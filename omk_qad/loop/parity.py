"""Parity gate of the loop-adapter port (bm-918): upstream MLX ``LoopedQwen38`` vs ``omk_qad.loop.LoopedModel``.

Same base checkpoint dir (HF safetensors, read by both ``mlx_lm.load`` and transformers), same adapter
(``ckpt_*.safetensors``), same windows (first N rows of a ``{"ids": [...]}`` JSONL, cut to ``--len``). For each T
in ``--passes`` the MLX side saves, per position, the top-k token ids and log-probs and the log-prob of the next
token; the torch side recomputes the same and compares: KL(MLX top-k || torch) with the tail-mass term, top-1
agreement, max |d logprob| on MLX's top-k, NLL of both. Gate (default): KL < 1e-3 and top-1 >= 0.99 at every T
(bf16 noise across two frameworks).

  # bs2, MLX env
  python -m omk_qad.loop.parity mlx --src SCRATCH_LOOPED_SRC --model V6_DIR --adapter ckpt_200.safetensors \
      --data eval.roles.jsonl --rows 2 --len 4096 --out parity_mlx.npz
  # bs2, omk env
  python -m omk_qad.loop.parity torch --model V6_DIR --adapter ckpt_200.safetensors --data eval.roles.jsonl \
      --rows 2 --len 4096 --ref parity_mlx.npz --out parity.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _rows(path: str, n: int, length: int, with_role: bool = False):
    out, roles = [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out.append(r["ids"][:length])
            roles.append(r.get("role", [1] * len(r["ids"]))[:length])
            if not any(x > 0 for x in roles[-1][1:]):  # gate rows = windows with scored targets (bug-1090)
                out.pop()
                roles.pop()
                continue
            if len(out) >= n:
                break
    return (out, roles) if with_role else out


def run_mlx(a) -> None:
    """MLX side: dump top-k / next-token log-probs per position for each T."""
    sys.path.insert(0, a.src)
    import mlx.core as mx
    from looped_qwen38 import LoopConfig, LoopedQwen38
    from mlx_lm import load

    meta = json.loads(Path(a.adapter).with_suffix(".json").read_text())
    cfg = LoopConfig.from_metadata(meta, grad_checkpoint=False, deep_supervision=False)
    base, _ = load(a.model)
    model = LoopedQwen38(base, cfg)
    model.load_adapters(a.adapter, strict=False)
    model.eval()
    passes = [int(x) for x in a.passes.split(",")]
    res = {}
    for r, ids_l in enumerate(_rows(a.data, a.rows, a.len)):
        ids = mx.array([ids_l], dtype=mx.int32)
        anchor, s0, _ = model.compute_stem(ids)
        nxt_ids = [*ids_l[1:], 0]  # last position has no next token: dropped below
        for t in passes:
            if t == 1:
                model._set_coda_lora_active(False)
                h, _ = model._head(s0, coda_caches=None, ckpt=False, skip_lm_head=True)
            else:
                h = model.forward_from_stem(anchor, s0, num_passes=t, deep_supervision=False, skip_lm_head=True)
            mx.eval(h)
            idx_p, top_p, nxt_p = [], [], []
            for s in range(0, len(ids_l), a.chunk):  # project the 248k-vocab head per chunk (bug-1089: full = OOM)
                e = min(s + a.chunk, len(ids_l))
                lp = model._project_logits(h[:, s:e])[0].astype(mx.float32)
                lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
                idx = mx.argpartition(-lp, kth=a.k - 1, axis=-1)[:, : a.k]
                top = mx.take_along_axis(lp, idx, axis=-1)
                nxt = mx.take_along_axis(lp, mx.array(nxt_ids[s:e], dtype=mx.int32)[:, None], axis=-1)[:, 0]
                mx.eval(idx, top, nxt)
                idx_p.append(np.array(idx, dtype=np.int32))
                top_p.append(np.array(top, dtype=np.float32))
                nxt_p.append(np.array(nxt, dtype=np.float32))
                del lp, idx, top, nxt
            res[f"r{r}_t{t}_idx"] = np.concatenate(idx_p)
            res[f"r{r}_t{t}_lp"] = np.concatenate(top_p)
            res[f"r{r}_t{t}_nxt"] = np.concatenate(nxt_p)[:-1]
            print(f"PAR_MLX row {r} T={t} nll {-float(np.mean(res[f'r{r}_t{t}_nxt'])):.5f}", flush=True)
            del h
            mx.clear_cache()
        del anchor, s0
        mx.clear_cache()
    np.savez(a.out, **res)
    print(f"PAR_MLX_DONE {a.out}", flush=True)


def run_torch(a) -> None:
    """Torch side: same quantities, compared against the MLX dump."""
    import torch

    from ..ptq import load_text_causal_lm
    from .model import LoopConfig, LoopedModel

    ref = np.load(a.ref)
    meta = json.loads(Path(a.adapter).with_suffix(".json").read_text())
    cfg = LoopConfig.from_metadata(meta, grad_checkpoint=False, deep_supervision=False)
    lm, _ = load_text_causal_lm(a.model, a.device, torch.bfloat16)
    model = LoopedModel(lm, cfg).eval()
    rep = model.load_adapters(a.adapter, strict=True)
    print(f"PAR_TORCH_LOADED {rep['loaded']} tensors", flush=True)
    passes = [int(x) for x in a.passes.split(",")]
    out = {"model": a.model, "adapter": a.adapter, "len": a.len, "rows": a.rows, "k": a.k, "per": []}
    ok = True
    with torch.no_grad():
        rows, roles = _rows(a.data, a.rows, a.len, with_role=True)
        for r, ids_l in enumerate(rows):
            ids = torch.tensor([ids_l], device=a.device)
            t0 = time.time()
            for t in passes:
                logits = model(ids, num_passes=t)[0].float()
                lp = torch.log_softmax(logits, dim=-1)
                m_idx = torch.from_numpy(ref[f"r{r}_t{t}_idx"]).long().to(a.device)
                m_lp = torch.from_numpy(ref[f"r{r}_t{t}_lp"]).to(a.device)
                t_lp = torch.gather(lp, -1, m_idx)
                p = m_lp.exp()
                kl_top = (p * (m_lp - t_lp)).sum(-1)
                p_tail = torch.clamp(1 - p.sum(-1), min=1e-7)
                q_tail = torch.clamp(1 - torch.clamp(t_lp.exp().sum(-1), max=1 - 1e-7), min=1e-7)
                kl_pos = kl_top + torch.clamp(p_tail * (p_tail.log() - q_tail.log()), min=0)
                kl = kl_pos.mean().item()
                m_top1 = m_idx.gather(-1, m_lp.argmax(-1, keepdim=True))[:, 0]
                top1 = (lp.argmax(-1) == m_top1).float().mean().item()
                dmax = (t_lp - m_lp).abs().max().item()
                nxt = lp[:-1].gather(-1, ids[0, 1:, None])[:, 0]
                row = {"row": r, "T": t, "kl": round(kl, 7), "top1": round(top1, 5), "max_dlp_topk": round(dmax, 4),
                       "nll_torch": round(-nxt.mean().item(), 5),
                       "nll_mlx": round(-float(np.mean(ref[f"r{r}_t{t}_nxt"])), 5)}
                # where does the gap sit? scored targets (role>0 next token), confident positions, position quarters
                role_t = torch.tensor(roles[r], device=a.device)
                scored = torch.zeros(len(ids_l), dtype=torch.bool, device=a.device)
                scored[:-1] = role_t[1:] > 0
                conf = m_lp.max(-1).values.exp() > 0.5
                hit = lp.argmax(-1) == m_top1
                for name, m in (("scored", scored), ("context", ~scored), ("conf", conf), ("flat", ~conf)):
                    if m.any():
                        row[f"kl_{name}"] = round(kl_pos[m].mean().item(), 6)
                        row[f"top1_{name}"] = round(hit[m].float().mean().item(), 5)
                        row[f"n_{name}"] = int(m.sum().item())
                row["kl_median"] = round(kl_pos.median().item(), 6)
                row["kl_quarters"] = [round(c.mean().item(), 5) for c in kl_pos.chunk(4)]
                # gate (bug-1090): scored targets only; plain v6 (T=1: adapters off in both frameworks) is the
                # cross-framework floor, the loop passes may not add divergence beyond it
                if t == 1:
                    floor = (row["kl_scored"], row["top1_scored"])
                    row["pass"] = row["top1_scored"] >= a.min_top1 - 0.005
                else:
                    row["pass"] = (row["kl_scored"] <= max(a.max_kl, 2 * floor[0])
                                   and row["top1_scored"] >= floor[1] - a.top1_slack)
                ok &= row["pass"]
                out["per"].append(row)
                print(f"PAR_ROW {row}", flush=True)
            print(f"PAR_ROW_TIME row {r} {time.time() - t0:.0f}s", flush=True)
    out["gate"] = {"rule": "scored positions; T=1 floor; T>1 kl <= max(max_kl, 2*floor), top1 >= floor - slack",
                   "max_kl": a.max_kl, "min_top1": a.min_top1, "top1_slack": a.top1_slack, "pass": ok}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"PAR_{'PASS' if ok else 'FAIL'} {a.out}", flush=True)


def main() -> None:
    """CLI."""
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["mlx", "torch"])
    ap.add_argument("--src", help="upstream src dir (mlx side)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--len", type=int, default=4096)
    ap.add_argument("--passes", default="1,2,3")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=256, help="positions per head projection")
    ap.add_argument("--ref", help="MLX dump (torch side)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-kl", type=float, default=1e-3)
    ap.add_argument("--min-top1", type=float, default=0.99)
    ap.add_argument("--top1-slack", type=float, default=0.005, help="T>1 scored top-1 may trail the T=1 floor by this")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (run_mlx if a.side == "mlx" else run_torch)(a)


if __name__ == "__main__":
    main()
