# SPDX-License-Identifier: Apache-2.0
"""Position- and role-bucketed held-out NLL of a model at T=1 and, with a loop adapter, at T=2.. (bm-918 / bm-920).

The torch port of ``omnimergekit/recipes/omnimergeloop_v6/bm918_nll_probe.py`` (which drove upstream's MLX model) on
omk_qad.loop's own ``LoopedModel``:

    python -m omk_qad.loop.probe --model DIR --data eval.roles.jsonl [--adapter ckpt.safetensors --passes 2,3] \
        [--every 3] [--seq-len 16384] --out probe.jsonl --summary probe.summary.json

Every target after the first token is scored (position j predicts token j + 1, as the bm-918 probe). Buckets, by
the target's position ``p`` and its corpus role code: ``all``, ``scored`` (role > 0: what the loop trainer's
validation scores), ``p0_4k`` / ``p4_8k`` / ``p8k``, ``role<r>`` and ``role<r>_<position bucket>``.

- No ``--adapter``: the plain model at T=1 (the baseline of a base, e.g. the dense ternary).
- ``--adapter``: T=1 = the stock head (coda LoRA off, as the trainer's ``nll_base_t1``) and T=n =
  ``forward_from_stem(n)``; the loop config is the adapter's ``.json`` (``loop_config``), refused on any mismatch.

One JSON line per window (``id``, ``L``, ``sec``, ``buckets`` = {bucket: {T: [sum, n]}}), appended: a rerun skips the
windows already in ``--out`` (resumable). ``--summary`` = token-weighted mean NLL per bucket and T, ``gain_t<n>`` =
nll_t1 - nll_t<n> (> 0: the loop helps), written atomically after every window.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import torch

POS_EDGES = (4096, 8192)


def pos_bucket(p: int) -> str:
    """Bucket of a target position (the loop trainer's names)."""
    return "p0_4k" if p < POS_EDGES[0] else "p4_8k" if p < POS_EDGES[1] else "p8k"


def bucket_sums(ces: dict[int, torch.Tensor], role: list[int]) -> dict[str, dict[str, list]]:
    """{bucket: {T: [sum, n]}} of per-target NLLs ``ces[T]`` (target j + 1 of position j)."""
    out: dict[str, dict[str, list]] = {}
    n = next(iter(ces.values())).numel()
    pos = torch.arange(1, n + 1)
    r = torch.tensor(role[1:n + 1])
    masks = {"all": torch.ones(n, dtype=torch.bool), "scored": r > 0,
             "p0_4k": pos < POS_EDGES[0], "p4_8k": (pos >= POS_EDGES[0]) & (pos < POS_EDGES[1]),
             "p8k": pos >= POS_EDGES[1]}
    for code in sorted(set(r.tolist())):
        masks[f"role{code}"] = r == code
        for pb in ("p0_4k", "p4_8k", "p8k"):
            masks[f"role{code}_{pb}"] = (r == code) & masks[pb]
    for b, m in masks.items():
        k = int(m.sum())
        if k:
            out[b] = {str(t): [round(float(c[m].double().sum()), 6), k] for t, c in ces.items()}
    return out


def summarise(lines: list[dict]) -> dict:
    """Token-weighted mean NLL per bucket and T, and the gain of every T > 1 over T = 1."""
    acc: dict[str, dict[str, list[float]]] = {}
    for ln in lines:
        for b, per in ln["buckets"].items():
            a = acc.setdefault(b, {})
            for t, (s, n) in per.items():
                x = a.setdefault(t, [0.0, 0])
                x[0] += s
                x[1] += n
    out = {}
    for b in sorted(acc):
        ts = sorted(acc[b], key=int)
        row = {f"nll_t{t}": round(acc[b][t][0] / max(acc[b][t][1], 1), 5) for t in ts}
        row["tokens"] = acc[b][ts[0]][1]
        for t in ts[1:]:
            row[f"gain_t{t}"] = round(row["nll_t1"] - row[f"nll_t{t}"], 5)
        out[b] = row
    return out


def _tok_nll(h: torch.Tensor, head, tgt: torch.Tensor, chunk: int) -> torch.Tensor:
    """Per-token CE of normed hidden ``h`` [1, L, D] vs ``tgt`` [1, L], in chunks (no [L, vocab] tensor)."""
    out = []
    for s in range(0, h.shape[1], chunk):
        lg = head(h[:, s:s + chunk]).float()
        out.append(torch.nn.functional.cross_entropy(lg[0], tgt[0, s:s + chunk], reduction="none").cpu())
    return torch.cat(out)


def _loop_model(lm, adapter: Path, passes: list[int]):
    from .model import LoopConfig, LoopedModel

    meta = json.loads(adapter.with_suffix(".json").read_text())
    lc = dict(meta.get("loop_config", meta))
    known = {f.name for f in fields(LoopConfig)}
    unknown = sorted(set(lc) - known)
    if unknown:
        raise SystemExit(f"PROBE_FAIL {adapter}: loop_config fields this port does not know: {unknown}")
    lc.update(grad_checkpoint=False, deep_supervision=False, max_passes=max([lc.get("max_passes", 8), *passes]))
    model = LoopedModel(lm, LoopConfig(**lc))
    model.load_adapters(adapter, strict=True)  # a partial adapter would probe a different model
    model.eval()
    return model


@torch.no_grad()
def probe(a) -> dict:
    """Run the probe (see the module docstring); returns the summary."""
    from ..ptq import load_text_causal_lm, use_torch_kernels
    from ..runctl import atomic_json

    passes = [int(x) for x in a.passes.split(",") if x.strip()] if a.passes else []
    if passes and not a.adapter:
        raise SystemExit("PROBE_FAIL --passes needs --adapter (T > 1 is a loop adapter's)")
    if any(t < 2 for t in passes):
        raise SystemExit("PROBE_FAIL --passes lists T >= 2 (T = 1 is always measured)")
    out = Path(a.out)
    done = set()
    lines = []
    if out.exists():
        lines = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
        done = {ln["id"] for ln in lines}
    rows = []
    with open(a.data) as f:
        for i, line in enumerate(f):
            if i % a.every == 0:
                r = json.loads(line)
                rid = r.get("id", str(i))
                if rid not in done:
                    rows.append((rid, r["ids"][:a.seq_len], r.get("role", [1] * len(r["ids"]))[:a.seq_len]))
    print(f"PROBE_START windows todo {len(rows)} (done {len(done)}) T 1{''.join(f',{t}' for t in passes)} "
          f"adapter {a.adapter or '-'}", flush=True)
    t0 = time.time()
    dt = torch.bfloat16 if a.device != "cpu" else torch.float32
    lm, _ = load_text_causal_lm(a.model, a.device, dt)
    if a.device == "cpu":
        use_torch_kernels(lm)
    lm.eval()
    head = lm.get_output_embeddings()
    model = _loop_model(lm, Path(a.adapter), passes) if a.adapter else None
    print(f"PROBE_LOADED {time.time() - t0:.0f}s", flush=True)
    with out.open("a") as fo:
        for rid, ids_l, role in rows:
            ts = time.time()
            ids = torch.tensor([ids_l], device=a.device)
            tgt = ids[:, 1:]
            sl = slice(0, ids.shape[1] - 1)
            ces = {}
            if model is None:
                h = lm.model(input_ids=ids).last_hidden_state[:, sl]  # normed (HF text models end on the norm)
                ces[1] = _tok_nll(h, head, tgt, a.chunk)
            else:
                anchor, s0, ctx = model.compute_stem(ids)
                ces[1] = _tok_nll(model.head_t1(s0, ctx, sl, skip_lm_head=True), head, tgt, a.chunk)
                for t in passes:
                    h = model.forward_from_stem(anchor, s0, ctx, t, deep_supervision=False, logit_slice=sl,
                                                skip_lm_head=True)
                    ces[t] = _tok_nll(h, head, tgt, a.chunk)
            line = {"id": rid, "L": len(ids_l), "sec": round(time.time() - ts, 1), "buckets": bucket_sums(ces, role)}
            fo.write(json.dumps(line) + "\n")
            fo.flush()
            lines.append(line)
            summ = summarise(lines)
            atomic_json(Path(a.summary), {"windows": len(lines), "adapter": a.adapter or None, "model": a.model,
                                          "data": a.data, "every": a.every, "seq_len": a.seq_len, "buckets": summ})
            al = summ["all"]
            print(f"PROBE_WINDOW {len(lines)} {rid} L {len(ids_l)} {line['sec']}s all "
                  + " ".join(f"t{k[5:]} {v}" for k, v in al.items() if k.startswith("nll_t")), flush=True)
    summ = summarise(lines)
    print(f"PROBE_DONE {len(lines)} windows {time.time() - t0:.0f}s", flush=True)
    return summ


def main(argv=None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.loop.probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF dir of the base (e.g. the dense ternary, omk_qad export)")
    ap.add_argument("--data", required=True, help="role-tagged JSONL (ids, role, id), e.g. corpus_v1 eval.roles")
    ap.add_argument("--adapter", default="", help="loop adapter ckpt_*.safetensors (its .json holds loop_config)")
    ap.add_argument("--passes", default="", help="T values > 1 to measure with --adapter, e.g. 2,3")
    ap.add_argument("--every", type=int, default=1, help="take every Nth window")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    probe(ap.parse_args(argv))


if __name__ == "__main__":
    main()
