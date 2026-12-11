"""Train a loop adapter on a frozen Qwen3.5-architecture model (bm-918): upstream ``train_loop.py`` recipe in PyTorch.

Data: an omk window corpus (``{"ids": [...], "role": [...]}`` JSONL, e.g.
``runs/v6_onpolicy/corpus_v1/train.roles.jsonl``), cut to ``--seq-len``. Each micro-batch samples a depth T
(``sample_depth``), runs the frozen stem once (no grad), builds the T=1 top-k teacher on the last ``--kl-window``
scored positions, and trains on the scored targets (role > 0); a ``--ret-frac`` share of rows is KL-only retention on
the window tail. ``--teacher-cache`` (bm-920): the rows AND the KL teacher come from an omk_qad QAD cache
(``train_NNNN.pt`` shards: ``x`` / ``role`` / top-k ``idx`` / log-prob ``val`` per position) instead of ``--data`` and
the frozen base at T=1, so a loop on a quantized base (the v6 ternary) learns toward the cache's teacher (v6 BF16).
Optimizer = upstream's seven AdamW groups (gate / gamma / slow / decayed low-rank / LoRA), each
clipped to grad norm 1, warmup + cosine (``lr_at``); phase A = ``--freeze-lora-steps``, phase B = ``--anchor-dropout``
/ ``--lam-margin`` / ``--lam-prog``.

Run plumbing (omk_qad.runctl): one process per ``--out`` (RunLock), ``<out>/control`` = run | pause | drain (drain saves
and exits 0 with ``LOOP_DRAINED``), ``state.json``, numbered adapter snapshots ``ckpt_<step>.safetensors`` (+ ``.json``,
upstream format: keep ``--keep``), ``last.pt`` (adapter + optimizer + rng + step) -> rerun resumes; ``ckpt_best`` on the
held-out state-gain score. Telemetry per step: loss / CE / KL, grad norm total + per group, clip factor, update / weight
ratio, tokens, depth, s/step, peak GiB; gate diagnostics every 10 steps; optional W&B (``--wandb-project``).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from ..runctl import Control, RunLock, State, atomic_json, atomic_torch_save
from .losses import (
    chunked_ce,
    lr_at,
    pass_weights,
    sample_depth,
    scored_positions,
    step_loss,
    topk_teacher,
)
from .model import LoopConfig, LoopedModel

NO_WD = (".norm", "gamma", "delta_kappa", "dkappa_", "g_state", "g_mix", "pass_delta", "rem_delta")


def say(msg: str) -> None:
    """Timestamped log line."""
    print(f"[loop {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def is_lora(k: str) -> bool:
    """LoRA group key (upstream ``_is_lora_group``)."""
    return "lora_" in k or "pass_delta" in k or "rem_delta" in k


def opt_groups(model: LoopedModel, a) -> list[dict]:
    """Upstream's seven AdamW groups -> ``[{name, keys, params, lr, wd}]``."""
    named = dict(model.named_adapter_params())
    keys = list(named)
    no_wd = {k for k in keys if any(p in k for p in NO_WD)}
    g_state = [k for k in keys if not is_lora(k) and k.endswith("g_state_base")]
    g_mix = [k for k in keys if not is_lora(k) and k.endswith("g_mix_base")]
    g_gamma = [k for k in keys if not is_lora(k) and k.endswith(".gamma")]
    g_wd = [k for k in keys if not is_lora(k) and k not in no_wd]
    l_wd = [k for k in keys if is_lora(k) and k not in no_wd]
    l_nowd = [k for k in keys if is_lora(k) and k in no_wd]
    taken = set(g_state) | set(g_mix) | set(g_gamma) | set(g_wd) | set(l_wd) | set(l_nowd)
    g_slow = [k for k in keys if k not in taken]
    gate_lr = a.gate_lr if a.gate_lr is not None else a.lr
    spec = [("gate_state_nowd", g_state, gate_lr, 0.0), ("gate_gmix_nowd", g_mix, a.lr, 0.0),
            ("gate_gamma_nowd", g_gamma, a.lr / math.sqrt(max(1, len(g_gamma))), 0.0),
            ("gate_slow_nowd", g_slow, 0.4 * a.lr, 0.0), ("gate_wd", g_wd, a.lr, 0.01),
            ("lora_wd", l_wd, a.lora_lr, 0.01), ("lora_nowd", l_nowd, a.lora_lr, 0.0)]
    out = []
    for name, ks, lr, wd in spec:
        if ks:
            out.append({"name": name, "keys": ks, "params": [named[k] for k in ks], "base_lr": lr, "lr": lr,
                        "weight_decay": wd})
    assert sum(len(g["keys"]) for g in out) == len(keys), "every adapter tensor in exactly one group"
    return out


class Rows:
    """Windows of a role-tagged JSONL, cut to ``seq_len`` (rows with no scored target are dropped)."""

    def __init__(self, path: str, seq_len: int, limit: int = 0):
        """Load ids + role."""
        self.rows = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                ids, role = r["ids"][:seq_len], r.get("role", [1] * len(r["ids"]))[:seq_len]
                if any(x > 0 for x in role[1:]):
                    self.rows.append((r.get("id", str(len(self.rows))), ids, role))
                if limit and len(self.rows) >= limit:
                    break

    def tensors(self, i: int, device: str) -> tuple[str, torch.Tensor, torch.Tensor]:
        """Row i as ``(id, ids [1, L], role [L])``."""
        rid, ids, role = self.rows[i]
        return rid, torch.tensor([ids], device=device), torch.tensor(role, device=device)


class CacheRows:
    """``--teacher-cache``: the windows of an omk_qad QAD cache with their cached teacher top-k (bm-920).

    Same ``rows`` / ``tensors`` contract as ``Rows`` (rows with no scored target dropped), plus ``teacher(i, pos)`` =
    the cached ``(idx, logprob)`` at hidden positions ``pos`` (position j predicts token j + 1, as ``idx`` / ``val``
    of the cache). Shards are memory-mapped; ``check`` refuses positions the cache did not score (a GGUF-teacher cache
    leaves unscored positions empty: their top-k log-probs do not sum to <= 1).
    """

    def __init__(self, cache: str, seq_len: int, limit: int = 0):
        """Index the cache's rows."""
        self.cache, self.seq_len = Path(cache), seq_len
        meta = json.loads((self.cache / "cache.json").read_text())
        self.n_seq, self.shard, self.topk = int(meta["n_seq"]), int(meta["shard"]), int(meta["topk"])
        self.open: dict[int, dict] = {}
        self.rows = []
        for r in range(self.n_seq):
            sh, j = self._shard(r // self.shard), r % self.shard
            role = sh["role"][j][:seq_len] if "role" in sh else torch.ones(sh["x"].shape[1], dtype=torch.int8)
            if bool((role[1:] > 0).any()):
                self.rows.append(r)
            if limit and len(self.rows) >= limit:
                break

    def _shard(self, k: int) -> dict:
        if k not in self.open:
            self.open[k] = torch.load(self.cache / f"train_{k:04d}.pt", mmap=True, weights_only=True)
        return self.open[k]

    def tensors(self, i: int, device: str) -> tuple[str, torch.Tensor, torch.Tensor]:
        """Row i as ``(id, ids [1, L], role [L])``."""
        r = self.rows[i]
        sh, j = self._shard(r // self.shard), r % self.shard
        ids = sh["x"][j][: self.seq_len].long()
        role = sh["role"][j][: self.seq_len] if "role" in sh else torch.ones(len(ids), dtype=torch.int8)
        return f"cache{r}", ids[None].to(device), role.to(device)

    def teacher(self, i: int, pos: torch.Tensor, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached teacher at hidden positions ``pos`` of row i: ``(idx long [1, P, k], logprob f32 [1, P, k])``."""
        r = self.rows[i]
        sh, j = self._shard(r // self.shard), r % self.shard
        pc = pos.cpu()
        idx, lp = sh["idx"][j][pc].long(), sh["val"][j][pc].float()
        mass = torch.logsumexp(lp, -1)
        if not bool(torch.isfinite(lp).all()) or float(mass.max()) > 1e-2:
            raise SystemExit(f"LOOP_FAIL --teacher-cache row {r}: cached top-k at {int((mass > 1e-2).sum())} of "
                             f"{len(pc)} positions is not a log-probability (unscored by the cache's teacher?)")
        return idx[None].to(device), lp[None].to(device)


@torch.no_grad()
def state_gain(model: LoopedModel, rows: Rows, device: str, passes=(2, 3)) -> dict:
    """Held-out NLL on scored targets: stock T=1, 1-pass same-LoRA control, T=2.. (upstream eval_state_gain_suite).

    Also by target position bucket (0-4k / 4-8k / 8k+).
    """
    was = model.training
    model.eval()
    head = model.lm.get_output_embeddings()
    acc: dict[str, list[float]] = {}

    def add(name: str, pos: torch.Tensor, nll_tok: torch.Tensor) -> None:
        for b, m in (("all", torch.ones_like(pos, dtype=torch.bool)), ("p0_4k", pos + 1 < 4096),
                     ("p4_8k", (pos + 1 >= 4096) & (pos + 1 < 8192)), ("p8k", pos + 1 >= 8192)):
            x = acc.setdefault(f"{name}.{b}", [0.0, 0])
            x[0] += nll_tok[m].sum().item()
            x[1] += int(m.sum().item())

    def tok_nll(h: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, h.shape[1], 256):
            lg = head(h[:, s:s + 256]).float()
            out.append(torch.nn.functional.cross_entropy(lg[0], tgt[0, s:s + 256], reduction="none"))
        return torch.cat(out)

    for i in range(len(rows.rows)):
        _, ids, role = rows.tensors(i, device)
        pos = scored_positions(role)
        tgt = ids[:, pos + 1]
        anchor, s0, ctx = model.compute_stem(ids)
        add("nll_base_t1", pos, tok_nll(model.head_t1(s0, ctx, pos, skip_lm_head=True), tgt))
        add("nll_control_t1", pos, tok_nll(model.forward_control_t1(anchor, ctx, pos, skip_lm_head=True), tgt))
        for t in passes:
            h = model.forward_from_stem(anchor, s0, ctx, t, deep_supervision=False, logit_slice=pos, skip_lm_head=True)
            add(f"nll_t{t}", pos, tok_nll(h, tgt))
    model.train(was)
    res = {k: round(s / max(n, 1), 5) for k, (s, n) in acc.items()}
    res["val_tokens"] = acc["nll_base_t1.all"][1]
    res["state_gain_t2"] = round(res["nll_control_t1.all"] - res["nll_t2.all"], 5)
    if "nll_t3.all" in res:
        res["prog_gain_t3"] = round(res["nll_t2.all"] - res["nll_t3.all"], 5)
    res.update(model.gate_diagnostics())
    return res


def val_score(v: dict, a) -> float:
    """Upstream's best-checkpoint score (lower = better; closed channel penalised)."""
    if a.lam_prog > 0.0:
        s = v.get("nll_t3.all", 99.0)
        if v.get("state_gain_t2", 0.0) <= 0.005 or v.get("prog_gain_t3", 0.0) <= 0.001:
            s += 0.25
        return s
    s = v.get("nll_t2.all", 99.0)
    return s + (0.25 if v.get("state_gain_t2", 0.0) <= 0.002 else 0.0)


def build_args(argv=None):
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None, help="role-tagged window JSONL (train); or --teacher-cache")
    ap.add_argument("--teacher-cache", default=None,
                    help="omk_qad QAD cache dir: training rows + their cached top-k teacher (e.g. v6 BF16) replace "
                         "--data and the T=1 self-teacher (bm-920: loop on a quantized base)")
    ap.add_argument("--eval", default=None, help="role-tagged window JSONL (held-out state-gain validation)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-train-passes", type=int, default=4)
    ap.add_argument("--t2-prob", type=float, default=0.45)
    ap.add_argument("--force-passes", type=int, default=0)
    ap.add_argument("--multi-coda-ds", action="store_true", help="supervise every pass (default: final pass only)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate-lr", type=float, default=None)
    ap.add_argument("--lora-lr", type=float, default=3e-5)
    ap.add_argument("--delta-rms-match", action="store_true")
    ap.add_argument("--force-plain-delta", action="store_true",
                    help="evaluate an --init-from ckpt with delta_rms_match OFF even if trained with it "
                         "(= what an engine without rms-matched deltas computes; opencoti c14 r29)")
    ap.add_argument("--freeze-lora-steps", type=int, default=0)
    ap.add_argument("--anchor-dropout", type=float, default=0.0)
    ap.add_argument("--lam-margin", type=float, default=0.0)
    ap.add_argument("--state-margin", type=float, default=0.02)
    ap.add_argument("--lam-prog", type=float, default=0.0)
    ap.add_argument("--prog-margin", type=float, default=0.012)
    ap.add_argument("--lam-kl", type=float, default=0.1)
    ap.add_argument("--kl-window", type=int, default=256)
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--no-kl-on-all", action="store_true", help="no T=1 KL anchor on supervised rows")
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--mixer-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-layers", type=int, default=12)
    ap.add_argument("--core-start", type=int, default=24)
    ap.add_argument("--core-end", type=int, default=40)
    ap.add_argument("--init-from", default=None, help="warm-start adapter ckpt_*.safetensors (phase B from phase A)")
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--val-n", type=int, default=12)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default="")
    ap.add_argument("--wandb-name", default="")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    """Train."""
    a = build_args(argv)
    if bool(a.data) == bool(a.teacher_cache):
        raise SystemExit("give exactly one of --data / --teacher-cache (the cache carries its own rows)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = RunLock(out / "run.lock", "omk_qad.loop.train")
    ctl = Control(out / "control", "loop", log=say)
    state = State(out / "state.json", out=str(out))
    from ..ptq import load_text_causal_lm, use_torch_kernels

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dt = torch.bfloat16 if a.device != "cpu" else torch.float32
    lm, _ = load_text_causal_lm(a.model, a.device, dt)
    if a.device == "cpu":
        use_torch_kernels(lm)
    drm = bool(a.delta_rms_match)
    if a.init_from:
        meta = json.loads(Path(a.init_from).with_suffix(".json").read_text())
        drm = drm or bool(meta.get("loop_config", meta).get("delta_rms_match", False))
    if a.force_plain_delta:
        drm = False
    cfg = LoopConfig(core_start=a.core_start, core_end=a.core_end, num_passes=a.max_train_passes,
                     mixer_rank=a.mixer_rank, entry_rank=a.mixer_rank, lora_rank=a.lora_rank,
                     coda_lora_rank=a.coda_lora_rank, coda_lora_layers=a.coda_lora_layers, deep_supervision=True,
                     grad_checkpoint=True, max_passes=max(8, a.max_train_passes), delta_rms_match=drm,
                     anchor_dropout=a.anchor_dropout)
    model = LoopedModel(lm, cfg)
    if a.init_from:
        say(f"LOOP_INIT_FROM {a.init_from} {model.load_adapters(a.init_from, strict=False)['loaded']} tensors")
    model.train()
    groups = opt_groups(model, a)
    opt = torch.optim.AdamW([{k: v for k, v in g.items() if k in ("params", "lr", "weight_decay")} for g in groups],
                            betas=(0.9, 0.999), eps=1e-8)
    train = CacheRows(a.teacher_cache, a.seq_len, a.train_limit) if a.teacher_cache else Rows(a.data, a.seq_len,
                                                                                                a.train_limit)
    val = Rows(a.eval, a.seq_len, a.val_n) if a.eval and a.val_every > 0 else None
    head = lm.get_output_embeddings()
    start, best = 0, float("inf")
    last = out / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=a.device, weights_only=False)
        for k in ("teacher_cache", "data"):
            if (st.get("args") or {}).get(k, getattr(a, k)) != getattr(a, k):
                raise SystemExit(f"RUN_REFUSED resume: --{k.replace('_', '-')} {getattr(a, k)} differs from the "
                                 f"run's {st['args'][k]}")
        with torch.no_grad():
            for k, p in model.named_adapter_params():
                p.copy_(st["adapter"][k].to(p.device))
        opt.load_state_dict(st["opt"])
        rng.setstate(st["rng"])
        start, best = int(st["step"]), float(st.get("best", best))
        say(f"LOOP_RESUME step {start}")
    say(f"LOOP_START params {model.num_trainable_parameters():,} rows {len(train.rows)} seq {a.seq_len} "
        f"teacher {'cache ' + a.teacher_cache if a.teacher_cache else 'T=1 self'} steps {a.steps} "
        f"groups {[(g['name'], len(g['keys'])) for g in groups]} drm {drm}")
    wb = None
    if a.wandb_project:
        import wandb

        wb = wandb.init(project=a.wandb_project, name=a.wandb_name or out.name, config=vars(a), resume="allow",
                        id=(out / "wandb_id").read_text().strip() if (out / "wandb_id").exists() else None)
        (out / "wandb_id").write_text(wb.id)
    if val is not None and start == 0:
        v0 = state_gain(model, val, a.device)
        say(f"LOOP_VAL step 0 {json.dumps(v0)}")
        with (out / "val.jsonl").open("a") as f:
            f.write(json.dumps({"step": 0, **v0}) + "\n")

    def save(step: int, tag: str) -> None:
        atomic_torch_save({"adapter": {k: v.cpu() for k, v in model.trainable_state().items()},
                           "opt": opt.state_dict(), "rng": rng.getstate(), "step": step, "best": best,
                           "args": vars(a)}, last)
        if tag:
            model.save_adapters(out / f"ckpt_{step}.safetensors", extra={"step": step, "T_max": a.max_train_passes})
            snaps = sorted(out.glob("ckpt_[0-9]*.safetensors"), key=lambda p: int(p.stem.split("_")[1]))
            for p in snaps[:-a.keep] if a.keep > 0 else []:
                p.unlink()
                p.with_suffix(".json").unlink(missing_ok=True)

    with (out / "train.jsonl").open("a") as logf:
        for step in range(start, a.steps):
            mode = ctl.boundary()
            if mode == "drain":
                save(step, "")
                state.update(status="drained", step=step)
                say(f"LOOP_DRAINED step {step} (rerun resumes)")
                ctl.restore()
                lock.release()
                return
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats() if a.device != "cpu" else None
            lora_frozen = a.freeze_lora_steps > 0 and step < a.freeze_lora_steps
            opt.zero_grad(set_to_none=True)
            rec = {"step": step, "Ts": [], "loss": 0.0, "ce": 0.0, "kl": 0.0, "tokens": 0, "ret": 0}
            for _ in range(max(1, a.grad_accum)):
                n_pass = a.force_passes or sample_depth(rng, a.max_train_passes, a.t2_prob)
                weights = pass_weights(n_pass, final_only=not a.multi_coda_ds)
                is_ret = rng.random() < a.ret_frac
                ri = rng.randrange(len(train.rows))
                _, ids, role = train.tensors(ri, a.device)
                anchor, s0, ctx = model.compute_stem(ids)
                pos_all = scored_positions(role)
                ref = None
                if is_ret or (not a.no_kl_on_all and a.lam_kl > 0):
                    n = ids.shape[1]
                    rpos = (torch.arange(max(0, n - 1 - a.kl_window), n - 1, device=a.device) if is_ret
                            else pos_all[-a.kl_window:])
                    if a.teacher_cache:
                        idx, lp = train.teacher(ri, rpos, a.device)
                    else:
                        with torch.no_grad():
                            idx, lp = topk_teacher(model.head_t1(s0, ctx, rpos), a.kl_topk)
                    ref = (rpos, idx, lp)
                force_carry, ce_ao, ce_prev = False, None, None
                if not is_ret and not lora_frozen:
                    if a.anchor_dropout > 0 and rng.random() < a.anchor_dropout:
                        force_carry = True
                    elif a.lam_margin > 0 or (n_pass >= 3 and a.lam_prog > 0):
                        model.eval()
                        with torch.no_grad():
                            tgt = ids[:, pos_all + 1]
                            if a.lam_margin > 0:
                                ce_ao = chunked_ce(head, model.forward_control_t1(anchor, ctx, pos_all, True), tgt)
                            if n_pass >= 3 and a.lam_prog > 0:
                                h = model.forward_from_stem(anchor, s0, ctx, n_pass - 1, deep_supervision=False,
                                                            logit_slice=pos_all, skip_lm_head=True)
                                ce_prev = chunked_ce(head, h, tgt)
                        model.train()
                loss, aux = step_loss(model, anchor, s0, ctx, ids, role, weights, is_ret, a.kl_window, ref, a.lam_kl,
                                      a.lam_margin, a.state_margin, a.lam_prog, a.prog_margin, force_carry, ce_ao,
                                      ce_prev)
                (loss / max(1, a.grad_accum)).backward()
                rec["Ts"].append(n_pass)
                rec["loss"] += loss.item() / max(1, a.grad_accum)
                rec["kl"] += float(torch.as_tensor(aux["kl"]).detach()) / max(1, a.grad_accum)
                rec["ce"] += (aux["ce_terms"][-1].item() if aux["ce_terms"] else 0.0) / max(1, a.grad_accum)
                rec["tokens"] += int(ids.shape[1])
                rec["ret"] += int(is_ret)
                del anchor, s0, ctx, loss, aux
            scale = lr_at(step, a.steps)
            lscale = (lr_at(step - a.freeze_lora_steps, max(1, a.steps - a.freeze_lora_steps))
                      if (a.freeze_lora_steps > 0 and step >= a.freeze_lora_steps) else scale)
            tot_sq = 0.0
            before = {}
            for g, pg in zip(groups, opt.param_groups):
                if lora_frozen and g["name"].startswith("lora_"):
                    for p in g["params"]:
                        p.grad = None
                gn = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in g["params"] if p.grad is not None))
                tot_sq += gn * gn
                clip = min(1.0, 1.0 / (gn + 1e-6))
                for p in g["params"]:
                    if p.grad is not None:
                        p.grad.mul_(clip)
                rec[f"gnorm/{g['name']}"] = round(gn, 5)
                rec[f"clip/{g['name']}"] = round(clip, 4)
                pg["lr"] = g["base_lr"] * (lscale if g["name"].startswith("lora_") else scale)
                before[g["name"]] = [p.detach().clone() for p in g["params"]]
            rec["grad_norm"] = math.sqrt(tot_sq)
            if not (math.isfinite(rec["grad_norm"]) and math.isfinite(rec["loss"])):
                raise SystemExit(f"LOOP_FAIL non-finite at step {step}: loss {rec['loss']} grad {rec['grad_norm']}")
            opt.step()
            for g in groups:
                num = sum(float((p.detach() - b).float().pow(2).sum()) for p, b in zip(g["params"], before[g["name"]]))
                den = sum(float(b.float().pow(2).sum()) for b in before[g["name"]])
                rec[f"upd/{g['name']}"] = math.sqrt(num) / (math.sqrt(den) + 1e-12)
            del before
            rec.update(lr_scale=scale, lora_frozen=lora_frozen, sec=round(time.time() - t0, 2),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device != "cpu" else 0.0)
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == a.steps:
                rec.update(model.gate_diagnostics())
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            say(f"step {step} Ts={rec['Ts']} loss {rec['loss']:.4f} ce {rec['ce']:.4f} kl {rec['kl']:.4f} "
                f"gnorm {rec['grad_norm']:.3f} {rec['sec']:.1f}s peak {rec['peak_gb']} GiB")
            if wb is not None:
                wb.log(rec, step=step)
            state.update(status="training", step=step + 1, loss=rec["loss"])
            if val is not None and ((step + 1) % a.val_every == 0 or step + 1 == a.steps):
                v = state_gain(model, val, a.device)
                with (out / "val.jsonl").open("a") as f:
                    f.write(json.dumps({"step": step + 1, **v}) + "\n")
                say(f"LOOP_VAL step {step + 1} {json.dumps(v)}")
                if wb is not None:
                    wb.log({f"val/{k}": x for k, x in v.items()}, step=step)
                sc = val_score(v, a)
                if sc < best:
                    best = sc
                    model.save_adapters(out / "ckpt_best.safetensors",
                                        extra={"step": step + 1, "T_max": a.max_train_passes, "val": v})
                    say(f"LOOP_BEST step {step + 1} score {sc:.5f}")
            if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
                save(step + 1, "ckpt")
    model.save_adapters(out / "final.safetensors", extra={"step": a.steps, "T_max": a.max_train_passes})
    atomic_json(out / "summary.json", {"steps": a.steps, "best": best})
    state.update(status="done", step=a.steps)
    say(f"LOOP_DONE {out / 'final.safetensors'}")
    ctl.restore()
    lock.release()


if __name__ == "__main__":
    sys.exit(main())
