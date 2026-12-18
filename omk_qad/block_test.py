# SPDX-License-Identifier: Apache-2.0
"""Block-wise start test of the ternary QAD (bm-926 test 3, owner 2026-12-18 20:07 CET).

Which start does a ternary student want: the K-FAC seeds (A), plain ternarization (C), or a nested 7-level grid phase
re-rounded to ternary (B)? End to end, 400 steps of the 27B take ~14 h and show only the first 7 % of stage B. Here one
MoE layer's routed experts are trained alone on cached teacher data, so a step costs one layer instead of 40 and the
horizon can exceed stage B's per-expert token count.

  capture   ONE forward of the BF16 teacher (exact host n-gram table, the eager experts loop) over cache rows in the
            ``--seed`` order: for each ``--layers`` layer the routed experts' input x (post-norm, what router and
            experts see), the teacher's selection (top-k expert ids + routing weights) and its routed-experts output y
            (BF16), plus the layer's BF16 expert weights. ``--train-windows`` from the start of the order (the K-FAC
            factor windows are its first 512), ``--eval-windows`` from its end (never seen by factors or seeds).
            Shards of ``--shard`` windows per (layer, split); drainable / resumable at window granularity.
  train     one (layer, arm): only that layer's routed-expert latents, the trainer's machinery (fakequant.Latent:
            PTQ1_0 folded basis, 128-groups, top:86, fp16 latents, the cache's folded imatrix, Adafactor, unit-RMS
            clip, stochastic rounding), loss = relative MSE of the routed-experts output vs the teacher's, ROUTING FIXED
            to the teacher's selection and weights (router and shared expert are BF16 and frozen in every arm; the
            shared expert's output is the same in student and teacher and cancels in the loss).
              A  the K-FAC seeds (``--seeds``, kfac_round --save-latents files of this layer), ternary throughout
              C  plain ternarization of the BF16 weights (the gate's 0.5515 start), ternary throughout
              B  BF16 latents on the nested grid {-3..3} x d (``--grid-levels``) for ``--grid-frac`` of the steps,
                 then ``omk_qad.kfac_round --base-ckpt`` re-rounds them to ternary (GPTQ + STE, the BF16 factors),
                 fresh optimizer state, ``--warmup`` again, ternary for the rest.
            Schedule = stage B's: cosine from ``--lr`` to ``--min-lr`` over ``--steps`` with ``--warmup`` (B's phase 3
            restarts the warmup on the same clock). Each step reads ``--tokens-per-step`` tokens (whole windows, an
            epoch-wise shuffle of the train windows, a pure function of the step: resumable without sampler state).
            Held-out relative MSE at ~10 log-spaced steps (+ B's phase boundary before and after the re-round).
            Drain (``python -m omk_qad.runctl drain OUT``, SIGTERM, SIGUSR1): snapshot at the next step, exit 75; the
            same command resumes from the snapshot (latents, optimizer, RNG, evals). ``DONE.json`` is written last.
  table     BLK_TABLE lines from finished train dirs: per layer and eval step A / C / B and the A - C gap.

  python -m omk_qad.block_test capture --model DIR --cache CACHE --out CAP [--layers 8,33] [--train-windows 1536]
      [--eval-windows 128] [--seq 2048] [--seed 1] [--shard 16] [--min-free-gb 150]
  python -m omk_qad.block_test train --capture CAP --layer 8 --arm A|B|C --layout L.pt --imatrix CACHE/imatrix.gguf
      --llama-cpp DIR --out DIR [--seeds SEEDS] [--factors K] [--steps 5475] [--tokens-per-step 65536]
  python -m omk_qad.block_test table DIR...
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SPLITS = ("train", "eval")
STEMS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
NAMES = ("gate_up_proj", "down_proj")


def say(m: str) -> None:
    """Print one log line at once."""
    print(m, flush=True)


def parse_layers(spec: str) -> list[int]:
    """Comma list / a-b ranges."""
    return sorted({j for part in spec.split(",") for j in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)})


# ==================================================================================================== capture
def _shard_name(split: str, k: int) -> str:
    return f"{split}_{k:05d}.pt"


def capture_windows(n_rows: int, n_train: int, n_eval: int) -> dict[str, list[int]]:
    """Window indices (positions in the --seed row order): train from the start, eval from the end, disjoint."""
    if n_train + n_eval > n_rows:
        raise SystemExit(f"BLK_FAIL --train-windows {n_train} + --eval-windows {n_eval} > {n_rows} cached rows")
    return {"train": list(range(n_train)), "eval": list(range(n_rows - n_eval, n_rows))}


def capture_done(out: Path) -> dict | None:
    """``DONE.json`` of a finished capture whose shard files are all present with their recorded sizes, else None."""
    p = out / "DONE.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    ok = all((out / f).exists() and (out / f).stat().st_size == sz for f, sz in d.get("files", {}).items())
    return d if ok else None


def capture(a) -> None:
    """Forward the BF16 teacher over the windows; per layer and split, shards of (x, idx, w, y)."""
    from .kfac import _window, moe_of
    from .ptq import load_text_causal_lm
    from .runctl import atomic_json, atomic_torch_save, open_run
    from .train import CacheRows

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if capture_done(out):
        say(f"BLK_CAPTURE_DONE {out} (already complete)")
        return
    _lock, ctl, state = open_run(out, "omk_qad.block_test capture", log=say)
    layers = parse_layers(a.layers)
    meta = json.loads((Path(a.cache) / "cache.json").read_text())
    want = {k: getattr(a, k) for k in ("model", "cache", "seq", "seed", "train_windows", "eval_windows", "ple_table")}
    want["layers"] = layers
    mpath = out / "meta.json"
    if mpath.exists() and json.loads(mpath.read_text()).get("args") != want:
        raise SystemExit(f"BLK_REFUSED {out} holds a capture of other settings: "
                         f"{json.loads(mpath.read_text()).get('args')} != {want}")
    rows = CacheRows(a.cache, meta["n_seq"], meta["shard"], "shuffle", a.seed, anchor_teacher=True)
    wins = capture_windows(len(rows.rows), a.train_windows, a.eval_windows)
    device = torch.device(a.device)
    model, _ = load_text_causal_lm(a.model, str(device), torch.bfloat16, a.ple_table)
    model.config._experts_implementation = "eager"  # the loop the student trains with (and kfac instruments)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dec = list(model.model.layers)
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    named = {p: n for n, p in model.named_parameters()}
    for j in layers:
        ex = moe_of(dec[j])
        if ex is None:
            raise SystemExit(f"BLK_FAIL layer {j} has no routed experts")
        if ex.num_experts >= 2**15:
            raise SystemExit("BLK_FAIL expert ids do not fit int16")
        wf = out / f"weights_{j:02d}.pt"
        if not wf.exists():  # the BF16 expert weights (model basis) + their parameter names: the student's start
            atomic_torch_save({"names": {k: named[getattr(ex, k)] for k in NAMES},
                               **{k: getattr(ex, k).detach().to("cpu", torch.bfloat16).clone() for k in NAMES}}, wf)
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))
    per_tok = 2 * 2 * cfg.hidden_size + top_k * (2 + 4)  # x and y bf16, ids int16, weights fp32
    est = len(layers) * (a.train_windows + a.eval_windows) * a.seq * per_tok
    free = shutil.disk_usage(out).free
    have = sum(f.stat().st_size for f in out.rglob("*_*.pt"))
    if free - max(0, est - have) < a.min_free_gb * 2**30:
        raise SystemExit(f"BLK_REFUSED capture needs ~{est / 2**30:.1f} GiB ({have / 2**30:.1f} written): "
                         f"{out} has {free / 2**30:.1f} GiB free, floor {a.min_free_gb} GiB")
    if not mpath.exists():
        mpath.write_text(json.dumps({"args": want, "cache_identity": meta.get("identity"), "windows": wins,
                                     "rows": {s: [rows.rows[w] for w in wins[s]] for s in SPLITS},
                                     "hidden_act": cfg.hidden_act, "num_experts": ex.num_experts, "top_k": top_k,
                                     "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    say(f"BLK_CAPTURE_START layers {layers}: {a.train_windows} train + {a.eval_windows} eval windows x {a.seq} "
        f"tokens, ~{est / 2**30:.1f} GiB, {free / 2**30:.0f} GiB free")
    buf: dict[int, dict[str, list]] = {}

    def hook(_j):
        def h(_mod, args, output):
            x, idx, w = args[:3]
            b = buf[_j]
            b["x"].append(x.detach().to("cpu", torch.bfloat16))
            b["idx"].append(idx.detach().to("cpu", torch.int16))
            b["w"].append(w.detach().to("cpu", torch.float32))
            b["y"].append(output.detach().to("cpu", torch.bfloat16))
        return h

    handles = [moe_of(dec[j]).register_forward_hook(hook(j)) for j in layers]
    t0, n_done = time.time(), 0
    for split in SPLITS:
        ws = wins[split]
        prog = out / f"progress_{split}.json"
        pr = json.loads(prog.read_text()) if prog.exists() else {"done": 0, "shards": 0}
        done, k = pr["done"], pr["shards"]  # written after every layer's shard file: a crash redoes that shard only
        while done < len(ws):
            if ctl.boundary() == "drain":
                state.update(status="drained", split=split, done=done)
                say(f"BLK_CAPTURE_DRAINED {split} {done}/{len(ws)} windows in shards; relaunch to continue")
                sys.exit(75)
            chunk = ws[done : done + a.shard]
            for j in layers:
                buf[j] = {"x": [], "idx": [], "w": [], "y": []}
            lens = []
            for w in chunk:
                x, _ = _window(rows, w, a.seq, device)
                lens.append(int(x.shape[1]))
                with torch.no_grad():
                    model.model(input_ids=x, use_cache=False)
                n_done += 1
                if ctl.mode() == "drain":
                    break  # the partial shard is written below: drain at window granularity
            lens_w = len(lens)
            for j in layers:
                b = buf[j]
                d = out / f"L{j:02d}"
                d.mkdir(exist_ok=True)
                atomic_torch_save({"windows": chunk[:lens_w], "lens": lens, **{t: torch.cat(v) for t, v in b.items()}},
                                  d / _shard_name(split, k))
            done += lens_w
            k += 1
            atomic_json(prog, {"done": done, "shards": k})
            dt = time.time() - t0
            say(f"BLK_CAPTURE {split} {done}/{len(ws)} windows ({dt / max(n_done, 1):.2f}s/window)")
    for hd in handles:
        hd.remove()
    files = {str(f.relative_to(out)): f.stat().st_size for f in sorted(out.glob("L*/*.pt"))}
    files.update({f.name: f.stat().st_size for f in sorted(out.glob("weights_*.pt"))})
    atomic_json(out / "DONE.json", {"layers": layers, "windows": {s: len(v) for s, v in wins.items()}, "files": files,
                                    "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    state.update(status="done")
    say(f"BLK_CAPTURE_DONE {out}: {sum(files.values()) / 2**30:.1f} GiB")


# ==================================================================================================== data
class LayerData:
    """One layer's captured shards (memory-mapped): windows of (x, idx, w, y) by split."""

    def __init__(self, cap: Path, layer: int):
        """Map every shard of ``cap/L<layer>``."""
        self.win: dict[str, list[tuple]] = {s: [] for s in SPLITS}
        for split in SPLITS:
            for f in sorted((cap / f"L{layer:02d}").glob(f"{split}_*.pt")):
                sh = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
                off = 0
                for n in sh["lens"]:
                    self.win[split].append((sh, off, off + n))
                    off += n
        if not self.win["train"] or not self.win["eval"]:
            raise SystemExit(f"BLK_FAIL {cap}/L{layer:02d}: no train or eval windows")

    def batch(self, split: str, ids: list[int], device, dtype) -> tuple:
        """(x, idx, w, y) of windows ``ids`` concatenated, on ``device`` (x, w, y in ``dtype``)."""
        parts = [self.win[split][i] for i in ids]
        cat = [torch.cat([sh[t][a:b] for sh, a, b in parts]) for t in ("x", "idx", "w", "y")]
        x, idx, w, y = cat
        return x.to(device, dtype), idx.to(device, torch.long), w.to(device, dtype), y.to(device, dtype)


@functools.lru_cache(maxsize=4)
def _perm(n: int, seed: int, epoch: int) -> list[int]:
    g = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=g).tolist()


def step_windows(step: int, per_step: int, n: int, seed: int) -> list[int]:
    """Train windows of 1-based ``step``: an epoch-wise shuffle, a pure function of the step."""
    c0 = (step - 1) * per_step
    return [_perm(n, seed, i // n)[i % n] for i in range(c0, c0 + per_step)]


def eval_points(steps: int, n: int = 10) -> list[int]:
    """0 and ~n log-spaced steps up to ``steps`` (always included)."""
    pts = {0, steps}
    for i in range(n):
        pts.add(max(1, round(steps ** (i / max(n - 1, 1)))))
    return sorted(p for p in pts if p <= steps)


# ==================================================================================================== model
def experts_forward(wgu: torch.Tensor, wdn: torch.Tensor, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor,
                    act) -> torch.Tensor:
    """Routed-experts output for a fixed selection: the HF eager loop's math, tokens grouped by a stable sort."""
    t, k = idx.shape
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=wgu.shape[0]).tolist()
    tok = order // k
    wt = w.reshape(-1)[order]
    out = torch.zeros_like(x)
    s = 0
    for e, n in enumerate(counts):
        if n == 0:
            continue
        ti = tok[s : s + n]
        gate, up = F.linear(x[ti], wgu[e]).chunk(2, dim=-1)
        y = F.linear(act(gate) * up, wdn[e]) * wt[s : s + n, None]
        out.index_add_(0, ti, y.to(out.dtype))
        s += n
    return out


def build_latents(a, wts: dict, layout: dict, device, grid_levels: int) -> tuple[dict, object]:
    """The layer's two routed-expert latents as ``omk_qad.train`` builds them (+ the cache's folded imatrix)."""
    from .fakequant import Codec, Control, Latent, build_segments
    from .imatrix import load as load_imatrix
    from .imatrix import mean_sq, set_convention
    from .ternary import install_layout_signs
    from .train import check_folded_basis

    set_convention(a.imatrix_convention)
    install_layout_signs(layout, say)
    cuda = device.type == "cuda"
    ctl = Control(compute_dtype=torch.bfloat16 if cuda else torch.float32, beta2=a.beta2, clip=a.clip,
                  track_move=False, dummy=torch.zeros((), requires_grad=True, device=device),
                  hadamard_block=layout.get("hadamard_block"), grid_levels=grid_levels)
    codec = Codec(Path(a.llama_cpp), ternary_method=a.ternary_method)
    ldt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.latent_dtype]
    fpath = Path(a.imatrix).with_name("imatrix.folded.pt")
    rec = None
    if a.imatrix != "none":
        rec = load_imatrix(fpath)
        check_folded_basis(rec, fpath)
    lats = {}
    for k in NAMES:
        name = wts["names"][k]
        segs = build_segments(layout, name)
        if not segs or any(s.qtype != "PTQ1_0" for s in segs):
            raise SystemExit(f"BLK_FAIL {name}: the layout does not make it PTQ1_0 ({[s.qtype for s in segs]})")
        if tuple(layout["params"][name]) != tuple(wts[k].shape):
            raise SystemExit(f"BLK_FAIL {name}: layout shape {layout['params'][name]} != {tuple(wts[k].shape)}")
        lat = Latent(name, torch.nn.Parameter(wts[k].to(device).clone()), segs, ctl, codec, ldt)
        if rec is not None:
            e = rec["entries"].get(name)
            if e is None or e["block"] != lat.basis.block:
                raise SystemExit(f"BLK_FAIL {fpath}: no folded statistic of {name} in block {lat.basis.block}")
            lat.set_imatrix(mean_sq(e).to(device), folded=True)
        lats[k] = lat
    return lats, ctl


def load_seeds(src: Path, layer: int, lats: dict, layout: dict) -> str:
    """This layer's folded K-FAC seeds (kfac_round --save-latents) into the latents; every row covered once."""
    from .ternary import sign_basis_tag

    by_name = {lat.name: lat for lat in lats.values()}
    full, cover = {}, {}
    for stem in STEMS:
        f = src / f"layer_{layer:02d}.{stem}.pt"
        if not f.exists():
            raise SystemExit(f"BLK_FAIL seeds: {f} missing")
        ck = torch.load(f, map_location="cpu", weights_only=False)
        t = layout["targets"][f"blk.{layer}.{stem}.weight"]
        lat = by_name.get(t["src"])
        if lat is None or t["mapping"] != "direct":
            raise SystemExit(f"BLK_FAIL seeds: {f.name} maps to {t['src']} ({t['mapping']}), not this layer's experts")
        if ck.get("basis") != "folded" or ck.get("block") != lat.basis.block or ck.get("sign_tag") != sign_basis_tag():
            raise SystemExit(f"BLK_FAIL seeds: {f.name} is not a folded seed of this basis ({ck.get('basis')}, block "
                             f"{ck.get('block')}, signs {ck.get('sign_tag')})")
        x = ck["latent"].float().reshape(-1, lat.cols)
        rows = t["rows"].long()
        if x.shape[0] != rows.numel():
            raise SystemExit(f"BLK_FAIL seeds: {f.name} {x.shape[0]} rows vs layout {rows.numel()}")
        if lat.name not in full:
            full[lat.name] = lat.param.data.float().cpu().reshape(-1, lat.cols).clone()
            cover[lat.name] = torch.zeros(full[lat.name].shape[0], dtype=torch.bool)
        if cover[lat.name][rows].any():
            raise SystemExit(f"BLK_FAIL seeds: {f.name} overlaps rows already seeded")
        full[lat.name][rows] = x
        cover[lat.name][rows] = True
    for n, wf in full.items():
        if not bool(cover[n].all()):
            raise SystemExit(f"BLK_FAIL seeds: {n} covered {int(cover[n].sum())}/{cover[n].numel()} rows")
        lat = by_name[n]
        lat.param.data.copy_(wf.reshape(lat.shape).to(lat.param.device, lat.param.dtype))
        lat.touch()
    return f"{src} layer {layer}: {', '.join(STEMS)}"


def reset_optimizer(lats: dict) -> None:
    """Fresh Adafactor state (B's ternary phase starts like a new run)."""
    for lat in lats.values():
        lat.r.zero_()
        lat.c.zero_()
        lat.t.zero_()
        lat.m = None


@torch.no_grad()
def evaluate(lats: dict, data: LayerData, device, dtype, act, per: int) -> float:
    """Held-out relative MSE sum||y_s - y_t||^2 / sum||y_t||^2 with the served (quantized) weights."""
    wgu, wdn = lats["gate_up_proj"].served(), lats["down_proj"].served()
    num = den = 0.0
    n = len(data.win["eval"])
    for s in range(0, n, per):
        x, idx, w, y = data.batch("eval", list(range(s, min(s + per, n))), device, dtype)
        ys = experts_forward(wgu, wdn, x, idx, w, act)
        num += float((ys.float() - y.float()).square().sum())
        den += float(y.float().square().sum())
    return num / max(den, 1e-30)


# ==================================================================================================== train
SNAP = "snapshot.pt"


def _ident(a) -> dict:
    keys = ("capture", "layer", "arm", "layout", "imatrix", "imatrix_convention", "ternary_method", "latent_dtype",
            "seeds", "factors", "steps", "tokens_per_step", "lr", "min_lr", "warmup", "beta2", "clip", "grid_levels",
            "grid_frac", "kr_ste", "kr_lr", "seed")
    return {k: getattr(a, k) for k in keys}


def _save_snap(out: Path, ident: dict, step: int, phase: str, lats: dict, evals: list, losses: list,
               device) -> None:
    from .fakequant import adafactor_state
    from .runctl import atomic_torch_save

    st = {"ident": ident, "step": step, "phase": phase, "evals": evals, "losses": losses,
          "latents": {k: lat.param.data.cpu().clone() for k, lat in lats.items()},
          "opt": adafactor_state(lats),
          "rng": torch.get_rng_state(), "grid_levels": next(iter(lats.values())).ctl.grid_levels}
    if device.type == "cuda":
        st["cuda_rng"] = torch.cuda.get_rng_state(device)
    atomic_torch_save(st, out / SNAP)


def _load_snap(out: Path, ident: dict, lats: dict, device) -> dict | None:
    from .fakequant import load_adafactor_state

    p = out / SNAP
    if not p.exists():
        return None
    st = torch.load(p, map_location="cpu", weights_only=False)
    if st["ident"] != ident:
        raise SystemExit(f"BLK_REFUSED {p} belongs to another run: {st['ident']} != {ident}")
    for k, lat in lats.items():
        lat.param.data.copy_(st["latents"][k].to(lat.param.device))
        lat.touch()
        lat.ctl.grid_levels = st["grid_levels"]
    load_adafactor_state(lats, st["opt"])
    torch.set_rng_state(st["rng"])
    if device.type == "cuda" and "cuda_rng" in st:
        torch.cuda.set_rng_state(st["cuda_rng"], device)
    return st


def reround(a, out: Path, lats: dict, layout_path: str, device) -> Path:
    """B's handoff: the grid latents (folded) -> kfac_round --base-ckpt GPTQ + STE -> ternary seeds of this layer."""
    from .runctl import atomic_torch_save

    ck = out / "b1_latents.pt"
    if not ck.exists():  # the grid phase's result in trainer-checkpoint form (folded, the layout's basis)
        atomic_torch_save({"step": a.grid_steps, "latents": {lat.name: lat.param.data.cpu().clone()
                                                           for lat in lats.values()},
                           "folded": {lat.name: lat.basis.block for lat in lats.values()},
                           "args": {"layout": layout_path}}, ck)
    sd = out / "seeds_B"
    cache = Path(a.imatrix).parent
    cmd = [*a.kr_cmd.split(), "--factors", a.factors, "--base-ckpt", str(ck), "--imatrix", a.imatrix,
           "--qtype", "PTQ1_0", "--stems", "qwen_routed", "--ternary-layout", layout_path,
           "--imatrix-folded", str(cache / "imatrix.folded.pt"), "--method", "gptq", "--ste", str(a.kr_ste),
           "--lr", str(a.kr_lr), "--save-latents", str(sd), "--layers", str(a.layer), "--device", str(device),
           "--ternary-method", a.ternary_method, "--report", str(out / "reround.json"),
           "--control", str(out / "reround.control")]
    say(f"BLK_REROUND_START {' '.join(cmd)}")
    with open(out / "reround.log", "a") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ}).returncode
    done = sd / f"layer_{a.layer:02d}.done.json"
    if rc == 75 and not done.exists():
        say("BLK_DRAINED phase reround (kfac_round drained; relaunch continues)")
        sys.exit(75)
    if rc != 0 or not done.exists():
        raise SystemExit(f"BLK_FAIL re-round rc {rc} (log {out / 'reround.log'})")
    say(f"BLK_REROUND_DONE {sd}")
    return sd


def train(a) -> None:
    """One (layer, arm) of the block-wise test; see the module doc."""
    from transformers.activations import ACT2FN

    from .fakequant import cosine_lr, served_tensor
    from .runctl import atomic_json, open_run

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        say(f"BLK_ARM_DONE {out} (already complete)")
        return
    if a.arm == "A" and not a.seeds:
        raise SystemExit("BLK_FAIL arm A needs --seeds")
    if a.arm == "B" and not a.factors:
        raise SystemExit("BLK_FAIL arm B needs --factors (the re-round)")
    _lock, ctl_run, state = open_run(out, f"omk_qad.block_test {a.arm} L{a.layer}", log=say)
    cap = Path(a.capture)
    if not capture_done(cap):
        raise SystemExit(f"BLK_FAIL {cap}: capture not complete (no valid DONE.json)")
    cmeta = json.loads((cap / "meta.json").read_text())
    act = ACT2FN[cmeta["hidden_act"]]
    device = torch.device(a.device)
    data = LayerData(cap, a.layer)
    wts = torch.load(cap / f"weights_{a.layer:02d}.pt", map_location="cpu", weights_only=False)
    layout = torch.load(a.layout, weights_only=False)
    a.grid_steps = round(a.steps * a.grid_frac) if a.arm == "B" else 0
    ident = _ident(a)
    lats, ctl = build_latents(a, wts, layout, device, a.grid_levels if a.arm == "B" else 1)
    dtype = ctl.compute_dtype
    n_train = len(data.win["train"])
    seq = int(cmeta["args"]["seq"])
    per_step = max(1, a.tokens_per_step // seq)
    # the fixed-routing reconstruction: the BF16 weights through this loop must give the teacher's output
    with torch.no_grad():
        x, idx, w, y = data.batch("eval", [0], device, dtype)
        y0 = experts_forward(wts["gate_up_proj"].to(device, dtype), wts["down_proj"].to(device, dtype), x, idx, w, act)
        rec_err = float((y0.float() - y.float()).square().sum() / y.float().square().sum().clamp_min(1e-30))
    if rec_err > a.max_recon_err:
        raise SystemExit(f"BLK_FAIL the BF16 weights do not reproduce the captured output: rel err {rec_err:.3g}")
    pts = eval_points(a.steps, a.eval_n)
    st = _load_snap(out, ident, lats, device)
    if st is None:
        step, phase, evals, losses = 0, "grid" if a.arm == "B" else "tern", [], []
        torch.manual_seed(a.seed)  # the stochastic rounding of the latent updates: a fresh run is reproducible
        if a.arm == "A":
            say(f"BLK_SEEDS {load_seeds(Path(a.seeds), a.layer, lats, layout)}")
        say(f"BLK_START layer {a.layer} arm {a.arm}: {n_train} train / {len(data.win['eval'])} eval windows, "
            f"{per_step} windows ({per_step * seq} tokens) a step, {a.steps} steps, ~"
            f"{a.steps * per_step * seq * (cmeta['top_k'] or 1) / cmeta['num_experts'] / 1e6:.1f}M tokens per expert, "
            f"bf16 reconstruction rel err {rec_err:.2e}")
    else:
        step, phase, evals, losses = st["step"], st["phase"], st["evals"], st["losses"]
        say(f"BLK_RESUME layer {a.layer} arm {a.arm} at step {step} phase {phase} from {out / SNAP}")
    done_tags = {(e["step"], e["tag"]) for e in evals}

    def lr_of(s: int) -> float:
        """The rate of the update that produced step ``s`` (0 for step 0): a pure function of the step."""
        if s < 1:
            return 0.0
        lr = cosine_lr(s - 1, a.steps, a.lr, a.min_lr, a.warmup)
        if a.arm == "B" and s > a.grid_steps:  # B's ternary phase: a fresh warmup on the same clock
            lr *= min(1.0, (s - a.grid_steps) / max(a.warmup, 1))
        return lr

    def log_eval(s: int, tag: str) -> None:
        if (s, tag) in done_tags:
            return
        r = evaluate(lats, data, device, dtype, act, max(1, per_step // 2))
        tr = sum(losses[-50:]) / max(len(losses[-50:]), 1) if losses else float("nan")
        e = {"step": s, "tag": tag, "phase": phase, "eval_rel_mse": r, "train_rel_mse": tr,
             "lr": lr_of(s), "time": time.time()}
        evals.append(e)
        done_tags.add((s, tag))
        with open(out / "evals.jsonl", "a") as f:
            f.write(json.dumps(e) + "\n")
        say(f"BLK_EVAL layer {a.layer} arm {a.arm} step {s} tag {tag} phase {phase} eval_rel_mse {r:.6f} "
            f"train_rel_mse {tr:.6f}")

    def drained(where: str) -> None:
        _save_snap(out, ident, step, phase, lats, evals, losses, device)
        state.update(status="drained", step=step, phase=phase)
        say(f"BLK_DRAINED layer {a.layer} arm {a.arm} {where} at step {step} (snapshot {out / SNAP}); "
            "relaunch the same command to continue")
        sys.exit(75)

    if step == 0:
        log_eval(0, "init")
    t0, n0, last_snap = time.time(), step, time.time()
    crash_at = int(os.environ.get("OMK_BLK_CRASH_AT", "0") or 0)  # fault injection (CPU tests)
    while step < a.steps:
        if a.arm == "B" and phase == "grid" and step >= a.grid_steps:
            log_eval(step, "grid_end")
            phase = "reround"
            _save_snap(out, ident, step, phase, lats, evals, losses, device)
        if phase == "reround":
            if ctl_run.boundary() == "drain":
                drained("before the re-round")
            sd = reround(a, out, lats, a.layout, device)
            ctl.grid_levels = 1
            load_seeds(sd, a.layer, lats, layout)
            reset_optimizer(lats)
            phase = "tern"
            log_eval(step, "rerounded")
            _save_snap(out, ident, step, phase, lats, evals, losses, device)
        if ctl_run.boundary() == "drain":
            drained(f"phase {phase}")
        step += 1
        ctl.step = step
        ctl.lr = lr = lr_of(step)
        x, idx, w, y = data.batch("train", step_windows(step, per_step, n_train, a.seed), device, dtype)
        wgu, wdn = served_tensor(lats["gate_up_proj"]), served_tensor(lats["down_proj"])
        ys = experts_forward(wgu, wdn, x, idx, w, act)
        loss = (ys.float() - y.float()).square().sum() / y.float().square().sum().clamp_min(1e-30)
        loss.backward()
        for lat in lats.values():
            lat.flush()
        losses.append(float(loss))
        if len(losses) > 200:
            del losses[:-200]
        if step in pts:
            log_eval(step, "final" if step == a.steps else "curve")
        if step % a.log_every == 0 or step == a.steps:
            dt = (time.time() - t0) / max(step - n0, 1)
            say(f"BLK_STEP layer {a.layer} arm {a.arm} step {step}/{a.steps} phase {phase} loss {float(loss):.6f} "
                f"lr {lr:.3g} {dt:.3f}s/step eta {dt * (a.steps - step) / 60:.1f} min")
        if step == crash_at:
            os._exit(9)
        if (a.snapshot_steps and step % a.snapshot_steps == 0) or time.time() - last_snap > a.snapshot_minutes * 60:
            _save_snap(out, ident, step, phase, lats, evals, losses, device)
            last_snap = time.time()
    final = next((e for e in evals if e["step"] == a.steps and e["tag"] == "final"), None)
    if final is None:
        log_eval(a.steps, "final")
    lat_sha = {k: float(lat.param.data.float().square().sum()) for k, lat in lats.items()}
    torch.save({k: lat.param.data.cpu() for k, lat in lats.items()}, out / "final_latents.pt")
    atomic_json(out / "DONE.json", {"layer": a.layer, "arm": a.arm, "steps": a.steps, "evals": evals,
                                    "final_eval_rel_mse": evals[-1]["eval_rel_mse"], "latent_sumsq": lat_sha,
                                    "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in ident.items()},
                                    "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    (out / SNAP).unlink(missing_ok=True)
    state.update(status="done", step=step)
    say(f"BLK_ARM_DONE layer {a.layer} arm {a.arm} final eval_rel_mse {evals[-1]['eval_rel_mse']:.6f}")


# ==================================================================================================== table
def table(a) -> None:
    """BLK_TABLE: per layer, every eval step of the A / C / B curves and the A - C gap (relative to C)."""
    runs: dict[int, dict[str, dict]] = {}
    for d in a.dirs:
        p = Path(d) / "DONE.json"
        if not p.exists():
            say(f"BLK_TABLE_MISSING {d} (no DONE.json)")
            continue
        r = json.loads(p.read_text())
        runs.setdefault(r["layer"], {})[r["arm"]] = {(e["step"], e["tag"]): e["eval_rel_mse"] for e in r["evals"]}
    for layer, arms in sorted(runs.items()):
        steps = sorted({k for v in arms.values() for k in v}, key=lambda k: (k[0], k[1] != "init"))
        for s, tag in steps:
            cells = [f"{arm} " + (f"{arms[arm][(s, tag)]:.6f}" if (s, tag) in arms.get(arm, {}) else "-")
                     for arm in ("A", "C", "B")]
            gap = ""
            av, cv = arms.get("A", {}).get((s, tag)), arms.get("C", {}).get((s, tag))
            if av is not None and cv is not None:
                gap = f" | A-C {av - cv:+.6f} ({(av - cv) / max(cv, 1e-30):+.1%})"
            say(f"BLK_TABLE layer {layer} step {s} {tag} | " + " | ".join(cells) + gap)


# ==================================================================================================== CLI
def main(argv=None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="teacher inputs / selection / output of the routed experts of some layers")
    c.add_argument("--model", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--layers", default="8,33")
    c.add_argument("--train-windows", type=int, default=1536)
    c.add_argument("--eval-windows", type=int, default=128)
    c.add_argument("--seq", type=int, default=2048)
    c.add_argument("--seed", type=int, default=1, help="the cache row order (the K-FAC factors' --seed)")
    c.add_argument("--shard", type=int, default=16, help="windows per shard file")
    c.add_argument("--device", default="cuda:0")
    c.add_argument("--ple-table", default="host", choices=["host", "dense"], help="the exact table (host RAM)")
    c.add_argument("--min-free-gb", type=float, default=150.0, help="refuse a capture that would leave less free")
    t = sub.add_parser("train", help="one (layer, arm)")
    t.add_argument("--capture", required=True)
    t.add_argument("--layer", type=int, required=True)
    t.add_argument("--arm", required=True, choices=["A", "B", "C"])
    t.add_argument("--layout", required=True, help="the ternary student's layout (PTQ1_0 routed experts)")
    t.add_argument("--imatrix", required=True, help="the trainer's --imatrix (imatrix.folded.pt beside it), or none")
    t.add_argument("--imatrix-convention", default="msq")
    t.add_argument("--llama-cpp", required=True)
    t.add_argument("--ternary-method", default="top:86")
    t.add_argument("--latent-dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    t.add_argument("--out", required=True)
    t.add_argument("--seeds", default="", help="A: kfac_round --save-latents dir")
    t.add_argument("--factors", default="", help="B: the K-FAC factor dir of the re-round")
    t.add_argument("--kr-cmd", default=f"{sys.executable} -W ignore -m omk_qad.kfac_round")
    t.add_argument("--kr-ste", type=int, default=40)
    t.add_argument("--kr-lr", type=float, default=0.01)
    t.add_argument("--steps", type=int, default=5475, help="stage B's update count (2 epochs of the Razor cache)")
    t.add_argument("--tokens-per-step", type=int, default=65536, help="stage B reads 32,768 a step (dp 2 x 16,384)")
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--min-lr", type=float, default=1e-7)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--beta2", type=float, default=0.999)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--grid-levels", type=int, default=3, help="B's nested grid {-L..L}")
    t.add_argument("--grid-frac", type=float, default=0.5, help="B: share of --steps on the grid")
    t.add_argument("--seed", type=int, default=1, help="the train-window shuffle")
    t.add_argument("--eval-n", type=int, default=10, help="log-spaced eval points")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--snapshot-steps", type=int, default=500)
    t.add_argument("--snapshot-minutes", type=float, default=10.0)
    t.add_argument("--max-recon-err", type=float, default=1e-3, help="BF16 weights vs the captured output")
    t.add_argument("--device", default="cuda:0")
    b = sub.add_parser("table", help="BLK_TABLE from finished train dirs")
    b.add_argument("dirs", nargs="+")
    a = ap.parse_args(argv)
    {"capture": capture, "train": train, "table": table}[a.cmd](a)


if __name__ == "__main__":
    main()
