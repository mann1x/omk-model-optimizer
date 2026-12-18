# SPDX-License-Identifier: Apache-2.0
"""Sequential K-FAC A factors: the routed experts' input statistics collected in the STUDENT (bm-926 v2, 2026-12-18).

``omk_qad.kfac`` collects ``gu_A = E[x xᵀ]`` (experts' input) and ``dn_A = E[h hᵀ]`` (down_proj's input,
``h = act(gate x) * up x``) on the BF16 model. A rounding of down_proj against that A assumes h is the BF16 one; in the
served model h comes out of the already-quantized gate/up (and x out of every quantized layer before). AtomicChat's
v4 refit (Qwen4-35B-A3B-GGUF card, 2026-12-18) fits the down scales on the quantized gate/up activations; this is the
same idea for GPTQ / K-FAC rounding: collect A in the student itself -- the trainer's step-0 student, every
``--init-latents`` seed installed and served exactly as ``omk_qad.train`` serves it -- then round against it.

Forward only (no G: the output-side curvature stays the BF16 run's, the ``merge`` step keeps it). Same windows as the
original factor run (cache rows, ``--windows``, ``--seq``, ``--seed``; ``--match-factors`` checks them), same file
format and normalisation (``kfac._save_layer``), HF basis: ``fakequant.install`` hands the forward the served weight
unfolded to the model basis (``Latent.served`` -> ``_to_model`` / ``tern_cuda.unfold``), so x and h are the
activations the HF-basis factors describe.

  python -m omk_qad.kfac_seqa collect --model DIR --layout L.pt --cache CACHE --llama-cpp DIR --imatrix IM.gguf
      --ple-table TABLE --init-latents SEEDS --out DIR --windows 512 --seq 2048 --seed 1 [--layers 8,33]
      [--keys gu,dn | dn] [--layers-per-pass 0 = as many as fit] [--match-factors BASE] [--check-only]
  python -m omk_qad.kfac_seqa merge --base FACTORS --seq-a DIR --out DIR
      BASE's layer files with gu_A / dn_A replaced by the student's (per expert; an expert the student never routed to
      keeps BASE's A), every G, n and meta kept -> ``omk_qad.kfac_round --factors DIR`` runs unchanged.

Memory (Qwen4 27B: E 192, H 2048, I 512): gu_A 3.22 GB and dn_A 0.20 GB per layer in fp32, so ``--keys dn`` takes all
40 layers in one pass (8 GB) and ``--keys gu,dn`` 3.4 GB a layer.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

KEYS = {"gu": "gu_A", "dn": "dn_A"}


def amp(device):
    """The trainer's forward regime (``train.hidden_of``): bf16 autocast over a student whose fp params are fp32.

    ``build_student`` keeps every non-quantized parameter (router, norms, ...) as an fp32 master and the served
    latents in bf16; only the autocast makes them meet (without it: the router's F.linear bf16 x fp32 RuntimeError).
    """
    return torch.autocast(device.type, dtype=torch.bfloat16)


class SeqAcc:
    """A-only accumulators of one layer's routed experts.

    The interface ``kfac._experts_forward`` and ``kfac._save_layer`` use.
    """

    def __init__(self, experts, device, keys: list[str]):
        """Zeroed fp32 ``keys`` factors sized from ``experts``."""
        self.f = {k: torch.zeros(*shape_of(experts, k), dtype=torch.float32, device=device) for k in keys}
        self.n = torch.zeros(experts.num_experts, dtype=torch.float64)
        self.keep = None
        self.dense, self.attn, self.attn_kind, self.cut_only = None, None, None, False
        self.dropped = self.rows_dropped = self.dense_rows_dropped = 0

    def add_a(self, key: str, e: int, x: torch.Tensor) -> None:
        """Add x xᵀ of expert ``e``'s rows to ``key`` (a key not collected is skipped)."""
        t = self.f.get(key)
        if t is not None:
            with torch.autocast(x.device.type, enabled=False):  # the sum in fp32, as kfac's (outside the bf16 regime)
                xf = x.detach().float()
                t[e].addmm_(xf.T, xf)


def shape_of(experts, key: str) -> tuple[int, int, int]:
    """[E, C, C] of an A factor."""
    e, h, i = experts.num_experts, experts.hidden_dim, experts.intermediate_dim
    return (e, h, h) if key == "gu_A" else (e, i, i)


def layer_bytes(experts, keys: list[str]) -> int:
    """fp32 bytes of one layer's accumulators."""
    n = 0
    for k in keys:
        s = shape_of(experts, k)
        n += s[0] * s[1] * s[2]
    return 4 * n


def parse_layers(spec: str, n: int) -> list[int]:
    """``all`` or a comma list / a-b ranges."""
    if spec == "all":
        return list(range(n))
    return sorted({j for part in spec.split(",") for j in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)})


def train_args(a):
    """The trainer's args for the run.sh student (RECIPE + STUDENT of recipes/qwen4_27b_ternary_qad), step 0, seeded."""
    from .train import build_parser

    argv = ["--phase", "train", "--mode", "qad", "--model", a.model, "--layout", a.layout, "--cache", a.cache,
            "--llama-cpp", a.llama_cpp, "--seq", str(a.seq), "--mtp", "train", "--imatrix", a.imatrix,
            "--imatrix-convention", a.imatrix_convention, "--ternary-method", a.ternary_method,
            "--latent-dtype", a.latent_dtype, "--export-only", "", "--ple-table", a.ple_table, "--device", a.device,
            "--init-latents", a.init_latents, "--out", a.out]
    return build_parser().parse_args(argv)


def build_seeded_student(a, say):
    """(student, latents) exactly as ``phase_train`` builds it, seeds installed, every latent frozen (forward only)."""
    from .imatrix import set_convention
    from .ternary import install_layout_signs
    from .train import build_student, seed_latents

    ta = train_args(a)
    set_convention(ta.imatrix_convention)
    layout = torch.load(ta.layout, weights_only=False)
    install_layout_signs(layout, say)  # before build_student: the folded latents take the basis at construction
    student, latents, _, _, _ = build_student(ta, layout)
    seeded = seed_latents(ta.init_latents, latents, say, layout)
    for lat in latents.values():
        lat.freeze()  # no gradient, payloads encoded once
        lat.offload()  # a frozen ternary latent serves from its payloads: its fp16 storage moves to the host
    student.config._experts_implementation = "eager"  # the loop kfac instruments: the reference must run it too
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    return student, seeded


def check(model, layers, rows, a, device, ref, keys) -> None:
    """Instrumented == uninstrumented student logits on one window; A finite with a non-negative diagonal."""
    from .kfac import _window, attach, head_logits, moe_of

    x, _ = _window(rows, 0, min(a.seq, 1024), device)
    probe = sorted({0, len(layers) // 2, len(layers) - 1})
    accs = {li: SeqAcc(moe_of(layers[li]), device, keys) for li in probe}
    attach(layers, accs)
    with torch.no_grad(), amp(device):
        got = head_logits(model, model.model(input_ids=x, use_cache=False).last_hidden_state[0, -64:])
    attach(layers, {})
    err = (got - ref).abs().max().item()
    if err > 0.05:
        raise SystemExit(f"KSEQ_FAIL check: instrumented student logits differ from the student's by {err:.4f}")
    for li, acc in accs.items():
        if acc.n.sum() == 0:
            raise SystemExit(f"KSEQ_FAIL check: layer {li}: no token routed")
        for k, t in acc.f.items():
            if not torch.isfinite(t).all() or (t.diagonal(dim1=-2, dim2=-1) < -1e-6).any() or t.abs().sum() == 0:
                raise SystemExit(f"KSEQ_FAIL check: layer {li} {k} zero, non-finite or negative diagonal")
    print(f"KSEQ_CHECK OK logits max|diff| {err:.2e} vs the uninstrumented student, layers {probe}, keys {keys}",
          flush=True)


def collect(a) -> None:
    """Forward the seeded student over the windows; write ``layer_XX.pt`` (A only) per selected layer."""
    from .kfac import _save_layer, _window, attach, instrument, moe_of, reference_logits
    from .runctl import open_run
    from .train import CacheRows

    keys = [KEYS[k] for k in a.keys.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.cache) / "cache.json").read_text())
    want = {k: getattr(a, k) for k in ("model", "cache", "windows", "seq", "seed", "layout", "init_latents", "imatrix",
                                       "imatrix_convention", "ple_table", "ternary_method", "latent_dtype", "keys")}
    mpath = out / "meta.json"
    if mpath.exists() and json.loads(mpath.read_text()).get("args") != want:
        raise SystemExit(f"KSEQ_REFUSED {out} holds A factors of other settings: "
                         f"{json.loads(mpath.read_text()).get('args')} != {want}")
    rows = CacheRows(a.cache, meta["n_seq"], meta["shard"], "shuffle", a.seed, anchor_teacher=True)
    if a.windows > len(rows.rows):
        raise SystemExit(f"KSEQ_FAIL --windows {a.windows} > {len(rows.rows)} cached rows")
    if a.match_factors:
        other = json.loads((Path(a.match_factors) / "meta.json").read_text())
        oa = other["args"]
        if ({k: oa.get(k) for k in ("model", "cache", "windows", "seq", "seed")}
                != {k: want[k] for k in ("model", "cache", "windows", "seq", "seed")}
                or other.get("cache_identity") != meta.get("identity") or other.get("rows") != rows.rows[: a.windows]):
            raise SystemExit(f"KSEQ_REFUSED --match-factors {a.match_factors}: model/cache/windows/seq/seed/rows "
                             "differ "
                             f"({oa} / {other.get('cache_identity')} vs {want} / {meta.get('identity')})")
        print(f"KSEQ_MATCH {a.match_factors}: same model, cache, rows, windows, seq and seed", flush=True)
    device = torch.device(a.device)
    say = lambda m: print(m, flush=True)  # noqa: E731
    model, seeded = build_seeded_student(a, say)
    with amp(device):  # kfac's reference, in the trainer's regime (both sides of the check under the same autocast)
        ref = reference_logits(model, rows, a, device)
    layers = instrument(model)
    sel = parse_layers(a.layers, len(layers))
    for j in sel:
        if moe_of(layers[j]) is None:
            raise SystemExit(f"KSEQ_FAIL layer {j} has no routed experts")
    check(model, layers, rows, a, device, ref, keys)
    if a.check_only:
        return
    per = layer_bytes(moe_of(layers[sel[0]]), keys)
    lpp = a.layers_per_pass
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(device)[0]
        if lpp <= 0:
            lpp = max(1, int((free - a.margin_gib * 2**30) // per))
        print(f"KSEQ_MEM {per / 2**30:.2f} GiB of accumulators a layer ({keys}); {free / 2**30:.1f} GiB free after "
              f"the student ({torch.cuda.memory_allocated(device) / 2**30:.1f} GiB held), margin {a.margin_gib} GiB "
              f"-> {lpp} layers a pass", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    elif lpp <= 0:
        lpp = len(sel)
    if not mpath.exists():
        mpath.write_text(json.dumps({"args": want, "cache_identity": meta.get("identity"),
                                     "rows": rows.rows[: a.windows], "student": seeded,
                                     "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    todo = [j for j in sel if not (out / f"layer_{j:02d}.pt").exists()]
    _lock, ctl, state = open_run(out, "omk_qad.kfac_seqa", log=say)
    groups = [todo[i : i + lpp] for i in range(0, len(todo), lpp)]
    print(f"KSEQ_START {len(todo)} layers to collect ({len(sel) - len(todo)} already written) in {len(groups)} passes "
          f"x {a.windows} windows x {a.seq} tokens, keys {keys}", flush=True)
    for gi, group in enumerate(groups):
        if ctl.boundary() == "drain":
            print(f"KSEQ_DRAINED before pass {gi + 1}/{len(groups)}; relaunch the same command to continue", flush=True)
            state.update(status="drained", passes_done=gi, passes=len(groups))
            return
        accs = {j: SeqAcc(moe_of(layers[j]), device, keys) for j in group}
        attach(layers, accs)
        t0, pos = time.time(), 0
        for w in range(a.windows):
            x, _ = _window(rows, w, a.seq, device)
            with torch.no_grad(), amp(device):
                model.model(input_ids=x, use_cache=False)
            pos += x.shape[1]
            if w % 16 == 15 or w == a.windows - 1:
                dt = time.time() - t0
                print(f"KSEQ pass {gi + 1}/{len(groups)} layers {group} window {w + 1}/{a.windows} "
                      f"{dt / (w + 1):.2f}s/window positions {pos} mem "
                      f"{(torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0) / 2**30:.1f}GiB",
                      flush=True)
        attach(layers, {})
        for j, acc in accs.items():
            info = _save_layer(acc, out / f"layer_{j:02d}.pt",
                               {"layer": j, "windows": a.windows, "seq": a.seq, "positions": pos, "seed": a.seed,
                                "keys": keys, "student": True})
            print(f"KSEQ_LAYER {j} {info}", flush=True)
        state.update(passes_done=gi + 1, passes=len(groups))
        del accs, acc
        if device.type == "cuda":
            torch.cuda.empty_cache()
    state.update(status="done")
    print(f"KSEQ_DONE {out}", flush=True)


def merge(a) -> None:
    """BASE's factor files with the student's A per expert (an unrouted expert keeps BASE's); everything else kept."""
    from .runctl import atomic_torch_save

    base, seqd, out = Path(a.base), Path(a.seq_a), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bmeta = json.loads((base / "meta.json").read_text())
    smeta = json.loads((seqd / "meta.json").read_text())
    if bmeta.get("rows") != smeta.get("rows") or bmeta.get("cache_identity") != smeta.get("cache_identity"):
        raise SystemExit("KSEQ_MERGE_REFUSED base and seq-A were collected on different rows / caches")
    done, linked = {}, []
    for bf in sorted(base.glob("layer_*.pt")):
        dst = out / bf.name
        if dst.exists():
            raise SystemExit(f"KSEQ_MERGE_REFUSED {dst} exists (never overwritten)")
        sf = seqd / bf.name
        if not sf.exists():
            os.link(bf, dst)  # a layer the student pass did not collect: BASE's file as it is
            linked.append(bf.name)
            continue
        b = torch.load(bf, map_location="cpu", weights_only=False)
        s = torch.load(sf, map_location="cpu", weights_only=False)
        keys = [k for k in KEYS.values() if k in s]
        kept = (s["n"] == 0)
        for k in keys:
            t, sc = s[k].clone(), s[k + "_scale"].clone()
            if kept.any():
                t[kept], sc[kept] = b[k][kept], b[k + "_scale"][kept]
            b[k], b[k + "_scale"] = t, sc
        b["seq_a"] = {"src": str(sf), "keys": keys, "seq_n": s["n"], "experts_kept_base": int(kept.sum())}
        atomic_torch_save(b, dst)
        done[bf.name] = {"keys": keys, "experts_kept_base": int(kept.sum()), "tokens_routed": int(s["n"].sum())}
        print(f"KSEQ_MERGED {bf.name} {done[bf.name]}", flush=True)
    meta = dict(bmeta)
    meta["seq_a"] = {"base": str(base), "seq_a": str(seqd), "seq_a_args": smeta.get("args"),
                     "student": smeta.get("student"), "merged": done, "linked_from_base": linked,
                     "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"KSEQ_MERGE_DONE {out}: {len(done)} layers with the student's A, {len(linked)} linked from {base}",
          flush=True)


def main(argv=None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="A factors in the seeded student")
    c.add_argument("--model", required=True)
    c.add_argument("--layout", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--llama-cpp", required=True)
    c.add_argument("--imatrix", required=True, help="the trainer's --imatrix (its imatrix.folded.pt beside it)")
    c.add_argument("--imatrix-convention", default="msq")
    c.add_argument("--ple-table", required=True, help="the trainer's --ple-table (the ternary table file)")
    c.add_argument("--init-latents", required=True, help="kfac_round --save-latents dir (the seeds)")
    c.add_argument("--ternary-method", default="top:86")
    c.add_argument("--latent-dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    c.add_argument("--out", required=True)
    c.add_argument("--device", default="cuda:0")
    c.add_argument("--windows", type=int, default=512)
    c.add_argument("--seq", type=int, default=2048)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--layers", default="all")
    c.add_argument("--keys", default="gu,dn", help="gu,dn | dn | gu: which A factors (gu_A is 16x dn_A)")
    c.add_argument("--layers-per-pass", type=int, default=0, help="0 = as many as fit beside the student")
    c.add_argument("--margin-gib", type=float, default=12.0, help="GPU memory left for the forward (auto pass size)")
    c.add_argument("--match-factors", default="", help="the BF16 factor dir: refuse unless same windows / rows")
    c.add_argument("--check-only", action="store_true")
    m = sub.add_parser("merge", help="BASE factors with the student's A")
    m.add_argument("--base", required=True)
    m.add_argument("--seq-a", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        bad = [k for k in a.keys.split(",") if k not in KEYS]
        if bad:
            raise SystemExit(f"--keys: unknown {bad} (gu, dn)")
        collect(a)
    else:
        merge(a)


if __name__ == "__main__":
    main()
