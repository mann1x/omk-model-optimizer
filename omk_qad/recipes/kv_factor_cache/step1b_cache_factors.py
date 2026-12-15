# SPDX-License-Identifier: Apache-2.0
"""bm-925 step 1b: K-FAC factors of the KV cache IN CACHE COORDINATES (GPU).

Step 1 showed that the pre-k_norm ``attn_k_G`` pushed through k_norm (gain / rms) misplaces K's sensitivity: every
factor-based K scheme lost to plain PCA. This pass measures both factors exactly where the cache holds the tensors,
so no mapping is needed: a wrapper around the SDPA attention function sees, per full-attention layer and KV head,

  * ``S = E[k kᵀ]``  of the cached key (after k_norm and RoPE) and of the cached value (after v_proj);
  * ``G = E[g gᵀ]``  of the loss gradient at those same tensors (a hook on the key / value tensor itself).

The gradient is omk_qad.kfac's true-Fisher one (``fisher_backward``: one token sampled per scored position from the
model's own distribution, its NLL back-propagated; ``--rademacher`` random-signs the per-position losses, removing the
attention-sink inflation). Under that loss ``½ δᵀ G δ`` is the expected KL increase of a cache perturbation δ, which is
what the quantization schemes of step 1 minimise. Both factors are normalised by the tokens seen (every position of a
window; positions after the last scored one carry g = 0, a uniform scale).

Windows come from the QAD cache's TRAIN shards (the held-out ``eval.pt`` that step 1 scores is never read), cropped to
the ``--seq`` span holding the most scored positions. Resumable and drainable: accumulators are checkpointed every
``--ckpt`` windows to ``OUT/partial.pt``; ``touch OUT/DRAIN`` stops at the next checkpoint, a rerun continues.

  python -m omk_qad.recipes.kv_factor_cache.step1b_cache_factors --model V6_DIR --cache CACHE --out OUT \
      [--windows 1024 --seq 2048 --seed 1 --rademacher]

Step 1d (long windows): ``--windows-file`` reads pre-built windows (step1d_calib_windows: x / role / family, e.g.
16,384 tokens of agentic + wikitext-train + code) instead of 2,048-token crops of the cache, and ``--grad-ckpt`` turns
on non-reentrant gradient checkpointing of the decoder layers so a 16k fwd+bwd fits (the 2k run peaked at 81 GiB; 4k
without checkpointing OOMs). Under checkpointing the SDPA wrapper runs again during the backward recompute; those calls
are skipped (they would double S and register hooks that never fire) - the hooks registered in the first forward still
fire, since non-reentrant checkpointing keeps that graph and only recomputes its saved tensors. ``--check-ckpt N``
collects N windows twice without and once with checkpointing from the same sampler state: the two plain runs give the
noise floor (bf16 backward kernels are not bitwise deterministic), and the checkpointed run must stay within 2x of it.

Writes ``OUT/cache_factors.pt``: layers, kS / kG / vS / vG [16, 4, 256, 256] float32, tokens, windows, scored, meta.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from omk_qad.recipes.kv_factor_cache.step0_spectra import HD, HEADS, LAYERS


def log(*a):
    """Timestamped, flushed print."""
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class FactorHook:
    """SDPA wrapper accumulating S (forward) and G (gradient hook) of the cached K / V per layer and KV head."""

    def __init__(self, device):
        """fp32 accumulators [layers, heads, 256, 256] for kS, kG, vS, vG."""
        z = lambda: torch.zeros(len(LAYERS), HEADS, HD, HD, dtype=torch.float64, device=device)  # noqa: E731
        self.acc = {"kS": z(), "kG": z(), "vS": z(), "vG": z()}
        self.slot = {L: i for i, L in enumerate(LAYERS)}
        self.active = False
        self.pending = 0
        self.seen = 0  # SDPA calls on the collected layers in the current window

    def _grad_hook(self, key: str, i: int):
        self.pending += 1

        def hook(g: torch.Tensor) -> None:
            gf = g.detach().float()  # [B, H, S, D]
            self.acc[key][i] += torch.einsum("bhsd,bhse->hde", gf, gf).double()
            self.pending -= 1

        return hook

    def install(self):
        """Replace the global SDPA attention function with the collecting wrapper (process-wide)."""
        from transformers.modeling_utils import AttentionInterface

        orig = AttentionInterface._global_mapping["sdpa"]

        def wrapped(module, query, key, value, *a, **kw):
            li = getattr(module, "layer_idx", None)
            recompute = torch._C._current_graph_task_id() != -1  # checkpoint recompute inside the backward
            if self.active and li in self.slot and not recompute:
                i = self.slot[li]
                if key.shape[1] != HEADS or key.shape[-1] != HD:
                    raise SystemExit(f"STEP1B_FAIL layer {li}: key {tuple(key.shape)}, expected [B, {HEADS}, S, {HD}]")
                for name, t in (("k", key), ("v", value)):
                    tf = t.detach().float()
                    self.acc[name + "S"][i] += torch.einsum("bhsd,bhse->hde", tf, tf).double()
                    if t.requires_grad:
                        t.register_hook(self._grad_hook(name + "G", i))
                self.seen += 1
            return orig(module, query, key, value, *a, **kw)

        AttentionInterface._global_mapping["sdpa"] = wrapped


def main(argv=None) -> None:
    """CLI entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True, help="omk_qad cache dir (cache.json + train shards)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--windows", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rademacher", action="store_true")
    ap.add_argument("--ckpt", type=int, default=32, help="checkpoint every N windows")
    ap.add_argument("--windows-file", default=None, help="step1d_calib_windows .pt (x/role) instead of cache crops")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing of the decoder layers")
    ap.add_argument("--check-ckpt", type=int, default=0, help="compare N windows with/without --grad-ckpt, exit")
    a = ap.parse_args(argv)

    from omk_qad.kfac import _window, fisher_backward
    from omk_qad.ptq import load_text_causal_lm
    from omk_qad.train import CacheRows

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    final = out / "cache_factors.pt"
    if final.exists():
        log(f"STEP1B_DONE {final} exists")
        return
    meta = json.loads((Path(a.cache) / "cache.json").read_text())
    keys = ("model", "cache", "windows", "seq", "seed", "rademacher")
    if a.windows_file:
        keys += ("windows_file", "grad_ckpt")
    args = {k: getattr(a, k) for k in keys}
    if a.windows_file:
        wf = torch.load(a.windows_file, map_location="cpu", weights_only=False)
        if a.windows > wf["x"].shape[0] or a.seq != wf["seq"]:
            raise SystemExit(f"STEP1B_FAIL --windows {a.windows} / --seq {a.seq} vs file {tuple(wf['x'].shape)}")

        def get_window(w: int):
            return wf["x"][w : w + 1].long().to(device), wf["role"][w : w + 1]
    else:
        rows = CacheRows(a.cache, meta["n_seq"], meta["shard"], "shuffle", a.seed, anchor_teacher=True)

        def get_window(w: int):
            return _window(rows, w, a.seq, device)
    device = torch.device(a.device)
    model, _ = load_text_causal_lm(a.model, str(device), torch.bfloat16)
    assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def set_ckpt(on: bool) -> None:
        """HF checkpoints only in training mode: train() is safe here only with every dropout at 0 (asserted)."""
        if on:
            drop = [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
            ad = getattr(model.config, "attention_dropout", 0.0) or 0.0
            if drop or ad:
                raise SystemExit(f"STEP1B_FAIL --grad-ckpt needs train(): dropout {drop} attention_dropout {ad}")
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
        else:
            model.gradient_checkpointing_disable()
            model.eval()
    model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    hook = FactorHook(device)
    hook.install()

    gen = torch.Generator(device=device).manual_seed(a.seed)
    if a.check_ckpt:
        res = {}
        for tag, on in (("off", False), ("off2", False), ("on", True)):
            set_ckpt(on)
            for v in hook.acc.values():
                v.zero_()
            gen.manual_seed(a.seed)
            torch.cuda.reset_peak_memory_stats(device)
            for w in range(a.check_ckpt):
                x, role = get_window(w)
                hook.active, hook.seen, hook.pending = True, 0, 0
                fisher_backward(model, x, role, gen, rademacher=a.rademacher)
                hook.active = False
                if hook.seen != len(LAYERS) or hook.pending:
                    raise SystemExit(f"STEP1B_CKPT_CHECK_FAIL ckpt={on} window {w}: {hook.seen} SDPA calls, "
                                     f"{hook.pending} hooks did not fire")
            res[tag] = {k: v.clone() for k, v in hook.acc.items()}
            log(f"STEP1B_CKPT_CHECK {tag}: peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f}GiB")

        def rel(t: str) -> dict:
            return {k: float((res[t][k] - res["off"][k]).norm() / res["off"][k].norm()) for k in res["off"]}

        floor, ck = rel("off2"), rel("on")
        ok = all(ck[k] <= 2 * floor[k] + 1e-4 for k in ck)
        fmt = lambda d: json.dumps({k: f"{v:.2e}" for k, v in d.items()})  # noqa: E731
        log(f"STEP1B_CKPT_CHECK {'PASS' if ok else 'FAIL'} ckpt-vs-plain {fmt(ck)} plain-vs-plain {fmt(floor)}")
        return
    set_ckpt(a.grad_ckpt)
    start, tokens, scored = 0, 0, 0
    part = out / "partial.pt"
    if part.exists():
        st = torch.load(part, map_location=device, weights_only=False)
        if st["args"] != args:
            raise SystemExit(f"STEP1B_REFUSED {part} holds other settings: {st['args']} != {args}")
        hook.acc, start, tokens, scored = st["acc"], st["windows_done"], st["tokens"], st["scored"]
        gen.set_state(st["gen"].cpu() if hasattr(st["gen"], "cpu") else st["gen"])
        log(f"STEP1B_RESUME at window {start}")

    def save_partial(w_done: int) -> None:
        tmp = part.with_name("partial.pt.tmp")
        torch.save({"args": args, "acc": hook.acc, "windows_done": w_done, "tokens": tokens, "scored": scored,
                    "gen": gen.get_state()}, tmp)
        os.replace(tmp, part)

    log(f"STEP1B_START windows {start}..{a.windows} x {a.seq} tokens, {len(LAYERS)} layers x {HEADS} KV heads, "
        f"rademacher {a.rademacher}, cache {meta.get('identity')}")
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    for w in range(start, a.windows):
        x, role = get_window(w)
        hook.active, hook.seen, hook.pending = True, 0, 0
        k = fisher_backward(model, x, role, gen, rademacher=a.rademacher)
        hook.active = False
        if k == 0:
            hook.pending = 0  # forward S was accumulated; no gradient for this window: drop it from both
            raise SystemExit(f"STEP1B_FAIL window {w} has no scored positions (S already accumulated)")
        if hook.seen != len(LAYERS) or hook.pending:
            raise SystemExit(f"STEP1B_FAIL window {w}: {hook.seen} SDPA calls (want {len(LAYERS)}), "
                             f"{hook.pending} gradient hooks did not fire")
        tokens += x.numel()
        scored += k
        done = w + 1
        if done % 16 == 0 or done == a.windows:
            dt = time.time() - t0
            log(f"STEP1B window {done}/{a.windows} {dt / (done - start):.2f}s/window scored {scored} "
                f"mem {torch.cuda.max_memory_allocated(device) / 2**30:.1f}GiB")
        if done % a.ckpt == 0 and done < a.windows:
            save_partial(done)
            if (out / "DRAIN").exists():
                log(f"STEP1B_DRAINED at window {done}; rerun the same command to continue")
                return
    res = {k: (v / tokens).float().cpu() for k, v in hook.acc.items()}
    res.update(layers=list(LAYERS), tokens=tokens, windows=a.windows, scored=scored, args=args,
               cache_identity=meta.get("identity"), finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = final.with_name("cache_factors.pt.tmp")
    torch.save(res, tmp)
    os.replace(tmp, final)
    part.unlink(missing_ok=True)
    tr = {k: [round(float(res[k][i].diagonal(dim1=-2, dim2=-1).sum(-1).mean()), 6) for i in range(len(LAYERS))]
          for k in ("kS", "kG", "vS", "vG")}
    log(f"STEP1B_TRACES {json.dumps(tr)}")
    log(f"STEP1B_DONE {final} tokens {tokens} scored {scored}")


if __name__ == "__main__":
    main()
