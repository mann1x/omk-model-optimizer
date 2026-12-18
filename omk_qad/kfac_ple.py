# SPDX-License-Identifier: Apache-2.0
"""K-FAC factors of Qwen4's n-gram (PLE) table.

bm-926, owner 2026-12-18: "can't we create kfac factors for the ngram table too?"

The table is read by a gather: per token, 16 hash heads each pick one 128-wide row, concatenated to the 2,048-wide
vector ``e`` that only ``key_proj`` and ``value_proj`` of the PLE block read. For a gather, K-FAC's input factor A is
one-hot: per row it reduces to how often the row is gathered. The output factor is the true Fisher of the gradient at
``e``, per head (the 16 heads are separate rows of separate tables):

    G_h = sum over positions of g_h g_hᵀ,   g_h = dL/de[h*128:(h+1)*128]  (128 x 128 per head)
    C_h = sum over the same positions of e_hᵀ e_h  (the gathered rows' usage-weighted covariance)

with L the sampled-label NLL of :func:`omk_qad.kfac.fisher_backward` (labels drawn from the model's own distribution,
the same windows / seed as the factor run: ``--match-factors``). A rounding error δ of a row then costs ≈ δ G_h δᵀ
per use, so rounding in a basis ``row @ A`` (inverse folded into the two projections, loss-free at run time) can spend
the error where the loss does not see it. A per-row-scale quantizer's error also grows with the stored row's norm, so
the optimal basis needs C too: A Aᵀ = C⁻¹ # G (matrix geometric mean), NOT G^{1/2} (full whitening is worse than
nothing). That basis is ``ngram_table_quant.py +fisher=`` in omnimergekit (``fisher_basis``).

The gradient is taken at the gathered vector itself (a forward hook on the n-gram embedding module makes its output a
leaf that requires grad), so it already holds everything after the gather: both projections, the key RMS norm, the
sigmoid gate against the query and the short conv. ``--check`` verifies that numerically (finite difference).

Out (``--out DIR``):
  ple_fisher.pt  {"meta": ..., "layers": {layer_idx: {"G", "C": fp32 [heads, 128, 128] (sums), "n": positions,
                 "heads", "row_dim", "head_offsets", "head_vocab_sizes"}}}             -- small, what the basis needs
  ple_rows.pt    {layer_idx: {"count": int32 [rows] (times gathered), "fisher": fp32 [rows] (sum of |g_h|² per use)}}
                 -- per-row usage and per-row Fisher trace, for frequency-aware mixed precision later (640 MB each)
  partial.pt     resume point every --save-every windows (generator state included); `touch OUT/drain` or SIGTERM
                 stops cleanly at the next window (snapshot first); a SIGKILL resumes from the last snapshot.

  python -m omk_qad.kfac_ple --model DIR --cache CACHE --out DIR --windows 512 --seq 2048 --seed 1
      [--match-factors FACTORS] [--rademacher] [--check] [--check-only]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def ngram_modules(model) -> dict[int, torch.nn.Module]:
    """{decoder layer index: n-gram embedding module} of every PLE block of ``model``."""
    out = {}
    for _, m in model.named_modules():
        if hasattr(m, "ngram_embedding") and hasattr(m, "head_offsets") and hasattr(m, "layer_idx"):
            out[int(m.layer_idx)] = m
    return out


class PleAcc:
    """Per PLE layer: G per head (on the device), row counts and row Fisher trace (host)."""

    def __init__(self, emb: torch.nn.Module, device):
        """Zeroed accumulators sized from the n-gram embedding module ``emb``."""
        self.heads, self.hd = emb.ngram_heads, emb.ngram_embedding.embedding_dim
        rows = emb.ngram_embedding.num_embeddings
        self.G = torch.zeros(self.heads, self.hd, self.hd, dtype=torch.float32, device=device)
        self.C = torch.zeros_like(self.G)
        self.count = torch.zeros(rows, dtype=torch.int32)
        self.fisher = torch.zeros(rows, dtype=torch.float32)
        self.n = 0
        self.ids = None  # this forward's row ids [S, heads] (host), set by the pre-hook
        self.emb = None  # this forward's gathered vectors [S, heads, hd], set by the forward hook
        self.pending = 0
        self.scale = None  # --check: added to the gathered vector (a perturbation), else None

    def add(self, g: torch.Tensor) -> None:
        """Accumulate one window's gradient at the gathered vector ([1, S, heads*hd])."""
        gh = g.detach().reshape(-1, self.heads, self.hd).float()  # [S, heads, hd]
        keep = gh.abs().amax(dim=(1, 2)) > 0  # positions after the last scored one get no gradient
        gk = gh[keep].transpose(0, 1)  # [heads, s, hd]
        self.G.baddbmm_(gk.transpose(1, 2), gk)
        ek = self.emb[keep].transpose(0, 1)  # the rows those positions gathered: C, same positions as G
        self.C.baddbmm_(ek.transpose(1, 2), ek)
        ids = self.ids[keep.cpu()].reshape(-1)
        self.fisher.index_add_(0, ids, gh[keep].square().sum(-1).reshape(-1).cpu())
        self.n += int(keep.sum())


def attach(mods: dict, accs: dict) -> list:
    """Hooks: the pre-hook records the row ids, the forward hook turns the gathered vector into a grad leaf."""
    hs = []
    for j, emb in mods.items():
        acc = accs[j]

        def pre(_m, args, acc=acc):
            ids = args[0].detach().reshape(-1, acc.heads).cpu()
            acc.ids = ids
            acc.count.index_add_(0, ids.reshape(-1), torch.ones(ids.numel(), dtype=torch.int32))

        def post(_m, _args, out, acc=acc):
            leaf = out.detach()
            acc.emb = leaf.reshape(-1, acc.heads, acc.hd).float()
            if acc.scale is not None:
                leaf = leaf + acc.scale.to(leaf.dtype)
            leaf.requires_grad_(True)
            acc.pending += 1

            def gh(g, acc=acc):
                acc.add(g)
                acc.pending -= 1

            leaf.register_hook(gh)
            return leaf

        hs.append(emb.ngram_embedding.register_forward_pre_hook(pre))
        hs.append(emb.register_forward_hook(post))
    return hs


def fixed_label_loss(model, x, role, y=None, cap: int = 512):
    """Sum of -log p(y) at the first ``cap`` scored positions (y sampled once if None). Returns (loss, y)."""
    from .kfac import head_logits

    hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
    mask = (role[:, 1:] > 0).to(hidden.device)
    hs = hidden[:, :-1][mask][:cap]
    logits = head_logits(model, hs)
    if y is None:
        g = torch.Generator(device=logits.device).manual_seed(0)
        with torch.no_grad():
            y = torch.multinomial(torch.softmax(logits, -1), 1, generator=g)
    return -torch.log_softmax(logits, -1).gather(1, y).sum(), y


def self_check(model, mods, x, role, device, frac: float = 0.02) -> dict:
    """The hooks are transparent and fire: same loss with and without them, a nonzero gradient at the gathered vector.

    Also REPORTED (not gated): a central finite difference along the gradient, step ``frac`` of the gathered vector's
    norm, against gᵀd. It is no exact test on this model: top-k expert routing, the indexer's top-k and the PLE gate's
    sign·sqrt|x| are not smooth, so a step that flips one choice moves the loss by a jump (tiny float64 model: 2-10 %
    with no trend in the step). The exact check is tiny_kfac_ple_check.py: the hooked gradients scattered to their
    rows equal autograd's gradient of a dense table.
    """
    with torch.no_grad():
        l_plain, y = fixed_label_loss(model, x, role)
    accs = {j: PleAcc(e, device) for j, e in mods.items()}
    grabbed = {}
    hs = attach(mods, accs)
    try:
        for j, acc in accs.items():
            acc.add = lambda g, j=j: grabbed.__setitem__(j, g.detach().float())
        loss, _ = fixed_label_loss(model, x, role, y)
        loss.backward()
        res: dict = {"loss_plain": float(l_plain), "loss_hooked": float(loss.detach())}
        if abs(float(loss.detach()) - float(l_plain)) > 1e-3 * max(1.0, abs(float(l_plain))):
            raise SystemExit(f"KPLE_FAIL hooked forward changed the loss: {res}")
        for j, acc in accs.items():
            if j not in grabbed or not float(grabbed[j].norm()) > 0:
                raise SystemExit(f"KPLE_FAIL layer {j}: the gradient hook did not fire (or a zero gradient)")
            g = grabbed[j]
            with torch.no_grad():
                emb = mods[j](x, None).float()
            d = g / g.norm()
            eps = frac * float(emb.norm())  # the step's norm
            vals = []
            for sgn in (1, -1):
                acc.scale = sgn * eps * d
                with torch.no_grad():
                    vals.append(float(fixed_label_loss(model, x, role, y)[0]))
            acc.scale = None
            fd, lin = (vals[0] - vals[1]) / 2, eps * float(g.norm())
            res[f"layer{j}"] = {"grad_norm": float(g.norm()), "step": eps, "fd": fd, "linear": lin,
                                "fd_rel_err": abs(fd - lin) / max(abs(lin), 1e-12),
                                "nonzero_positions": int((g.abs().amax(-1) > 0).sum())}
    finally:
        for h in hs:
            h.remove()
    print("KPLE_CHECK_OK", json.dumps(res), flush=True)
    return res


def main(argv=None) -> None:
    """Collect (or only check) the table's factors; see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True, help="KD cache dir (cache.json + shards): the windows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--windows", type=int, default=512)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rademacher", action="store_true")
    ap.add_argument("--match-factors", default="", help="a kfac factor dir: model, cache, windows, seq, seed and rows "
                    "must equal its meta.json (the table's G then describes the same positions as the experts')")
    ap.add_argument("--save-every", type=int, default=64)
    ap.add_argument("--check", action="store_true", help="finite-difference self-check before collecting")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)

    from .kfac import _window, fisher_backward
    from .ptq import load_text_causal_lm
    from .train import CacheRows

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.cache) / "cache.json").read_text())
    rows = CacheRows(a.cache, meta["n_seq"], meta["shard"], "shuffle", a.seed, anchor_teacher=True)
    want = {"model": a.model, "cache": a.cache, "windows": a.windows, "seq": a.seq, "seed": a.seed,
            "rademacher": a.rademacher}
    if a.match_factors:
        other = json.loads((Path(a.match_factors) / "meta.json").read_text())
        oa = other["args"]
        bad = {k: (oa.get(k), want[k]) for k in ("model", "cache", "windows", "seq", "seed") if oa.get(k) != want[k]}
        if bool(oa.get("rademacher", False)) != a.rademacher:
            bad["rademacher"] = (oa.get("rademacher", False), a.rademacher)
        if bad or other.get("rows") != rows.rows[: a.windows] or other.get("cache_identity") != meta.get("identity"):
            raise SystemExit(f"KPLE_REFUSED --match-factors {a.match_factors}: differs {bad} "
                             "(or rows / cache identity)")
        print(f"KPLE_MATCH {a.match_factors}: same model, cache, rows, windows, seq, seed", flush=True)
    if a.windows > len(rows.rows):
        raise SystemExit(f"KPLE_FAIL --windows {a.windows} > {len(rows.rows)} cached rows")

    device = torch.device(a.device)
    model, _ = load_text_causal_lm(a.model, str(device), torch.bfloat16, "host")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = ngram_modules(model)
    if not mods:
        raise SystemExit("KPLE_FAIL no n-gram embedding in this model")
    info = {j: {"heads": e.ngram_heads, "row_dim": e.ngram_embedding.embedding_dim,
                "rows": e.ngram_embedding.num_embeddings, "table_device": str(e.ngram_embedding.weight.device)}
            for j, e in mods.items()}
    print(f"KPLE_MODEL {json.dumps(info)}", flush=True)

    if a.check or a.check_only:
        x, role = _window(rows, 0, min(a.seq, 1024), device)
        self_check(model, mods, x, role, device)
        if a.check_only:
            return

    fpath, ppath = out / "ple_fisher.pt", out / "partial.pt"
    if fpath.exists():
        print(f"KPLE_DONE {fpath} exists", flush=True)
        return
    accs = {j: PleAcc(e, device) for j, e in mods.items()}
    gen = torch.Generator(device=device).manual_seed(a.seed)
    start = 0
    if ppath.exists():
        p = torch.load(ppath, map_location="cpu", weights_only=False)
        if p["args"] != want:
            raise SystemExit(f"KPLE_REFUSED {ppath} holds other settings: {p['args']} != {want}")
        for j, acc in accs.items():
            s = p["layers"][j]
            acc.G.copy_(s["G"])
            acc.C.copy_(s["C"])
            acc.count.copy_(s["count"])
            acc.fisher.copy_(s["fisher"])
            acc.n = s["n"]
        gen.set_state(p["gen"])
        start = p["windows_done"]
        print(f"KPLE_RESUME from window {start}", flush=True)

    def snapshot(done: int) -> None:
        tmp = ppath.with_suffix(".tmp")
        torch.save({"args": want, "windows_done": done, "gen": gen.get_state(),
                    "layers": {j: {"G": acc.G.cpu(), "C": acc.C.cpu(), "count": acc.count, "fisher": acc.fisher,
                                   "n": acc.n} for j, acc in accs.items()}}, tmp)
        tmp.replace(ppath)

    import signal

    def _term(_sig, _frm):  # SIGTERM = drain: snapshot at the next window boundary
        (out / "drain").touch()
        print("KPLE_SIGTERM drain requested", flush=True)

    signal.signal(signal.SIGTERM, _term)
    hooks = attach(mods, accs)
    t0, scored = time.time(), 0
    for w in range(start, a.windows):
        if (out / "drain").exists():
            snapshot(w)
            print(f"KPLE_DRAINED at window {w}/{a.windows}; remove {out / 'drain'} and relaunch to continue",
                  flush=True)
            return
        x, role = _window(rows, w, a.seq, device)
        k = fisher_backward(model, x, role, gen, rademacher=a.rademacher)
        for acc in accs.values():
            if k and acc.pending:
                raise SystemExit(f"KPLE_FAIL window {w}: the gradient hook did not fire")
            acc.pending = 0
        scored += k
        if w % 16 == 15 or w == a.windows - 1:
            dt = time.time() - t0
            print(f"KPLE window {w + 1}/{a.windows} {dt / (w + 1 - start):.2f}s/window scored {scored} "
                  f"mem {(torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0) / 2**30:.1f}GiB",
                  flush=True)
        if (w + 1) % a.save_every == 0 and w + 1 < a.windows:
            snapshot(w + 1)
    for h in hooks:
        h.remove()
    layers, rowsout = {}, {}
    for j, acc in accs.items():
        e = mods[j]
        layers[j] = {"G": acc.G.cpu(), "C": acc.C.cpu(), "n": acc.n, "heads": acc.heads, "row_dim": acc.hd,
                     "head_offsets": list(e.head_offsets), "head_vocab_sizes": list(e.head_vocab_sizes)}
        rowsout[j] = {"count": acc.count, "fisher": acc.fisher}
        ev = torch.linalg.eigvalsh(acc.G.double().cpu())
        print(f"KPLE_LAYER {j} positions {acc.n} rows_used {int((acc.count > 0).sum())}/{acc.count.numel()} "
              f"G eig max/median per head {[round(float(v[-1] / v[v.shape[0] // 2]), 1) for v in ev]}", flush=True)
    torch.save(rowsout, out / "ple_rows.tmp")
    (out / "ple_rows.tmp").replace(out / "ple_rows.pt")
    torch.save({"meta": {"args": want, "cache_identity": meta.get("identity"), "rows": rows.rows[: a.windows],
                         "scored": scored, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                "layers": layers}, fpath.with_suffix(".tmp"))
    fpath.with_suffix(".tmp").replace(fpath)  # ple_fisher.pt exists = the collection is complete
    ppath.unlink(missing_ok=True)
    print(f"KPLE_DONE {fpath}", flush=True)


if __name__ == "__main__":
    main()
