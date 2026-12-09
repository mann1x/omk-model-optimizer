# SPDX-License-Identifier: Apache-2.0
"""bm-917 item 2 on a trained model: full-factor scale refit of a ternary GGUF's attention tensors, trits unchanged.

The trainer and the exporter pick each 128-group's fp16 scale ``d`` with the DIAGONAL importance rule
(omk_qad.ternary.ternarize). In the folded (Hadamard) basis the input second moment is far from diagonal, and the
proxy (omk_qad.ptq_proxy) shows the diagonal scale costs most of the error. This tool keeps every trit of the exported
GGUF and re-solves the scales of each row jointly under the full K-FAC input factor rotated into the latent basis,

    A_lat = Fᵀ A[perm][:, perm] F       (perm = ternary.fold_colperm, F = the layout's HadamardBasis fold)
    d_r   = argmin_d (y_r - T_r d)ᵀ A_lat (y_r - T_r d)

toward one of two targets y (owner 2026-12-09: "test both ... only an eval can tell"):
  latent   the checkpoint's trained latents (folded, what QAD optimised; the trits are their snap)
  bf16     the model's BF16 weights, permuted + folded the same way (pure PTQ target; undoes QAD compensation)

Only the PTQ1_0 block scales (bytes 26..27 of each 28-byte block) are rewritten in a copy of the GGUF. Alignment is
proved first: re-snapping the checkpoint latent with top:86 must reproduce the GGUF trits exactly (top:86 support
does not depend on the importance), else the tensor is refused.

  python -m omk_qad.tern_refit --gguf in.gguf --out out.gguf --layout layout.pt --ckpt ckpt.pt --target latent \
      --factors <dir of layer_NN.pt attention factors> [--model <HF dir, for --target bf16>] --device cuda
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import ternary
from .ternary import (
    HadamardBasis,
    fold_colperm,
    gguf_raw_rows,
    gguf_tensor_index,
    install_layout_signs,
    unpack,
)

G = 128
BLK = 28  # PTQ1_0 bytes per 128 weights; d (fp16) at bytes 26..27
ATTN = re.compile(r"\.layers\.(\d+)\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                  r"self_attn\.(q_proj|k_proj|v_proj|o_proj))\.weight$")
A_KEY = {"in_proj_qkv": "attn_in_A", "in_proj_z": "attn_in_A", "q_proj": "attn_in_A", "k_proj": "attn_in_A",
         "v_proj": "attn_in_A", "out_proj": "attn_out_A", "o_proj": "attn_out_A"}


def factor(fdir: Path, layer: int, key: str, cache: dict) -> torch.Tensor:
    """fp32 attention factor (scale applied) of a layer, cached for the layer's tensors."""
    if cache.get("layer") != layer:
        cache.clear()
        cache["layer"] = layer
        cache["f"] = torch.load(fdir / f"layer_{layer:02d}.pt", map_location="cpu", weights_only=False)
    f = cache["f"]
    t = f[key].float()
    if key + "_scale" in f:
        t = t * f[key + "_scale"].float()
    return t[0] if t.dim() == 3 else t


def refit_scales(y: torch.Tensor, trits: torch.Tensor, a: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """Per row, all groups jointly: d = argmin (y - T d)ᵀ A (y - T d); returns d [rows, n/128] (fp16 values)."""
    rows, n = y.shape
    ng = n // G
    a4 = a.reshape(ng, G, ng, G)
    out = torch.empty(rows, ng, device=y.device)
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        t = trits[r0:r1].float().reshape(r1 - r0, ng, G)
        ta = torch.einsum("rgi,gihj->rghj", t, a4)  # (T_r ᵀ A) per group, [R, ng, ng, 128]
        m = torch.einsum("rghj,rhj->rgh", ta, t)  # T_rᵀ A T_r  [R, ng, ng]
        rhs = torch.einsum("rghj,rhj->rg", ta, y[r0:r1].reshape(r1 - r0, ng, G))
        # a group with no nonzero trit has a zero row/column: pin its d to 0 (ridge on the diagonal only)
        diag = m.diagonal(dim1=1, dim2=2)
        ridge = 1e-9 * diag.mean(1, keepdim=True).clamp_min(1e-30) + (diag == 0).float()
        m = m + torch.diag_embed(ridge)
        out[r0:r1] = torch.linalg.solve(m.double(), rhs.double()[..., None])[..., 0].float()
    return out.half().float()


def rel(y: torch.Tensor, w: torch.Tensor, a: torch.Tensor) -> float:
    """tr(Δ A Δᵀ) / tr(y A yᵀ), Δ = w - y."""
    d = (w - y).double()
    return float(((d @ a.double()) * d).sum() / ((y.double() @ a.double()) * y.double()).sum())


def main(argv=None) -> None:
    """CLI: patch the PTQ1_0 scales of every trained attention tensor; RFT_* lines + a JSON report."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--ckpt", required=True,
                    help="training checkpoint with folded 'latents' (alignment check + target)")
    ap.add_argument("--target", choices=("latent", "bf16"), required=True)
    ap.add_argument("--model", default=None, help="HF model dir (BF16 weights) for --target bf16")
    ap.add_argument("--factors", required=True, help="dir with layer_NN.pt attention K-FAC factors (HF order)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-method", default="top:86", help="the method the GGUF trits came from")
    ap.add_argument("--layers", default=None, help="comma list: refit only these layers (a test run)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"RFT_FAIL {out} exists (never overwrite)")
    dev = torch.device(a.device)
    layout = torch.load(a.layout, weights_only=False)
    tag = install_layout_signs(layout)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    lat = ck["latents"]
    hf = None
    if a.target == "bf16":
        from .kfac_round import HfWeights
        hf = HfWeights(a.model)
    idx, _ = gguf_tensor_index(Path(a.gguf))
    names = [g for g, t in layout["targets"].items()
             if t["type"] == "PTQ1_0" and t.get("src") and ATTN.search(t["src"]) and g in idx]
    if a.layers:
        keep = {int(x) for x in a.layers.split(",")}
        names = [g for g in names if int(ATTN.search(layout["targets"][g]["src"]).group(1)) in keep]
    print(f"RFT_START {len(names)} attention tensors, target {a.target}, signs {tag}, block {layout['hadamard_block']}",
          flush=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    shutil.copyfile(a.gguf, tmp)
    report, cache, t0 = [], {}, time.time()
    for g in sorted(names, key=lambda s: (int(s.split(".")[1]), s)):
        t = layout["targets"][g]
        m = ATTN.search(t["src"])
        layer, stem = int(m.group(1)), (m.group(3) or m.group(4))
        info = idx[g]
        n = info["shape"][0]
        raw = gguf_raw_rows(Path(a.gguf), info, "PTQ1_0")
        trits, d0 = unpack("PTQ1_0", raw, n)
        trits, d0 = trits.to(dev), d0.to(dev)
        rows = t["rows"].long()
        y_lat = lat[t["src"]].float().reshape(-1, n)[rows].to(dev)
        chk, _ = ternary.ternarize(y_lat, a.check_method)
        if not torch.equal(chk, trits):
            raise SystemExit(f"RFT_FAIL {g}: {a.check_method} snap of the checkpoint latent != GGUF trits "
                             f"({(chk != trits).float().mean().item():.2e} differ) -- wrong checkpoint/layout/basis")
        basis = HadamardBasis(n, dev, block=layout["hadamard_block"])
        perm = fold_colperm(layout, g)
        if a.target == "latent":
            y = y_lat
        else:
            w = hf.get(layer, t["src"].split(f".layers.{layer}.")[1].removesuffix(".weight")).to(dev)
            w = w.reshape(-1, n)[rows]
            y = basis.fold(w if perm is None else w[:, perm.long().to(dev)])
        af = factor(Path(a.factors), layer, A_KEY[stem], cache).to(dev)
        if af.shape[0] != n:
            raise SystemExit(f"RFT_FAIL {g}: factor {A_KEY[stem]} is {tuple(af.shape)}, tensor input {n}")
        ap_ = af if perm is None else af[perm.long().to(dev)][:, perm.long().to(dev)]
        a_lat = basis.fold(basis.fold(ap_).T)  # Fᵀ A F (A symmetric)
        a_lat = 0.5 * (a_lat + a_lat.T)
        d1 = refit_scales(y, trits, a_lat)
        w0 = (trits.float().reshape(-1, n // G, G) * d0[..., None]).reshape(-1, n)
        w1 = (trits.float().reshape(-1, n // G, G) * d1[..., None]).reshape(-1, n)
        e = {"tensor": g, "rows": int(trits.shape[0]), "cols": n, "rel_before": rel(y, w0, a_lat),
             "rel_after": rel(y, w1, a_lat), "rel_after_vs_latent": rel(y_lat, w1, a_lat),
             "rel_before_vs_latent": rel(y_lat, w0, a_lat), "neg_d": int((d1 < 0).sum())}
        report.append(e)
        # patch the d bytes of every block in the copy
        nrows = trits.shape[0]
        mm = np.memmap(tmp, dtype=np.uint8, mode="r+", offset=info["offset"], shape=(nrows, n // G, BLK))
        mm[:, :, 26:28] = d1.cpu().numpy().astype(np.float16).view(np.uint8).reshape(nrows, n // G, 2)
        mm.flush()
        del mm
        print(f"RFT {g:28s} rel {e['rel_before']:.5f} -> {e['rel_after']:.5f} "
              f"(vs latent {e['rel_before_vs_latent']:.5f} -> {e['rel_after_vs_latent']:.5f}) neg_d {e['neg_d']}",
              flush=True)
    tmp.rename(out)
    Path(str(out) + ".refit.json").write_text(json.dumps({"target": a.target, "src": a.gguf, "ckpt": a.ckpt,
                                                           "tensors": report}, indent=1))
    print(f"RFT_DONE {out} {len(report)} tensors {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
