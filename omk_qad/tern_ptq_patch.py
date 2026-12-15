# SPDX-License-Identifier: Apache-2.0
"""bm-917 Phase B step-0 test: PTQ the model's BF16 attention into a ternary GGUF, top:86 vs K-FAC GPTQ.

Owner 2026-12-10: the Phase-A proxy says K-FAC GPTQ ternary cuts the K-FAC-weighted attention error by ~62 % vs the
plain top:86 ternarizer (~69 % with the Hadamard fold), but the proxy's `opt` gain did not survive end to end on a
top:86-TRAINED model. This tool removes that bias: every trained attention tensor (full + linear attention) of a
PTQ1_0 GGUF is REPLACED by a fresh ternary PTQ of the BF16 weights -- no training -- in the layout's basis

    y     = F (W_bf16[rows][:, perm])            (perm = ternary.fold_colperm, F = layout HadamardBasis fold)
    A_lat = Fᵀ A[perm][:, perm] F                (the K-FAC input factor in the same basis)

  --method top86   ternary.ternarize(y, "top:86")  (unweighted, exactly the run's snap / export rule)
  --method gptq    K-FAC GPTQ over 128-groups (kfac_round's loop, damp 0.01) with ternarize(., "opt", importance=diag A)
                   as the group encoder (= Phase-A arm tern_gptq in the hadamard basis)

Everything else in the GGUF (frozen Bonsai MLP / fp params, embedding, MTP) is untouched, so with a frozen-MLP
attention-only run's export as --gguf the result is that run's STEP-0 student with v6-PTQ attention.
Whole 28-byte PTQ1_0 blocks (trits + d) are rewritten in a copy; pack/unpack round trip is checked per tensor.

  python -m omk_qad.tern_ptq_patch --gguf in.gguf --out out.gguf --layout layout.pt --model <HF dir> \
      --factors <dir of layer_NN.pt attention factors> --method gptq --device cuda
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import ternary
from .kfac_round import HfWeights, inverse_cholesky
from .tern_refit import A_KEY, ATTN, BLK, G, factor, rel
from .ternary import HadamardBasis, fold_colperm, gguf_tensor_index, install_layout_signs, pack, unpack


def gptq_ternary(w: torch.Tensor, a: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """K-FAC GPTQ with the ternary group encoder; returns (trits int8 [rows, n], d [rows, n // 128])."""
    rows, n = w.shape
    u, _ = inverse_cholesky(a, damp)
    imp = a.diagonal().clamp_min(0)
    w = w.clone()
    trits = torch.empty(rows, n, dtype=torch.int8, device=w.device)
    ds = torch.empty(rows, n // G, device=w.device)
    for g, s0 in enumerate(range(0, n, G)):
        s1 = s0 + G
        blk = w[:, s0:s1]
        t, d = ternary.ternarize(blk, "opt", importance=imp[s0:s1])
        q = ternary.decode(t, d)
        if s1 < n:
            err = torch.linalg.solve_triangular(u[s0:s1, s0:s1], blk - q, upper=True, left=False)
            w[:, s1:].addmm_(err, u[s0:s1, s1:], alpha=-1.0)
        trits[:, s0:s1], ds[:, g] = t, d[:, 0]
    return trits, ds


def main(argv=None) -> None:
    """CLI: replace every trained attention tensor with a fresh ternary PTQ; TPP_* lines + a JSON report."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--model", required=True, help="HF model dir (BF16 weights)")
    ap.add_argument("--factors", required=True, help="dir with layer_NN.pt attention K-FAC factors (HF order)")
    ap.add_argument("--method", choices=("top86", "gptq"), required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", default=None, help="comma list: patch only these layers (a test run)")
    ap.add_argument("--reset-from", default=None,
                    help="GGUF whose tensors ending in --reset-suffix are copied byte for byte (type/shape must match): "
                         "the step-0 values of trained non-ternary params (attention-only run: ssm_norm.weight = Bonsai)")
    ap.add_argument("--reset-suffix", default="ssm_norm.weight")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"TPP_FAIL {out} exists (never overwrite)")
    dev = torch.device(a.device)
    layout = torch.load(a.layout, weights_only=False)
    tag = install_layout_signs(layout)
    hf = HfWeights(a.model)
    idx, _ = gguf_tensor_index(Path(a.gguf))
    names = [g for g, t in layout["targets"].items()
             if t["type"] == "PTQ1_0" and t.get("src") and ATTN.search(t["src"]) and g in idx]
    if a.layers:
        keep = {int(x) for x in a.layers.split(",")}
        names = [g for g in names if int(ATTN.search(layout["targets"][g]["src"]).group(1)) in keep]
    print(f"TPP_START {len(names)} attention tensors, method {a.method}, signs {tag}, block {layout['hadamard_block']}",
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
        rows = t["rows"].long()
        basis = HadamardBasis(n, dev, block=layout["hadamard_block"])
        perm = fold_colperm(layout, g)
        w = hf.get(layer, t["src"].split(f".layers.{layer}.")[1].removesuffix(".weight")).to(dev).float()
        w = w.reshape(-1, n)[rows]
        y = basis.fold(w if perm is None else w[:, perm.long().to(dev)])
        af = factor(Path(a.factors), layer, A_KEY[stem], cache).to(dev)
        if af.shape[0] != n:
            raise SystemExit(f"TPP_FAIL {g}: factor {A_KEY[stem]} is {tuple(af.shape)}, tensor input {n}")
        ap_ = af if perm is None else af[perm.long().to(dev)][:, perm.long().to(dev)]
        a_lat = basis.fold(basis.fold(ap_).T)
        a_lat = 0.5 * (a_lat + a_lat.T)
        t1 = time.time()
        if a.method == "top86":
            trits, d = ternary.ternarize(y, "top:86")
        else:
            trits, d = gptq_ternary(y, a_lat)
        raw = pack("PTQ1_0", trits, d)
        nrows = trits.shape[0]
        if raw.shape != (nrows, n // G * BLK):
            raise SystemExit(f"TPP_FAIL {g}: packed {tuple(raw.shape)} != ({nrows}, {n // G * BLK})")
        t2, d2 = unpack("PTQ1_0", raw.cpu().numpy(), n)
        if not (torch.equal(t2.to(dev), trits) and torch.equal(d2.to(dev).float(), d.float())):
            raise SystemExit(f"TPP_FAIL {g}: PTQ1_0 pack/unpack round trip differs")
        wq = ternary.decode(trits, d)
        top = ternary.decode(*ternary.ternarize(y, "top:86"))
        e = {"tensor": g, "rows": nrows, "cols": n, "method": a.method, "rel": rel(y, wq, a_lat),
             "rel_top86": rel(y, top, a_lat), "sec": round(time.time() - t1, 1)}
        report.append(e)
        mm = np.memmap(tmp, dtype=np.uint8, mode="r+", offset=info["offset"], shape=(nrows, n // G * BLK))
        mm[:] = raw.cpu().numpy()
        mm.flush()
        del mm
        print(f"TPP {g:28s} rel {e['rel']:.5f} (top86 {e['rel_top86']:.5f}) {e['sec']}s", flush=True)
    resets = 0
    if a.reset_from:
        ridx, _ = gguf_tensor_index(Path(a.reset_from))
        for g, info in idx.items():
            if not g.endswith(a.reset_suffix):
                continue
            r = ridx.get(g)
            if r is None or r["type"] != info["type"] or list(r["shape"]) != list(info["shape"]) or info["type"] != 0:
                raise SystemExit(f"TPP_FAIL reset {g}: missing, type/shape differ, or not F32 in {a.reset_from}")
            nbytes = 4 * int(np.prod(info["shape"]))  # F32 only (GGML type 0)
            src = np.memmap(a.reset_from, dtype=np.uint8, mode="r", offset=r["offset"], shape=(nbytes,))
            dst = np.memmap(tmp, dtype=np.uint8, mode="r+", offset=info["offset"], shape=(nbytes,))
            dst[:] = src
            dst.flush()
            del src, dst
            resets += 1
        if resets == 0:
            raise SystemExit(f"TPP_FAIL reset: no tensor ends in {a.reset_suffix}")
        print(f"TPP_RESET {resets} tensors *{a.reset_suffix} from {a.reset_from}", flush=True)
    tmp.rename(out)
    Path(str(out) + ".ptq.json").write_text(json.dumps({"method": a.method, "src": a.gguf, "reset_from": a.reset_from, "resets": resets, "tensors": report}, indent=1))
    print(f"TPP_DONE {out} {len(report)} tensors {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
