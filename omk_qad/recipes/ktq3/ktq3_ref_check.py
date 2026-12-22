# SPDX-License-Identifier: Apache-2.0
"""bm-934: a KTQ3_0 v2 GGUF's tensors, numpy-decoded and unfolded, against the dense / F16 export of the same student.

    python ktq3_ref_check.py --gguf X-KTQ3_0.gguf --layout layout.pt --out report.json [--hf DENSE_DIR]
                             [--ref-gguf X-F16.gguf] [--unfold-recip]

For every KTQ3_0 tensor: ``ktq3_codec.decode`` (folded basis) -> ``HadamardBasis.unfold`` with the layout's signs and
block -> HF column order (``fold_colperm``) -> compared with

* ``--hf``: the dense export's fp32 tensor (``--out-hf``: the served weights) -- max |diff|, values that differ;
* ``--ref-gguf``: the same tensor of the F16 (or any float) GGUF converted from that dense export -- after the same
  fp16 rounding, bit for bit (signed zeros compared as equal: +0 and -0 are the same weight).

Every other tensor of the GGUF (Q4_K / Q5_K / Q6_K / F32 ...) is dequantized (gguf-py) and compared with the ref
GGUF's tensor of the same name the same way. ``--unfold-recip``: unfold with ``x * float32(1 / sqrt(block))`` instead
of ``x / sqrt(block)`` (what torch's CUDA kernel computes for a division by a scalar; the dense export ran on CUDA).
Exit 1 if a KTQ3_0 tensor differs from --hf by more than 1e-6 relative, or any tensor differs from --ref-gguf.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from omk_qad import ktq3_codec
from omk_qad.ternary import (
    HadamardBasis,
    fold_colperm,
    gdn_src,
    gguf_tensor_index,
    install_layout_signs,
)


def _fwht_recip(x: torch.Tensor, block: int) -> torch.Tensor:
    """``ternary.fwht``'s butterflies, then one multiply by float32(1 / sqrt(block)) instead of the division."""
    shape = x.shape
    x = x.reshape(-1, shape[-1] // block, block)
    h = 1
    while h < block:
        x = x.reshape(x.shape[0], x.shape[1], block // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    inv = np.float32(1) / np.float32(math.sqrt(block))  # CUDA div_true by a CPU scalar: a * (1.0f / float(b))
    return x.reshape(shape) * torch.tensor(inv, dtype=torch.float32)


def _unfold(y: torch.Tensor, basis: HadamardBasis, recip: bool) -> torch.Tensor:
    if not recip:
        return basis.unfold(y)
    from omk_qad import ternary

    real = ternary.fwht
    ternary.fwht = _fwht_recip
    try:
        return basis.unfold(y)
    finally:
        ternary.fwht = real


def _f16_mismatch(a: np.ndarray, ref: np.ndarray) -> tuple[int, float]:
    """(values whose fp16 rounding differs from ref's fp16 bits, signed zeros equal; max |fp16(a) - ref|)."""
    h = np.asarray(a, dtype=np.float32).astype(np.float16)
    r = np.asarray(ref).astype(np.float16)
    bad = (h.view(np.uint16) != r.view(np.uint16)) & ~((h == 0) & (r == 0))
    return int(bad.sum()), float(np.abs(h.astype(np.float32) - r.astype(np.float32))[bad].max()) if bad.any() else 0.0


def main(argv=None) -> int:
    """Check every tensor; write the report; return the exit status."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf", default="")
    ap.add_argument("--ref-gguf", default="")
    ap.add_argument("--unfold-recip", action="store_true")
    ap.add_argument("--llama-cpp", default="/opt/llama.cpp")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(a.llama_cpp) / "gguf-py"))
    import gguf

    from omk_qad.ternary import register_gguf_types

    register_gguf_types(gguf)
    layout = torch.load(a.layout, weights_only=False)
    install_layout_signs(layout)
    block = layout["hadamard_block"]
    idx, _ = gguf_tensor_index(Path(a.gguf))
    where = {}
    if a.hf:
        from safetensors import safe_open

        for s in sorted(Path(a.hf).glob("*.safetensors")):
            with safe_open(s, "pt") as f:
                for k in f.keys():  # noqa: SIM118  (safe_open has no __iter__)
                    where[k] = s
    ref = {t.name: t for t in gguf.GGUFReader(a.ref_gguf).tensors} if a.ref_gguf else {}
    raw_all = np.memmap(a.gguf, dtype=np.uint8, mode="r")
    rep, worst, ref_bad = {}, 0.0, []
    for t in gguf.GGUFReader(a.gguf).tensors:
        name = t.name
        info = idx[name]
        e: dict = {"type": t.tensor_type.name}
        if info["type"] == ktq3_codec.TYPE_ID_TBD:
            lt = layout["targets"][name]
            cols = int(info["shape"][0])
            rows = int(np.prod(info["shape"][1:]))
            nbytes = rows * cols // ktq3_codec.QK * ktq3_codec.BLOCK_BYTES
            raw = np.asarray(raw_all[info["offset"] : info["offset"] + nbytes]).reshape(rows, -1)
            y = torch.from_numpy(ktq3_codec.decode(raw, cols))
            basis = HadamardBasis(cols, block=block)
            uf = _unfold(y, basis, a.unfold_recip)  # GGUF column order, or the grouped order of a gdn ssm_out
            src = gdn_src(layout, name)
            vals = (uf if src is None else uf[:, torch.argsort(src.long())]).numpy()  # the GGUF tensor's column order
            perm = fold_colperm(layout, name)
            u = uf if perm is None else uf[:, torch.argsort(perm.long())]  # HF column order
            if a.hf:
                from safetensors import safe_open

                src = lt["src"]
                key = src if src in where else src.replace("model.", "model.language_model.", 1)
                with safe_open(where[key], "pt") as f:
                    h = f.get_tensor(key).float()
                h = h.reshape(-1, cols)[lt["rows"].long()] if lt.get("rows") is not None else h.reshape(-1, cols)
                diff = (u - h).abs()
                rel = float(diff.max()) / (float(h.abs().max()) or 1.0)
                worst = max(worst, rel)
                e.update(hf_src=key, hf_max_abs=float(diff.max()), hf_rel=rel, hf_n_diff=int((diff > 0).sum()))
                # folded basis: the dense tensor folded back (float32 round-off ~1e-7 relative) vs the decoded codes,
                # per 16-sub-block: a sub-block off by more than 1 % of its scale was ENCODED differently (other q/D/k)
                hf_fold = basis.fold(h if perm is None else h[:, perm.long()])
                d16 = torch.from_numpy(ktq3_codec.scales(*ktq3_codec.unpack(raw, cols)[2:])).reshape(rows, -1)
                off = ((hf_fold - y).abs().reshape(rows, -1, ktq3_codec.SUB).amax(-1) > 0.01 * d16)
                e.update(subblocks=int(off.numel()), subblocks_reencoded=int(off.sum()))
        else:
            vals = gguf.quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32)
        e["n"] = int(vals.size)
        if ref:
            r = ref.get(name)
            if r is None:
                e["ref"] = "missing"
                ref_bad.append(name)
            else:
                rv = np.asarray(r.data)
                if r.tensor_type.name == "F16":
                    nd, md = _f16_mismatch(vals.reshape(rv.shape), rv)
                else:
                    rf = gguf.quants.dequantize(rv, r.tensor_type).astype(np.float32).reshape(-1)
                    v = np.ascontiguousarray(vals, dtype=np.float32).reshape(-1)
                    bad = (v.view(np.uint32) != rf.view(np.uint32)) & ~((v == 0) & (rf == 0))
                    nd, md = int(bad.sum()), float(np.abs(v - rf)[bad].max()) if bad.any() else 0.0
                e.update(ref_type=r.tensor_type.name, ref_n_diff=nd, ref_max_abs=md)
                if nd:
                    ref_bad.append(name)
        rep[name] = e
        keys = ("type", "ref_type", "ref_n_diff", "ref_max_abs", "hf_n_diff", "hf_max_abs", "subblocks_reencoded")
        print(f"KTQ3_REF {name:44s} " + " ".join(f"{k} {e[k]}" for k in keys if k in e), flush=True)
    n_k = sum(1 for v in rep.values() if v["type"] == "KTQ3_0")
    sb = [sum(v.get(k, 0) for v in rep.values()) for k in ("subblocks", "subblocks_reencoded")]
    out = {"tensors": rep, "n_tensors": len(rep), "n_ktq3": n_k, "subblocks": sb[0], "subblocks_reencoded": sb[1],
           "hf_worst_rel": worst if a.hf else None,
           "ref_gguf": a.ref_gguf or None, "ref_mismatch": ref_bad, "unfold_recip": a.unfold_recip,
           "ok": bool(n_k) and (not a.hf or worst <= 1e-6) and not ref_bad}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"KTQ3_REF_DONE {len(rep)} tensors ({n_k} KTQ3_0) hf worst rel {worst:.2e} ref mismatches "
          f"{len(ref_bad)} sub-blocks re-encoded {sb[1]} / {sb[0]} ok {out['ok']}", flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
