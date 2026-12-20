# SPDX-License-Identifier: Apache-2.0
"""bm-934: a KTQ3_0 GGUF's tensors, numpy-decoded and unfolded, against the dense export of the same student.

The dense export (``--out-hf``) is the "numpy decode -> dense" reference path the opencoti runtime gate compares with.

    python ktq3_ref_check.py --gguf X-KTQ3_0.gguf --hf DENSE_DIR --layout layout.pt --out report.json

For every KTQ3_0 tensor: ``ktq3_codec.decode`` (folded basis) -> ``HadamardBasis.unfold`` with the layout's signs and
block -> HF column order (``fold_colperm``) -> compared with the HF tensor's rows (``rows`` of the layout target).
Reports max |diff| and the count of differing values per tensor; exit 1 if any tensor differs by more than 1e-6
relative to its max |value| (the unfold is a float32 transform: the two paths may round its last bit differently).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from omk_qad import ktq3_codec
from omk_qad.ternary import HadamardBasis, fold_colperm, gguf_tensor_index, install_layout_signs


def main(argv=None) -> int:
    """Check every KTQ3_0 tensor; write the report; return the exit status."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from safetensors import safe_open

    layout = torch.load(a.layout, weights_only=False)
    install_layout_signs(layout)
    block = layout["hadamard_block"]
    idx, _ = gguf_tensor_index(Path(a.gguf))
    shards = sorted(Path(a.hf).glob("*.safetensors"))
    where = {}
    for s in shards:
        with safe_open(s, "pt") as f:
            for k in f.keys():  # noqa: SIM118  (safe_open has no __iter__)
                where[k] = s
    raw_all = np.memmap(a.gguf, dtype=np.uint8, mode="r")
    rep, worst = {}, 0.0
    for name, info in idx.items():
        if info["type"] != ktq3_codec.TYPE_ID_TBD:
            continue
        t = layout["targets"][name]
        cols = int(info["shape"][0])
        rows = int(np.prod(info["shape"][1:]))
        nbytes = rows * cols // ktq3_codec.G * ktq3_codec.BLOCK_BYTES
        raw = np.asarray(raw_all[info["offset"] : info["offset"] + nbytes]).reshape(rows, -1)
        y = torch.from_numpy(ktq3_codec.decode(raw, cols))
        u = HadamardBasis(cols, block=block).unfold(y)
        perm = fold_colperm(layout, name)
        if perm is not None:
            u = u[:, torch.argsort(perm.long())]
        src = t["src"]
        key = src if src in where else next(k for k in (src.replace("model.", "model.language_model.", 1),)
                                            if k in where)
        with safe_open(where[key], "pt") as f:
            ref = f.get_tensor(key).float()
        ref = ref.reshape(-1, cols)[t["rows"].long()] if t.get("rows") is not None else ref.reshape(-1, cols)
        diff = (u - ref).abs()
        scale = float(ref.abs().max()) or 1.0
        rel = float(diff.max()) / scale
        worst = max(worst, rel)
        rep[name] = {"src": key, "shape": [rows, cols], "max_abs": float(diff.max()), "rel": rel,
                     "n_diff": int((diff > 0).sum()), "n": diff.numel()}
        print(f"KTQ3_REF {name:40s} max|d| {float(diff.max()):.3e} rel {rel:.2e} differ {rep[name]['n_diff']}",
              flush=True)
    out = {"tensors": rep, "n_tensors": len(rep), "worst_rel": worst, "ok": bool(rep) and worst <= 1e-6}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"KTQ3_REF_DONE {len(rep)} tensors worst rel {worst:.2e} ok {out['ok']}", flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
