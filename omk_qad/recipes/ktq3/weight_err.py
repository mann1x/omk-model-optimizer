"""bm-934 KTQ3 investigation: per-tensor relative weight error vs the BF16 GGUF.

For every 2-D weight: ||W_x - W|| / ||W|| for Q3_K_M (llama dequant), the r15 QAD GGUF (trained, served values) and
an r15 round-to-nearest of the BF16 weights (omk ternary.grid_quant table r15, unweighted, raw basis). Prints a
per-class summary and writes the per-tensor table as JSON. usage: weight_err.py W_DIR OUT.json
"""
import json
import re
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, "/opt/llama.cpp/gguf-py")
from gguf import GGUFReader
from gguf.quants import dequantize

from omk_qad.ternary import grid_quant

W, out = sys.argv[1], sys.argv[2]
G = f"{W}/gguf/Qwen3.5-4B-"


def tensors(path):
    """Name -> GGUF tensor."""
    return {t.name: t for t in GGUFReader(path).tensors}


def values(t):
    """Flat float32 values of a GGUF tensor (BF16/F16/F32 or llama dequant)."""
    raw = np.asarray(t.data)
    name = t.tensor_type.name
    if name == "BF16":
        v = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif name in ("F16", "F32"):
        v = raw.astype(np.float32)
    else:
        v = dequantize(raw, t.tensor_type).astype(np.float32)
    return v.reshape(-1)


def cls(n):
    """Tensor class from its GGUF name."""
    m = re.search(r"\.(attn_[a-z_]+|ffn_[a-z]+|ssm_[a-z]+)\.weight$", n)
    return m.group(1) if m else n


bf, q3, r15 = tensors(G + "BF16.gguf"), tensors(G + "Q3_K_M.gguf"), tensors(G + "r15-qad-F16.gguf")
rows, agg = [], defaultdict(lambda: defaultdict(list))
for n, t in bf.items():
    if len(t.shape) < 2 or q3[n].tensor_type.name in ("F32", "F16", "BF16"):
        continue
    w = values(t)
    ne0 = int(t.shape[0])
    norm = float(np.linalg.norm(w))
    e = {"q3": float(np.linalg.norm(values(q3[n]) - w)) / norm,
         "r15_qad": float(np.linalg.norm(values(r15[n]) - w)) / norm}
    if ne0 % 128 == 0:
        x = torch.from_numpy(w.reshape(-1, ne0))
        e["r15_rtn"] = float(torch.linalg.norm(grid_quant(x, 0, table="r15") - x)) / norm
    e |= {"name": n, "q3_type": q3[n].tensor_type.name, "n": int(w.size)}
    rows.append(e)
    for k in ("q3", "r15_qad", "r15_rtn"):
        if k in e:
            agg[cls(n)][k].append((e[k], e["n"]))
json.dump(rows, open(out, "w"), indent=1)
print(f"{'class':<14}{'n':>6}{'Q3_K_M':>9}{'r15 RTN':>9}{'r15 QAD':>9}")
for c, d in sorted(agg.items()):
    def mean(k):
        """Size-weighted mean error of one variant over the class."""
        v = d.get(k)
        return sum(a * b for a, b in v) / sum(b for _, b in v) if v else float("nan")
    print(f"{c:<14}{len(d['q3']):>6}{mean('q3'):>9.4f}{mean('r15_rtn'):>9.4f}{mean('r15_qad'):>9.4f}")
