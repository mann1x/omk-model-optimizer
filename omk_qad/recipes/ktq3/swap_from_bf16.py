"""bm-934 KTQ3 investigation: overwrite chosen tensors of a QAD F16 GGUF copy with BF16 values.

Copies a QAD F16 GGUF and writes the BF16 GGUF's values (as F16)
in place at their data offsets (same tensor set, same shapes). Isolates which class's quantization costs the quality.
usage: swap_from_bf16.py SRC_F16.gguf BF16.gguf OUT.gguf REGEX [REGEX...]
"""
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, "/opt/llama.cpp/gguf-py")
from gguf import GGUFReader

src, bf16, out, pats = sys.argv[1], sys.argv[2], sys.argv[3], [re.compile(p) for p in sys.argv[4:]]
shutil.copyfile(src, out + ".partial")
s, b = GGUFReader(src), {t.name: t for t in GGUFReader(bf16).tensors}
n = 0
with open(out + ".partial", "r+b") as f:
    for t in s.tensors:
        if not any(p.search(t.name) for p in pats):
            continue
        assert t.tensor_type.name == "F16", (t.name, t.tensor_type.name)
        bt = b[t.name]
        assert bt.tensor_type.name in ("BF16", "F16", "F32"), (t.name, bt.tensor_type.name)
        raw = np.asarray(bt.data)
        if bt.tensor_type.name == "BF16":
            v = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            v = raw.astype(np.float32)
        h = v.astype(np.float16).reshape(-1)
        assert h.nbytes == t.n_bytes, (t.name, h.nbytes, t.n_bytes)
        f.seek(t.data_offset)
        f.write(h.tobytes())
        n += 1
print(f"SWAPPED {n} tensors -> {out}")
assert n > 0
shutil.move(out + ".partial", out)
