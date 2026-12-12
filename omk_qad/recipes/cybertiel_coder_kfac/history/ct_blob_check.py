#!/usr/bin/env python3
"""ct_blob_check.py BLOB [GGUF] -- is an ollama model blob our GGUF? (memory feedback_ollama_reserialises_gguf_on_import:
ollama re-serialises a GGUF on create, so blob sha256 != file sha256 while the length stays equal; only KV bytes change.)

With GGUF: sizes equal AND sha256 of the tensor-data region (from each file's own data offset to EOF) equal -> BLOBCHK_OK.
Without:   size + KV provenance printed (expert/block count, imatrix file, file type) -> BLOBCHK_KV (the source is gone).
"""
import hashlib
import os
import sys

from gguf import GGUFReader


def data_sha(path):
    r = GGUFReader(path)
    off = r.data_offset
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(off)
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return off, h.hexdigest(), r


def kv(r, key):
    f = r.fields.get(key)
    if f is None:
        return None
    v = f.parts[f.data[0]]
    return bytes(v).decode(errors="replace") if v.dtype.kind == "u" and f.types and f.types[0].name == "STRING" else v.tolist()


blob = sys.argv[1]
if len(sys.argv) > 2:
    src = sys.argv[2]
    sb, ss = os.path.getsize(blob), os.path.getsize(src)
    if sb != ss:
        sys.exit(f"BLOBCHK_FAIL size blob {sb} != gguf {ss}")
    ob, hb, _ = data_sha(blob)
    os_, hs, _ = data_sha(src)
    if hb != hs:
        sys.exit(f"BLOBCHK_FAIL tensor data sha {hb[:16]} != {hs[:16]} (offsets {ob}/{os_})")
    print(f"BLOBCHK_OK size {sb} tensor-data sha256 {hb}")
else:
    r = GGUFReader(blob)
    keys = ["general.architecture", "qwen35moe.expert_count", "qwen35moe.block_count", "general.file_type",
            "quantize.imatrix.file", "quantize.imatrix.entries_count", "quantize.imatrix.chunks_count"]
    print("BLOBCHK_KV size", os.path.getsize(blob), "tensors", len(r.tensors),
          " ".join(f"{k.split('.')[-1]}={kv(r, k)}" for k in keys))
