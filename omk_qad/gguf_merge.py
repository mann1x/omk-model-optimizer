"""Rewrite a qwen35 / qwen4exp GGUF from the split shared-input layout into the merged one, without re-quantizing.

bm-926 (owner 2026-12-22 22:32 CET "Ok to ktq3 merged"; quality check 17:37 -> 19:52): KTQ3_0 exports are written in
the merged layout llama.cpp >= b12386's converter writes, which the qwen4exp / qwen35 loaders read as one matmul:

  blk.N.attn_qkv  + blk.N.attn_gate         -> blk.N.attn_qkv_gate       (linear-attention layers)
  blk.N.ssm_beta  + blk.N.ssm_alpha         -> blk.N.ssm_beta_alpha
  blk.N.hc_attn_down + blk.N.hc_attn_inject -> blk.N.hc_attn_down_inject (Qwen4 hyper-connections)
  blk.N.hc_ffn_down  + blk.N.hc_ffn_inject  -> blk.N.hc_ffn_down_inject

The loader (opencoti r33 src/models/qwen4exp.cpp ``create_merged``) takes a merged weight as ``[a | b]``: a's rows,
then b's rows, same row length. A GGUF tensor is stored row after row, so the merged tensor is a's bytes followed by
b's bytes when both have the same ggml type; a pair of different types stays split and is reported. Every other byte
(KV, other tensors, types gguf-py cannot name such as KTQ3_0) is copied verbatim; tensor sizes come from the offsets
and, for a merged pair, from the ggml block table. ``merge_layout`` then re-reads both files and requires every
tensor to be byte-identical to its source (a merged one to the concatenation of its halves).

Measured on Qwen4-27B-A3B-Coder KTQ3_0 v2 (bm-926 validation): 912/912 tensors identical, KL 0.0727 vs 0.0725 split
(the engine's merged code path), RTX 3090 CUDA +4-5 % prompt and decode, RX 9070 XT Vulkan unchanged.
PTQ1_0 exports stay split (owner 2026-12-22 17:37 "ptq1 cant change now"); omk_qad.gguf_unmerge is the inverse.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

PAIRS = (("attn_qkv", "attn_gate", "attn_qkv_gate"), ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
         ("hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"),
         ("hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"))
_VT_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # fixed-size GGUF value types
_VT_STRING, _VT_ARRAY = 8, 9
# ggml type -> (weights per block, bytes per block): gguf-py's GGML_QUANT_SIZES (llama.cpp b12386 + Q1_0/Q2_0), plus
# the ternary rows gguf-py cannot name (bm-926 fix 2026-12-23: the table held only the 27B's types, so a KTQ3_0 export
# whose attention / ssm_beta are themselves KTQ3_0 / IQ2_S, e.g. the tiny test student, failed MERGE_FAIL).
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 40),
          10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
          16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
          23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
          34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18),
          142: (128, 34), 143: (128, 28), 151: (256, 112)}  # PQ2_0, PTQ1_0, KTQ3_0 (omk_qad.ternary / ktq3_codec)


class _R:
    def __init__(self, f):
        self.f = f

    def u32(self) -> int:
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.f.read(8))[0]

    def string(self) -> str:
        return self.f.read(self.u64()).decode("utf-8")

    def skip(self, vt: int) -> None:
        if vt == _VT_STRING:
            self.f.seek(self.u64(), 1)
        elif vt == _VT_ARRAY:
            et, n = self.u32(), self.u64()
            if et == _VT_STRING:
                for _ in range(n):
                    self.f.seek(self.u64(), 1)
            elif et == _VT_ARRAY:
                for _ in range(n):
                    self.skip(_VT_ARRAY)
            else:
                self.f.seek(_VT_SIZES[et] * n, 1)
        else:
            self.f.seek(_VT_SIZES[vt], 1)


def read_header(path) -> dict:
    """Version, KV bytes, tensor infos (name, dims, type, off, padded size) and data start of a GGUF."""
    with open(path, "rb") as f:
        r = _R(f)
        if f.read(4) != b"GGUF":
            raise SystemExit(f"MERGE_FAIL {path}: not a GGUF")
        version, n_t, n_kv = r.u32(), r.u64(), r.u64()
        kv_start, align = f.tell(), 32
        for _ in range(n_kv):
            key, vt = r.string(), r.u32()
            if key == "general.alignment" and vt == 4:
                align = r.u32()
            else:
                r.skip(vt)
        kv_end = f.tell()
        f.seek(kv_start)
        kv = f.read(kv_end - kv_start)
        tensors = []
        for _ in range(n_t):
            name = r.string()
            dims = [r.u64() for _ in range(r.u32())]
            tensors.append({"name": name, "dims": dims, "type": r.u32(), "off": r.u64()})
        hdr_end = f.tell()
    data_start = (hdr_end + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["off"])
    for k, i in enumerate(order):
        nxt = tensors[order[k + 1]]["off"] if k + 1 < len(order) else size - data_start
        tensors[i]["padded"] = nxt - tensors[i]["off"]
    return {"version": version, "n_kv": n_kv, "kv": kv, "tensors": tensors, "data_start": data_start, "align": align}


def exact_nbytes(t: dict) -> int:
    """Unpadded bytes of a tensor of a plain ggml type (padding can exceed a small tensor's row count)."""
    if t["type"] not in BLOCKS:
        raise SystemExit(f"MERGE_FAIL {t['name']}: ggml type {t['type']} not in the block table")
    bs, bb = BLOCKS[t["type"]]
    if t["dims"][0] % bs:
        raise SystemExit(f"MERGE_FAIL {t['name']}: row of {t['dims'][0]} not a multiple of the block {bs}")
    rows = 1
    for d in t["dims"][1:]:
        rows *= d
    n = t["dims"][0] // bs * bb * rows
    if not n <= t["padded"] < n + 64:
        raise SystemExit(f"MERGE_FAIL {t['name']}: {n} bytes vs {t['padded']} padded")
    return n


def plan(h: dict) -> tuple[dict, list]:
    """{first half name: (second half name, merged name)} for every mergeable pair, and the pairs left split."""
    by = {t["name"]: t for t in h["tensors"]}
    merged, skipped = {}, []
    for t in h["tensors"]:
        p = t["name"].split(".")
        if len(p) != 4 or p[0] != "blk" or p[3] != "weight":
            continue
        for a, b, m in PAIRS:
            tb = by.get(f"blk.{p[1]}.{b}.weight") if p[2] == a else None
            if tb is None:
                continue
            if tb["type"] != t["type"] or tb["dims"][0] != t["dims"][0] or len(t["dims"]) != 2 or len(tb["dims"]) != 2:
                skipped.append(f"{t['name']} type {t['type']} / {tb['name']} type {tb['type']}")
                continue
            merged[t["name"]] = (tb["name"], f"blk.{p[1]}.{m}.weight")
    return merged, skipped


def write_merged(src, dst) -> dict:
    """Write ``dst`` = ``src`` in the merged layout; returns {"merged": {merged stem: n}, "kept_split": [...]}."""
    h = read_header(src)
    by = {t["name"]: t for t in h["tensors"]}
    merged, skipped = plan(h)
    drop = {v[0] for v in merged.values()}
    out = []  # (name, dims, type, [(src off, nbytes), ...])
    for t in h["tensors"]:
        if t["name"] in drop:
            continue
        if t["name"] in merged:
            tb = by[merged[t["name"]][0]]
            out.append((merged[t["name"]][1], [t["dims"][0], t["dims"][1] + tb["dims"][1]], t["type"],
                        [(t["off"], exact_nbytes(t)), (tb["off"], exact_nbytes(tb))]))
        else:
            out.append((t["name"], t["dims"], t["type"], [(t["off"], t["padded"])]))
    align, offs, cur = h["align"], [], 0
    for *_, chunks in out:
        offs.append(cur)
        cur = (cur + sum(n for _, n in chunks) + align - 1) // align * align
    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", h["version"], len(out), h["n_kv"]) + h["kv"])
    for (name, dims, ty, _), o in zip(out, offs):
        nm = name.encode()
        hdr += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", len(dims))
        hdr += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, o)
    hdr += b"\0" * ((len(hdr) + align - 1) // align * align - len(hdr))
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(hdr)
        base = fo.tell()
        for (name, *_, chunks), o in zip(out, offs):
            fo.write(b"\0" * (base + o - fo.tell()))
            for so, n in chunks:
                fi.seek(h["data_start"] + so)
                left = n
                while left:
                    buf = fi.read(min(left, 1 << 26))
                    if not buf:
                        raise SystemExit(f"MERGE_FAIL short read {name}")
                    fo.write(buf)
                    left -= len(buf)
        fo.write(b"\0" * (base + cur - fo.tell()))
    counts: dict[str, int] = {}
    for _, m in merged.values():
        stem = m.split(".")[2]
        counts[stem] = counts.get(stem, 0) + 1
    return {"merged": counts, "kept_split": skipped}


def verify(src, dst) -> int:
    """Every tensor of ``dst`` byte-identical to its source in ``src`` (merged = a + b); returns tensors checked."""
    hs, hd = read_header(src), read_header(dst)
    s = {t["name"]: t for t in hs["tensors"]}
    stem_of = {m: (a, b) for a, b, m in PAIRS}
    used, n = set(), 0
    with open(src, "rb") as fs, open(dst, "rb") as fd:
        def raw(f, base, t, k):
            f.seek(base + t["off"])
            return f.read(k)

        for t in hd["tensors"]:
            p = t["name"].split(".")
            if len(p) == 4 and p[2] in stem_of and t["name"] not in s:
                a, b = (s[f"blk.{p[1]}.{x}.weight"] for x in stem_of[p[2]])
                na, nb = exact_nbytes(a), exact_nbytes(b)
                same = (t["type"] == a["type"] == b["type"]
                        and raw(fd, hd["data_start"], t, na + nb) == raw(fs, hs["data_start"], a, na)
                        + raw(fs, hs["data_start"], b, nb))
                used |= {a["name"], b["name"]}
            else:
                o = s[t["name"]]
                k = min(o["padded"], t["padded"])
                same = (o["type"] == t["type"] and o["dims"] == t["dims"]
                        and raw(fd, hd["data_start"], t, k) == raw(fs, hs["data_start"], o, k))
                used.add(o["name"])
            if not same:
                raise SystemExit(f"MERGE_VERIFY_FAIL {t['name']} differs from its source")
            n += 1
    missing = sorted(set(s) - used)
    if missing:
        raise SystemExit(f"MERGE_VERIFY_FAIL source tensors not in the merged file: {missing[:5]}")
    if hs["kv"] != hd["kv"]:
        raise SystemExit("MERGE_VERIFY_FAIL KV data differs")
    return n


def merge_layout(path) -> dict:
    """Rewrite ``path`` in place in the merged layout (built + verified under ``<path>.merging``)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".merging")
    try:
        rep = write_merged(path, tmp)
        rep["verified"] = verify(path, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return rep
