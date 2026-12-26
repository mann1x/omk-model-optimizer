# SPDX-License-Identifier: Apache-2.0
r"""Split a GGUF into the model (file 1 of 2) and its per-layer n-gram table (file 2 of 2), or cut the table alone.

    python -m omk_qad.gguf_split_ple model SRC.gguf OUT_PREFIX  # OUT_PREFIX-00001-of-00002.gguf + -00002-..
    python -m omk_qad.gguf_split_ple table SRC.gguf OUT.gguf       # the table only, stamped as file 2 of 2

The layout is the one llama.cpp's own splits use and Unsloth / AtomicChat publish for Qwen4: file 1 has every KV of
SRC byte for byte plus ``split.no`` = 0, ``split.count`` = 2, ``split.tensors.count`` = all tensors, and every tensor
except the table; file 2 has only the three ``split.*`` KVs and ``per_layer_token_embd.weight``. The table's
projections (``blk.N.ple_key`` / ``ple_value``) stay in file 1. Loading: ``-m <file 1>`` alone reads its own file 2;
``-m <file 1> --ple <any table file>`` (llama.cpp #31185, opencoti c14 r31+) takes the table from that file instead,
and file 2 may then be missing.

Every tensor's bytes are copied verbatim; before ``*.partial`` is renamed, each output is re-parsed and every tensor's
data hashes the same as in SRC (names, shapes and types too). ``<out>.split_ple.json``: hashes, sizes, sha256.
Outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

from omk_qad.gguf_swap_tensor import _copy, _hash, _sha, parse, type_size

TABLE = "per_layer_token_embd.weight"
_EXTRA = {20: (32, 18), 8: (32, 34), 30: (1, 2), 1: (1, 2), 0: (1, 4), 42: (64, 18)}  # IQ4_NL etc. without gguf-py


def _nbytes(t: dict) -> int:
    try:
        blk, bb = type_size(t["type"])
    except SystemExit:
        if t["type"] not in _EXTRA:
            raise
        blk, bb = _EXTRA[t["type"]]
    n = 1
    for d in t["dims"]:
        n *= d
    if n % blk:
        raise SystemExit(f"GGUF_SPLITPLE_FAIL {t['name']}: {n} values not a multiple of block {blk}")
    return n // blk * bb


def _s(b: str) -> bytes:
    e = b.encode()
    return struct.pack("<Q", len(e)) + e


def _split_kvs(no: int, count: int, n_tensors: int) -> bytes:
    return (_s("split.no") + struct.pack("<IH", 2, no) + _s("split.count") + struct.pack("<IH", 2, count)
            + _s("split.tensors.count") + struct.pack("<Ii", 5, n_tensors))


def _write(src: Path, lay: dict, out: Path, kv_bytes: bytes, n_kv: int, keep: list[dict], say=print) -> dict:
    """Write ``out`` with header KVs ``kv_bytes`` (``n_kv`` of them) and the tensors ``keep`` (data copied verbatim)."""
    if out.exists():
        raise SystemExit(f"GGUF_SPLITPLE_FAIL {out} exists (never overwritten)")
    align = lay["align"]
    infos, off = b"", 0
    plan = []
    for t in keep:
        n = _nbytes(t)
        infos += _s(t["name"]) + struct.pack("<I", len(t["dims"])) + b"".join(struct.pack("<Q", d) for d in t["dims"])
        infos += struct.pack("<IQ", t["type"], off)
        plan.append((t, off, n))
        off = -(-(off + n) // align) * align
    head = b"GGUF" + struct.pack("<IQQ", lay["version"], len(keep), n_kv) + kv_bytes + infos
    part = out.with_name(out.name + ".partial")
    hashes = {}
    t0 = time.time()
    with open(src, "rb") as fi, open(part, "wb") as fo:
        fo.write(head)
        fo.write(b"\0" * (-(-len(head) // align) * align - len(head)))
        base = fo.tell()
        for i, (t, o, n) in enumerate(plan):
            if fo.tell() != base + o:
                fo.write(b"\0" * (base + o - fo.tell()))
            h = hashlib.sha256()
            _copy(fi, fo, lay["data_start"] + t["offset"], n, h)
            hashes[t["name"]] = h.hexdigest()
            if i < len(plan) - 1:  # no padding after the last tensor
                fo.write(b"\0" * (-(-(o + n) // align) * align - (o + n)))
    say(f"GGUF_SPLITPLE wrote {part.name}: {len(keep)} tensors, {part.stat().st_size} bytes, {time.time() - t0:.0f} s")
    # verify: re-parse, same tensors, and each tensor's bytes hash as in SRC
    chk = parse(part)
    got = [(t["name"], t["dims"], t["type"]) for t in chk["tensors"]]
    want = [(t["name"], t["dims"], t["type"]) for t in keep]
    if got != want:
        raise SystemExit(f"GGUF_SPLITPLE_FAIL {part}: tensor list differs after re-parse")
    with open(part, "rb") as f:
        for t in chk["tensors"]:
            if _hash(f, chk["data_start"] + t["offset"], _nbytes(t)) != hashes[t["name"]]:
                raise SystemExit(f"GGUF_SPLITPLE_FAIL {part}: {t['name']} bytes differ from SRC")
    part.rename(out)
    return {"file": out.name, "bytes": out.stat().st_size, "sha256": _sha(out), "n_tensors": len(keep),
            "tensor_sha256": hashes}


def split_model(src: Path, prefix: str, say=print) -> dict:
    """SRC -> PREFIX-00001-of-00002.gguf (model, no table) + PREFIX-00002-of-00002.gguf (table only)."""
    lay = parse(src)
    names = [t["name"] for t in lay["tensors"]]
    if TABLE not in names:
        raise SystemExit(f"GGUF_SPLITPLE_FAIL {src}: no {TABLE}")
    with open(src, "rb") as f:
        f.seek(24)
        kv = f.read(lay["kv_end"] - 24)
    if b"split.count" in kv:
        raise SystemExit(f"GGUF_SPLITPLE_FAIL {src}: already a split file")
    n = len(names)
    out1 = Path(f"{prefix}-00001-of-00002.gguf")
    out2 = Path(f"{prefix}-00002-of-00002.gguf")
    body = [t for t in lay["tensors"] if t["name"] != TABLE]
    table = [t for t in lay["tensors"] if t["name"] == TABLE]
    r1 = _write(src, lay, out1, kv + _split_kvs(0, 2, n), lay["n_kv"] + 3, body, say)
    r2 = _write(src, lay, out2, _split_kvs(1, 2, n), 3, table, say)
    rep = {"src": str(src), "src_bytes": lay["size"], "table_type": table[0]["type"], "files": [r1, r2]}
    Path(f"{prefix}.split_ple.json").write_text(json.dumps(rep, indent=1))
    say(f"GGUF_SPLITPLE_DONE {out1.name} ({r1['bytes']}) + {out2.name} ({r2['bytes']})")
    return rep


def cut_table(src: Path, out: Path, n_tensors: int, say=print) -> dict:
    """SRC's table alone into OUT, stamped as file 2 of 2 of a model with ``n_tensors`` tensors."""
    lay = parse(src)
    table = [t for t in lay["tensors"] if t["name"] == TABLE]
    if not table:
        raise SystemExit(f"GGUF_SPLITPLE_FAIL {src}: no {TABLE}")
    r = _write(src, lay, out, _split_kvs(1, 2, n_tensors), 3, table, say)
    r.update(src=str(src), table_type=table[0]["type"])
    out.with_name(out.name + ".split_ple.json").write_text(json.dumps(r, indent=1))
    say(f"GGUF_SPLITPLE_DONE {out.name} ({r['bytes']}) type {table[0]['type']}")
    return r


def main(argv=None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.gguf_split_ple", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model", help="SRC -> PREFIX-00001-of-00002.gguf (model) + PREFIX-00002-of-00002.gguf (table)")
    m.add_argument("src", type=Path)
    m.add_argument("prefix")
    t = sub.add_parser("table", help="SRC -> OUT, the table only (file 2 of 2)")
    t.add_argument("src", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--split-tensors", type=int, required=True,
                   help="split.tensors.count to stamp: the tensor count of the model this table goes with")
    a = ap.parse_args(argv)
    if a.cmd == "model":
        split_model(a.src, a.prefix)
    else:
        cut_table(a.src, a.out, a.split_tensors)


if __name__ == "__main__":
    main()
