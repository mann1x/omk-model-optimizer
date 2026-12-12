# SPDX-License-Identifier: Apache-2.0
"""Copy a GGUF with some tensors' bytes taken from a donor GGUF (same name, type and shape); nothing else changes.

    python -m omk_qad.gguf_swap OURS.gguf DONOR.gguf OUT.gguf --tensors 'blk[.][0-9]+[.]ssm_a' [--tensors ...]

OUT is a byte copy of OURS in which the data of every tensor whose name fully matches a ``--tensors`` regex is
overwritten in place with the donor's bytes: the header, KVs, tensor order and every other byte stay OURS's (the file
size cannot change, so the swap needs the same type and shape on both sides; refused otherwise). Works on any type
gguf-py can size, the PrismML ternary types (PQ2_0 / PTQ1_0) included. OUT is never overwritten; it is written as
``OUT.partial`` and renamed after the patched regions are read back. ``OUT.swap.json``: the swapped tensors with how
many of their bytes changed, and the sha256 of the three files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path


def _nbytes(gguf, info: dict) -> int:
    from .ternary import register_gguf_types

    register_gguf_types(gguf)
    block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(info["type"])]
    n = math.prod(info["shape"])
    if n % block:
        raise SystemExit(f"GGUF_SWAP_FAIL {n} elements is not a multiple of the type's block {block}")
    return n // block * size


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def swap(ours: Path, donor: Path, out: Path, patterns: list[str], say=print) -> dict:
    """Write OUT (see the module docstring); returns the report."""
    import gguf

    from .ternary import gguf_tensor_index

    if out.exists() or out.with_name(out.name + ".partial").exists():
        raise SystemExit(f"GGUF_SWAP_FAIL {out} (or its .partial) exists: never overwritten")
    oi, _ = gguf_tensor_index(ours)
    di, _ = gguf_tensor_index(donor)
    rx = [re.compile(p) for p in patterns]
    names = [n for n in oi if any(r.fullmatch(n) for r in rx)]
    if not names:
        raise SystemExit(f"GGUF_SWAP_FAIL no tensor of {ours} matches {patterns}")
    for n in names:
        if n not in di:
            raise SystemExit(f"GGUF_SWAP_FAIL {n} is not in the donor {donor}")
        if (oi[n]["type"], oi[n]["shape"]) != (di[n]["type"], di[n]["shape"]):
            raise SystemExit(f"GGUF_SWAP_FAIL {n}: type/shape {oi[n]['type']}/{oi[n]['shape']} here, "
                             f"{di[n]['type']}/{di[n]['shape']} in the donor")
    t0 = time.time()
    part = out.with_name(out.name + ".partial")
    shutil.copyfile(ours, part)
    rows = []
    with open(part, "r+b") as fo, open(donor, "rb") as fd:
        for n in names:
            nb = _nbytes(gguf, oi[n])
            fd.seek(di[n]["offset"])
            new = fd.read(nb)
            fo.seek(oi[n]["offset"])
            old = fo.read(nb)
            if len(new) != nb or len(old) != nb:
                raise SystemExit(f"GGUF_SWAP_FAIL {n}: short read")
            fo.seek(oi[n]["offset"])
            fo.write(new)
            rows.append({"name": n, "bytes": nb, "bytes_changed": sum(a != b for a, b in zip(old, new, strict=True))})
        fo.flush()
        os.fsync(fo.fileno())
        for n in names:  # read back
            nb = _nbytes(gguf, oi[n])
            fo.seek(oi[n]["offset"])
            fd.seek(di[n]["offset"])
            if fo.read(nb) != fd.read(nb):
                raise SystemExit(f"GGUF_SWAP_FAIL {n}: read-back differs from the donor")
    if part.stat().st_size != ours.stat().st_size:
        raise SystemExit("GGUF_SWAP_FAIL the copy changed size")
    part.rename(out)
    rep = {"ours": str(ours), "donor": str(donor), "out": str(out), "patterns": patterns, "swapped": rows,
           "n_swapped": len(rows), "n_changed": sum(r["bytes_changed"] > 0 for r in rows),
           "sha256": {"ours": _sha(ours), "donor": _sha(donor), "out": _sha(out)},
           "seconds": round(time.time() - t0, 1)}
    Path(str(out) + ".swap.json").write_text(json.dumps(rep, indent=1))
    say(f"GGUF_SWAP_DONE {len(rows)} tensors ({rep['n_changed']} had different bytes) from {donor.name} -> {out} "
        f"sha {rep['sha256']['out'][:12]}")
    return rep


def main(argv=None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.gguf_swap", description=__doc__.split("\n\n")[0])
    ap.add_argument("ours")
    ap.add_argument("donor")
    ap.add_argument("out")
    ap.add_argument("--tensors", action="append", required=True, help="regex on the tensor name (full match)")
    a = ap.parse_args(argv)
    swap(Path(a.ours), Path(a.donor), Path(a.out), a.tensors)


if __name__ == "__main__":
    main()
