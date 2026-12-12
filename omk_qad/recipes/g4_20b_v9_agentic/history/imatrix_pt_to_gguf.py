#!/usr/bin/env python3
"""imatrix_pt_to_gguf.py -- RUNS ON bs2 (omk-modelopt env, PYTHONPATH = an omk_qad tree). Writes llama.cpp's
``imatrix.gguf`` next to an existing ``imatrix.pt`` from the layout that names the GGUF tensors -- the same
``omk_qad.imatrix.save`` call the cache phase makes when it is given ``--layout``, so the result is byte-for-byte
what a cache run with the layout would have written (same entries, same per_gguf mapping). Needed when the cache ran
before the layout existed (20B chain 2026-11-17: "WARNING: no --layout: imatrix.pt only", bug-953). Never touches
imatrix.pt: save() runs in a scratch dir beside the cache and only the GGUF is moved into place (never overwritten).

usage: imatrix_pt_to_gguf.py --imatrix <cache>/imatrix.pt --layout layout.pt --llama-cpp <llama.cpp dir>
sentinel: IMAT_GGUF_DONE <path> <n tensors>   (exit 1 with a reason otherwise)
"""
import argparse
import shutil
import sys
from pathlib import Path

import torch

from omk_qad.imatrix import load, per_gguf, save


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--llama-cpp", required=True)
    a = ap.parse_args()
    src = Path(a.imatrix)
    out = src.with_name("imatrix.gguf")
    if out.exists():
        print(f"IMAT_GGUF_EXISTS {out} (never overwritten)")
        return 1
    rec = load(src)
    layout = torch.load(a.layout, weights_only=False)
    entries = rec["entries"]
    mapped = per_gguf(entries, layout)
    if not mapped:
        print("IMAT_GGUF_FAIL the layout maps none of the imatrix entries to a GGUF tensor")
        return 1
    scratch = src.parent / ".imatrix_gguf_build"
    scratch.mkdir(exist_ok=True)
    try:
        paths = save(entries, layout, scratch, rec["datasets"], rec["chunk_size"], rec["chunk_count"], Path(a.llama_cpp))
        got = [p for p in paths if p.name == "imatrix.gguf"]
        if not got or not got[0].exists():
            print(f"IMAT_GGUF_FAIL save() wrote {paths}, no imatrix.gguf")
            return 1
        # read back: tensor count must equal the mapping (in_sum2 + counts per GGUF weight)
        sys.path.insert(0, str(Path(a.llama_cpp) / "gguf-py"))
        from gguf import GGUFReader

        r = GGUFReader(str(got[0]))
        n = len(r.tensors)
        if n != 2 * len(mapped):
            print(f"IMAT_GGUF_FAIL read-back {n} tensors, expected {2 * len(mapped)}")
            return 1
        if out.exists():
            print(f"IMAT_GGUF_EXISTS {out} appeared meanwhile (never overwritten)")
            return 1
        shutil.move(str(got[0]), str(out))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)  # the scratch imatrix.pt is a re-save of the same entries; discarded
    print(f"IMAT_GGUF_DONE {out} {n} tensors ({len(mapped)} weights, {len(entries)} HF entries, "
          f"{rec['chunk_count']} x {rec['chunk_size']} tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
