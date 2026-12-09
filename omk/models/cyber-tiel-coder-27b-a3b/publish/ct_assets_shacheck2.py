#!/usr/bin/env python3
"""bm-910: before freeing the OLD Coder K-FAC factors + teacher cache from bs2 (owner 2026-12-07 21:33 CET "go with option 2"),
prove every file under runs/ct_coder_qad/{cache, kfac/factors_mlp_attn_w512_s2048} is on the HF assets dataset with the SAME
sha256 (LFS oid) / git blob size for small files. Read-only. Prints SHACHECK_OK or SHACHECK_FAIL with the first mismatches.

  ct_assets_shacheck.py
"""
import hashlib
import os
import sys

from huggingface_hub import HfApi

REPO = "ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-KFAC-QAD-assets"
R = "/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad"
DIRS = {"cache": f"{R}/cache", "kfac/factors_mlp_attn_w512_s2048": f"{R}/kfac/factors_mlp_attn_w512_s2048", "ladder/kfac_cache": f"{R}/ladder/kfac_cache"}  # 2026-12-09: + rounding cache


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    rem = {s.rfilename: s for s in HfApi().dataset_info(REPO, files_metadata=True).siblings}
    bad, n, tot = [], 0, 0
    for pre, d in DIRS.items():
        for r, _, fs in os.walk(d):
            for f in fs:
                p = os.path.join(r, f)
                key = f"{pre}/{os.path.relpath(p, d)}"
                s = rem.get(key)
                sz = os.path.getsize(p)
                n += 1
                tot += sz
                if s is None or s.size != sz:
                    bad.append(f"{key}: missing/size")
                    continue
                if s.lfs:  # big files: the LFS sha256 must equal the local file's
                    if s.lfs.sha256 != sha(p):
                        bad.append(f"{key}: sha256")
    print(f"checked {n} files {tot / 1e9:.1f} GB; mismatches {len(bad)}")
    if bad:
        print("SHACHECK_FAIL", bad[:8])
        return 1
    print("SHACHECK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
