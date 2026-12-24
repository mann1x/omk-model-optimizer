#!/usr/bin/env python3
"""bm-926 KTQ3 validation: per-family KL / top-1 table of GGUFs scored by score_positions.py on the 27B eval set.

Families come from the eval rows' ids, exactly as the trainer's EVAL lines (omk_qad.train.families_from_row_ids,
omk c6d1f7be2): the eval file is the cache's cache.json args.eval_data. Overall = mean over all scored positions (the
KLC_RESULT number); a family = mean over its positions. Every model must be complete and scored on the same positions.

  family_table.py --cache CACHE_DIR NAME=POS.npz [NAME=POS.npz ...] [--json OUT.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from omk_qad.train import families_from_row_ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    cache = Path(a.cache)
    meta = json.loads((cache / "cache.json").read_text())
    files = meta.get("args", {}).get("eval_data") or []
    files = files if isinstance(files, list) else [files]
    ev = torch.load(cache / "eval.pt", weights_only=False, mmap=True)
    ev = families_from_row_ids(ev, files, say=lambda m: print(m, file=sys.stderr))
    names = ev.get("families") or []
    if len(names) < 2:
        raise SystemExit(f"FAMTAB_FAIL no per-source families (eval files {files})")
    fam_of_row = ev["family"].numpy()
    res, ref_pos = {}, None
    for spec in a.models:
        n, f = spec.split("=", 1)
        p = np.load(f)
        if not bool(p["complete"]):
            raise SystemExit(f"FAMTAB_FAIL {n}: {f} is not complete")
        key = np.stack([p["row"], p["pos"]])
        if ref_pos is None:
            ref_pos = key
        elif key.shape != ref_pos.shape or not np.array_equal(key, ref_pos):
            raise SystemExit(f"FAMTAB_FAIL {n}: scored positions differ from {a.models[0]}")
        fam = fam_of_row[p["row"]]
        r = {"overall": {"klk": float(p["klk"].mean()), "top1": float(p["top1"].mean()), "n": int(len(fam))}}
        for i, q in enumerate(names):
            m = fam == i
            r[q] = {"klk": float(p["klk"][m].mean()), "top1": float(p["top1"][m].mean()), "n": int(m.sum())}
        res[n] = r
    cols = list(res)
    print("| family | positions | " + " | ".join(f"{c} KL / top-1" for c in cols) + " |")
    print("|---|---:|" + "---|" * len(cols))
    for q in ["overall"] + names:
        row = res[cols[0]][q]
        print(f"| {q} | {row['n']:,} | " + " | ".join(f"{res[c][q]['klk']:.4f} / {res[c][q]['top1']:.4f}" for c in cols) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
