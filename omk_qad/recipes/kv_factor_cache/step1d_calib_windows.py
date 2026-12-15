# SPDX-License-Identifier: Apache-2.0
"""bm-925 step 1d: LONG mixed calibration windows for the cache-coordinate factors (CPU, tokenizer only).

Step 1b collected the factors on 2,048-token crops of the v6 QAD cache (agentic traffic). On the 64k long-context
reference (wikitext test + ggml/src, positions 32k-64k) the K gain of those factors mostly vanished, while the V gain
held. This builds the calibration windows that separate length from text: ``--seq`` tokens (default 16,384) from
three families, ``--per-family`` windows each, interleaved in a seeded order so a drained/partial collection stays
balanced:

  * ``agentic``: v6 QAD cache TRAIN rows (16,384 tokens; role = the cache's own scored positions, anchor as teacher);
  * ``NAME=PATH[,PATH...]``: text sources, every position scored (role 1). A directory reads its ``--glob`` files in
    sorted order with ``// FILE:`` headers (step1_long_ref.read_source), several paths are concatenated.

Keep the eval texts out: the long reference uses wikitext-2 TEST and opencoti ``src/ggml/src``; calibrate on wikitext-2
TRAIN and other code (opencoti ``src/src`` + ``src/common``). Output (``step1b --windows-file``): x [N, seq] int32,
role [N, seq] int8, family [N] int32, families, seq, seed, sources.

  python -m omk_qad.recipes.kv_factor_cache.step1d_calib_windows --model V6_DIR --cache CACHE --out calib16k.pt \
      --source wikitext=wiki.train.raw --source code=SRC/src,SRC/common [--seq 16384 --per-family 42 --seed 1]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from omk_qad.recipes.kv_factor_cache.step1_long_ref import read_source


def log(*a):
    """Timestamped, flushed print."""
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main(argv=None) -> None:
    """CLI entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="model dir (tokenizer only)")
    ap.add_argument("--cache", required=True, help="omk_qad cache dir: the agentic family's TRAIN rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", default=[], help="NAME=PATH[,PATH...] text family, repeatable")
    ap.add_argument("--glob", default="*.c,*.cpp,*.h,*.cu,*.cuh,*.py")
    ap.add_argument("--seq", type=int, default=16384)
    ap.add_argument("--per-family", type=int, default=42)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    from omk_qad.kfac import _window
    from omk_qad.train import CacheRows

    out = Path(a.out)
    if out.exists():
        log(f"CALIBWIN_DONE {out} exists")
        return
    xs, roles, fam, names = [], [], [], []

    meta = json.loads((Path(a.cache) / "cache.json").read_text())
    if meta["seq"] < a.seq:
        raise SystemExit(f"CALIBWIN_FAIL cache rows are {meta['seq']} tokens < --seq {a.seq}")
    rows = CacheRows(a.cache, meta["n_seq"], meta["shard"], "shuffle", a.seed + 1000, anchor_teacher=True)
    for w in range(a.per_family):
        x, role = _window(rows, w, a.seq, "cpu")
        xs.append(x[0].int())
        roles.append(role[0].to(torch.int8))
        fam.append(0)
    names.append("agentic")
    sc = sum(int((r > 0).sum()) for r in roles)
    log(f"CALIBWIN agentic: {a.per_family} cache rows x {a.seq}, scored {sc} ({sc / (a.per_family * a.seq):.0%})")

    tok = AutoTokenizer.from_pretrained(a.model)
    for spec in a.source:
        name, paths = spec.split("=", 1)
        text = "".join(read_source(Path(p), a.glob.split(",")) for p in paths.split(","))
        ids = tok(text, add_special_tokens=False)["input_ids"]
        need = a.seq * a.per_family
        if len(ids) < need:
            raise SystemExit(f"CALIBWIN_FAIL source {name}: {len(ids)} tokens < {need} ({a.per_family} x {a.seq})")
        stride = len(ids) // a.per_family  # spread the windows over the whole source
        fi = len(names)
        for j in range(a.per_family):
            xs.append(torch.tensor(ids[j * stride : j * stride + a.seq], dtype=torch.int32))
            roles.append(torch.ones(a.seq, dtype=torch.int8))
            fam.append(fi)
        names.append(name)
        log(f"CALIBWIN {name}: {len(ids)} tokens, {a.per_family} windows of {a.seq} (stride {stride})")

    g = torch.Generator().manual_seed(a.seed)
    order = torch.randperm(len(xs), generator=g).tolist()
    ev = {"x": torch.stack([xs[i] for i in order]), "role": torch.stack([roles[i] for i in order]),
          "family": torch.tensor([fam[i] for i in order], dtype=torch.int32), "families": names, "seq": a.seq,
          "seed": a.seed, "sources": a.source, "cache": a.cache, "cache_identity": meta.get("identity")}
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ev, tmp)
    os.replace(tmp, out)
    log(f"CALIBWIN_DONE {out}: {len(xs)} windows x {a.seq} ({len(xs) * a.seq} tokens), families {names}")


if __name__ == "__main__":
    main()
