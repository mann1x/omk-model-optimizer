# SPDX-License-Identifier: Apache-2.0
"""bm-925 step 1 long-context reference: an ``eval.pt``-format file of LONG windows scored against the BF16 model.

The QAD eval windows stop at 16,384 tokens; the KV cache saving matters most far beyond that. This builds windows of
``--seq`` tokens (default 65,536) from long single sources, runs the unquantized BF16 model once and stores its own
top-64 log-probs at the far positions (``--score-from`` on), in the exact layout of the QAD cache's ``eval.pt``
(x, role, idx, val, family, families). ``step1_kl --eval`` then scores any KV scheme against it unchanged: the base
pass is ~0 by construction, so a run's KL is the quantization's own effect on positions that attend over a long cache.

Sources, one family each (``NAME=PATH``; a directory is read as its matching files in sorted path order, concatenated
with a file-name header, so a code tree reads like a repository dump):
  python -m omk_qad.recipes.kv_factor_cache.step1_long_ref --model V6_DIR --out longeval.pt \
      --source wikitext=wiki.test.raw --source code=SRC_DIR [--glob '*.c,*.cpp,*.h'] [--seq 65536 --per-family 2]
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch


def log(*a):
    """Timestamped, flushed print."""
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def read_source(path: Path, globs: list[str]) -> str:
    """A file's text, or a directory's matching files concatenated in sorted order with ``// FILE: rel`` headers."""
    if path.is_file():
        return path.read_text(errors="replace")
    files = sorted({f for g in globs for f in path.rglob(g) if f.is_file()})
    return "".join(f"\n// FILE: {f.relative_to(path)}\n{f.read_text(errors='replace')}" for f in files)


@torch.no_grad()
def main(argv=None) -> None:
    """CLI entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", required=True, help="NAME=PATH (file or directory), repeatable")
    ap.add_argument("--glob", default="*.c,*.cpp,*.h,*.cu,*.cuh,*.py", help="directory sources: file patterns")
    ap.add_argument("--seq", type=int, default=65536)
    ap.add_argument("--per-family", type=int, default=2)
    ap.add_argument("--score-from", type=int, default=32768, help="first scored target position")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    from omk_qad.ptq import load_text_causal_lm

    out = Path(a.out)
    if out.exists():
        log(f"LONGREF_DONE {out} exists")
        return
    model, tok = load_text_causal_lm(a.model, a.device)
    lm_head = model.get_output_embeddings()
    xs, fam, names = [], [], []
    for fi, spec in enumerate(a.source):
        name, path = spec.split("=", 1)
        ids = tok(read_source(Path(path), a.glob.split(",")), add_special_tokens=False)["input_ids"]
        need = a.seq * a.per_family
        if len(ids) < need:
            raise SystemExit(f"LONGREF_FAIL source {name}: {len(ids)} tokens < {need} ({a.per_family} x {a.seq})")
        for j in range(a.per_family):
            xs.append(torch.tensor(ids[j * a.seq : (j + 1) * a.seq], dtype=torch.int32))
            fam.append(fi)
        names.append(name)
        log(f"LONGREF source {name}: {len(ids)} tokens, {a.per_family} windows of {a.seq}")
    n, seq, k = len(xs), a.seq, a.topk
    x = torch.stack(xs)
    role = torch.zeros(n, seq, dtype=torch.int8)
    role[:, a.score_from :] = 1
    idx = torch.zeros(n, seq - 1, k, dtype=torch.int32)
    val = torch.zeros(n, seq - 1, k, dtype=torch.float16)
    pos = torch.arange(a.score_from - 1, seq - 1)  # hidden index p predicts target p + 1
    for r in range(n):
        t0 = time.time()
        hs = model.model(input_ids=x[r : r + 1].long().to(a.device), use_cache=False).last_hidden_state[0]
        for s in range(0, len(pos), 2048):
            p = pos[s : s + 2048]
            lp = torch.log_softmax(lm_head(hs[p.to(a.device)]).float(), -1)
            v, i = lp.topk(k, dim=-1)
            idx[r, p] = i.int().cpu()
            val[r, p] = v.half().cpu()
        log(f"LONGREF window {r + 1}/{n} ({names[fam[r]]}) {time.time() - t0:.1f}s "
            f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
        del hs
    ev = {"x": x, "role": role, "idx": idx, "val": val, "family": torch.tensor(fam, dtype=torch.int32),
          "families": names, "seq": seq, "score_from": a.score_from, "model": a.model,
          "identity": f"longref-{seq}-{a.score_from}-" + "-".join(names)}
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ev, tmp)
    os.replace(tmp, out)
    log(f"LONGREF_DONE {out}: {n} windows x {seq}, scored {n * (seq - a.score_from)} positions")


if __name__ == "__main__":
    main()
