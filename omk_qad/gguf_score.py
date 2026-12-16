# SPDX-License-Identifier: Apache-2.0
r"""Score a GGUF against a QAD cache's held-out teacher eval set, the way ``omk_qad.train`` scores the torch student.

The trainer's eval gives per position, over the teacher's cached top-K + one rest bin: top-1 agreement (student
argmax == teacher top-1) and KL(teacher || student). Here the student is a GGUF run by ``llama_topk`` (libllama, the
serving kernels), which returns only the student's own top-``--topk`` log-probs. A teacher token missing from that
set gets the student's K-th log-prob, an upper bound on its true log-prob, so ``klk`` is a LOWER bound of the
trainer's quantity; ``miss_mass`` (teacher probability on such tokens) says how loose it is. Score the teacher's own
BF16 GGUF too: that is the method floor (llama.cpp vs the torch teacher).

Mask = the trainer's with ``--anchor-as-teacher``: positions predicting a token whose role is > 0 (roles 1..4).
``--expect-scored`` (the trainer's scored count) turns a mismatch into a failure.

Moved here verbatim in its arithmetic from the run-dir script ``step0_gguf_student_eval.py`` (bm-892; sha256
dadb2c843d15b7ae) that scored every v6 / Gemma GGUF so far (bm-921, owner 2026-12-12: no run-dir code).

  python -m omk_qad.gguf_score --gguf F.gguf --eval CACHE/eval.pt --bin llama_topk --n-vocab 248320 \
      --expect-scored N --out F.score.json

``--stride S`` scores rows 0, S, 2S, ... only (a subset for a slow engine, e.g. CPU while the GPUs train): the result
names the rows, and two files are comparable only at the same stride. ``--ngl 0 --device cpu`` runs libllama on CPU.
``--resume-rows F`` keeps each row's sums in F after every row: a stopped run continues from its last finished row, and
a later run at a smaller stride (or the full set) reuses the rows already scored. ``--order scored`` takes the rows
with the most scored positions first; ``coverage`` is the share of the set's scored positions done. ``--shard I/N``
with ``--seed-rows`` (the other shards' files) runs N processes on one file; a last run seeded with all of them and no
engine work writes the complete result (``complete``: every row of the row set is in). Each row is cut
after its last scored position (a causal model: the scored positions do not see what follows).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .gguf_teacher import GGUFTeacher
from .runctl import atomic_json


def score(gguf: str, eval_pt: str, binary: str, topk: int = 256, n_vocab: int = 262144, device: str = "cuda:0",
          log=print, stride: int = 1, ngl: int = 999, threads: int = 16, resume_rows: str = "",
          order: str = "index", max_rows: int = 0, shard: tuple[int, int] = (0, 1), seed_rows=()) -> dict:
    """Return klk / top1 / miss_mass of ``gguf`` on ``eval_pt`` (overall and per family), on every ``stride``-th row."""
    ev = torch.load(eval_pt, weights_only=False)
    x_all, role_all, ti_all, tv_all = ev["x"], ev["role"], ev["idx"], ev["val"]
    fams, fam_of = ev["families"], ev["family"].tolist()
    n_rows, seq = x_all.shape
    rows = list(range(0, n_rows, max(1, stride)))
    per_row = (role_all[:, 1:] > 0).sum(1).tolist()  # scored positions of every row of the set
    total = sum(per_row)
    if order == "scored":  # most scored positions first: the running numbers cover the set's positions fastest
        rows.sort(key=lambda r: -per_row[r])
    rows = rows[:max_rows] if max_rows else rows
    ident = {"gguf": gguf, "gguf_bytes": os.path.getsize(gguf) if os.path.exists(gguf) else 0, "eval": eval_pt,
             "eval_rows": n_rows, "seq": seq, "topk": topk}
    state = {"identity": ident, "rows": {}}
    if resume_rows and os.path.exists(resume_rows):
        with open(resume_rows) as fh:
            state = json.load(fh)
        if state["identity"] != ident:
            raise SystemExit(f"GGUF_SCORE RESUME_MISMATCH {resume_rows}: {state['identity']} != {ident}")
    seeded: dict = {}  # rows other processes scored (their --resume-rows files): read, never written
    for f in seed_rows:
        with open(f) as fh:
            other = json.load(fh)
        if other["identity"] != ident:
            raise SystemExit(f"GGUF_SCORE SEED_MISMATCH {f}: {other['identity']} != {ident}")
        seeded.update({k: v for k, v in other["rows"].items() if k not in state["rows"]})
    todo = [r for r in rows if str(r) not in state["rows"] and str(r) not in seeded]
    mine = set(todo[shard[0]::shard[1]])  # the same list in every shard started on the same files
    kept = sum(str(r) in state["rows"] or str(r) in seeded for r in rows)
    acc = [{"n": 0, "top1": 0.0, "klk": 0.0, "miss": 0.0} for _ in fams]

    def add(r: int) -> None:
        for key, v in (state["rows"].get(str(r)) or seeded[str(r)]).items():
            acc[fam_of[r]][key] += v

    g = None
    t0 = time.time()
    try:
        for k, r in enumerate(rows):
            if str(r) in state["rows"] or str(r) in seeded:
                add(r)
                continue
            if r not in mine:  # another shard's row
                continue
            role = role_all[r].long()
            want = (role[1:] > 0)[None]  # roles 1..4 (anchor as teacher)
            end = int(want[0].nonzero().max()) + 2 if want.any() else 0  # nothing is scored after it (causal model)
            x, want = x_all[r : r + 1, :end].long(), want[:, : max(end - 1, 0)]
            f = {"n": 0, "top1": 0.0, "klk": 0.0, "miss": 0.0}
            if want.any():
                if g is None:
                    g = GGUFTeacher(gguf, seq + 8, topk, n_vocab, binary, ngl=ngl, threads=threads, device=device)
                gi, gv, _ = g(x, want)
                gi = np.asarray(gi[0])
                gv = np.asarray(gv[0].float() if torch.is_tensor(gv) else gv[0], np.float32)
                ti, tv = ti_all[r].numpy(), tv_all[r].float().numpy()
                for p in np.nonzero(want[0].numpy())[0]:
                    s = dict(zip(gi[p].tolist(), gv[p].tolist(), strict=True))
                    floor = gv[p, -1]
                    lps = np.array([s.get(int(t), floor) for t in ti[p]], np.float64)
                    miss = np.array([int(t) not in s for t in ti[p]])
                    lpt = tv[p].astype(np.float64)
                    pt = np.exp(lpt)
                    pt_rest = max(0.0, 1.0 - pt.sum())
                    ps_rest = max(1e-12, 1.0 - np.exp(lps).sum())
                    kl = float((pt * (lpt - lps)).sum() + (pt_rest * math.log(pt_rest) if pt_rest > 0 else 0.0)
                               - pt_rest * math.log(ps_rest))
                    f["n"] += 1
                    f["top1"] += float(gi[p, 0] == ti[p, 0])
                    f["klk"] += kl
                    f["miss"] += float((pt * miss).sum())
            state["rows"][str(r)] = f
            add(r)
            if resume_rows:
                atomic_json(resume_rows, state)
            done = sum(v["n"] for v in acc)
            run_klk = sum(v["klk"] for v in acc) / max(done, 1)
            run_top1 = sum(v["top1"] for v in acc) / max(done, 1)
            log(f"row {r + 1}/{n_rows} ({k + 1}/{len(rows)}) {fams[fam_of[r]]} scored {done} {time.time() - t0:.0f}s"
                f" running klk {run_klk:.4f} top1 {run_top1:.4f} coverage {done / max(total, 1):.4f}")
    finally:
        if g is not None:
            g.close()
    n = sum(v["n"] for v in acc)
    return {"gguf": gguf, "eval": eval_pt, "topk": topk, "scored": n, "stride": stride, "rows": len(rows),
            "rows_total": n_rows, "rows_resumed": kept, "ngl": ngl, "seconds": round(time.time() - t0, 1),
            "order": order, "coverage": n / max(total, 1), "shard": f"{shard[0]}/{shard[1]}",
            "complete": all(str(r) in state["rows"] or str(r) in seeded for r in rows),
            "klk": sum(v["klk"] for v in acc) / n, "top1": sum(v["top1"] for v in acc) / n,
            "miss_mass": sum(v["miss"] for v in acc) / n,
            "families": {nm: {"n": v["n"], "klk": v["klk"] / v["n"], "top1": v["top1"] / v["n"],
                              "miss_mass": v["miss"] / v["n"]}
                         for nm, v in zip(fams, acc, strict=True) if v["n"]}}


def main(argv: list[str] | None = None) -> None:
    """CLI: see the module docstring."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.gguf_score", description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--eval", required=True, help="the QAD cache's eval.pt")
    ap.add_argument("--bin", required=True, help="llama_topk binary (omk_qad/llama_topk, built against llama.cpp)")
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--n-vocab", type=int, default=262144)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--expect-scored", type=int, default=0, help="the trainer's scored count (0 = do not check)")
    ap.add_argument("--stride", type=int, default=1, help="score every STRIDE-th row of the eval set (1 = all)")
    ap.add_argument("--ngl", type=int, default=999, help="GPU layers of the engine (0 with --device cpu = CPU)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--order", choices=("index", "scored"), default="index",
                    help="scored = rows with the most scored positions first (coverage of the set rises fastest)")
    ap.add_argument("--max-rows", type=int, default=0, help="only the first N rows of that order (0 = all)")
    ap.add_argument("--shard", default="0/1", help="I/N: this process scores every N-th of the rows still to do")
    ap.add_argument("--seed-rows", nargs="*", default=[], help="--resume-rows files of other processes on the same "
                    "GGUF + eval set: their rows count as done (a run with all rows seeded writes the full result)")
    ap.add_argument("--resume-rows", default="", help="per-row sums, written after every row and reused on the next "
                    "run of the same GGUF + eval set at any stride (a stopped run continues; a subset extends)")
    ap.add_argument("--out", default="", help="result json (written atomically)")
    a = ap.parse_args(argv)
    res = score(a.gguf, a.eval, a.bin, a.topk, a.n_vocab, a.device, log=lambda m: print(m, flush=True),
                stride=a.stride, ngl=a.ngl, threads=a.threads, resume_rows=a.resume_rows,
                order=a.order, max_rows=a.max_rows, shard=tuple(int(v) for v in a.shard.split("/")),
                seed_rows=a.seed_rows)
    print(json.dumps(res, indent=1))
    if a.out:
        atomic_json(a.out, res)
    if a.expect_scored and res["complete"] and res["scored"] != a.expect_scored:
        raise SystemExit(f"GGUF_SCORE SCORED_MISMATCH {res['scored']} != {a.expect_scored}")
    print("GGUF_SCORE OK", flush=True)


if __name__ == "__main__":
    main()
