#!/usr/bin/env python
r"""bm-926: omk_qad.gguf_score with PER-POSITION output (for the KL-by-token-class split).

Same windows, same mask, same engine call and the same arithmetic as ``omk_qad.gguf_score.score`` (omk 18ae7d41b, the
producer of gguf_score/{IQ2_M,IQ2_XXS}.s1.json): per scored position, KL(teacher top-K + rest || GGUF), top-1 agreement,
miss mass. gguf_score keeps only per-window sums (*.rows.json), so a class split needs this rerun. In addition it keeps,
per position, the teacher's and the GGUF's log-prob of ``</think>`` (P(skip reasoning) at a turn's first token) and both
top-1 ids. Check: the pooled klk / top1 / miss here must equal gguf_score's on the same engine (printed at the end).

Resumable: every finished window is one file ``PARTS/row_NNNNN.npz``; a rerun skips them. Assembled into ``--out``
(npz: row, pos, klk, top1, miss, t_top, s_top, t_lp_close, s_lp_close; nan = not in that top-K).

  PYTHONPATH=$OMK python score_positions.py --gguf F.gguf --eval eval.pt --bin llama_topk --parts DIR --out F.pos.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from omk_qad.gguf_teacher import GGUFTeacher

THINK_CLOSE = 248069


def score_row(g, x_row, role_row, ti, tv):
    """Per-position arrays of one window (gguf_score's loop, verbatim arithmetic)."""
    role = role_row.long()
    want = (role[1:] > 0)[None]
    end = int(want[0].nonzero().max()) + 2 if want.any() else 0
    x, want = x_row[None, :end].long(), want[:, : max(end - 1, 0)]
    gi, gv, _ = g(x, want)
    gi = np.asarray(gi[0])
    gv = np.asarray(gv[0].float() if torch.is_tensor(gv) else gv[0], np.float32)
    ps = np.nonzero(want[0].numpy())[0]
    out = {k: np.empty(len(ps), dt) for k, dt in (("pos", np.int32), ("klk", np.float64), ("top1", np.float32),
                                                  ("miss", np.float64), ("t_top", np.int32), ("s_top", np.int32),
                                                  ("t_lp_close", np.float32), ("s_lp_close", np.float32))}
    for n, p in enumerate(ps):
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
        tl = np.nonzero(ti[p] == THINK_CLOSE)[0]
        out["pos"][n] = p
        out["klk"][n] = kl
        out["top1"][n] = float(gi[p, 0] == ti[p, 0])
        out["miss"][n] = float((pt * miss).sum())
        out["t_top"][n] = ti[p, 0]
        out["s_top"][n] = gi[p, 0]
        out["t_lp_close"][n] = lpt[tl[0]] if len(tl) else np.nan
        out["s_lp_close"][n] = s.get(THINK_CLOSE, np.nan)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--n-vocab", type=int, default=248320)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke: only the first N windows")
    ap.add_argument("--rows", default="", help="smoke: only these windows (comma list)")
    a = ap.parse_args()
    ev = torch.load(a.eval, weights_only=False, mmap=True)
    x_all, role_all, ti_all, tv_all = ev["x"], ev["role"], ev["idx"], ev["val"]
    n_rows, seq = x_all.shape
    rows = [int(v) for v in a.rows.split(",")] if a.rows else list(range(n_rows))[: a.max_rows or None]
    parts = Path(a.parts)
    parts.mkdir(parents=True, exist_ok=True)
    ident = {"gguf": a.gguf, "gguf_bytes": os.path.getsize(a.gguf), "eval": a.eval, "eval_rows": n_rows, "seq": seq,
             "topk": a.topk, "eval_identity": str(ev.get("identity", ""))}
    idf = parts / "identity.json"
    if idf.exists() and json.loads(idf.read_text()) != ident:
        raise SystemExit(f"SCOREPOS_IDENTITY_MISMATCH {idf}: {idf.read_text()} != {ident}")
    idf.write_text(json.dumps(ident))
    g, t0, done = None, time.time(), 0
    try:
        for r in rows:
            f = parts / f"row_{r:05d}.npz"
            if f.exists() or not bool((role_all[r, 1:] > 0).any()):
                continue
            if g is None:
                g = GGUFTeacher(a.gguf, seq + 8, a.topk, a.n_vocab, a.bin, ngl=a.ngl, threads=a.threads,
                                device=a.device, log=lambda m: print(m, flush=True))
            o = score_row(g, x_all[r], role_all[r], ti_all[r].numpy(), tv_all[r].float().numpy())
            tmp = parts / f".row_{r:05d}.tmp.npz"
            np.savez(tmp, **o)
            os.replace(tmp, f)
            done += len(o["pos"])
            print(f"SCOREPOS row {r + 1}/{n_rows} n {len(o['pos'])} klk {o['klk'].mean():.4f} "
                  f"top1 {o['top1'].mean():.4f} {time.time() - t0:.0f}s", flush=True)
    finally:
        if g is not None:
            g.close()
    cat: dict[str, list] = {}
    for r in rows:
        f = parts / f"row_{r:05d}.npz"
        if not f.exists():
            continue
        p = np.load(f)
        cat.setdefault("row", []).append(np.full(len(p["pos"]), r, np.int32))
        for k in p.files:
            cat.setdefault(k, []).append(p[k])
    res = {k: np.concatenate(v) for k, v in cat.items()}
    want_total = int(sum(int((role_all[r, 1:] > 0).sum()) for r in rows))
    complete = len(res.get("pos", [])) == want_total
    np.savez(a.out, **res, identity=np.array(json.dumps(ident)), complete=np.array(complete))
    n = len(res["pos"])
    print(f"SCOREPOS_DONE {a.out} scored {n}/{want_total} complete {complete} klk {res['klk'].sum() / n:.6f} "
          f"top1 {res['top1'].sum() / n:.6f} miss {res['miss'].sum() / n:.6f}", flush=True)


if __name__ == "__main__":
    main()
