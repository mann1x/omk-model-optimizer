#!/usr/bin/env python
r"""bm-926: KL / top-1 of several GGUFs split by token class (classify_tokens.py x score_positions.py).

For every class (fine, rolled-up, and each orthogonal flag) and every model: positions n, mean klk, top-1, miss mass,
and the paired difference to ``--ref`` on the SAME positions with a 95 % window-bootstrap interval (windows resampled,
2,000 draws: positions inside one window are not independent). At a turn's first generated token (b.after_tool /
b.after_user) it also gives P(skip reasoning) = P("</think>"), teacher vs model (mean probability, and how often each
one's argmax is "</think>").

  python split_by_class.py --classes classes.npz --ref IQ2_XXS IQ2_XXS=a.pos.npz IQ2_M=b.pos.npz s2800=c.pos.npz \
      --out split.json   (also writes split.md)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

THINK_CLOSE = 248069


def key(row: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return row.astype(np.int64) * (1 << 32) + pos.astype(np.int64)


def boot_delta(rows: np.ndarray, d: np.ndarray, n_rows: int, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of mean(d) with windows resampled."""
    s = np.bincount(rows, weights=d, minlength=n_rows)
    c = np.bincount(rows, minlength=n_rows).astype(np.float64)
    live = np.nonzero(c)[0]
    if len(live) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    pick = live[rng.integers(0, len(live), (draws, len(live)))]
    m = s[pick].sum(1) / np.maximum(c[pick].sum(1), 1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--classes", required=True)
    ap.add_argument("--ref", required=True, help="model NAME the deltas are taken against")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-n", type=int, default=1, help="classes with fewer positions are listed without stats")
    ap.add_argument("models", nargs="+", help="NAME=positions.npz")
    a = ap.parse_args()
    c = np.load(a.classes)
    names, fnames = [str(v) for v in c["names"]], [str(v) for v in c["flag_names"]]
    ck = key(c["row"], c["pos"])
    order = np.argsort(ck)
    ck, cls, flags, crow = ck[order], c["cls"][order], c["flags"][order], c["row"][order]
    n_rows = int(crow.max()) + 1
    M = {}
    for spec in a.models:
        nm, f = spec.split("=", 1)
        p = np.load(f)
        pk = key(p["row"], p["pos"])
        o = np.argsort(pk)
        pk = pk[o]
        idx = np.searchsorted(pk, ck)
        idx[idx >= len(pk)] = 0
        have = pk[idx] == ck
        M[nm] = {k: np.where(have, p[k][o][idx].astype(np.float64), np.nan) for k in
                 ("klk", "top1", "miss", "t_lp_close", "s_lp_close", "t_top", "s_top")}
        M[nm]["have"] = have
        M[nm]["complete"] = bool(p["complete"]) if "complete" in p.files else None
        print(f"{nm}: {int(have.sum())}/{len(ck)} classified positions scored (file complete={M[nm]['complete']})")
    if a.ref not in M:
        raise SystemExit(f"--ref {a.ref} not among {list(M)}")
    groups: dict[str, np.ndarray] = {"ALL": np.ones(len(ck), bool)}
    rollup = {"tool": [n for n in names if n.startswith("tool.")], "boundary": [n for n in names if n.startswith("b.")],
              "think": ["think"], "text": ["text.prose", "text.code"], "other": ["other"]}
    for g, mem in rollup.items():
        groups[g] = np.isin(cls, [names.index(m) for m in mem])
    for i, n in enumerate(names):
        groups[n] = cls == i
    for i, f in enumerate(fnames):
        groups[f"flag:{f}"] = (flags & (1 << i)) > 0
    groups["flag:copy_pre & tool"] = groups["flag:copy_pre"] & groups["tool"]
    groups["tool & not copy_pre"] = groups["tool"] & ~groups["flag:copy_pre"]
    res: dict = {"ref": a.ref, "models": list(M), "groups": {}}
    md = [f"# KL by token class (ref {a.ref}; delta = model - ref, paired, 95% window bootstrap)\n",
          "| class | n | " + " | ".join(f"{m} klk / top1" for m in M) + " | " +
          " | ".join(f"d klk {m} [CI]" for m in M if m != a.ref) + " |",
          "|---|---:|" + "---:|" * (len(M) + len(M) - 1)]
    both = np.logical_and.reduce([M[m]["have"] for m in M])
    for g, m in groups.items():
        sel = m & both
        n = int(sel.sum())
        ent: dict = {"n": n}
        if n >= a.min_n and n > 0:
            for nm in M:
                ent[nm] = {k: float(np.nanmean(M[nm][k][sel])) for k in ("klk", "top1", "miss")}
            for nm in M:
                if nm == a.ref:
                    continue
                d = M[nm]["klk"][sel] - M[a.ref]["klk"][sel]
                d1 = M[nm]["top1"][sel] - M[a.ref]["top1"][sel]
                ent[nm]["d_klk"] = float(d.mean())
                ent[nm]["d_klk_ci"] = boot_delta(crow[sel], d, n_rows)
                ent[nm]["d_top1"] = float(d1.mean())
                ent[nm]["d_top1_ci"] = boot_delta(crow[sel], d1, n_rows)
            if g in ("b.after_tool", "b.after_user"):
                ent["p_skip_reasoning"] = {
                    "teacher": float(np.nanmean(np.nan_to_num(np.exp(M[a.ref]["t_lp_close"][sel]), nan=0.0))),
                    "teacher_argmax": float(np.mean(M[a.ref]["t_top"][sel] == THINK_CLOSE)),
                    **{nm: float(np.mean(np.nan_to_num(np.exp(M[nm]["s_lp_close"][sel]), nan=0.0))) for nm in M},
                    **{f"{nm}_argmax": float(np.mean(M[nm]["s_top"][sel] == THINK_CLOSE)) for nm in M}}
            cells = " | ".join(f"{ent[nm]['klk']:.4f} / {ent[nm]['top1']:.4f}" for nm in M)
            dcell = " | ".join(f"{ent[nm]['d_klk']:+.4f} [{ent[nm]['d_klk_ci'][0]:+.4f}, {ent[nm]['d_klk_ci'][1]:+.4f}]"
                               for nm in M if nm != a.ref)
            md.append(f"| {g} | {n} | {cells} | {dcell} |")
        else:
            md.append(f"| {g} | {n} | " + " | ".join("-" for _ in range(2 * len(M) - 1)) + " |")
        res["groups"][g] = ent
    skip = [(g, res["groups"][g].get("p_skip_reasoning")) for g in ("b.after_tool", "b.after_user")]
    md.append("\n## P(skip reasoning) = P(\"</think>\") at a turn's first generated token\n")
    for g, s in skip:
        if s:
            md.append(f"- {g} (n {res['groups'][g]['n']}): " + ", ".join(f"{k} {v:.3f}" for k, v in s.items()))
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    mdf = a.out.removesuffix(".json") + ".md"
    with open(mdf, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
