# SPDX-License-Identifier: Apache-2.0
"""Gate readouts of a loop-adapter run (bm-918 / bm-920): print the verdict, exit 0 = PASS, 1 = FAIL.

    python -m omk_qad.loop.gate a RUN/val.jsonl [--min-tanh 0.08]
        phase-A gate on the LAST validation of a run: the loop at T=2 beats the stock T=1 on all scored targets
        (``nll_t2.all < nll_base_t1.all``) and the gates opened (``max_abs_tanh_gs >= --min-tanh``). Phase B starts
        only from a passing A (bm-918 recipe).

    python -m omk_qad.loop.gate final PROBE.summary.json [--buckets all,p0_4k,p4_8k,p8k] [--margin 0]
        final gate on an ``omk_qad.loop.probe`` summary: NLL(T3) < NLL(T2) < NLL(T1) in every listed bucket
        (each step better by more than ``--margin``); the probe must have measured T=2 and T=3. Add the tool-span
        role bucket (e.g. ``role2``) to ``--buckets`` for the tool-call gate.

One line ``LOOP_GATE_<A|FINAL> PASS|FAIL ...`` with every number the verdict used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def gate_a(val: Path, min_tanh: float = 0.08) -> tuple[bool, str]:
    """Phase-A verdict from the last line of ``val.jsonl``."""
    lines = [json.loads(x) for x in val.read_text().splitlines() if x.strip()]
    if not lines:
        raise SystemExit(f"LOOP_GATE_A FAIL {val}: no validation recorded")
    v = lines[-1]
    for k in ("nll_t2.all", "nll_base_t1.all", "max_abs_tanh_gs"):
        if k not in v:
            raise SystemExit(f"LOOP_GATE_A FAIL {val}: the last validation has no {k}")
    ok = v["nll_t2.all"] < v["nll_base_t1.all"] and v["max_abs_tanh_gs"] >= min_tanh
    buckets = " ".join(f"{b} {v.get('nll_base_t1.' + b)}/{v.get('nll_t2.' + b)}" for b in ("p0_4k", "p4_8k", "p8k")
                       if "nll_base_t1." + b in v)
    msg = (f"LOOP_GATE_A {'PASS' if ok else 'FAIL'} step {v.get('step')} t1 {v['nll_base_t1.all']} "
           f"t2 {v['nll_t2.all']} t3 {v.get('nll_t3.all')} buckets t1/t2 {buckets} "
           f"max_tanh_gs {v['max_abs_tanh_gs']} (min {min_tanh})")
    return ok, msg


def gate_final(summary: Path, buckets: list[str], margin: float = 0.0) -> tuple[bool, str]:
    """NLL(T3) < NLL(T2) < NLL(T1) by more than ``margin`` in every bucket of a probe summary."""
    s = json.loads(summary.read_text())
    rows = s.get("buckets", s)
    parts, ok = [], True
    for b in buckets:
        r = rows.get(b)
        if r is None or not {"nll_t1", "nll_t2", "nll_t3"} <= set(r):
            raise SystemExit(f"LOOP_GATE_FINAL FAIL {summary}: bucket {b} lacks T=1/2/3 (probe with --passes 2,3)")
        good = r["nll_t3"] < r["nll_t2"] - margin and r["nll_t2"] < r["nll_t1"] - margin
        ok &= good
        parts.append(f"{b} {r['nll_t1']}/{r['nll_t2']}/{r['nll_t3']}{'' if good else ' X'} ({r['tokens']} tok)")
    return ok, (f"LOOP_GATE_FINAL {'PASS' if ok else 'FAIL'} t1/t2/t3 " + " | ".join(parts)
                + f" (margin {margin}, windows {s.get('windows')})")


def main(argv=None) -> None:
    """CLI (see the module docstring)."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.loop.gate", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="which", required=True)
    pa = sub.add_parser("a", help="phase-A gate on a run's val.jsonl")
    pa.add_argument("val")
    pa.add_argument("--min-tanh", type=float, default=0.08)
    pf = sub.add_parser("final", help="T3 < T2 < T1 per bucket on a probe summary")
    pf.add_argument("summary")
    pf.add_argument("--buckets", default="all,p0_4k,p4_8k,p8k")
    pf.add_argument("--margin", type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.which == "a":
        ok, msg = gate_a(Path(a.val), a.min_tanh)
    else:
        ok, msg = gate_final(Path(a.summary), [b for b in a.buckets.split(",") if b], a.margin)
    print(msg, flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
