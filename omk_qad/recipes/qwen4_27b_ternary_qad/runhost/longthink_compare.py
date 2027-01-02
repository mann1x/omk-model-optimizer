"""bm-935 long-thinking gate: paired AIME comparison of two omk_eval result dirs (step 0 vs step 200).

Per problem (doc_id) exact_match of each side -> solved both / only A / only B / neither, McNemar exact two-sided p
(binomial on the discordant pairs), and the generated tokens per request from each server log ("eval time = ... /
N tokens" lines of the opencoti llama-server): median, p90, and how many reached 49,000 (the thinking budget).
  longthink_compare.py RESULT_DIR_A RESULT_DIR_B OUT.json
The last printed line is the one-line summary.
"""
import glob
import json
import math
import re
import sys
from pathlib import Path


def samples(d):
    """doc_id -> exact_match (0/1) of the newest samples file under ``d``."""
    f = sorted(glob.glob(f"{d}/**/samples_*.jsonl", recursive=True))
    if not f:
        raise SystemExit(f"no samples_*.jsonl under {d}")
    out = {}
    for line in open(f[-1]):
        r = json.loads(line)
        out[str(r["doc_id"])] = int(float(r["exact_match"]))
    return out


def gen_tokens(d):
    """Generated tokens per request from the server log of the result's model dir (…/results/NAME/server.on49.log)."""
    log = Path(d).parent / "server.on49.log"
    if not log.exists():
        return []
    pat = re.compile(r"\|\s+eval time =.*?/\s*(\d+) tokens")  # not "prompt eval time"
    return [int(m.group(1)) for line in open(log, errors="ignore") if (m := pat.search(line))]


def pct(x, q):
    """The ``q`` quantile of ``x`` (nan when empty)."""
    if not x:
        return float("nan")
    x = sorted(x)
    return x[min(len(x) - 1, int(q * len(x)))]


def tok(t):
    """Generated-token summary of one side."""
    return {"n": len(t), "median": pct(t, 0.5), "p90": pct(t, 0.9), "ge49000": sum(x >= 49000 for x in t)}


def mcnemar(b, c):
    """Exact two-sided McNemar p of ``b`` vs ``c`` discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def fmt(t):
    """median/p90/budget-hits."""
    return f"{t['median']}/{t['p90']}/{t['ge49000']}"


def main():
    """Compare, write OUT.json, print per-problem rows and the summary line."""
    a, b = samples(sys.argv[1]), samples(sys.argv[2])
    ids = sorted(set(a) & set(b), key=lambda s: int(s) if s.isdigit() else s)
    if len(ids) != len(a) or len(ids) != len(b):
        raise SystemExit(f"different problem sets: {len(a)} vs {len(b)} ({len(ids)} common)")
    both = sum(1 for i in ids if a[i] and b[i])
    only_a = [i for i in ids if a[i] and not b[i]]
    only_b = [i for i in ids if b[i] and not a[i]]
    ta, tb = gen_tokens(sys.argv[1]), gen_tokens(sys.argv[2])
    res = {"n": len(ids), "score_a": sum(a[i] for i in ids) / len(ids), "score_b": sum(b[i] for i in ids) / len(ids),
           "both": both, "only_a": only_a, "only_b": only_b, "neither": len(ids) - both - len(only_a) - len(only_b),
           "mcnemar_p": mcnemar(len(only_a), len(only_b)),
           "tokens_a": tok(ta), "tokens_b": tok(tb)}
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
    for i in ids:
        print(f"{i}\t{a[i]}\t{b[i]}")
    print(f"AIME{res['n']} step0 {res['score_a']:.2f} -> step200 {res['score_b']:.2f} | both {both} only_step0 "
          f"{len(only_a)} only_step200 {len(only_b)} neither {res['neither']} | McNemar p {res['mcnemar_p']:.4f} | "
          f"gen tokens median/p90/>=49k step0 {fmt(res['tokens_a'])} step200 {fmt(res['tokens_b'])}")


if __name__ == "__main__":
    main()
