# SPDX-License-Identifier: Apache-2.0
"""Markers, assembly, drop-in check and table of runhost/bs2_seqa_full.sh (bm-926 v2, the full sequential seed set).

python seqa_full_util.py col-done DIR LAYERS            exit 0: DIR/DONE.json verified for LAYERS (kfac_seqa)
python seqa_full_util.py assemble COL LAYERS PART...    hard-link the parts' layer files into COL (atomic rename)
python seqa_full_util.py merge-done DIR LAYERS          exit 0: DIR/meta.json seq_a lists every layer
python seqa_full_util.py round-done REPORT LAYERS SEEDS exit 0: report covers LAYERS, every layer's done marker + file
python seqa_full_util.py score-done REPORT LAYERS       exit 0: a --score-latents report covering LAYERS
python seqa_full_util.py dropin CUR NEW LAYERS OUT      NEW is a drop-in for CUR (train.seed_latents' view) -> OUT
python seqa_full_util.py scorecheck CHECK LAYER ROUND.. the re-encoded seeds reproduce their own round report
python seqa_full_util.py table R NP [score]             SQF_LAYER / SQF_STEM / SQF_TOTAL lines
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

from omk_qad.kfac_seqa import done_marker, parse_layers

SEED_KEYS = ("stem", "layer", "qtype", "method", "basis", "block", "sign_tag", "ternary_method")


def layers_of(spec: str) -> list[int]:
    """``0-39`` / ``8,33`` -> layers."""
    return parse_layers(spec, 10**6)


def col_done(d: str, spec: str) -> bool:
    """A finished kfac_seqa collection (or an assembled one) covering ``spec``."""
    return done_marker(Path(d), layers_of(spec)) is not None


def assemble(col: str, spec: str, parts: list[str]) -> None:
    """The parts' layer files hard-linked into ``col`` (built in col.partial, renamed whole)."""
    col_p, ps = Path(col), [Path(p) for p in parts]
    part = Path(f"{col}.partial")
    shutil.rmtree(part, ignore_errors=True)  # links only: rebuilt in seconds
    part.mkdir(parents=True)
    metas = [json.loads((p / "meta.json").read_text()) for p in ps]
    same = ("args", "cache_identity", "rows")
    for p, m in zip(ps, metas):
        if {k: m.get(k) for k in same} != {k: metas[0].get(k) for k in same}:
            raise SystemExit(f"SQF_ASSEMBLE_FAIL {p} collected with other settings than {ps[0]}")
        if not done_marker(p, json.loads((p / "DONE.json").read_text())["layers"]):
            raise SystemExit(f"SQF_ASSEMBLE_FAIL {p}: DONE.json does not verify")
    files = {}
    for p in ps:
        for f, sz in json.loads((p / "DONE.json").read_text())["files"].items():
            if f in files:
                raise SystemExit(f"SQF_ASSEMBLE_FAIL {f} in two parts")
            os.link(p / f, part / f)
            files[f] = sz
    want = sorted(f"layer_{j:02d}.pt" for j in layers_of(spec))
    if sorted(files) != want:
        raise SystemExit(f"SQF_ASSEMBLE_FAIL parts hold {sorted(files)}, expected {want}")
    (part / "meta.json").write_text(json.dumps(dict(metas[0], parts=[str(p) for p in ps]), indent=1))
    (part / "DONE.json").write_text(json.dumps({"layers": layers_of(spec), "files": files, "args": metas[0]["args"],
                                                "parts": [str(p) for p in ps],
                                                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    os.replace(part, col_p)
    print(f"SQF_ASSEMBLE {col}: {len(files)} layer files from {len(ps)} parts", flush=True)


def merge_done(d: str, spec: str) -> bool:
    """``kfac_seqa merge`` finished: the final dir with every layer merged."""
    try:
        m = json.loads((Path(d) / "meta.json").read_text())["seq_a"]["merged"]
    except (OSError, KeyError, ValueError):
        return False
    return all(f"layer_{j:02d}.pt" in m for j in layers_of(spec))


def _report(path: str) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def round_done(report: str, spec: str, seeds: str) -> bool:
    """A finished seq-arm part: its report covers the layers and every layer has its seeds + done marker."""
    r, s = _report(report), Path(seeds)
    if r is None or "under" not in r or "total" not in r:
        return False
    have = {str(k) for k in r["per_layer"]}
    return all(str(j) in have and (s / f"layer_{j:02d}.done.json").exists()
               and any(s.glob(f"layer_{j:02d}.*pt")) for j in layers_of(spec))


def score_done(report: str, spec: str) -> bool:
    """A finished --score-latents part."""
    r = _report(report)
    return r is not None and "under" in r and "score_latents" in r and all(
        str(j) in {str(k) for k in r["per_layer"]} for j in layers_of(spec))


def dropin(cur: str, new: str, spec: str, out: str) -> None:
    """NEW holds the same seed files as CUR, each with the same metadata and latent shape / dtype -> OUT."""
    import torch

    c, n = Path(cur), Path(new)
    a = sorted(f.name for f in c.glob("layer_*.pt"))
    b = sorted(f.name for f in n.glob("layer_*.pt"))
    if a != b:
        raise SystemExit(f"SQF_DROPIN_FAIL file sets differ: only in {cur} {sorted(set(a) - set(b))[:6]}, only in "
                         f"{new} {sorted(set(b) - set(a))[:6]}")
    for name in a:
        x = torch.load(c / name, map_location="cpu", weights_only=False, mmap=True)
        y = torch.load(n / name, map_location="cpu", weights_only=False, mmap=True)
        diff = [(k, x.get(k), y.get(k)) for k in SEED_KEYS if x.get(k) != y.get(k)]
        lx, ly = x["latent"], y["latent"]
        if diff or lx.shape != ly.shape or lx.dtype != ly.dtype or not bool(ly.float().isfinite().all()):
            raise SystemExit(f"SQF_DROPIN_FAIL {name}: {diff} {tuple(lx.shape)}/{lx.dtype} vs "
                             f"{tuple(ly.shape)}/{ly.dtype}")
    miss = [j for j in layers_of(spec) if not (n / f"layer_{j:02d}.done.json").exists()]
    if miss:
        raise SystemExit(f"SQF_DROPIN_FAIL no done marker for layers {miss}")
    Path(out).write_text(json.dumps({"files": len(a), "checked": [*SEED_KEYS, "latent shape/dtype/finite"],
                                     "current": cur, "new": new}))
    print(f"SQF_DROPIN OK {len(a)} files: same names, {list(SEED_KEYS)} and latent shape/dtype as {cur}", flush=True)


def scorecheck(check: str, layer: str, rounds: list[str]) -> None:
    """--score-latents of the NEW seeds must reproduce their round report's final error (the scorer is exact)."""
    s = json.loads(Path(check).read_text())
    r = next(rr for f in rounds if (rr := _report(f)) is not None and layer in {str(k) for k in rr["per_layer"]})
    pl = {str(k): v for k, v in r["per_layer"].items()}
    a = {st: v["final"]["kfac"] for st, v in {str(k): v for k, v in s["per_layer"].items()}[layer]["stems"].items()}
    b = {st: v["final"]["kfac"] for st, v in pl[layer]["stems"].items()}
    bad = {st: (a.get(st), b[st]) for st in b if st not in a or abs(a[st] - b[st]) > 1e-4 * max(abs(b[st]), 1e-12)}
    print(f"SQF_SCORER_CHECK layer {layer}: re-encoded {a} vs rounded {b}" + (f" MISMATCH {bad}" if bad else " OK"),
          flush=True)
    if bad:
        raise SystemExit(1)


def table(r_prefix: str, n_parts: int, score: bool) -> None:
    """Per layer and total K-FAC error, current vs sequential seeds, under the student's A and the BF16 A."""

    def load(kind):  # {layer: {stem: (final under --factors, final under --score-factors)}}
        per = {}
        for p in range(n_parts):
            r = json.loads(Path(f"{r_prefix}.{kind}.p{p}.json").read_text())
            per.update({int(j): v for j, v in r["per_layer"].items()})
        return {j: {st: (s["final"]["kfac"], s["under"]["final"]["kfac"]) for st, s in v["stems"].items()}
                for j, v in per.items()}

    seq = load("round")  # --factors MERGED (student A), --score-factors BF16
    cur = load("score_cur") if score else None  # the same two
    stems = sorted({st for v in seq.values() for st in v})
    print("SQF_HEAD layer | student's A: current seeds, sequential seeds, ratio | BF16 A: current, sequential, ratio")
    tot = {st: [0.0, 0.0, 0.0, 0.0] for st in stems}  # cur-student, seq-student, cur-bf16, seq-bf16
    for j in sorted(seq):
        s_a, s_b = sum(v[0] for v in seq[j].values()), sum(v[1] for v in seq[j].values())
        for st, (x, y) in seq[j].items():
            tot[st][1] += x
            tot[st][3] += y
        if cur is None:
            print(f"SQF_LAYER {j:2d} student-A seq {s_a:.5f} | BF16-A seq {s_b:.5f}")
            continue
        c_a, c_b = sum(v[0] for v in cur[j].values()), sum(v[1] for v in cur[j].values())
        for st, (x, y) in cur[j].items():
            tot[st][0] += x
            tot[st][2] += y
        print(f"SQF_LAYER {j:2d} student-A cur {c_a:.5f} seq {s_a:.5f} {s_a / max(c_a, 1e-30):.3f}x | "
              f"BF16-A cur {c_b:.5f} seq {s_b:.5f} {s_b / max(c_b, 1e-30):.3f}x")
    for st in [*stems, "all"]:
        t = [sum(tot[x][i] for x in stems) for i in range(4)] if st == "all" else tot[st]
        tag = "SQF_TOTAL" if st == "all" else f"SQF_STEM {st}"
        if cur is None:
            print(f"{tag} student-A seq {t[1]:.5f} | BF16-A seq {t[3]:.5f}")
        else:
            print(f"{tag} student-A cur {t[0]:.5f} seq {t[1]:.5f} {t[1] / max(t[0], 1e-30):.3f}x | BF16-A cur "
                  f"{t[2]:.5f} seq {t[3]:.5f} {t[3] / max(t[2], 1e-30):.3f}x")


def main(argv: list[str]) -> None:
    """Dispatch (exit 1 = not done / check failed)."""
    cmd, args = argv[0], argv[1:]
    if cmd == "col-done":
        sys.exit(0 if col_done(*args) else 1)
    if cmd == "assemble":
        assemble(args[0], args[1], args[2:])
    elif cmd == "merge-done":
        sys.exit(0 if merge_done(*args) else 1)
    elif cmd == "round-done":
        sys.exit(0 if round_done(*args) else 1)
    elif cmd == "score-done":
        sys.exit(0 if score_done(*args) else 1)
    elif cmd == "dropin":
        dropin(*args)
    elif cmd == "scorecheck":
        scorecheck(args[0], args[1], args[2:])
    elif cmd == "table":
        table(args[0], int(args[1]), len(args) > 2 and args[2] == "score")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
