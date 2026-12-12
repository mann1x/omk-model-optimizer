# SPDX-License-Identifier: Apache-2.0
"""A model (and a loop adapter at T=2..) scored against a QAD cache's teacher on its held-out ``eval.pt`` (bm-920).

    python -m omk_qad.loop.score --model DIR --eval CACHE/eval.pt [--adapter ckpt.safetensors --passes 2,3] \
        --device cuda:0 --out score.jsonl --summary score.json

The arithmetic is the trainer's own (``omk_qad.train._score``): ``token_terms`` per position (top-K + rest Jaccard,
KL, CE, top-1 vs the teacher's top-1), hidden position j predicting ``x[j+1]`` against the teacher's top-K at j,
only teacher-scored positions when the eval set carries roles (``teacher_scored`` of the predicted token's role),
the model's final-logit soft cap. So T=1 without an adapter on the dense copy of a QAD student
(``train --phase export --mode qad --out-hf``) reproduces that run's ``EVAL klk`` up to float error, and on the
v6 cache the gate "KL to v6 BF16 at T=3 below the base's T=1" reads straight off one summary
(``python -m omk_qad.loop.gate kl``).

- No ``--adapter``: the plain model at T=1.
- ``--adapter``: T=1 = the stock head (coda LoRA off, the trainer's ``nll_base_t1``), T=n = ``forward_from_stem(n)``;
  the loop config is the adapter's ``.json`` (omk_qad.loop.probe's loader, refused on any mismatch).

One JSON line per eval row (sums per T, per family, per target-position bucket), appended: a rerun skips the rows
already in ``--out``. ``--summary`` (atomic, after every row): per T ``klk`` / ``top1`` / ``jaccard`` / ``ppl`` /
``scored``, ``families`` and ``buckets`` (p0_4k / p4_8k / p8k), and ``kl_gain_t<n>`` = klk_t1 - klk_t<n>.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

TERMS = ("jac", "klk", "nll", "top1")


def _zero() -> dict:
    return dict.fromkeys((*TERMS, "n"), 0.0)


def _add(acc: dict, terms: dict, n: int) -> None:
    for k in TERMS:
        acc[k] += terms[k]
    acc["n"] += n


def _metrics(acc: dict) -> dict:
    n = acc["n"]
    if not n:
        return {"scored": 0}
    return {"klk": acc["klk"] / n, "top1": acc["top1"] / n, "jaccard": acc["jac"] / n,
            "ppl": math.exp(acc["nll"] / n), "scored": int(n)}


def summarise(lines: list[dict], families: list[str]) -> dict:
    """Merge the per-row sums into the metrics per T (overall, per family, per position bucket)."""
    out: dict = {}
    for ln in lines:
        for t, per in ln["sums"].items():
            o = out.setdefault(t, {"all": _zero(), "families": {}, "buckets": {}})
            _add(o["all"], per["all"], int(per["all"]["n"]))
            fam = families[ln["family"]] if families else str(ln["family"])
            _add(o["families"].setdefault(fam, _zero()), per["all"], int(per["all"]["n"]))
            for b, s in per["buckets"].items():
                _add(o["buckets"].setdefault(b, _zero()), s, int(s["n"]))
    res = {}
    for t in sorted(out, key=int):
        o = out[t]
        res[f"t{t}"] = {**_metrics(o["all"]),
                        "families": {k: _metrics(v) for k, v in sorted(o["families"].items())},
                        "buckets": {k: _metrics(v) for k, v in sorted(o["buckets"].items())}}
    if "t1" in res:
        for t in [k for k in res if k != "t1"]:
            if "klk" in res[t]:
                res[f"kl_gain_{t}"] = round(res["t1"]["klk"] - res[t]["klk"], 6)
    return res


def _row_sums(lg_of, x: torch.Tensor, idx: torch.Tensor, val: torch.Tensor, role, chunk: int, device) -> dict:
    """Sums of one row at one T: ``lg_of(c0, c1)`` = logits of hidden positions c0..c1-1."""
    from ..train import teacher_scored, token_terms

    tot, buckets = _zero(), {}
    n_pos = x.shape[0]
    for c0 in range(0, n_pos - 1, chunk):
        c1 = min(c0 + chunk, n_pos - 1)
        m = None if role is None else teacher_scored(role[c0 + 1:c1 + 1]).to(device)
        if m is not None and not m.any():
            continue
        lg = lg_of(c0, c1)
        j, k, ce, t1 = token_terms(lg, idx[c0:c1].to(device), val[c0:c1].to(device), x[c0 + 1:c1 + 1])
        pos = torch.arange(c0 + 1, c1 + 1, device=device)  # the predicted token's position
        if m is not None:
            j, k, ce, t1, pos = j[m], k[m], ce[m], t1[m], pos[m]
        _add(tot, {"jac": j.sum().item(), "klk": k.sum().item(), "nll": ce.sum().item(), "top1": t1.sum().item()},
             int(j.numel()))
        for b, bm in (("p0_4k", pos < 4096), ("p4_8k", (pos >= 4096) & (pos < 8192)), ("p8k", pos >= 8192)):
            if bm.any():
                _add(buckets.setdefault(b, _zero()), {"jac": j[bm].sum().item(), "klk": k[bm].sum().item(),
                                                      "nll": ce[bm].sum().item(), "top1": t1[bm].sum().item()},
                     int(bm.sum()))
    return {"all": tot, "buckets": buckets}


@torch.no_grad()
def score(a) -> dict:
    """Run the scorer (see the module docstring); returns the summary."""
    from ..ptq import load_text_causal_lm, use_torch_kernels
    from ..recovery import softcap, softcap_of
    from ..runctl import atomic_json
    from .probe import _loop_model

    passes = [int(x) for x in a.passes.split(",") if x.strip()] if a.passes else []
    if passes and not a.adapter:
        raise SystemExit("SCORE_FAIL --passes needs --adapter (T > 1 is a loop adapter's)")
    if any(t < 2 for t in passes):
        raise SystemExit("SCORE_FAIL --passes lists T >= 2 (T = 1 is always measured)")
    ev = torch.load(a.eval, map_location="cpu", weights_only=False, mmap=True)
    families = list(ev.get("families") or [])
    fam = ev["family"].tolist() if "family" in ev else [0] * len(ev["x"])
    role = ev.get("role")
    out = Path(a.out)
    lines = [json.loads(x) for x in out.read_text().splitlines() if x.strip()] if out.exists() else []
    done = {ln["row"] for ln in lines}
    todo = [i for i in range(len(ev["x"])) if i not in done]
    print(f"SCORE_START rows todo {len(todo)} (done {len(done)}) T 1{''.join(f',{t}' for t in passes)} "
          f"adapter {a.adapter or '-'}", flush=True)
    t0 = time.time()
    dt = torch.bfloat16 if a.device != "cpu" else torch.float32
    lm, _ = load_text_causal_lm(a.model, a.device, dt)
    if a.device == "cpu":
        use_torch_kernels(lm)
    lm.eval()
    head, cap = lm.get_output_embeddings(), softcap_of(lm)
    model = _loop_model(lm, Path(a.adapter), passes) if a.adapter else None
    print(f"SCORE_LOADED {time.time() - t0:.0f}s softcap {cap}", flush=True)

    def logits(h):
        return lambda c0, c1: softcap(head(h[0, c0:c1]).float(), cap)

    with out.open("a") as fo:
        for i in todo:
            ts = time.time()
            x = ev["x"][i].long().to(a.device)
            ids = x[None]
            r = None if role is None else role[i]
            hs = {}
            if model is None:
                hs[1] = lm.model(input_ids=ids).last_hidden_state
            else:
                anchor, s0, ctx = model.compute_stem(ids)
                hs[1] = model.head_t1(s0, ctx, skip_lm_head=True)
                for t in passes:
                    hs[t] = model.forward_from_stem(anchor, s0, ctx, t, deep_supervision=False, skip_lm_head=True)
            sums = {str(t): _row_sums(logits(h), x, ev["idx"][i], ev["val"][i], r, a.chunk, a.device)
                    for t, h in hs.items()}
            del hs
            line = {"row": i, "family": fam[i], "sec": round(time.time() - ts, 1), "sums": sums}
            fo.write(json.dumps(line) + "\n")
            fo.flush()
            lines.append(line)
            summ = summarise(lines, families)
            atomic_json(Path(a.summary), {"rows": len(lines), "of": len(ev["x"]), "model": a.model,
                                          "adapter": a.adapter or None, "eval": a.eval, **summ})
            print(f"SCORE_ROW {len(lines)}/{len(ev['x'])} row {i} {line['sec']}s "
                  + " ".join(f"{t} klk {summ[t]['klk']:.5f}" for t in summ if t.startswith("t")
                             and "klk" in summ[t]), flush=True)
    summ = summarise(lines, families)
    print(f"SCORE_DONE {len(lines)} rows {time.time() - t0:.0f}s", flush=True)
    return summ


def main(argv=None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.loop.score", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF dir of the base (e.g. the dense ternary, omk_qad export)")
    ap.add_argument("--eval", required=True, help="the QAD cache's eval.pt (teacher top-K per position)")
    ap.add_argument("--adapter", default="", help="loop adapter ckpt_*.safetensors (its .json holds loop_config)")
    ap.add_argument("--passes", default="", help="T values > 1 to score with --adapter, e.g. 2,3")
    ap.add_argument("--chunk", type=int, default=256, help="positions per logits chunk (the trainer's --loss-chunk)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, help="per-row sums (JSONL, appended; a rerun resumes)")
    ap.add_argument("--summary", required=True)
    score(ap.parse_args(argv))


if __name__ == "__main__":
    main()
