# SPDX-License-Identifier: Apache-2.0
"""GRPO prompts from an automaticum capture export (loop-onset and turn-start prefixes).

GRPO prompts from an automaticum capture export: loop-onset prefixes and turn-start prefixes, as raw text the
policy continues (bm-898 GRPO plan, docs/plans/plan_bm898_grpo_26b_gpu1.md in backup_models).

Each captured request + response is rendered exactly as the server rendered it (``rollouts.render_captured``,
the same fidelity checks the SFT corpora pass). Then:
  onset   a response with a detector/guard loop span in its reasoning: the text up to the first span's start, i.e.
          the prompt, the turn opening and the reasoning written before the first repeat
  turn    a response with no loop span: the prompt + the turn opening (the model writes the whole turn)
Every prefix keeps what the reward needs: how the original turn ended (tool call or final answer), its tool names
and schemas, the original reasoning length. Runs are split by id: ``--heldout`` share never trains.

  python -m omk_qad.grpo_prefixes --model M --capture EXPORT/conversations --loop-spans EXPORT/loop_spans.jsonl \
      --manifest EXPORT/manifest.jsonl --template-kwargs '{"enable_thinking": true}' --max-tokens 24576 --out P.jsonl
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .rollouts import _norm, parse_response, read_capture, render_captured


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="omk_qad.grpo_prefixes")
    ap.add_argument("--model", required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--loop-spans", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--template-kwargs", required=True)
    ap.add_argument("--max-tokens", type=int, default=24576, help="drop prefixes longer than this (tokens)")
    ap.add_argument("--heldout", type=float, default=0.2)
    ap.add_argument("--turns-per-onset", type=float, default=1.0, help="turn prefixes kept per onset prefix")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    kw = json.loads(a.template_kwargs)
    man = {r["run"]: r for r in map(json.loads, open(a.manifest)) if r.get("run")}
    runs = sorted(man)
    rng = random.Random(a.seed)
    held = set(rng.sample(runs, round(len(runs) * a.heldout)))
    stats, onsets, turns = Counter(), [], []
    for rid, req, resp, spans in read_capture(Path(a.capture), Path(a.loop_spans)):
        body = req.get("body", req)  # the request-capture file wraps the request (as build_capture reads it)
        if isinstance(body, str):
            body = json.loads(body)
        run = rid.split("/")[0]
        if run not in man:
            stats["no_manifest"] += 1
            continue
        got = render_captured(tok, body, resp, spans, kw)
        if isinstance(got, str):
            stats["refused_" + got] += 1
            continue
        text, _roles = got
        m, _ = parse_response(resp.get("body") or "")
        m = _norm([m])[0]
        p = tok.apply_chat_template(_norm(body["messages"]), tools=body.get("tools"), tokenize=False,
                                    add_generation_prompt=True, **kw, **(body.get("chat_template_kwargs") or {}))
        if not text.startswith(p):
            stats["prompt_not_prefix"] += 1
            continue
        reasoning = m.get("reasoning_content") or ""
        rs = [s for s in spans if s["field"] == "reasoning_content"]  # read_capture maps the export's "reasoning"
        meta = {"run": run, "request": rid, "task": man[run].get("task"), "verdict": man[run].get("verdict"),
                "split": "heldout" if run in held else "train",
                "orig_end": "tool" if m.get("tool_calls") else "final",
                "orig_tools": [tc["function"]["name"] for tc in m.get("tool_calls") or [] if "function" in tc],
                "orig_reasoning_chars": len(reasoning),
                "tools": [{"name": t["function"]["name"], "parameters": t["function"].get("parameters")}
                          for t in body.get("tools") or [] if "function" in t]}
        if rs:
            at = text.find(reasoning, len(p)) if reasoning else -1
            if at < 0:
                stats["reasoning_not_located"] += 1
                continue
            prefix = text[: at + min(s["start"] for s in rs)]
            kind = "onset"
        else:
            prefix, kind = p, "turn"
        n = len(tok(prefix, add_special_tokens=False)["input_ids"])
        if n > a.max_tokens:
            stats[f"too_long_{kind}"] += 1
            continue
        row = {"id": f"{kind}/{hashlib.sha1((rid + kind).encode()).hexdigest()[:12]}", "kind": kind, "prompt": prefix,
               "prompt_tokens": n, **meta}
        (onsets if kind == "onset" else turns).append(row)
    rng.shuffle(turns)
    keep_turns = []
    for split in ("train", "heldout"):
        n_on = sum(1 for r in onsets if r["split"] == split)
        keep_turns += [r for r in turns if r["split"] == split][: round(n_on * a.turns_per_onset)]
    rows = onsets + keep_turns
    rng.shuffle(rows)
    with open(out, "w") as w:
        w.writelines(json.dumps(r) + "\n" for r in rows)
    toks = sorted(r["prompt_tokens"] for r in rows) or [0]
    summary = {"rows": len(rows), "by": Counter(f"{r['kind']}/{r['split']}" for r in rows),
               "turn_pool": len(turns), "runs": len(runs), "heldout_runs": len(held),
               "prompt_tokens_p50_p90_max": [toks[len(toks) // 2], toks[int(len(toks) * .9)], toks[-1]],
               "orig_end_onset": Counter(r["orig_end"] for r in onsets), "stats": stats}
    out.with_suffix(".stats.json").write_text(json.dumps(summary, indent=1, default=dict))
    print("GRPO_PREFIXES", json.dumps(summary, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
