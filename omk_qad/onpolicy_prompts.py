# SPDX-License-Identifier: Apache-2.0
"""On-policy prompts from a conversation corpus (cut before an assistant turn).

On-policy prompts from a conversation corpus: cut each conversation before an assistant turn, so the target
model writes that turn itself (``omk_qad.replay generate``), and the corpus scores the model's own text.

Origin: the v6 QAD incident (omk/docs/incidents/2026-12-01-v6-qad-corpus.md). The sft11 assistant turns were
another family's; the prompts (system, tools, user turns, tool results) are reusable, the answers are not.

  python -m omk_qad.onpolicy_prompts --conv DIR --split train --target 7000 --cuts last,random \
      --sampler '{"temperature":1,"top_p":0.95,"top_k":20,"min_p":0.05}' --out prompts.jsonl

``--cuts``: ``last`` = before the last scored assistant turn; ``random`` = one more cut before a random earlier
scored assistant turn (seeded). History assistant turns keep their content as context (their reasoning is not in
the conversation files: served with history reasoning stripped). Family shares follow the corpus row counts,
capped by ``--target``.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

KEEP = ("role", "content", "tool_calls", "tool_call_id", "name")


def clean(m: dict) -> dict:
    """OpenAI chat message: tool-call arguments as a JSON string (the conversation files keep dicts)."""
    out = {k: m[k] for k in KEEP if k in m and m[k] is not None}
    if out.get("tool_calls"):
        calls = []
        for c in out["tool_calls"]:
            c = dict(c)
            fn = dict(c.get("function", {}))
            if not isinstance(fn.get("arguments", ""), str):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
            c["function"], c["type"] = fn, c.get("type", "function")
            calls.append(c)
        out["tool_calls"] = calls
    return out


def cuts_of(msgs: list, modes: list, rng: random.Random) -> list:
    """Indices i where msgs[i] is a scored assistant turn; the prompt is msgs[:i]."""
    idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and m.get("score", True) and i > 0]
    out = []
    if not idx:
        return out
    if "last" in modes:
        out.append(idx[-1])
    if "random" in modes and len(idx) > 1:
        out.append(rng.choice(idx[:-1]))
    return out


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="omk_qad.onpolicy_prompts")
    ap.add_argument("--conv", required=True, help="dir of <family>.<split>.conv.jsonl")
    ap.add_argument("--split", default="train")
    ap.add_argument("--target", type=int, default=0, help="total prompts (0 = all cuts)")
    ap.add_argument("--cuts", default="last")
    ap.add_argument("--sampler", default="{}", help="JSON merged into every body (overrides replay.SAMPLER)")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--enable-thinking", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    rng = random.Random(a.seed)
    modes = a.cuts.split(",")
    extra = json.loads(a.sampler)
    if a.max_tokens:
        extra["max_tokens"] = a.max_tokens
    extra["chat_template_kwargs"] = {"enable_thinking": bool(a.enable_thinking)}
    fams = {}
    for f in sorted(Path(a.conv).glob(f"*.{a.split}.conv.jsonl")):
        fam = f.name.split(".")[0]
        rows = []
        for line in open(f):
            r = json.loads(line)
            msgs = r["messages"]
            for c in cuts_of(msgs, modes, rng):
                body = {"messages": [clean(m) for m in msgs[:c]], **extra}
                if r.get("tools"):
                    body["tools"] = r["tools"]
                rid = f"{r['id']}@{c}"
                rows.append({"id": f"{fam}/{hashlib.sha1(rid.encode()).hexdigest()[:12]}", "category": fam,
                             "source": rid, "body": body})
        fams[fam] = rows
    total = sum(len(v) for v in fams.values())
    keep = []
    for fam, rows in fams.items():
        n = len(rows) if not a.target else max(1, round(a.target * len(rows) / total))
        rng.shuffle(rows)
        keep += rows[:n]
    rng.shuffle(keep)
    with open(out, "w") as w:
        for r in keep:
            w.write(json.dumps(r) + "\n")
    stats = {"available": {k: len(v) for k, v in fams.items()}, "kept": dict(Counter(r["category"] for r in keep)),
             "total_kept": len(keep), "args": vars(a)}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print("ONPOLICY_PROMPTS", json.dumps(stats["kept"]), "total", len(keep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
