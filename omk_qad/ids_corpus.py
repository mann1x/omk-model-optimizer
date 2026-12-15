# SPDX-License-Identifier: Apache-2.0
"""On-policy corpus from EXACT token ids (``replay generate --extra-body '{"return_token_ids": true}'`` on vLLM).

A server that renders with its own chat encoding (Qwen4: ``tokenizer_mode=qwen4``, not the Jinja template) is not
reproduced by re-rendering the captured text; the response's ``prompt_token_ids`` and ``choices[0].token_ids`` are
what the model saw and wrote. This reads capture dirs and writes one sequence per answered prompt plus the numbers a
corpus card needs.

  python -m omk_qad.ids_corpus --part NAME=CAPTURE_DIR=PROMPTS.jsonl [--part ...] --out DIR

Writes ``DIR/seqs.<NAME>.jsonl`` (``{id, part, category, finish, prompt_ids, gen_ids}``), ``DIR/card.json`` (per part
and category: rows, finish reasons, prompt / generated tokens, generated tokens by class thinking / answer / tool
call, empty thinking, capped turns, turns without the end token, image tokens) and ``DIR/suspects.jsonl`` (turns with
repeated long n-grams inside the thinking or inside the answer: read them, a count is not a verdict). Token classes
come from the ids: a prompt that ends on ``--think-open`` starts the turn in thinking until ``--think-close``;
``--call-open`` .. ``--call-close`` is a tool call.
Defaults are the Qwen3.5 / Qwen4 vocabulary.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def repeat_share(ids: list[int], n: int) -> float:
    """Share of the n-grams of ``ids`` that occurred before (0 when shorter than 2n)."""
    if len(ids) < 2 * n:
        return 0.0
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def classes(prompt_ids: list[int], gen_ids: list[int], a) -> Counter:
    """Generated tokens by class (thinking, answer, tool, end)."""
    c = Counter()
    state = "thinking" if prompt_ids and prompt_ids[-1] == a.think_open else "answer"
    for t in gen_ids:
        if t == a.end:
            c["end"] += 1
        elif t == a.think_open:
            state = "thinking"
            c["thinking"] += 1
        elif t == a.think_close:
            c["thinking"] += 1
            state = "answer"
        elif t == a.call_open:
            state = "tool"
            c["tool"] += 1
        elif t == a.call_close:
            c["tool"] += 1
            state = "answer"
        else:
            c[state] += 1
    return c


def segments(thinks: bool, gen_ids: list[int], a) -> tuple[list[int], list[int], list[list[int]]]:
    """Generated tokens as (thinking, answer outside tool calls, [tokens of each tool call])."""
    th, an, tools = [], [], []
    state = "thinking" if thinks else "answer"
    for t in gen_ids:
        if t == a.end:
            continue
        if t in (a.think_open, a.think_close):
            state = "thinking" if t == a.think_open else "answer"
        elif t == a.call_open:
            state = "tool"
            tools.append([])
        elif t == a.call_close:
            state = "answer"
        else:
            (th if state == "thinking" else an if state == "answer" else tools[-1]).append(t)
    return th, an, tools


def loop_suspect(thinks: bool, gen_ids: list[int], a) -> dict | None:
    """A record when a turn repeats itself, else None.

    Measured inside the thinking, inside the answer and inside each tool call, never across: an answer restating a
    draft from the thinking is not a loop, and an edit call that carries the old text next to the new one repeats
    by design (so a tool call needs ``suspect_tool_r50``, a block written about three times over).
    """
    th, an, tools = segments(thinks, gen_ids, a)
    r20 = {"thinking": repeat_share(th, 20), "answer": repeat_share(an, 20)}
    r50 = {"thinking": repeat_share(th, 50), "answer": repeat_share(an, 50)}
    rt = max((repeat_share(t, 50) for t in tools), default=0.0)
    where = [k for k in ("thinking", "answer") if r50[k] >= a.suspect_r50 or r20[k] >= a.suspect_r20]
    if rt >= getattr(a, "suspect_tool_r50", 0.6):
        where.append("tool")
    if not where:
        return None
    return {"where": "+".join(where), "repeat20": round(max(r20.values()), 4), "repeat50": round(max(r50.values()), 4),
            "tool_repeat50": round(rt, 4)}


def read_part(name: str, cap: Path, prompts: Path, out: Path, a, suspects) -> dict:
    """One capture dir -> ``seqs.<name>.jsonl``; returns its card block."""
    want = {}
    for ln in prompts.open():
        if ln.strip():
            r = json.loads(ln)
            want[r["id"]] = r.get("category") or r["id"].split("/")[0]
    by_cat: dict[str, Counter] = {}
    seen = set()
    with open(out / f"seqs.{name}.jsonl.tmp", "w") as w:
        for rid in sorted(want):
            c = by_cat.setdefault(want[rid], Counter())
            c["rows"] += 1
            rf = cap / f"{rid}.response.json"
            if not rf.is_file():
                c["missing"] += 1
                continue
            rec = json.loads(rf.read_text())
            if not rec.get("complete") or rec.get("status") != 200:
                c["error"] += 1
                continue
            body = json.loads(rec["body"])
            ch = body["choices"][0]
            p, g, fin = body.get("prompt_token_ids"), ch.get("token_ids"), ch.get("finish_reason")
            if not p or g is None or len(g) != body.get("usage", {}).get("completion_tokens"):
                c["no_ids"] += 1
                continue
            seen.add(rid)
            c["answered"] += 1
            c[f"finish:{fin}"] += 1
            c["prompt_tokens"] += len(p)
            c["gen_tokens"] += len(g)
            c["image_tokens"] += sum(1 for t in p if t == a.image)
            k = classes(p, g, a)
            for key in ("thinking", "answer", "tool", "end"):
                c[f"gen_{key}"] += k[key]
            thinks = p[-1] == a.think_open
            c["thinking_open"] += thinks
            c["empty_thinking"] += thinks and k["thinking"] <= 1
            c["tool_call_turns"] += bool(ch["message"].get("tool_calls"))
            c["capped"] += fin == "length"
            c["no_end_token"] += fin in ("stop", "tool_calls") and (not g or g[-1] != a.end)
            sus = loop_suspect(thinks, g, a)
            if sus is not None:
                c["suspects"] += 1
                suspects.write(json.dumps({"part": name, "id": rid, "category": want[rid], "finish": fin,
                                           "gen_tokens": len(g), **sus}) + "\n")
            w.write(json.dumps({"id": rid, "part": name, "category": want[rid], "finish": fin, "prompt_ids": p,
                                "gen_ids": g}) + "\n")
    (out / f"seqs.{name}.jsonl.tmp").replace(out / f"seqs.{name}.jsonl")
    have = sum(1 for rid in want if (cap / f"{rid}.response.json").is_file())
    extra = sum(1 for _ in cap.rglob("*.response.json")) - have
    total = Counter()
    for c in by_cat.values():
        total.update(c)
    return {"capture": str(cap), "prompts": str(prompts), "responses_not_in_prompts": extra,
            "total": dict(total), "by_category": {k: dict(v) for k, v in sorted(by_cat.items())}}


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="omk_qad.ids_corpus")
    ap.add_argument("--part", action="append", required=True, metavar="NAME=CAPTURE_DIR=PROMPTS")
    ap.add_argument("--out", required=True)
    ap.add_argument("--think-open", type=int, default=248068)
    ap.add_argument("--think-close", type=int, default=248069)
    ap.add_argument("--call-open", type=int, default=248058)
    ap.add_argument("--call-close", type=int, default=248059)
    ap.add_argument("--end", type=int, default=248046)
    ap.add_argument("--image", type=int, default=248056)
    ap.add_argument("--suspect-r20", type=float, default=0.30)
    ap.add_argument("--suspect-r50", type=float, default=0.10)
    ap.add_argument("--suspect-tool-r50", type=float, default=0.60)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    card = {"args": vars(a), "parts": {}}
    with open(out / "suspects.jsonl.tmp", "w") as sus:
        for spec in a.part:
            name, cap, prompts = spec.split("=", 2)
            card["parts"][name] = read_part(name, Path(cap), Path(prompts), out, a, sus)
            t = card["parts"][name]["total"]
            print(f"IDS_PART {name} rows {t.get('rows', 0)} answered {t.get('answered', 0)} "
                  f"missing {t.get('missing', 0)} error {t.get('error', 0)} no_ids {t.get('no_ids', 0)} "
                  f"gen_tokens {t.get('gen_tokens', 0)} capped {t.get('capped', 0)} "
                  f"suspects {t.get('suspects', 0)}", flush=True)
    (out / "suspects.jsonl.tmp").replace(out / "suspects.jsonl")
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print("IDS_DONE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
