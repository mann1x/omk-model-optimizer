# SPDX-License-Identifier: Apache-2.0
"""GRPO reward against looping (R1 with guards; bm-898 plan_bm898_grpo_26b_gpu1.md in backup_models).

A completion continues a prefix from ``omk_qad.grpo_prefixes``: an ``onset`` prefix ends inside the thinking channel
just before the first repeat of a captured loop; a ``turn`` prefix ends at the turn opening.

  loop       automaticum's detector library (``automaticum detect -json -sdk 4.100.316``: the guard's rules of the SDK
             the policy is served with, block-cycle included) on the prefix's reasoning + the completion's reasoning;
             see loop_matches for what counts as the continuation's loop.
  malformed  thinking not closed, a tool call opened and not closed, a tool call to a tool the request does not
             offer, or no end of turn: a completion cut by the length cap is malformed (a loop that never closes)
  reward     0 on loop or malformed; else 1, +0.2 for a tool call naming an offered tool with its required arguments,
             and 0.2 instead of 1 when the turn gives a final answer where the original run went on with tool calls
             (the guard against learning to stop instead of to work)

  python -m omk_qad.grpo_reward selftest --prefixes P.jsonl --capture C --loop-spans S --model M --n 200
"""
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .rollouts import code_like

THOUGHT_OPEN, THOUGHT_CLOSE = "<|channel>thought\n", "<channel|>"
CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"
TURN_END = "<turn|>"
ALWAYS = {"short_unit_repeat", "repetition_guard"}
DETECT = os.environ.get("AUTOMATICUM_BIN", "/mnt/sdc/automaticum/bin/automaticum")
SDK_RULES = os.environ.get("GRPO_REWARD_SDK", "4.100.316")  # empty -> 4.100.250 rules: NO block-cycle
SCRATCH = os.environ.get("GRPO_REWARD_SCRATCH", "/mnt/sdc/omk-model-optimizer/runs/grpo26b/reward_scratch")
CALL_RX = re.compile(r"call:([\w.-]+)\{(.*)\}\s*$", re.DOTALL)


def detect(text: str) -> list:
    """Run automaticum's detector library on one text; [] when nothing fires."""
    if not text.strip():
        return []
    Path(SCRATCH).mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=SCRATCH, delete=False) as f:
        f.write(text)
        p = f.name
    try:
        out = subprocess.run([DETECT, "detect", "-json", "-sdk", SDK_RULES, p],
                             capture_output=True, text=True, timeout=60).stdout
        return json.loads(out[out.index("["):]) if "[" in out else []
    finally:
        os.unlink(p)


def prefix_reasoning(prompt: str) -> str:
    """The reasoning the prefix already holds (an onset prefix ends inside the thinking channel)."""
    i = prompt.rfind(THOUGHT_OPEN)
    if i < 0 or prompt.rfind(THOUGHT_CLOSE) > i:
        return ""
    return prompt[i + len(THOUGHT_OPEN):]


def split_completion(prompt: str, completion: str) -> dict:
    """Split a completion into reasoning / after-thinking parts, and whether the thinking channel was closed."""
    in_thought = bool(prefix_reasoning(prompt)) or prompt.endswith(THOUGHT_OPEN)
    text = completion
    if not in_thought and text.lstrip().startswith(THOUGHT_OPEN):
        text, in_thought = text.lstrip()[len(THOUGHT_OPEN):], True
    if in_thought:
        k = text.find(THOUGHT_CLOSE)
        if k < 0:
            return {"reasoning": text, "rest": "", "closed": False}
        return {"reasoning": text[:k], "rest": text[k + len(THOUGHT_CLOSE):], "closed": True}
    return {"reasoning": "", "rest": text, "closed": True}


CODE_REPEATS_IN_CONT = 4   # a code line written this many times inside one continuation is a redraft loop


def loop_matches(pre: str, cont: str) -> list:
    """Loops the continuation made, by automaticum's detector library read with the SDK guard's rules.

    reasoning_loop (the guard: line cycles, block cycles, low uniqueness) counts when it FIRES inside the continuation
    (its offset is past the prefix; its unit is a " / "-joined block, not a substring). The other detectors count when
    their unit occurs in the continuation; a code-like sentence repeat only when the continuation itself writes it
    CODE_REPEATS_IN_CONT times (repeated code lines are not a reasoning loop: the known false positive).
    """
    out = []
    for m in detect(pre + cont):
        unit = (m.get("unit") or "").strip()
        det = m["detector"]
        if det == "reasoning_loop":
            ok = (m.get("offset") or 0) > len(pre)
        elif not unit or unit not in cont:
            ok = False  # the repeat is all in the prefix: not the continuation's doing
        elif det in ALWAYS:
            ok = True
        else:
            ok = det == "sentence_repeat" and (not code_like(unit) or cont.count(unit) >= CODE_REPEATS_IN_CONT)
        if ok:
            out.append({"detector": det, "kind": m.get("kind"), "count": m.get("count"), "unit": unit[:120]})
    return out


def tool_calls(rest: str) -> tuple[list, bool]:
    """The tool calls of the after-thinking text, and whether every one was closed."""
    calls, ok, i = [], True, 0
    while (a := rest.find(CALL_OPEN, i)) >= 0:
        b = rest.find(CALL_CLOSE, a)
        if b < 0:
            return calls, False
        calls.append(rest[a + len(CALL_OPEN):b].strip())
        i = b + len(CALL_CLOSE)
    return calls, ok


def call_valid(call: str, tools: list) -> bool:
    """A call names an offered tool and carries its required arguments."""
    m = CALL_RX.match(call)
    if not m:
        return False
    spec = next((t for t in tools if t["name"] == m.group(1)), None)
    if spec is None:
        return False
    req = (spec.get("parameters") or {}).get("required") or []
    return all(re.search(rf"(^|[{{,\s]){re.escape(k)}:", m.group(2)) for k in req)


def score(row: dict, completion: str) -> dict:
    """Reward and diagnosis of one completion."""
    sp = split_completion(row["prompt"], completion)
    loops = loop_matches(prefix_reasoning(row["prompt"]), sp["reasoning"]) if sp["reasoning"] else []
    calls, calls_closed = tool_calls(sp["rest"])
    tools = row.get("tools") or []
    why = []
    if not sp["closed"]:
        why.append("thinking_not_closed")
    if not calls_closed:
        why.append("tool_call_not_closed")
    if sp["closed"] and TURN_END not in sp["rest"] and not calls:
        why.append("no_turn_end")
    valid = [call_valid(c, tools) for c in calls]
    if calls and not any(valid):
        why.append("no_valid_tool_call")
    if loops or why:
        r = 0.0
    elif not calls and row.get("orig_end") == "tool":
        r = 0.2
    else:
        r = 1.0 + (0.2 if calls and all(valid) else 0.0)
    return {"reward": r, "loop": bool(loops), "loops": loops, "malformed": why, "calls": len(calls),
            "final": not calls}


def make_reward(workers: int = 16):
    """TRL reward function: dataset columns arrive as kwargs, one list per column."""
    def reward(prompts, completions, **kw):
        rows = [{"prompt": p, **{k: v[i] for k, v in kw.items() if isinstance(v, list) and len(v) == len(prompts)}}
                for i, p in enumerate(prompts)]
        comp = [c if isinstance(c, str) else c[0]["content"] for c in completions]
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda rc: score(*rc), zip(rows, comp)))
        reward.last = res
        return [r["reward"] for r in res]
    reward.__name__ = "loop_reward"
    reward.last = []
    return reward


def selftest(a) -> int:
    """Detector gate: known loop spans must be flagged, clean captured turns must score >= 1."""
    import random

    from transformers import AutoTokenizer

    from .rollouts import _norm, parse_response, read_capture, render_captured
    tok = AutoTokenizer.from_pretrained(a.model)
    rng = random.Random(0)
    loops, cleans = [], []
    for rid, req, resp, spans in read_capture(Path(a.capture), Path(a.loop_spans)):
        body = req.get("body", req)
        rs = [s for s in spans if s["field"] == "reasoning_content"]
        m, _ = parse_response((resp or {}).get("body") or "")
        reasoning = (m or {}).get("reasoning_content") or ""
        if rs and reasoning:
            s0, s1 = min(s["start"] for s in rs), max(s["end"] for s in rs)
            loops.append((reasoning[:s0], reasoning[s0:s1]))
        elif not spans and resp:
            got = render_captured(tok, body, resp, [], {"enable_thinking": True})
            if not isinstance(got, str):
                p = tok.apply_chat_template(_norm(body["messages"]), tools=body.get("tools"), tokenize=False,
                                            add_generation_prompt=True, enable_thinking=True)
                if got[0].startswith(p):
                    tools = [{"name": t["function"]["name"], "parameters": t["function"].get("parameters")}
                             for t in body.get("tools") or [] if "function" in t]
                    cleans.append(({"prompt": p, "tools": tools,
                                    "orig_end": "tool" if m.get("tool_calls") else "final"}, got[0][len(p):]))
    rng.shuffle(loops)
    rng.shuffle(cleans)
    loops, cleans = loops[:a.n], cleans[:a.n]
    with ThreadPoolExecutor(16) as ex:
        lf = list(ex.map(lambda pc: bool(loop_matches(*pc)), loops))
        cs = list(ex.map(lambda rc: score(*rc), cleans))
    lr = sum(lf) / max(len(lf), 1)
    cr = sum(1 for r in cs if r["reward"] >= 1.0) / max(len(cs), 1)
    fails = {}
    for r in cs:
        for w in r["malformed"] + (["loop"] if r["loop"] else []):
            fails[w] = fails.get(w, 0) + 1
    ok = lr >= 0.95 and cr >= 0.95
    print(json.dumps({"GRPO_REWARD_SELFTEST": "PASS" if ok else "FAIL", "loops_flagged": f"{sum(lf)}/{len(lf)}",
                      "clean_ge1": f"{sum(1 for r in cs if r['reward'] >= 1.0)}/{len(cs)}", "clean_fail_reasons": fails,
                      "clean_loop_examples": [r["loops"] for r in cs if r["loop"]][:5]}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="omk_qad.grpo_reward")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--capture", required=True)
    s.add_argument("--loop-spans", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--n", type=int, default=200)
    raise SystemExit(selftest(ap.parse_args()))
