# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""CPU tests of the rollout -> token-role builder (omk_qad.rollouts) on the Gemma-4 tokenizer + template."""

import json
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from omk_qad.rollouts import (
    ANCHOR,
    IGNORE,
    LEAD,
    LOOP,
    TEACHER,
    build,
    render_segment,
    segment_ends,
    token_roles,
    windows,
)

_DEFAULT_WORK = "/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/omk_qad_work/pytest"
WORK = Path(os.environ.get("OMK_QAD_WORK", _DEFAULT_WORK)) / "recovery"
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
    "required": ["path", "content"]}}}]
CODE = "function f(x){\n  return x+1;\n}"
CONV = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Fix game.js"},
    {"role": "assistant", "reasoning_content": "I should look. I should look. I should look.", "content": "",
     "loop_spans": [{"field": "reasoning_content", "start": 15, "end": 43}],
     "tool_calls": [{"id": "c1", "type": "function", "function": {
         "name": "write_file", "arguments": json.dumps({"path": "game.js", "content": CODE})}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "write_file", "content": "ok"},
    {"role": "assistant", "reasoning_content": "Done.", "content": "Here:\n```js\nx=1\n```\nFixed it."},
    {"role": "user", "content": "thanks, now add tests"},
    {"role": "assistant", "reasoning_content": "Adding tests.", "content": "Sure."},
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from omk_qad.tiny import make_tiny

    d = WORK / "tiny_g4_s0"
    if not (d / "config.json").exists():
        make_tiny("gemma4_moe", d, seed=0)
    return AutoTokenizer.from_pretrained(d)


def test_score_reasoning_cap_keeps_the_first_n_thought_tokens(tok):
    """sft7c --score-reasoning-cap N: only a thought's first N tokens stay scored; the rest is unscored context."""
    from omk_qad import rollouts

    conv = json.loads(json.dumps(CONV))
    long_thought = " ".join(f"step{k} checks the file." for k in range(40))
    conv[-1]["reasoning_content"] = long_thought
    rows = [{"id": "c", "messages": conv, "tools": TOOLS}]
    full, st0 = build(tok, rows, seq=4096, stride=2048)
    try:
        rollouts.REASONING_CAP.update(n=8, tok=tok)
        cut, st = build(tok, rows, seq=4096, stride=2048)
    finally:
        rollouts.REASONING_CAP.update(n=0, tok=None)
    assert "reasoning_capped_turns" not in st0 and st["reasoning_capped_turns"] >= 1
    assert st["reasoning_capped_tokens"] > 0
    assert [w["ids"] for w in cut] == [w["ids"] for w in full]  # the text is unchanged, only roles move
    n_full = sum(r != IGNORE for w in full for r in w["role"])
    n_cut = sum(r != IGNORE for w in cut for r in w["role"])
    assert n_full - n_cut >= st["reasoning_capped_tokens"] - 2, (n_full, n_cut, st)
    text = tok.decode([t for w in cut for t, r in zip(w["ids"], w["role"], strict=True) if r != IGNORE])
    assert "step0 checks" in text and "step39 checks" not in text and "Sure." in text  # the answer stays scored


def test_merged_turn_without_reasoning_after_a_tool_response_is_scored(tok):
    """sft7b: a no-reasoning turn after a tool response, merged by the render, is scored in the segment render."""
    conv = json.loads(json.dumps(CONV))
    conv[2]["content"] = "Writing it."  # text AND a tool call: the served prompt closes the model turn
    conv[4] = {"role": "assistant", "content": "Fixed it."}  # after the tool response, no reasoning_content
    out, st = build(tok, [{"id": "m", "messages": conv, "tools": TOOLS}], seq=4096, stride=2048)
    assert st["refused_not_prefix"] == 0 and st.get("merged_no_reasoning") == 1 and out, st
    text = tok.decode([t for w in out for t, r in zip(w["ids"], w["role"], strict=True) if r != IGNORE])
    assert "Fixed it." in text


def _spans(tok, text, roles):
    ids, r = token_roles(tok, text, roles)
    out, cur, buf = [], None, []
    for i, q in zip(ids, r, strict=True):
        if q != cur and buf:
            out.append((cur, tok.decode(buf)))
            buf = []
        cur = q
        buf.append(i)
    out.append((cur, tok.decode(buf)))
    return out


def test_segments_split_at_later_user_messages():
    from omk_qad.rollouts import _norm

    assert segment_ends(_norm(CONV)) == [5, 7]
    assert segment_ends(_norm(CONV[:5])) == [5]


def test_text_parts_join_with_a_newline_like_the_server():
    from omk_qad.rollouts import _norm

    m = {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
    assert _norm([m])[0]["content"] == "a\nb"
    img = {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {}}]}
    assert _norm([img])[0]["content"] == img["content"]  # not text-only: left to the template


def test_sdk_editor_new_text_is_anchored(tok):
    from omk_qad.rollouts import _norm

    tools = [{"type": "function", "function": {"name": "editor", "description": "Edit a file", "parameters": {
        "type": "object", "properties": {"file_path": {"type": "string"}, "new_text": {"type": "string"}},
        "required": ["file_path", "new_text"]}}}]
    conv = [CONV[0], CONV[1], {"role": "assistant", "reasoning_content": "Edit it.", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {
            "name": "editor", "arguments": json.dumps({"file_path": "game.js", "new_text": CODE})}}]}]
    text, roles = render_segment(tok, _norm(conv), tools, 3)
    assert CODE in "".join(s for r, s in _spans(tok, text, roles) if r == ANCHOR)


def test_roles_of_a_gemma4_agentic_turn(tok):
    from omk_qad.rollouts import _norm

    text, roles = render_segment(tok, _norm(CONV), TOOLS, 5)
    sp = _spans(tok, text, roles)
    by = {q: "".join(s for r, s in sp if r == q) for q in (IGNORE, TEACHER, ANCHOR, LOOP)}
    assert CODE in by[ANCHOR] and "x=1" in by[ANCHOR]
    assert "<|tool_response>" in by[TEACHER] and "<tool_call|>" in by[TEACHER] and by[TEACHER].endswith("<turn|>")
    assert "response:write_file" in by[IGNORE] and "Fix game.js" in by[IGNORE]  # injected / prompt: not trained
    assert by[LOOP].strip().startswith("I should look") and "I should look." in by[TEACHER]  # first one is not loop
    assert "```" in by[TEACHER] and "```" not in by[ANCHOR]  # fences are prose, their inside is code
    assert sp[-1] == (IGNORE, "\n")  # the template newline after <turn|> is not generated
    assert any(q0 == IGNORE and s0.endswith("<tool_response|><|channel>thought\n") and q1 == TEACHER
               and s1.startswith("Done.") for (q0, s0), (q1, s1) in pairwise(sp))  # server's gen prompt: unscored


def test_earlier_segment_turns_are_context_only(tok):
    from omk_qad.rollouts import _norm

    text, roles = render_segment(tok, _norm(CONV), TOOLS, 7)
    sp = _spans(tok, text, roles)
    scored = "".join(s for r, s in sp if r != IGNORE)
    assert "Adding tests." in scored and "Fixed it" not in scored and CODE not in scored
    assert "I should look" not in text  # the template dropped turn-2 reasoning: the context the model really saw


def test_windows_score_each_token_once_with_context():
    rng = np.random.default_rng(0)
    n, seq, stride = 1000, 128, 48
    ids = list(range(n))
    roles = rng.integers(0, 4, n).astype(np.int8)
    roles[:40] = 0
    seen = np.zeros(n, int)
    for x, r in windows(ids, roles, seq, stride, pad=-1):
        assert len(x) == seq == len(r)
        w0 = x[0]
        for k in np.nonzero(r)[0]:
            t = w0 + int(k)
            seen[t] += 1
            assert roles[t] == r[k]
            assert k >= seq - stride or w0 == 0  # at least seq - stride tokens of context, or the whole prefix
    assert (seen[roles > 0] == 1).all() and (seen[roles == 0] == 0).all()


def test_build_statistics_and_refusal(tok):
    out, st = build(tok, [{"id": "a", "messages": CONV, "tools": TOOLS}], seq=64, stride=32)
    assert st["segments"] == 2 and st["refused_not_prefix"] == 0 and st["code_args_not_found"] == 0
    assert st["loop_spans_not_found"] == 0 and all(st["tokens_by_role"][q] > 0 for q in range(4))
    assert all(len(w["ids"]) == 64 == len(w["role"]) for w in out)
    bad = [dict(m) for m in CONV[:5]]
    bad[2]["loop_spans"] = [{"field": "content", "start": 0, "end": 3}]  # empty field: span cannot be placed
    _, st2 = build(tok, [{"messages": bad, "tools": TOOLS}], seq=64, stride=32)
    assert st2["loop_spans_not_found"] == 1


def test_a_repeated_tool_call_is_loop_with_its_lead_in(tok):
    """A tool_calls span: the whole k-th rendered call is loop (its code too), ``lead`` chars before it lead-in.

    The first call stays teacher/anchor; an index past the turn's calls is counted, not guessed.
    """
    from omk_qad.rollouts import _norm

    call = {"type": "function", "function": {"name": "write_file",
                                             "arguments": json.dumps({"path": "game.js", "content": CODE})}}
    turn = {"role": "assistant", "reasoning_content": "Write it.", "content": "",
            "tool_calls": [{**call, "id": "c1"}, {**call, "id": "c2"}],
            "loop_spans": [{"field": "tool_calls", "index": 1, "lead": 12}]}
    text, roles = render_segment(tok, _norm([*CONV[:2], turn]), TOOLS, 3)
    sp = _spans(tok, text, roles)
    by = {q: "".join(s for r, s in sp if r == q) for q in (TEACHER, ANCHOR, LOOP, LEAD)}
    assert by[LOOP].startswith("<|tool_call>call:write_file") and by[LOOP].endswith("<tool_call|>")
    assert CODE in by[LOOP] and CODE in by[ANCHOR]  # loop > anchor in the repeat; the first call keeps its code
    assert by[LOOP].count("<|tool_call>") == 1 and "<|tool_call>call:write_file" in by[TEACHER]
    assert [q for q, _ in sp].count(LEAD) == 1 and any(q0 == LEAD and q1 == LOOP for (q0, _), (q1, _) in pairwise(sp))
    st = {"code_args_not_found": 0, "loop_spans_not_found": 0}
    turn["loop_spans"] = [{"field": "tool_calls", "index": 2}]
    _, roles = render_segment(tok, _norm([*CONV[:2], turn]), TOOLS, 3, stats=st)
    assert st["loop_spans_not_found"] == 1 and not (roles == LOOP).any()


def test_stripped_history_one_example_per_turn(tok):
    """opencoti-provider rollouts: earlier reasoning is not re-sent, so each turn is its own example."""
    from omk_qad.rollouts import _norm, render_turns

    items = render_turns(tok, _norm(CONV), TOOLS, "strip")
    assert len(items) == 3  # one per assistant turn
    sp = [_spans(tok, t, r) for t, r in items]
    scored = ["".join(s for q, s in x if q != IGNORE) for x in sp]
    ctx = ["".join(s for q, s in x if q == IGNORE) for x in sp]
    assert "I should look" in scored[0] and "I should look" not in items[1][0]  # no reasoning re-sent in turn 2
    assert CODE in items[1][0] and CODE not in scored[1]  # turn 1's tool call is context of turn 2
    assert "Done." in scored[1] and "Done." not in items[2][0] and "Adding tests." in scored[2]
    assert all("<channel|>" not in c.split("<|turn>model")[-1] for c in ctx[1:])  # no earlier thought re-sent
    assert "<tool_response|><|channel>thought\n" in ctx[1]  # the server's generation prompt is context
    out, st = build(tok, [{"id": "a", "messages": CONV, "tools": TOOLS}], seq=256, stride=128, history="strip")
    assert st["segments"] == 3 and st["refused_not_prefix"] == 0 and len(out) == 3


def test_a_context_only_turn_makes_no_example(tok):
    """``"score": false`` (bm-889 sft2: history written by another model): context for later turns, never trained."""
    from omk_qad.rollouts import _norm, render_turns

    conv = [dict(m) for m in CONV]
    first = next(i for i, m in enumerate(conv) if m["role"] == "assistant")
    conv[first]["score"] = False
    st = {}
    items = render_turns(tok, _norm(conv), TOOLS, "strip", stats=st)
    assert len(items) == 2 and st["context_only_turns"] == 1
    sp = [_spans(tok, t, r) for t, r in items]
    scored = ["".join(s for q, s in x if q != IGNORE) for x in sp]
    assert CODE in items[0][0] and CODE not in scored[0]  # its tool call is still the next turn's context
    assert not any("I should look" in s for s in scored)  # its reasoning is trained nowhere
    assert "Done." in scored[0] and "Adding tests." in scored[1]
    out, bst = build(tok, [{"id": "a", "messages": conv, "tools": TOOLS}], seq=256, stride=128, history="strip")
    assert bst["segments"] == 2 and len(out) == 2


def test_last_inline_history_matches_the_sdk(tok):
    """Cerebriline SDK >= 4.100.260 (ai-sdk.ts): only the newest reasoning is re-sent, as <think>R</think> text."""
    from omk_qad.rollouts import _context_last_inline, _norm, render_turns

    items = render_turns(tok, _norm(CONV), TOOLS, "last-inline")
    assert len(items) == 3
    sp = [_spans(tok, t, r) for t, r in items]
    scored = ["".join(s for q, s in x if q != IGNORE) for x in sp]
    reasoning = "I should look. I should look. I should look."
    assert f"<think>{reasoning}</think>" in items[1][0] and "<think>" not in scored[1]  # turn 1 inlined, context
    assert f"<think>{reasoning}</think>\n" not in items[1][0]  # it had no text: the block alone
    assert "I should look" not in items[2][0]  # older reasoning dropped once a newer one exists
    assert "<think>Done.</think>\nHere:" in items[2][0] and "Adding tests." in scored[2]
    assert "</think><turn|>\n<|channel>thought\n" in items[1][0]  # the server's prompt, closed turn and all
    assert "I should look" in scored[0] and "Done." in scored[1]  # each turn's own reasoning is still trained
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "reasoning_content": "only thinking"},  # emptied by the drop: omitted
            {"role": "assistant", "reasoning_content": " recap ", "content": "Plan.", "pinned_reasoning": True},
            {"role": "assistant", "reasoning_content": " newest ", "content": "ok"}]
    ctx = _context_last_inline(msgs)
    assert [m.get("content") for m in ctx] == ["go", "recap\n\nPlan.", "<think>newest</think>\nok"]
    out, st = build(tok, [{"id": "a", "messages": CONV, "tools": TOOLS}], seq=256, stride=128, history="last-inline")
    assert st["segments"] == 3 and st["refused_not_prefix"] == 0 and len(out) == 3


def _sse(*deltas, finish=None):
    ev = [{"choices": [{"delta": d, "finish_reason": None}]} for d in deltas]
    ev.append({"choices": [{"delta": {}, "finish_reason": finish}]}) if finish else None
    return "".join(f"data: {json.dumps(e)}\n\n" for e in ev) + ("data: [DONE]\n\n" if finish else "")


def _wire(messages):
    """CONV in OpenAI wire form: tool-call arguments as JSON strings, no loop_spans."""
    return [{k: v for k, v in m.items() if k != "loop_spans"} for m in messages]


def _capture(tmp_path, reqs):
    d = tmp_path / "cap" / "sess_1"
    d.mkdir(parents=True)
    for n, (body, resp) in enumerate(reqs):
        stem = d / f"2026-10-23T17-00-00-000Z-{n:04d}"
        (stem.with_suffix(".json")).write_text(json.dumps({"at": "t", "url": "u", "method": "POST", "body": body}))
        if resp is not None:
            (stem.parent / (stem.name + ".response.json")).write_text(json.dumps(resp))
    return tmp_path / "cap"


def test_request_capture(tok, tmp_path):
    """SDK capture: the body is the context, the response the scored turn; a cut turn stops at its last char."""
    from omk_qad.rollouts import _norm, build_capture, parse_response, read_capture, render_captured

    kw = {"enable_thinking": True}
    body = {"model": "g", "messages": _wire(CONV[:4]), "tools": TOOLS, "stream": True}
    done = {"status": 200, "complete": True,
            "body": _sse({"reasoning_content": "Do"}, {"reasoning_content": "ne.\n"}, {"content": "Fixed it."},
                         finish="stop")}  # llama-server keeps the model's own '\n' before <channel|>
    call = {"status": 200, "complete": True, "body": _sse(
        {"tool_calls": [{"index": 0, "id": "c9",
                         "function": {"name": "write_file", "arguments": '{"path": "a.js", '}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"content": "let a = 1;"}'}}]}, finish="tool_calls")}
    loop = "Hmm. Hmm. Hmm. Hmm."
    cut = {"status": 200, "complete": False, "error": "cancelled by the reader",
           "body": _sse({"reasoning_content": "Let me think. "}, {"reasoning_content": loop})}
    m, fin = parse_response(call["body"])
    assert fin == "tool_calls"
    assert m["tool_calls"][0]["function"]["arguments"] == '{"path": "a.js", "content": "let a = 1;"}'
    root = _capture(tmp_path, [(body, done), (body, call), (body, cut), (body, None)])
    rid = sorted(str(f.relative_to(root)) for f in root.glob("**/*.json") if "response" not in f.name)[2]
    spans = tmp_path / "spans.jsonl"
    spans.write_text(json.dumps({"request": rid, "field": "reasoning", "start": 14, "end": 14 + len(loop),
                                 "source": "guard"}))  # automaticum's export names (D106)
    items = list(read_capture(root, spans))
    assert [len(x[3]) for x in items] == [0, 0, 1, 0] and items[3][2] is None
    assert items[2][3] == [{"field": "reasoning_content", "start": 14, "end": 14 + len(loop), "source": "guard",
                            "lead": 0}]

    st0 = {}
    text, roles = render_captured(tok, body, done, [], kw, stats=st0)
    sp = _spans(tok, text, roles)
    scored = "".join(s for q, s in sp if q != IGNORE)
    assert scored.startswith("Done.") and scored.endswith("Fixed it.<turn|>")  # gen prompt is context
    # bm-898 2026-11-30: the template adds '\n' before <channel|> itself -> exactly the generated newline, not two
    assert "Done.\n<channel|>" in text and "Done.\n\n<channel|>" not in text
    assert st0["generated_fixed"] == {"reasoning_newline": 1}
    no_nl = {**done, "body": _sse({"reasoning_content": "Done."}, {"content": "Fixed it."}, finish="stop")}
    text2, _ = render_captured(tok, body, no_nl, [], kw)  # the model closed right after its text: no '\n' scored
    assert "Done.<channel|>" in text2 and "Done.\n<channel|>" not in text2
    assert "<tool_response|><|channel>thought\n" in "".join(s for q, s in sp if q == IGNORE)
    from omk_qad import rollouts as R

    st1 = {}
    R.TOOL_KEYS["mode"] = "context"
    try:
        text, roles = render_captured(tok, body, call, [], kw, stats=st1)
    finally:
        R.TOOL_KEYS["mode"] = "train"
    st2 = {}
    t_train, r_train = render_captured(tok, body, call, [], kw, stats=st2)
    assert t_train == text and r_train[t_train.index("path:", int((r_train > 0).argmax()))] > 0  # default: keys scored
    # bm-898 2026-11-30: generated {"path", "content"}; the template's dictsort would score content before path
    g = t_train[int((r_train > 0).argmax()):]
    assert 0 <= g.index("path:") < g.index("content:") and st2["generated_fixed"] == {"arg_order": 1}
    sp = _spans(tok, text, roles)
    by = {q: "".join(s for r, s in sp if r == q) for q in (TEACHER, ANCHOR)}
    # --tool-keys context: key names are context, values scored (captures whose key order is not the generated one)
    g0 = int((roles > 0).argmax())
    for key in ("path:", "content:"):
        at = text.index(key, g0)
        assert (roles[at:at + len(key)] == 0).all()
    assert roles[text.index("a.js", g0)] > 0 and st1["tool_arg_keys_context"] == 2
    assert "let a = 1;" in by[ANCHOR] and by[TEACHER].endswith("<|tool_response>")
    assert "<tool_response|><|channel>thought\n<channel|><|tool_call>" in text  # empty thought: closed at once
    assert by[TEACHER].startswith("<channel|><|tool_call>")  # the close tag is generated, so scored
    text, roles = render_captured(tok, body, cut, items[2][3], kw)
    sp = _spans(tok, text, roles)
    assert [q for q, _ in sp if q != IGNORE] == [TEACHER, LOOP] and sp[-2][1].strip() == loop.strip()
    assert "<channel|>" in sp[-1][1] and sp[-1][0] == IGNORE  # the closure after the cut is never scored

    def ok(b):
        return tok.apply_chat_template(_norm(b["messages"]), tools=b["tools"], add_generation_prompt=True,
                                       tokenize=False, **kw).removeprefix(tok.bos_token)

    assert isinstance(render_captured(tok, body, done, [], kw, verify=ok), tuple)
    assert render_captured(tok, body, done, [], kw, verify=lambda b: "x") == "server_mismatch"
    assert render_captured(tok, body, {**done, "status": 500}, [], kw) == "bad_status"
    out, st = build_capture(tok, read_capture(root, spans), 256, 128, kw)
    assert st["requests"] == 4 and st["examples"] == 3 and st["cut"] == 1 and st["refused"] == {"no_response": 1}
    assert st["tokens_by_role"][LOOP] > 0 and st["tokens_by_role"][ANCHOR] > 0


def test_code_detector_spans_are_dropped_and_d117_calls_are_read(tok, tmp_path):
    """--loop-drop-code-detector: a detector repeat in code is dropped (guard and prose kept); D117 call fields."""
    from omk_qad.rollouts import code_like, in_fence, read_capture, render_captured

    assert code_like("    x = 1\n    y = 2") and code_like("```js\nx\n```") and not code_like("I should look.")
    assert in_fence("a\n```py\nx = 1\n```\nb", 9, 14) and not in_fence("a\n```py\nx = 1\n```\nb", 0, 1)
    assert in_fence("Plan.\n```py\nx = 1\n", 13, 18)  # a fence still open at the end of the field
    draft = "```js\nlet a = 1;\n```\n"
    reason = "Plan. Plan. " + draft + draft
    call = {"index": 0, "id": "c1", "function": {"name": "write_file", "arguments": '{"path": "a.js", "content": "x"}'}}
    resp = {"status": 200, "complete": True, "body": _sse({"reasoning_content": reason},
                                                          {"tool_calls": [call]}, {"tool_calls": [{**call, "index": 1,
                                                                                                   "id": "c2"}]},
                                                          finish="tool_calls")}
    body = {"model": "g", "messages": _wire(CONV[:2]), "tools": TOOLS, "stream": True}
    root = _capture(tmp_path, [(body, resp)])
    rid = next(str(f.relative_to(root)) for f in root.glob("**/*.json") if "response" not in f.name)
    d2 = len("Plan. Plan. ") + len(draft)
    rows = [{"request": rid, "field": "reasoning", "start": 6, "end": 11, "source": "detector"},  # prose: kept
            {"request": rid, "field": "reasoning", "start": d2, "end": d2 + len(draft), "source": "detector"},
            {"request": rid, "field": "reasoning", "start": d2 + 6, "end": d2 + 16, "source": "guard"},  # kept
            {"request": rid, "field": "tool_calls[1].function.arguments", "start": 0, "end": 33,
             "source": "detector", "detail": "repeated_tool_call"}]
    spans = tmp_path / "spans.jsonl"
    spans.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (_, _, _, got), = read_capture(root, spans, drop_code=True)
    assert [g.get("drop_code", False) for g in got] == [True, True, False, False]
    assert got[3]["field"] == "tool_calls" and got[3]["index"] == 1 and "start" not in got[3]
    from omk_qad import rollouts as R

    st = {"code_args_not_found": 0, "loop_spans_not_found": 0}
    R.TOOL_KEYS["mode"] = "context"
    try:
        text, roles = render_captured(tok, body, resp, got, {"enable_thinking": True}, stats=st)
    finally:
        R.TOOL_KEYS["mode"] = "train"
    sp = _spans(tok, text, roles)
    loop = [s for q, s in sp if q == LOOP]
    assert st.get("loop_spans_code_dropped") == 1 and st["loop_spans_not_found"] == 0
    assert any(x.strip() == "Plan." for x in loop) and any("let a = 1" in x for x in loop)  # prose + guard
    # the repeated call is loop-scored around its key names, which are context (bm-898 2026-11-30 keys as context)
    assert any(x.startswith("<|tool_call>") for x in loop) and len(loop) == 5
    assert not any("content:" in x or "path:" in x for x in loop)
    (_, _, _, kept), = read_capture(root, spans)  # without the flag nothing is marked
    assert not any("drop_code" in g for g in kept)


def test_pack_shares_windows_and_keeps_roles():
    """--pack: short examples go back to back in one window, roles kept in place, the rest padding (role 0)."""
    from omk_qad.rollouts import Packer

    p = Packer(10, pad=0)
    assert p.add("a", [1, 2, 3, 4], np.array([0, 1, 1, 0], np.int8)) == []
    assert p.add("b", [5, 6, 7], np.array([0, 3, 2], np.int8)) == []
    (name, ids, r), = p.add("c", [8, 9, 10, 11], np.array([0, 1, 1, 1], np.int8))  # does not fit: closes a+b
    assert name == "a+b" and ids == [1, 2, 3, 4, 5, 6, 7, 0, 0, 0]
    assert r.tolist() == [0, 1, 1, 0, 0, 3, 2, 0, 0, 0]
    (name, ids, r), = p.flush()
    assert name == "c" and ids[:4] == [8, 9, 10, 11] and len(ids) == 10 and r[4:].tolist() == [0] * 6
    assert p.flush() == []


def test_conversations_pack_like_captures(tok):
    """--in --pack: short segments share a window with every role kept; the unpacked build scores the same tokens."""
    rows = [{"id": i, "messages": CONV, "tools": TOOLS} for i in "ab"]
    one, st1 = build(tok, rows, seq=4096, stride=2048)
    packed, st2 = build(tok, rows, seq=4096, stride=2048, pack=True)
    assert len(one) == st1["segments"] and len(packed) == 1 and st2["segments"] == st1["segments"]
    assert st2["tokens_by_role"][1:] == st1["tokens_by_role"][1:]
    assert packed[0]["id"] == "+".join(w["id"].removesuffix("/w0") for w in one)
    scored = [t for w in one for t, r in zip(w["ids"], w["role"]) if r]
    assert [t for t, r in zip(packed[0]["ids"], packed[0]["role"]) if r] == scored


def test_max_tokens_cuts_each_segment_and_drops_the_unscored(tok):
    """--max-tokens: a segment keeps its first N tokens and their roles; one with nothing scored left is dropped."""
    rows = [{"id": "a", "messages": CONV, "tools": TOOLS}]
    whole, _ = build(tok, rows, seq=4096, stride=2048)
    lens = [sum(1 for t in w["ids"] if t != (tok.pad_token_id or 0)) for w in whole]
    cap = min(lens) - 5
    cut, st = build(tok, rows, seq=4096, stride=2048, max_tokens=cap)
    assert st["truncated"] == len(whole) and len(cut) == len(whole) - st["truncated_empty"]
    for w0 in cut:
        w = next(x for x in whole if x["id"] == w0["id"])
        assert w0["ids"][:cap] == w["ids"][:cap] and w0["role"][:cap] == w["role"][:cap]
        assert all(r == 0 for r in w0["role"][cap:])
    tiny, st2 = build(tok, rows, seq=4096, stride=2048, max_tokens=3)  # nothing generated fits in 3 tokens
    assert tiny == [] and st2["truncated_empty"] == st2["truncated"] == st2["segments"]


def test_a_tool_call_preamble_moves_into_the_reasoning(tok):
    """OpenAI-form preamble beside a tool call: its own served-prompt example as given, thought -> call when moved.

    On Gemma-4 such a turn is not prefix-stable; since sft7 (2026-11-07) it is kept with its served prompt instead
    of refusing the segment.
    """
    from omk_qad.rollouts import preamble_to_reasoning

    conv = json.loads(json.dumps(CONV))
    i = next(j for j, m in enumerate(conv) if m["role"] == "assistant" and m.get("tool_calls"))
    conv[i]["content"] = "I'll look at the file first."
    rows = [{"id": "p", "messages": conv, "tools": TOOLS}]
    _, st = build(tok, rows, seq=4096, stride=2048)
    assert st["refused_not_prefix"] == 0 and st.get("served_context_turns", 0) > 0
    out, st2 = build(tok, rows, seq=4096, stride=2048, tool_preamble="reasoning")
    assert st2["refused_not_prefix"] == 0 and out
    moved = preamble_to_reasoning(conv)[i]
    assert moved["content"] == "" and moved["reasoning_content"].endswith("I'll look at the file first.")
    text = tok.decode([t for w in out for t in w["ids"]])
    assert text.index("I'll look at the file first.") < text.index("<|tool_call>", text.index("I'll look"))


def test_turns_without_reasoning_after_a_tool_response_are_scored(tok):
    """Gemma-4 opens the thought after a tool response; a turn with no reasoning closed it at once (not refused)."""
    conv = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in json.loads(json.dumps(CONV))]
    assert sum(m["role"] == "tool" for m in conv) and not any(m.get("reasoning_content") for m in conv)
    out, st = build(tok, [{"id": "n", "messages": conv, "tools": TOOLS}], seq=4096, stride=2048)
    assert st["refused_not_prefix"] == 0 and st.get("thought_closed", 0) > 0
    scored = tok.decode([t for w in out for t, r in zip(w["ids"], w["role"]) if r])
    for m in conv:
        for c in m.get("tool_calls") or []:
            assert (c.get("function") or c)["name"] in scored  # every call after a tool response is trained


def test_plain_text_rows_score_every_token_after_bos(tok):
    """A {"text"} row (FineWeb SFT): <bos> + tokens, no template, all but <bos> scored; packs with conversations."""
    text = "The white-tailed spider is a dark, elongated spider."
    out, st = build(tok, [{"id": "t", "text": text}, {"id": "a", "messages": CONV, "tools": TOOLS}], seq=4096,
                    stride=2048, pack=True)
    assert st["text_rows"] == 1 and len(out) == 1
    ids, role = out[0]["ids"], out[0]["role"]
    want = [tok.bos_token_id, *tok(text, add_special_tokens=False).input_ids]
    assert ids[: len(want)] == want and role[0] == 0 and all(r == 1 for r in role[1 : len(want)])
    assert "<|turn>" not in tok.decode(ids[: len(want)])


def test_generated_turn_fidelity_guard_units(tok):
    """bm-898 2026-11-30: the generated turn is checked per field; tool-call keys must sit inside their own call."""
    from omk_qad.rollouts import _fidelity

    m = {"content": "", "tool_calls": [{"function": {"name": "edit", "arguments": {"path": "x", "line": 3}}}]}
    assert _fidelity("<|tool_call>call:edit{path:x,line:3}", m, "", False) == []
    assert _fidelity("<|tool_call>call:edit{line:3,path:x}", m, "", False) == ["tool_call_args"]  # generated order
    assert _fidelity("<|tool_call>call:edit{path:x}", m, "", False) == ["tool_call_args"]
    view = {"name": "view", "arguments": {"files": [{"path": "a", "line": 1}]}}
    m2 = {"content": "", "tool_calls": [{"function": view},
                                        {"function": {"name": "edit", "arguments": {"path": "b", "line": 2}}}]}
    # a key missing from its own call must not pass because another call (or the reasoning) prints it
    assert _fidelity("view path line<channel|><|tool_call>call:view{files:[{path:a}]}<tool_call|>"
                     "<|tool_call>call:edit{path:b,line:2}", m2, "", False) == ["tool_call_args"]
    assert _fidelity("plan\n\n<channel|>", {"content": ""}, "plan\n", False) == ["reasoning"]
    assert _fidelity("plan\n<channel|>", {"content": ""}, "plan\n", False) == []


def test_trajectory_chains_and_drops_retries(tok, tmp_path, monkeypatch):
    """--trajectory: continuing requests chain, retries are dropped, a non-continuation starts a new chain.

    A request continuing the previous render joins its chain (scored once, one example); a retry
    (same body as the next request) is dropped; a request that does not continue the render starts a new chain.
    """
    import numpy as np

    from omk_qad import rollouts as R

    def fake_render(tok_, body, resp, spans, kw, code_args=None, stats=None, verify=None):
        """Prompt = the messages joined; generated = the response content (scored)."""
        p = "".join(f"<{m['role']}>{m['content']}" for m in body["messages"]) + "<assistant>"
        g = R.parse_response(resp["body"])[0]["content"]
        roles = np.zeros(len(p) + len(g), np.int8)
        roles[len(p):] = R.TEACHER
        return p + g, roles

    monkeypatch.setattr(R, "render_captured", fake_render)
    m1 = [{"role": "system", "content": "agent"}, {"role": "user", "content": "say A"}]
    m2 = [*m1, {"role": "assistant", "content": "AAA"}, {"role": "user", "content": "say B"}]
    m3 = [{"role": "system", "content": "summary"}, {"role": "user", "content": "go on"}]
    ok = lambda c: {"status": 200, "complete": True, "body": _sse({"content": c}, finish="stop")}  # noqa: E731
    fake_render(None, {"messages": m1}, ok("AAA"), [], {})[0]
    root = _capture(tmp_path, [({"messages": m1}, ok("AAA")), ({"messages": m2}, ok("XXX")),
                               ({"messages": m2}, ok("BBB")), ({"messages": m3}, ok("CCC"))])
    out, st = R.build_trajectory(tok, list(R.read_capture(root)), 4096, 2048, {})
    assert st["retry_dropped"] == 1 and st["chains"] == 2 and st["chained_requests"] == 3 and st["windows"] == 2
    scored = [tok.decode([i for i, r in zip(w["ids"], w["role"], strict=True) if r > 0]) for w in out]
    assert "AAA" in scored[0] and "BBB" in scored[0] and "XXX" not in scored[0]  # both turns once, retry gone
    assert "say A" not in scored[0] and "CCC" in scored[1]
