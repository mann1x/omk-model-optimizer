# SPDX-License-Identifier: Apache-2.0
"""Agentic rollouts -> fixed-length token windows with a training role per token (bf16 recovery data).

Input: JSONL rows ``{"id", "messages", "tools"?}`` in OpenAI chat form (assistant ``reasoning_content``,
``content``, ``tool_calls``; ``tool`` results). An assistant message may carry ``loop_spans``:
``[{"field": "reasoning_content" | "content", "start": c0, "end": c1}]`` (character offsets in that field,
e.g. from automaticum's detectors), or ``{"field": "tool_calls", "index": k}`` (the k-th tool call of the turn,
as rendered, a repeated call); ``"lead": n`` marks the n characters before the span (inside the turn) lead-in.

Each token gets a role (what the trainer does at the position that PREDICTS it):

  0 ignore   prompt, system, user, injected tool responses, template text the model did not generate
  1 teacher  generated reasoning, prose, tool-call structure and the stop token (Gemma-4: ``<|tool_response>``
             ends a tool-calling turn, ``<turn|>`` a final answer) -> KL to the (stable) teacher
  2 anchor   generated code: string values of code-carrying tool arguments (``--code-args``) and the inside
             of fenced code blocks in prose -> KL to the original student (keeps its coding)
  3 loop     generated text inside a loop span -> teacher KL plus unlikelihood of the repeated token
  4 lead     generated text just before a loop span (``lead``) -> teacher KL (the turn into the loop; the
             trainer's ``--loop-weight`` scales roles 3 and 4)

Rendering is the model's own chat template, so the context of every scored token is what the model saw when
it generated it. Templates that drop the reasoning of turns before the last user message (Gemma-4) are
handled by splitting a conversation into segments at each later user message: a segment is rendered alone,
its assistant turns after its last user message are scored, earlier ones are context. Every scored turn's
prompt must be an exact prefix of its segment's render, or the conversation is refused (counted, not
guessed).

A segment longer than ``--seq`` becomes overlapping windows ``[e - seq, e)`` stepped by ``--stride``; each
window scores only tokens no earlier window scored, so every scored token has at least ``seq - stride``
tokens of context (or the whole prefix) and is scored once.

Request capture (``--capture DIR``): the Cerebriline SDK's "Save model requests" files, ``<session>/<stem>.json``
(``{at, url, method, sessionId, body}``: the exact chat-completions body sent) and ``<stem>.response.json``
(``{at, status, body, complete, error}``: the raw SSE or JSON the server returned). Each request is one
example: its messages, rendered with its own ``chat_template_kwargs`` over the server's (``--template-kwargs``),
are the context, and the response is the scored turn. No history mode is modelled; the body is what the model
was shown. A response cut short (``complete: false``, a guard's cancel, or a finish other than stop /
tool_calls) is scored up to its last generated character only: the template's closure after it was never
generated. ``--verify-server URL`` posts each body to llama-server's ``/apply-template`` and refuses any
example whose prompt differs from the builder's render; answers are cached per body in ``<out>.verify.jsonl``
(keyed on the server's chat template), so a server error after retries stops the build and a rerun resumes it.
A capture dir that a ``replay generate`` still holds (``<capture>.lock``) or did not finish (``<capture>.state.json``
status != done) is refused unless ``--allow-live-capture``. The output is written to a temp file and renamed; its
stats (``.stats.json``) carry the window count and sha256 the trainer checks.

    python -m omk_qad.rollouts --model DIR --in conv.jsonl --out X.roles.jsonl --seq 16384 [--stride 8192]
    python -m omk_qad.rollouts --model DIR --capture CAPDIR --template-kwargs '{"enable_thinking": true}' \
        [--loop-spans spans.jsonl] [--verify-server http://host:port] --out X.roles.jsonl
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

IGNORE, TEACHER, ANCHOR, LOOP, LEAD = 0, 1, 2, 3, 4
N_ROLES = 5
PRIORITY = np.array([0, 2, 1, 4, 3])  # a token spanning several roles takes the highest: loop > lead > teacher > anchor
# "new_text"/"old_text": the Cerebriline SDK's editor (the automaticum pool, bm-889) -- 690k of the pool's code
# chars; without them the pool had 496 anchor tokens. The rest are other harnesses' editors (not verified on data).
CODE_ARGS = ("content", "new_text", "old_text", "new_string", "old_string", "new_str", "old_str", "code", "patch",
             "diff", "file_text", "replace", "search", "text")
THOUGHT_OPEN, THOUGHT_CLOSE = "<|channel>thought\n", "<channel|>"  # Gemma-4 thinking channel
CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"  # Gemma-4 rendered tool call
FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
CALL_FIELD = re.compile(r"tool_calls\[(\d+)\]")  # automaticum D117: "tool_calls[<i>].function.arguments"


def code_like(s: str) -> bool:
    """Text that reads as code: a ``` fence, or at least half its non-blank lines indented or ending in {};)."""
    if "```" in s:
        return True
    lines = [x for x in s.splitlines() if x.strip()]
    hits = sum(x.startswith(("    ", "\t")) or x.rstrip().endswith(("{", "}", ";", ")")) for x in lines)
    return bool(lines) and hits / len(lines) >= 0.5


def in_fence(field: str, start: int, end: int) -> bool:
    """Whether ``field[start:end]`` overlaps a fenced code block of the field (closed or still open at its end)."""
    for f in re.finditer(r"```[^\n`]*\n(.*?)(?:```|\Z)", field, re.DOTALL):
        if f.start(1) < end and start < f.end(1):
            return True
    return False


class NotPrefixError(ValueError):
    """A scored turn's prompt is not a prefix of its segment's render (template not prefix-stable here)."""


def preamble_to_reasoning(messages: list[dict]) -> list[dict]:
    """``--tool-preamble reasoning``: text an assistant wrote BEFORE its tool call becomes (the end of) its reasoning.

    OpenAI-form SFT sets (Nemotron OpenCode) put a preamble ("I'll check the file first") in ``content`` beside
    ``tool_calls``. Gemma-4's template renders a message's content AFTER its tool responses, i.e. as the answer to
    them, so the render is not a prefix of the conversation and the turn is refused (26/32 OpenCode rows). Gemma's
    own tool turns are thought -> call: the preamble goes into the thought, in the order it was written.
    """
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls") and (m.get("content") or "").strip():
            m = dict(m)
            r = (m.get("reasoning_content") or "").strip()
            m["reasoning_content"] = f"{r}\n\n{m['content'].strip()}" if r else m["content"].strip()
            m["content"] = ""
        out.append(m)
    return out


def _norm(messages: list[dict]) -> list[dict]:
    """Tool-call arguments as dicts (the template renders dicts; OpenAI wire form carries JSON strings).

    Content given as text parts becomes one string joined by newlines, as llama-server joins them before its template;
    the HF template concatenates parts with nothing between (54 server_mismatch refusals in the bm-889 pool).
    """
    out = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list) and c and all(isinstance(p, dict) and p.get("type") == "text" for p in c):
            m["content"] = "\n".join(p.get("text") or "" for p in c)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = json.loads(json.dumps(c))
                fn = c.get("function", c)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


def segment_ends(messages: list[dict]) -> list[int]:
    """End index (exclusive) of each segment: a new segment starts at a user message after a model turn."""
    ends, seen_model = [], False
    for j, m in enumerate(messages):
        if m["role"] == "user" and seen_model:
            ends.append(j)
            seen_model = False
        elif m["role"] in ("assistant", "tool"):
            seen_model = True
    return [*ends, len(messages)] if seen_model or not ends else ends


def render_segment(tok, messages: list[dict], tools, end: int, code_args=CODE_ARGS, stats=None, extras=None):
    """(text, char roles) of ``messages[:end]``; the assistant turns after its last user message are scored.

    ``extras`` (a list, sft7 2026-11-07): a turn whose served prompt is not a prefix of the segment render (Gemma-4
    after an assistant turn with text AND tool calls: the generation prompt closes the model turn with ``<turn|>``,
    the full render merges the two turns) is not scored in the segment; ``(served prompt + what the model generated,
    roles)`` is appended to ``extras`` as its own example, so every scored token keeps its served context. Without
    ``extras`` such a turn refuses the segment (NotPrefixError), as before.
    """
    kw = {"tools": tools, "tokenize": False, "enable_thinking": True}
    msgs = messages[:end]
    text = tok.apply_chat_template(msgs, **kw)
    roles = np.zeros(len(text), np.int8)
    last_user = max((j for j, m in enumerate(msgs) if m["role"] == "user"), default=-1)
    for i in range(last_user + 1, end):
        m = msgs[i]
        if m["role"] != "assistant" or m.get("score") is False:  # "score": false = context only (sft7, 2026-11-07)
            continue
        p = tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)  # what the server sent
        a = tok.apply_chat_template(msgs[: i + 1], **kw)
        if (p.endswith(THOUGHT_OPEN) and not m.get("reasoning_content") and not text.startswith(p)
                and text.startswith(p[: -len(THOUGHT_OPEN)])):
            # Gemma-4 after a tool response opens the thought channel; a turn without reasoning closed it at once,
            # and the segment render has no empty thought there (as in _prompt_and_generated): score what follows
            p = p[: -len(THOUGHT_OPEN)]
            if stats is not None:
                stats["thought_closed"] = stats.get("thought_closed", 0) + 1
        if not (text.startswith(p) and text.startswith(a) and len(a) > len(p)):
            got = None
            if extras is not None and a.startswith(p) and len(a) > len(p):
                got = a[len(p) :]  # the turn as served: its prompt, then the turn rendered as the last message
            elif extras is not None and text.startswith(a):
                got = _served_turn(p, a)  # the turn after it: the prompt closed the model turn, the render merged
            if (got is None and extras is not None and not m.get("reasoning_content") and p.endswith(THOUGHT_OPEN)
                    and text.startswith(a)):
                # sft7b (bm-889 2026-11-08, owner "train all"): a turn without reasoning after a tool response whose
                # served prompt closed the model turn (the render merged it). Scored in the segment render, as the
                # thought_closed case above: what the turn generated, a[k:], with no empty thought.
                k = 0
                while k < min(len(p), len(a)) and p[k] == a[k]:
                    k += 1
                if len(a) > k:
                    _label_turn(text, roles, k, len(a), m, code_args, stats)
                    if stats is not None:
                        stats["merged_no_reasoning"] = stats.get("merged_no_reasoning", 0) + 1
                    continue
            if got is None:
                raise NotPrefixError(f"turn {i}: prompt/turn render is not a prefix of the segment render")
            xt = p + got
            xr = np.zeros(len(xt), np.int8)
            _label_turn(xt, xr, len(p), len(xt), m, code_args, stats)
            extras.append((xt, xr))
            if stats is not None:
                stats["served_context_turns"] = stats.get("served_context_turns", 0) + 1
            continue
        _label_turn(text, roles, len(p), len(a), m, code_args, stats)
    return text, roles


def _served_turn(p: str, a: str) -> str | None:
    """What the model generated after the served prompt ``p``, read from the merged render ``a`` of the turn.

    ``p`` and ``a`` agree up to ``k``; ``p[k:]`` is the generation prompt's closure (``<turn|>`` newline, thought
    opener) and ``a[k:]`` continues the merged turn (thought opener, ...). The longest suffix of ``p[k:]`` that
    ``a[k:]`` starts with is the shared opener; what follows it in ``a`` was generated. None when there is none.
    """
    k = 0
    while k < min(len(p), len(a)) and p[k] == a[k]:
        k += 1
    tail = p[k:]
    for j in range(len(tail)):
        if a.startswith(tail[j:], k):
            g = a[k + len(tail) - j :]
            return g or None
    return None


def _context_without_reasoning(messages: list[dict]) -> list[dict]:
    """``strip``: every earlier assistant turn without its reasoning (what such a provider sends back)."""
    return [{k: v for k, v in q.items() if k != "reasoning_content"} if q["role"] == "assistant" else q
            for q in messages]


def _context_last_inline(messages: list[dict]) -> list[dict]:
    r"""``last-inline``: Cerebriline SDK >= 4.100.260 when the template drops the reasoning field (ai-sdk.ts).

    Only the newest message that carries reasoning keeps it, trimmed and folded into its text as
    ``<think>R</think>\n`` + text (``<think>R</think>`` alone when it has no text); every other reasoning is
    dropped, and an assistant turn emptied by that is omitted. A ``pinned_reasoning`` turn (the harness's
    post-compaction retrospective) keeps its reasoning as text, ``R\n\n`` + text.
    """
    last = max((j for j, q in enumerate(messages) if q["role"] == "assistant" and q.get("reasoning_content")),
               default=-1)
    out = []
    for j, q in enumerate(messages):
        if q["role"] != "assistant":
            out.append(q)
            continue
        r = (q.get("reasoning_content") or "").strip()
        m = {k: v for k, v in q.items() if k != "reasoning_content"}
        text = m.get("content") or ""
        if r and q.get("pinned_reasoning"):
            m["content"] = f"{r}\n\n{text}"
        elif r and j == last:
            m["content"] = f"<think>{r}</think>\n{text}" if text else f"<think>{r}</think>"
        elif q.get("reasoning_content") and not text and not m.get("tool_calls"):
            continue  # emptied only by its dropped reasoning: the SDK sends no such turn
        out.append(m)
    return out


HISTORY_CONTEXT = {"strip": _context_without_reasoning, "last-inline": _context_last_inline}


def render_turns(tok, messages: list[dict], tools, history: str, code_args=CODE_ARGS, stats=None):
    """One (text, char roles) per assistant turn, for clients whose re-sent history changes every turn.

    The context of turn i is every earlier message as the client re-sent it (``HISTORY_CONTEXT[history]``),
    followed by turn i as generated, reasoning included; only turn i is scored. An assistant turn marked
    ``"score": false`` is context only and makes no example (a regenerated corpus whose history turns were
    written by another model: only the regenerated turns are trained).
    """
    kw = {"tools": tools, "tokenize": False, "enable_thinking": True}
    out = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        if m.get("score") is False:
            if stats is not None:
                stats["context_only_turns"] = stats.get("context_only_turns", 0) + 1
            continue
        ctx = HISTORY_CONTEXT[history](messages[:i])
        p, gen = _prompt_and_generated(tok, ctx, m, kw, i)
        text = p + gen
        roles = np.zeros(len(text), np.int8)
        _label_turn(text, roles, len(p), len(text), m, code_args, stats)
        out.append((text, roles))
    return out


def _prompt_and_generated(tok, ctx: list[dict], m: dict, kw: dict, i: int) -> tuple[str, str]:
    r"""(the prompt the server rendered, the text the model generated after it) for turn ``m`` after ``ctx``.

    The prompt is the template with its generation prompt, as llama-server sends it. The generated text is
    taken from the render of ``ctx + [m]``: what follows the history there, minus the generation prompt. The
    history render may close the model turn (``<turn|>``) where the continued turn does not (Gemma-4 after a
    tool response whose message also carries text, e.g. last-inline reasoning); only such a closure may
    differ, anything else is refused. When the generation prompt opened the thought channel (Gemma-4 after a
    tool response) and the turn has no reasoning, the model closed it at once: the generated text starts with
    the close tag (the template's own empty-thought form is ``<|channel>thought\n<channel|>``).
    """
    p = tok.apply_chat_template(ctx, add_generation_prompt=True, **kw)
    q = tok.apply_chat_template(ctx, **kw)
    a = tok.apply_chat_template([*ctx, m], **kw)
    if not p.startswith(q):
        raise NotPrefixError(f"turn {i}: the history render is not a prefix of the prompt")
    g = p[len(q):]
    for h in (q, q.removesuffix("<turn|>\n")):
        if a.startswith(h + g) and len(a) > len(h + g):
            return p, a[len(h + g):]
        if g.endswith(THOUGHT_OPEN) and not m.get("reasoning_content") and a.startswith(h + g[: -len(THOUGHT_OPEN)]):
            return p, THOUGHT_CLOSE + a[len(h + g) - len(THOUGHT_OPEN):]
    raise NotPrefixError(f"turn {i}: the turn render does not continue the prompt render")


REASONING_CAP = {"n": 0, "tok": None}  # sft7c (bm-889 2026-11-08): set by --score-reasoning-cap


def _cap_reasoning(text: str, roles: np.ndarray, g0: int, g1: int, stats) -> None:
    """Keep only the first N tokens of a generated turn's thought scored; the rest becomes context (IGNORE).

    The thought is text[r0:r1]: after THOUGHT_OPEN (inside the turn, or ending the served prompt after a tool
    response) up to THOUGHT_CLOSE. THOUGHT_CLOSE itself, tool calls and the answer keep their roles.
    """
    n, tok = REASONING_CAP["n"], REASONING_CAP["tok"]
    if n <= 0 or tok is None:
        return
    at = text.find(THOUGHT_OPEN, g0, g1)
    if at >= 0:
        r0 = at + len(THOUGHT_OPEN)
    elif text.endswith(THOUGHT_OPEN, 0, g0):
        r0 = g0
    else:
        return
    r1 = text.find(THOUGHT_CLOSE, r0, g1)
    r1 = g1 if r1 < 0 else r1
    if r1 <= r0:
        return
    off = tok(text[r0:r1], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if len(off) <= n:
        return
    cut = r0 + off[n][0]
    roles[cut:r1] = IGNORE
    if stats is not None:
        stats["reasoning_capped_turns"] = stats.get("reasoning_capped_turns", 0) + 1
        stats["reasoning_capped_tokens"] = stats.get("reasoning_capped_tokens", 0) + len(off) - n


def _label_turn(text: str, roles: np.ndarray, g0: int, g1: int, m: dict, code_args, stats) -> None:
    """Roles of one generated assistant turn ``text[g0:g1]`` (teacher, code -> anchor, loop spans -> loop)."""
    while g1 > g0 and text[g1 - 1] in "\n " and not text[:g1].endswith("|>"):  # template whitespace after
        g1 -= 1  # the stop token is not generated
    roles[g0:g1] = TEACHER
    span = text[g0:g1]
    for c in m.get("tool_calls") or []:
        for key, val in ((c.get("function") or c).get("arguments") or {}).items():
            if key not in code_args or not isinstance(val, str) or not val:
                continue
            hit = _find_value(span, key, val)
            if hit is None:
                if stats is not None:
                    stats["code_args_not_found"] += 1
                continue
            roles[g0 + hit : g0 + hit + len(val)] = ANCHOR
    content = m.get("content") or ""
    base = span.rfind(content) if content else -1
    if content and base >= 0:
        for f in FENCE.finditer(content):
            roles[g0 + base + f.start(1) : g0 + base + f.end(1)] = ANCHOR
    found = []
    for ls in m.get("loop_spans") or []:
        if ls["field"] == "tool_calls":
            s0 = _nth_call(span, ls["index"])
            hit = None if s0 is None else (s0, span.index(CALL_CLOSE, s0) + len(CALL_CLOSE))
        else:
            field = m.get(ls["field"]) or ""
            if ls.get("drop_code") and (code_like(field[ls["start"] : ls["end"]])
                                        or in_fence(field, ls["start"], ls["end"])):
                if stats is not None:
                    stats["loop_spans_code_dropped"] = stats.get("loop_spans_code_dropped", 0) + 1
                continue  # a detector repeat inside code is a re-drafted edit, not a loop to unlearn
            at = span.find(field) if field else -1
            hit = None if at < 0 else (at + ls["start"], at + ls["end"])
        if hit is None:
            if stats is not None:
                stats["loop_spans_not_found"] += 1
            continue
        found.append((g0 + hit[0], g0 + hit[1], ls.get("lead", 0)))
    for s0, _, lead in found:  # lead-ins first: a loop span overlapping another's lead-in stays loop
        roles[max(g0, s0 - lead) : s0] = LEAD
    for s0, s1, _ in found:
        roles[s0:s1] = LOOP
    _cap_reasoning(text, roles, g0, g1, stats)


def _nth_call(span: str, k: int) -> int | None:
    """Offset of the k-th (0-based) rendered tool call ``<|tool_call>..<tool_call|>`` in a turn, or None."""
    at = -1
    for _ in range(k + 1):
        at = span.find(CALL_OPEN, at + 1)
        if at < 0:
            return None
    return at if span.find(CALL_CLOSE, at) >= 0 else None


def _find_value(span: str, key: str, val: str) -> int | None:
    """Offset of a tool argument's string value in a rendered call (Gemma-4 ``key:<|"|>value<|"|>``, or JSON)."""
    for pre in (f'{key}:<|"|>', f'"{key}": "', f'"{key}":"'):
        at = span.find(pre + val)
        if at >= 0:
            return at + len(pre)
    at = span.find(val)  # other renderings: the value verbatim
    return at if at >= 0 else None


def token_roles(tok, text: str, roles: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Token ids of ``text`` and each token's role (highest-priority role among its characters)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    out = np.zeros(len(ids), np.int8)
    for t, (s, e) in enumerate(enc["offset_mapping"]):
        if e > s:
            r = roles[s:e]
            out[t] = r[PRIORITY[r].argmax()]
    if tok.decode(ids) != text:
        # v6 2026-12-02: tool output holding binary (an agent cat'ing a file) is Unicode-normalised by the tokenizer
        # ("A" + U+0300 -> "À"), exactly as the server tokenised it. Only SCORED text must round-trip: every run of
        # scored tokens must decode to its own characters, else the char <-> token role map would be wrong.
        off, t, n = enc["offset_mapping"], 0, len(ids)
        while t < n:
            if out[t] <= 0:
                t += 1
                continue
            u = t
            while u + 1 < n and out[u + 1] > 0:
                u += 1
            if tok.decode(ids[t: u + 1]) != text[off[t][0]: off[u][1]]:
                raise ValueError("tokenization does not round-trip the scored text")
            t = u + 1
    return ids, out


def windows(ids: list[int], roles: np.ndarray, seq: int, stride: int, pad: int):
    """Fixed-length ``seq`` windows; each scores only tokens no earlier window scored (see module doc)."""
    n = len(ids)
    out, scored_to, e = [], 0, min(seq, n)
    while True:
        w0 = max(0, e - seq)
        r = roles[w0:e].copy()
        r[: max(0, scored_to - w0)] = IGNORE
        if (r > 0).any():
            x = list(ids[w0:e]) + [pad] * (seq - (e - w0))
            out.append((x, np.concatenate([r, np.zeros(seq - (e - w0), np.int8)])))
        scored_to = e
        if e >= n:
            return out
        e = min(e + stride, n)


class Packer:
    """``--pack``: examples that fit one window share it back to back (each keeps its own <bos>).

    Short chat examples then do not each cost a ``seq``-long forward of padding; longer ones go through ``windows``.
    """

    def __init__(self, seq: int, pad: int):
        """An empty window of ``seq`` tokens."""
        self.seq, self.pad, self.ids, self.roles, self.names = seq, pad, [], [], []

    def add(self, name: str, ids: list[int], roles: np.ndarray) -> list[tuple[str, list[int], np.ndarray]]:
        """Add one example (``len(ids) <= seq``); returns the window it closed, if any."""
        out = self.flush() if len(self.ids) + len(ids) > self.seq else []
        self.ids += list(ids)
        self.roles.append(roles)
        self.names.append(name)
        return out

    def flush(self) -> list[tuple[str, list[int], np.ndarray]]:
        """The current window, padded (none when empty)."""
        if not self.ids:
            return []
        n = len(self.ids)
        r = np.concatenate([*self.roles, np.zeros(self.seq - n, np.int8)])
        out = [("+".join(self.names), self.ids + [self.pad] * (self.seq - n), r)]
        self.ids, self.roles, self.names = [], [], []
        return out


def build(tok, rows, seq: int, stride: int, code_args=CODE_ARGS, history: str = "keep",
          pack: bool = False, max_tokens: int = 0, tool_preamble: str = "keep") -> tuple[list[dict], dict]:
    """Windows of every row plus build statistics.

    ``history``: ``keep`` = the serving client re-sent earlier reasoning (one render per segment); ``strip`` =
    it re-sent none; ``last-inline`` = only the newest, folded into the text (Cerebriline SDK >= 4.100.260 on a
    template that drops the field). ``strip`` and ``last-inline`` give one example per assistant turn.
    ``pack``: segments that fit one window share it (``Packer``), e.g. SFT conversations far shorter than ``seq``.
    ``max_tokens``: each segment is cut to its first ``max_tokens`` tokens (an SFT corpus's per-document cap, e.g.
    omk/datasets build_mix's 4096); a segment left with nothing scored is dropped (``truncated_empty``).
    ``tool_preamble``: ``reasoning`` = ``preamble_to_reasoning`` before rendering (``keep``: as given).
    A row with ``text`` and no ``messages`` is plain text (e.g. FineWeb for SFT): ``<bos>`` + its tokens, every token
    after ``<bos>`` scored (role 1), no template and no end token.
    """
    stats = {"rows": 0, "segments": 0, "refused_not_prefix": 0, "windows": 0, "code_args_not_found": 0,
             "loop_spans_not_found": 0, "tokens_by_role": [0] * N_ROLES,
             **({"truncated": 0, "truncated_empty": 0} if max_tokens else {})}
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = []
    packer = Packer(seq, pad) if pack else None

    def emit(done):
        for name, x, r in done:
            out.append({"id": name, "ids": x, "role": r.tolist()})
            for q in range(N_ROLES):
                stats["tokens_by_role"][q] += int((r == q).sum())

    def add(sid: str, ids: list[int], troles: np.ndarray) -> None:  # one segment: cap, then pack or window it
        stats["segments"] += 1
        if max_tokens and len(ids) > max_tokens:
            ids, troles = ids[:max_tokens], troles[:max_tokens]
            stats["truncated"] += 1
            if not (troles[1:] > 0).any():
                stats["truncated_empty"] += 1
                return
        if packer is not None and len(ids) <= seq:
            emit(packer.add(sid, ids, troles))
        else:
            emit([(f"{sid}/w{w}", x, r) for w, (x, r) in enumerate(windows(ids, troles, seq, stride, pad))])

    for row in rows:
        stats["rows"] += 1
        if "messages" not in row:  # plain text: <bos> + tokens, all scored but <bos>
            stats["text_rows"] = stats.get("text_rows", 0) + 1
            bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
            ids = bos + tok(row["text"], add_special_tokens=False).input_ids
            troles = np.full(len(ids), TEACHER, np.int8)
            troles[: len(bos)] = IGNORE
            add(f"{row.get('id', stats['rows'])}/s0", ids, troles)
            continue
        msgs = _norm(row["messages"])
        if tool_preamble == "reasoning":
            msgs = preamble_to_reasoning(msgs)
        if history in HISTORY_CONTEXT:
            try:
                items = render_turns(tok, msgs, row.get("tools"), history, code_args, stats)
            except NotPrefixError:
                stats["refused_not_prefix"] += 1
                continue
        else:
            items = []
            for end in segment_ends(msgs):
                try:
                    extra: list = []
                    items.append(render_segment(tok, msgs, row.get("tools"), end, code_args, stats, extra))
                    items.extend(extra)
                except NotPrefixError:  # noqa: PERF203 (refuse one segment, keep the others)
                    stats["refused_not_prefix"] += 1
        for k, (text, roles) in enumerate(items):
            try:
                ids, troles = token_roles(tok, text, roles)
            except ValueError:  # a text this tokenizer does not round-trip (the id <-> char map would be wrong)
                stats["refused_roundtrip"] = stats.get("refused_roundtrip", 0) + 1
                continue
            add(f"{row.get('id', stats['rows'])}/s{k}", ids, troles)
    emit(packer.flush() if packer is not None else [])
    stats["windows"] = len(out)
    return out, stats


# ============================================================================================ request capture
FINISHED = ("stop", "tool_calls")
FIELD_ALIAS = {"reasoning": "reasoning_content", "text": "content"}  # automaticum export names


def parse_response(body: str) -> tuple[dict, str | None]:
    """(assistant message, finish_reason) of a chat-completions response: an SSE stream or one JSON body."""
    msg = {"role": "assistant", "reasoning_content": "", "content": ""}
    calls: dict[int, dict] = {}
    finish = None
    if body.lstrip().startswith("{"):
        ch = json.loads(body)["choices"][0]
        m = ch.get("message") or {}
        msg["reasoning_content"] = m.get("reasoning_content") or m.get("reasoning") or ""
        msg["content"] = m.get("content") or ""
        calls = dict(enumerate(m.get("tool_calls") or []))
        finish = ch.get("finish_reason")
    else:
        for ln in body.splitlines():
            if not ln.startswith("data:") or ln[5:].strip() == "[DONE]":
                continue
            ev = json.loads(ln[5:])
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                msg["reasoning_content"] += d.get("reasoning_content") or d.get("reasoning") or ""
                msg["content"] += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", len(calls)),
                                         {"type": "function", "function": {"name": "", "arguments": ""}})
                    c["id"] = tc.get("id") or c.get("id")
                    fn = tc.get("function") or {}
                    c["function"]["name"] += fn.get("name") or ""
                    c["function"]["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    return msg, finish


def read_capture(root: Path, loop_spans: Path | None = None, lead: int = 0, drop_code: bool = False):
    """Captured (id, request, response or None) in send order, with loop spans attached to their response.

    ``loop_spans``: JSONL rows ``{"request": "<session>/<stem>.json", "field", "start", "end", "source"}``
    (automaticum D106: ``source`` is ``guard`` (an SDK reasoning_loop cut) or ``detector``; ``field``
    ``reasoning`` names the response's reasoning_content), or ``{"request", "field": "tool_calls", "index",
    "source", "detail"?}`` (a repeated tool call; automaticum D117 names it ``"field":
    "tool_calls[<i>].function.arguments"``). ``lead``: lead-in characters before each span (role 4).
    ``drop_code``: detector (not guard) text spans that read as code or sit in a fence are dropped when labelled.
    """
    spans: dict[str, list] = {}
    if loop_spans:
        for ln in loop_spans.open():
            if ln.strip():
                r = json.loads(ln)
                field = FIELD_ALIAS.get(r["field"], r["field"])
                call = CALL_FIELD.match(field)
                if call:
                    field, r = "tool_calls", {**r, "index": int(call.group(1))}
                at = {"index": r["index"]} if field == "tool_calls" else {"start": r["start"], "end": r["end"]}
                src = r.get("source", "detector")
                spans.setdefault(r["request"], []).append(
                    {"field": field, **at, "source": src, "lead": lead,
                     **({"detail": r["detail"]} if "detail" in r else {}),
                     **({"drop_code": True} if drop_code and src != "guard" and field != "tool_calls" else {})})
    for f in sorted(root.glob("**/*.json")):
        if f.name.endswith(".response.json"):
            continue
        rid = str(f.relative_to(root))
        rf = f.with_name(f.name[: -len(".json")] + ".response.json")
        resp = json.loads(rf.read_text()) if rf.exists() else None
        yield rid, json.loads(f.read_text()), resp, spans.get(rid, [])


def apply_template_on(url: str):
    """``verify(body) -> prompt`` through llama-server's ``/apply-template`` (the server's own render)."""
    def verify(body: dict) -> str:
        req = urllib.request.Request(url.rstrip("/") + "/apply-template", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["prompt"]
    return verify


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


class TemplateVerifier:
    """``/apply-template`` checks with retries and a resumable per-body cache of the served prompt's sha256.

    The cache's first line names the server's chat template (``/props``); a cache made against another template
    is set aside (``.stale-<time>``), never reused. A request still failing after the retries stops the build
    (SystemExit): every answer so far is cached, so the rerun asks only the rest.
    """

    def __init__(self, url: str, cache: Path | None, retries=(2, 8, 30), log=print):
        """Open (or start) the cache for the server at ``url``."""
        self.url, self.retries, self.log, self.ask = url, retries, log, apply_template_on(url)
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/props", timeout=60) as r:
                props = json.loads(r.read())
            head = {"server_template_sha256": _sha(props.get("chat_template") or "")}
        except Exception as e:  # an old server without /props: the cache is keyed on the URL alone
            head = {"server_template_sha256": None, "url": url, "props_error": f"{type(e).__name__}"}
        self.seen: dict[str, str] = {}
        self.cache, self.fh = cache, None
        if cache is None:
            return
        if cache.exists():
            lines = cache.read_text().splitlines()
            old = json.loads(lines[0]) if lines else {}
            if old.get("head") != head:
                stale = cache.with_name(f"{cache.name}.stale-{time.strftime('%Y%m%dT%H%M%S')}")
                os.replace(cache, stale)
                self.log(f"verify cache made against {old.get('head')}, server is {head}: kept as {stale.name}")
            else:
                for ln in lines[1:]:
                    try:
                        r = json.loads(ln)
                    except ValueError:  # a torn last line of a killed build
                        continue
                    self.seen[r["key"]] = r["served_sha256"]
                self.log(f"verify cache: {len(self.seen)} answers reused")
        new = not cache.exists()
        self.fh = cache.open("a")
        if new:
            self.fh.write(json.dumps({"head": head}) + "\n")
            self.fh.flush()

    def __call__(self, body: dict) -> str:
        """The served prompt (uncached; retried)."""
        for i, wait_s in enumerate((*self.retries, None)):
            try:
                return self.ask(body)
            except Exception as e:  # noqa: PERF203  (a retry loop)
                if wait_s is None:
                    raise SystemExit(f"verify server {self.url}: {type(e).__name__}: {e} after {i} retries; "
                                     f"{len(self.seen)} answers are cached, rerun the same command to resume")
                self.log(f"verify server: {type(e).__name__}: {e}; retry in {wait_s}s")
                time.sleep(wait_s)
        raise AssertionError("unreachable")

    def matches(self, body: dict, prompt: str) -> bool:
        """Does the server render ``body`` as ``prompt``? (cached by body)."""
        key = _sha(json.dumps(body, sort_keys=True))
        if key not in self.seen:
            self.seen[key] = _sha(self(body))
            if self.fh is not None:
                self.fh.write(json.dumps({"key": key, "served_sha256": self.seen[key]}) + "\n")
                self.fh.flush()
        return self.seen[key] == _sha(prompt)


def refuse_live_capture(root: Path) -> None:
    """SystemExit unless ``root`` is a finished capture: no ``replay generate`` holds it, and its state says done."""
    lock = root.with_name(root.name + ".lock")
    if lock.exists():
        with lock.open("a+") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.seek(0)
                raise SystemExit(f"RUN_REFUSED rollouts: {root} is still being written ({fh.read().strip()}); "
                                 "wait for GENERATE_DONE or pass --allow-live-capture") from None
    st = root.with_name(root.name + ".state.json")
    if st.exists():
        status = json.loads(st.read_text()).get("status")
        if status != "done":
            raise SystemExit(f"RUN_REFUSED rollouts: {root} capture status is {status!r}, not done; finish it "
                             "(replay generate) or pass --allow-live-capture")


def _served_order(o):
    """Tool-call arguments as a ``| dictsort`` template prints them (case-insensitive key sort), recursively."""
    if isinstance(o, dict):
        return {k: _served_order(o[k]) for k in sorted(o, key=lambda k: str(k).lower())}
    if isinstance(o, list):
        return [_served_order(v) for v in o]
    return o


_ARG_SORTS = ("function['arguments'] | dictsort", "argument | dictsort")  # Gemma-4: top-level and nested arguments


def generated_order_template(template: str | None) -> str | None:
    """The chat template printing tool-call arguments in their own order, or None if it does not sort them.

    bm-898 2026-11-30 (sft17 gate 2: tool_call 1.81x off-policy): Gemma-4's template iterates tool-call arguments
    with ``| dictsort``. That is right for HISTORY (it is what the server sends) but a re-render of the GENERATED turn
    then trains keys in an order the model never produced (22 % of multi-key argument dicts in the 26B rollouts).
    """
    if not template or not any(x in template for x in _ARG_SORTS):
        return None
    return template.replace(_ARG_SORTS[0], "function['arguments'].items()").replace(_ARG_SORTS[1], "argument.items()")


def _key_dfs(o, out):
    """Argument keys in the order a template prints them: each key, then its value's keys (depth first)."""
    if isinstance(o, dict):
        for k, v in o.items():
            out.append(k)
            _key_dfs(v, out)
    elif isinstance(o, list):
        for v in o:
            _key_dfs(v, out)
    return out


def _fidelity(gen: str, m: dict, reasoning: str, cut: bool) -> list[str]:
    """Fields of the generated turn ``m`` that the rendered ``gen`` does NOT reproduce as generated (empty = faithful).

    The scored text must be what the model emitted: its reasoning (followed directly by the close tag when the
    template has a thinking channel), its content, and every tool call with its argument keys in generated order.
    """
    bad = []
    if reasoning:
        r = reasoning.rstrip() if cut else reasoning
        if r not in gen or (not cut and THOUGHT_CLOSE in gen and r + THOUGHT_CLOSE not in gen):
            bad.append("reasoning")
    c = (m.get("content") or "").strip()
    if c and c not in gen:
        bad.append("content")
    calls = [tc.get("function", tc) for tc in m.get("tool_calls") or []]
    starts, at = [], (gen.find(THOUGHT_CLOSE) + len(THOUGHT_CLOSE)) if THOUGHT_CLOSE in gen else 0  # calls follow it
    for fn in calls:  # each call's span: from its name to the next call's name
        name = fn.get("name") or ""
        j = gen.find(f"call:{name}", at)
        j = gen.find(name, at) if j < 0 else j
        if j < 0:
            bad.append("tool_call_name")
            return bad
        starts.append(j)
        at = j + 1
    for i, fn in enumerate(calls):
        end = starts[i + 1] if i + 1 < len(calls) else len(gen)
        q = starts[i]
        for k in _key_dfs(fn.get("arguments") or {}, []):  # in generated order, never searching backwards
            hits = [h for h in (gen.find(f"{k}:", q, end), gen.find(f'"{k}"', q, end)) if h >= 0]
            if not hits:
                bad.append("tool_call_args")
                return bad
            q = min(hits) + len(k)
    return bad


TOOL_KEYS = {"mode": "train"}  # --tool-keys: "context" = argument key names are not scored (see _keys_as_context)


def _keys_as_context(text: str, roles, g0: int, m: dict) -> int:
    """Tool-call argument key names of the generated turn become context (role 0); their values stay scored.

    --tool-keys context, for captures whose argument key order is NOT the generated one (bm-898 2026-11-30: the
    sft14_build schema augmentation renamed keys in their original order; 17 % of multi-key calls were neither
    alphabetical nor schema order and the init model put ~100 % on another key). Key names come from the tool schema;
    the values (paths, code, numbers) carry what the call says. Default (train): keys scored in generated order.
    """
    calls = [tc.get("function", tc) for tc in m.get("tool_calls") or []]
    at = text.find(THOUGHT_CLOSE, g0)
    at = at + len(THOUGHT_CLOSE) if at >= 0 else g0
    starts = []
    for fn in calls:
        name = fn.get("name") or ""
        j = text.find(f"call:{name}", at)
        j = text.find(name, at) if j < 0 else j
        if j < 0:
            return 0
        starts.append(j)
        at = j + 1
    n = 0
    for i, fn in enumerate(calls):
        end = starts[i + 1] if i + 1 < len(calls) else len(text)
        for k in dict.fromkeys(_key_dfs(fn.get("arguments") or {}, [])):
            q = starts[i]
            while (h := text.find(f"{k}:", q, end)) >= 0:
                if text[h - 1] in "{,":  # a key position, not text inside a value
                    roles[h:h + len(k) + 1] = 0
                    n += 1
                q = h + 1
    return n


def render_captured(tok, body: dict, resp: dict, spans: list, server_kwargs: dict, code_args=CODE_ARGS,
                    stats=None, verify=None):
    """(text, char roles) of one captured request + response, or a refusal reason (str)."""
    if resp is None:
        return "no_response"
    if resp.get("status") != 200:
        return "bad_status"
    m, finish = parse_response(resp.get("body") or "")
    cut = not resp.get("complete", False) or finish not in FINISHED
    try:
        m = _norm([m])[0]
        msgs = _norm(body["messages"])
    except json.JSONDecodeError:
        return "cut_in_tool_call" if cut else "bad_tool_arguments"
    if not (m["reasoning_content"] or m["content"] or m.get("tool_calls")):
        return "empty_response"
    if cut and m.get("tool_calls"):
        return "cut_in_tool_call"
    m["loop_spans"] = spans
    kw = {"tools": body.get("tools"), "tokenize": False, **server_kwargs, **(body.get("chat_template_kwargs") or {})}
    try:
        p, gen = _prompt_and_generated(tok, msgs, m, kw, len(msgs))
    except NotPrefixError:
        return "not_prefix"
    # The template serializes HISTORY; re-rendering the generated turn through it can rewrite what the model emitted
    # (bm-898 2026-11-30: sorted tool arguments; '\n' written between the reasoning and <channel|>, which the model
    # never generates: reasoning_content keeps the model's own trailing text). Undo the known rewrites, then the scored
    # turn must reproduce every generated field, else the request is refused (counted, never trained).
    reasoning = m.get("reasoning_content") or ""
    bad = _fidelity(gen, m, reasoning, cut)
    fixed = []
    if "tool_call_args" in bad and (t := generated_order_template(getattr(tok, "chat_template", None))):
        msgs2 = [{**q, "tool_calls": [{**tc, "function": {**tc["function"], "arguments": _served_order(
            tc["function"].get("arguments") or {})}} if "function" in tc else tc for tc in q["tool_calls"]]}
                 if q.get("tool_calls") else q for q in msgs]  # context printed in served (sorted) order
        try:
            p2, gen = _prompt_and_generated(tok, msgs2, m, {**kw, "chat_template": t}, len(msgs2))
        except NotPrefixError:
            return "not_prefix"
        if p2 != p:
            return "generated_fix_changed_prompt"
        fixed.append("arg_order")
    if reasoning and not cut and (k := gen.find(reasoning + "\n" + THOUGHT_CLOSE)) >= 0:
        gen = gen[: k + len(reasoning)] + gen[k + len(reasoning) + 1:]  # drop the template's separator
        fixed.append("reasoning_newline")
    if fixed:
        bad = _fidelity(gen, m, reasoning, cut)
    if bad:
        return "generated_mismatch_" + "_".join(bad)
    if fixed and stats is not None:
        for f in fixed:
            stats.setdefault("generated_fixed", {})[f] = stats.setdefault("generated_fixed", {}).get(f, 0) + 1
    if verify is not None:
        vbody, want = {k: v for k, v in body.items() if k != "stream"}, p.removeprefix(tok.bos_token or "")
        ok = verify.matches(vbody, want) if isinstance(verify, TemplateVerifier) else verify(vbody) == want
        if not ok:
            return "server_mismatch"
    text = p + gen
    roles = np.zeros(len(text), np.int8)
    _label_turn(text, roles, len(p), len(text), m, code_args, stats)
    n_keys = _keys_as_context(text, roles, len(p), m) if TOOL_KEYS["mode"] == "context" else 0
    if n_keys and stats is not None:
        stats["tool_arg_keys_context"] = stats.get("tool_arg_keys_context", 0) + n_keys
    if cut:
        last = (m["content"] or m["reasoning_content"]).rstrip()
        at = text.rfind(last, len(p))
        if at < 0:
            return "cut_not_located"
        roles[at + len(last):] = IGNORE  # the template's closure after a cut was never generated
    return text, roles


def build_capture(tok, items, seq: int, stride: int, server_kwargs: dict, code_args=CODE_ARGS, verify=None,
                  pack: bool = False):
    """Windows of every captured request + response (see module doc) plus build statistics."""
    stats = {"requests": 0, "examples": 0, "cut": 0, "windows": 0, "code_args_not_found": 0,
             "loop_spans_not_found": 0, "refused": {}, "tokens_by_role": [0] * N_ROLES}
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = []
    packer = Packer(seq, pad) if pack else None

    def emit(done):
        for name, x, r in done:
            out.append({"id": name, "ids": x, "role": r.tolist()})
            for q in range(N_ROLES):
                stats["tokens_by_role"][q] += int((r == q).sum())

    for rid, req, resp, spans in items:
        stats["requests"] += 1
        got = render_captured(tok, req["body"], resp, spans, server_kwargs, code_args, stats, verify)
        if isinstance(got, str):
            stats["refused"][got] = stats["refused"].get(got, 0) + 1
            continue
        text, roles = got
        stats["examples"] += 1
        stats["cut"] += int(not resp.get("complete", False) or parse_response(resp["body"])[1] not in FINISHED)
        ids, troles = token_roles(tok, text, roles)
        if packer is not None and len(ids) <= seq:
            done = packer.add(rid, ids, troles)
        else:
            done = [(f"{rid}/w{w}", x, r) for w, (x, r) in enumerate(windows(ids, troles, seq, stride, pad))]
        emit(done)
    emit(packer.flush() if packer is not None else [])
    stats["windows"] = len(out)
    return out, stats


def _same_request(a: dict, b: dict) -> bool:
    """Two request bodies that ask the same thing (a retry): same messages and tools."""
    return a.get("messages") == b.get("messages") and a.get("tools") == b.get("tools")


def build_trajectory(tok, items, seq: int, stride: int, server_kwargs: dict, code_args=CODE_ARGS, pack: bool = False):
    """``--trajectory``: one example per prefix CHAIN of a session instead of one per request.

    Requests of one session (``<session>/``) are taken in send order. A run of consecutive requests with the same
    body (messages + tools) is a retry (a failed stream, or an SDK compaction call answered again after its output
    was rejected): only the LAST of the run is kept, the others are counted (``retry_dropped``). Request k+1
    continues request k's chain when request k's render (prompt + generated turn) is a string prefix of request
    k+1's render, i.e. the template showed the model its own turn verbatim; the chain is then rendered once (its last
    request) with the scored characters of every request laid onto it, and windowed with ``stride`` like any long
    example, so every generated token is scored once with at least ``seq - stride`` tokens of context. A request whose
    render does not continue the chain (a compaction call, a changed tool list) starts a new chain.
    """
    stats = {"requests": 0, "examples": 0, "chains": 0, "chained_requests": 0, "retry_dropped": 0, "cut": 0,
             "windows": 0, "code_args_not_found": 0, "loop_spans_not_found": 0, "refused": {},
             "tokens_by_role": [0] * N_ROLES}
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out, packer = [], (Packer(seq, pad) if pack else None)

    def emit(done):
        for name, x, r in done:
            out.append({"id": name, "ids": x, "role": r.tolist()})
            for q in range(N_ROLES):
                stats["tokens_by_role"][q] += int((r == q).sum())

    def close(chain):
        if not chain:
            return
        name, last = chain[-1][0], chain[-1][1]
        u = np.zeros(len(last), np.int8)
        for _, text, roles in chain:
            u[: len(roles)] = np.where(PRIORITY[roles] > PRIORITY[u[: len(roles)]], roles, u[: len(roles)])
        try:
            ids, troles = token_roles(tok, last, u)
        except ValueError:
            stats["refused"]["no_roundtrip"] = stats["refused"].get("no_roundtrip", 0) + len(chain)
            return
        stats["chains"] += 1
        stats["chained_requests"] += len(chain)
        if packer is not None and len(ids) <= seq:
            emit(packer.add(name, ids, troles))
        else:
            emit([(f"{name}/w{w}", x, r) for w, (x, r) in enumerate(windows(ids, troles, seq, stride, pad))])

    sessions: dict = {}
    for rid, req, resp, spans in items:
        sessions.setdefault(str(Path(rid).parent), []).append((rid, req, resp, spans))
    for sess in sorted(sessions):
        reqs = sessions[sess]
        keep = [x for i, x in enumerate(reqs)
                if not (i + 1 < len(reqs) and _same_request(x[1]["body"], reqs[i + 1][1]["body"]))]
        stats["retry_dropped"] += len(reqs) - len(keep)
        stats["requests"] += len(reqs)
        chain, prev = [], None
        for rid, req, resp, spans in keep:
            got = render_captured(tok, req["body"], resp, spans, server_kwargs, code_args, stats)
            if isinstance(got, str):
                stats["refused"][got] = stats["refused"].get(got, 0) + 1
                continue
            text, roles = got
            stats["examples"] += 1
            stats["cut"] += int(not resp.get("complete", False) or parse_response(resp["body"])[1] not in FINISHED)
            if prev is not None and text.startswith(prev):
                chain.append((rid, text, roles))
            else:
                close(chain)
                chain = [(rid, text, roles)]
            prev = text
        close(chain)
    emit(packer.flush() if packer is not None else [])
    stats["windows"] = len(out)
    return out, stats


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model dir whose tokenizer + chat template render the rows")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="inp", help="conversations JSONL (needs --history-reasoning)")
    src.add_argument("--capture", help="SDK request-capture dir (<session>/<stem>.json + .response.json)")
    ap.add_argument("--out", required=True, help="output .roles.jsonl")
    ap.add_argument("--seq", type=int, default=16384)
    ap.add_argument("--score-reasoning-cap", type=int, default=0, help="score only the first N tokens of each "
                    "generated turn's thought; the rest stays in the text as unscored context (0 = off)")
    ap.add_argument("--stride", type=int, default=0, help="window step (default seq // 2)")
    ap.add_argument("--code-args", default=",".join(CODE_ARGS))
    ap.add_argument("--history-reasoning", choices=["keep", *HISTORY_CONTEXT],
                    help="how the serving client re-sent earlier turns' reasoning: keep = all of it (one render per "
                    "segment); strip = none; last-inline = only the newest, as <think>..</think> in its text "
                    "(Cerebriline SDK >= 4.100.260, automaticum's opencoti provider). strip / last-inline: one "
                    "example per assistant turn")
    ap.add_argument("--tool-keys", choices=("train", "context"), default="train",
                    help="--capture: score tool-call argument key names (train) or keep them as context, values scored "
                    "(bm-898 2026-11-30: for captures whose generated key order is not recorded)")
    ap.add_argument("--template-kwargs", help="--capture: the server's --chat-template-kwargs JSON (request "
                    "kwargs override it), e.g. '{\"enable_thinking\": true}'; '{}' when the server sets none")
    ap.add_argument("--loop-spans", help="--capture: JSONL {request, field, start, end} or {request, field: "
                    "tool_calls, index} (automaticum export)")
    ap.add_argument("--loop-lead-chars", type=int, default=0, help="lead-in role (4) on this many generated "
                    "characters before each loop span (--in: spans without their own \"lead\")")
    ap.add_argument("--loop-drop-code-detector", action="store_true", help="--capture: drop detector (non-guard) "
                    "text loop spans that read as code or sit in a ``` fence (re-drafted edits, quoted output)")
    ap.add_argument("--pack", action="store_true", help="examples shorter than --seq share windows "
                    "back to back (chat replay), instead of one padded window each")
    ap.add_argument("--tool-preamble", choices=["keep", "reasoning"], default="keep",
                    help="--in: assistant text beside a tool call; reasoning = move it into the reasoning (OpenAI-form "
                    "SFT sets on Gemma-4, whose template renders such text after the tool responses)")
    ap.add_argument("--max-tokens", type=int, default=0, help="--in: cut each rendered segment to this many tokens "
                    "(an SFT corpus's per-document cap); 0 = whole")
    ap.add_argument("--verify-server", help="--capture: llama-server URL; refuse examples whose /apply-template "
                    "prompt differs from the builder's render (answers cached in <out>.verify.jsonl)")
    ap.add_argument("--trajectory", action="store_true", help="--capture: one example per prefix chain of a session "
                    "(retries dropped, see build_trajectory) instead of one per request")
    ap.add_argument("--allow-live-capture", action="store_true", help="--capture: build from a capture dir that "
                    "a replay generate still holds or did not finish (a partial dataset)")
    a = ap.parse_args()
    if a.inp and not a.history_reasoning:
        raise SystemExit("--in needs --history-reasoning (keep | strip | last-inline)")
    if a.capture and a.template_kwargs is None:
        raise SystemExit("--capture needs --template-kwargs: the server's own template defaults are not in the body")
    if not a.out.endswith(".roles.jsonl"):
        raise SystemExit("--out must end in .roles.jsonl (the trainer recognises role data by that suffix)")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    TOOL_KEYS["mode"] = a.tool_keys
    print(f"OMK_TOOL_KEYS {a.tool_keys}", flush=True)
    REASONING_CAP.update(n=a.score_reasoning_cap, tok=tok)
    code_args, stride = tuple(a.code_args.split(",")), a.stride or a.seq // 2
    if a.capture:
        if not a.allow_live_capture:
            refuse_live_capture(Path(a.capture))
        items = read_capture(Path(a.capture), Path(a.loop_spans) if a.loop_spans else None, a.loop_lead_chars,
                             a.loop_drop_code_detector)
        verify = (TemplateVerifier(a.verify_server, Path(a.out + ".verify.jsonl")) if a.verify_server else None)
        if a.trajectory:
            if verify is not None:
                raise SystemExit("--trajectory does not take --verify-server (chains are checked by render prefix)")
            out, stats = build_trajectory(tok, items, a.seq, stride, json.loads(a.template_kwargs), code_args, a.pack)
        else:
            out, stats = build_capture(tok, items, a.seq, stride, json.loads(a.template_kwargs), code_args, verify,
                                       a.pack)
    else:
        rows = [json.loads(ln) for ln in Path(a.inp).open() if ln.strip()]
        for m in (m for r in rows for m in r.get("messages") or []):
            for ls in m.get("loop_spans") or []:
                ls.setdefault("lead", a.loop_lead_chars)
        out, stats = build(tok, rows, a.seq, stride, code_args, a.history_reasoning, a.pack, a.max_tokens,
                           a.tool_preamble)
    from .runctl import atomic_json, atomic_write

    data = "".join(json.dumps(w) + "\n" for w in out)
    stats = {**stats, "sha256": _sha(data), "complete": True}
    atomic_write(a.out, data)  # the data first: stats with complete=true never describe a file that is not there
    atomic_json(Path(a.out).with_suffix(".stats.json"), {**stats, "args": vars(a)})
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
