# SPDX-License-Identifier: Apache-2.0
"""Agentic runs (a harness's captured chat-completions requests) -> token sequences, checked against the server.

A harness does not ask the server for token ids, so each request is rendered again with the model's reference chat
encoding and CHECKED: the rendered prompt must have the server's ``usage.prompt_tokens``; the turn the model wrote,
rendered back as history, must extend the prompt and have ``usage.completion_tokens``. A turn that fails a check is
kept as context and never scored (counted, not guessed). Requests of one run whose prompt extends the previous
prompt + turn are one sequence (a trajectory) with one generated span per turn; a rewritten history (compaction)
starts a new sequence.

  python ids_trajectory.py --model DIR --runs DIR --tasks runs.tsv --out seqs.p2.jsonl [--render-kwargs JSON]

``--runs``: ``run-<id>/<stem>.json`` (``{body}``) + ``<stem>.response.json`` (``{status, body, complete}``; SSE or
JSON).
``--tasks``: ``run<TAB>task`` (the runs to take, e.g. the PASS runs). Writes ``{id, part, category, run, ids, spans}``
rows (``spans`` = ``[start, end]`` of each generated turn) and ``<out>.stats.json``.
"""
import argparse
import contextlib
import json
import sys
from collections import Counter
from pathlib import Path

try:
    from omk_qad.ids_corpus import classes, loop_suspect
except ImportError:  # run as a script (python -I ids_trajectory.py): the package root is not on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from omk_qad.ids_corpus import classes, loop_suspect


def parse_response(body: str) -> tuple[dict, str | None, dict]:
    """(assistant message, finish_reason, usage) of a chat-completions response: an SSE stream or one JSON body."""
    msg = {"role": "assistant", "reasoning_content": "", "content": ""}
    calls: dict[int, dict] = {}
    finish, usage = None, {}
    events = [json.loads(body)] if body.lstrip().startswith("{") else [
        json.loads(ln[5:]) for ln in body.splitlines() if ln.startswith("data:") and ln[5:].strip() != "[DONE]"]
    for ev in events:
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or ch.get("message") or {}
            msg["reasoning_content"] += d.get("reasoning_content") or d.get("reasoning") or ""
            msg["content"] += d.get("content") or ""
            for k, tc in enumerate(d.get("tool_calls") or []):
                c = calls.setdefault(tc.get("index", k),
                                     {"type": "function", "function": {"name": "", "arguments": ""}})
                c["id"] = tc.get("id") or c.get("id")
                fn = tc.get("function") or {}
                c["function"]["name"] += fn.get("name") or ""
                c["function"]["arguments"] += fn.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    return msg, finish, usage


def dict_args(messages: list[dict]) -> list[dict]:
    """Copies of the messages with tool-call arguments as objects (what a server hands its chat encoding)."""
    out = json.loads(json.dumps(messages))
    for m in out:
        for tc in m.get("tool_calls") or []:
            a = tc.get("function", {}).get("arguments")
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    tc["function"]["arguments"] = json.loads(a)
    return out


def render(tok, messages, tools, gen_prompt: bool, kw: dict) -> list[int]:
    """Token ids of the messages in the model's reference chat encoding."""
    ids = tok.apply_chat_template(dict_args(messages), tools=tools or [], add_generation_prompt=gen_prompt,
                                  tokenize=True, return_dict=True, **kw)["input_ids"]
    return list(ids[0]) if ids and isinstance(ids[0], (list, tuple)) else list(ids)


def try_render(tok, messages, tools, gen_prompt: bool, kw: dict) -> list[int] | None:
    """``render``, or None when the reference encoding refuses the messages.

    It refuses a tool call whose arguments are not valid JSON, which a length cut inside a call always leaves.
    """
    try:
        return render(tok, messages, tools, gen_prompt, kw)
    except ValueError:
        return None


def turn_stats(p: list[int], gen: list[int], a, st: Counter) -> dict | None:
    """Count one scored turn by token class (as ids_corpus does); returns a suspect record when it repeats itself."""
    k = classes(p, gen, a)
    for key in ("thinking", "answer", "tool", "end"):
        st[f"gen_{key}"] += k[key]
    thinks = bool(p) and p[-1] == a.think_open
    st["thinking_open"] += thinks
    st["empty_thinking"] += thinks and k["thinking"] <= 1
    st["tool_call_turns"] += a.call_open in gen
    sus = loop_suspect(thinks, gen, a)
    if sus is not None:
        st["suspects"] += 1
        return {"gen_tokens": len(gen), **sus}
    return None


def capped_tail(tail: list[int], msg: dict, want: int, end: int, think_close: int) -> list[int] | None:
    """The tokens of a turn cut by the token cap, when the re-render has exactly the server's completion count.

    A turn cut inside its thinking renders back as thinking + a closing tag the model never wrote; one cut inside its
    answer renders with an end token it never wrote. The cut point is taken only when it gives the server's count; a
    turn cut inside a tool call is never reconstructed.
    """
    if msg.get("tool_calls"):
        return None
    if not msg.get("content"):
        cut = tail.index(think_close) if think_close in tail else -1
    else:
        cut = len(tail) - 1 - tail[::-1].index(end) if end in tail else -1
    return tail[:cut] if cut == want else None


def run_sequences(tok, rdir: Path, kw: dict, end: int, st: Counter, ns=None, suspects: list | None = None):
    """The sequences of one run: ``(ids, spans)`` per prefix chain."""
    cur: list[int] = []
    spans: list[list[int]] = []
    for rf in sorted(f for f in rdir.glob("*.json") if not f.name.endswith(".response.json")):
        body = json.loads(rf.read_text()).get("body") or {}
        resp_f = rf.with_name(rf.name[:-5] + ".response.json")
        if not body.get("messages") or not resp_f.is_file():
            st["requests_skipped"] += 1
            continue
        st["requests"] += 1
        rec = json.loads(resp_f.read_text())
        p = try_render(tok, body["messages"], body.get("tools"), True, kw)
        gen, why = None, None
        if p is None:
            # the request itself cannot be rendered: it is neither context nor a scored turn, and it ends the chain
            st["requests_not_renderable"] += 1
            if cur and spans:
                yield cur, spans
            cur, spans = [], []
            continue
        if not rec.get("complete") or rec.get("status") != 200:
            why = "response_incomplete"
        else:
            a, finish, usage = parse_response(rec["body"])
            if finish == "length" and ns is not None and len(p) == usage.get("prompt_tokens"):
                full = try_render(tok, [*body["messages"], a], body.get("tools"), False, kw)
                if full is not None and full[:len(p)] == p:
                    gen = capped_tail(full[len(p):], a, usage.get("completion_tokens"), end, ns.think_close)
                why = None if gen is not None else "finish_length"
                st["turns_capped_kept"] += gen is not None
            elif finish not in ("stop", "tool_calls"):
                why = f"finish_{finish}"
            elif len(p) != usage.get("prompt_tokens"):
                why = "prompt_tokens_differ"
            else:
                full = try_render(tok, [*body["messages"], a], body.get("tools"), False, kw)
                tail = full[len(p):] if full is not None else []
                if full is None:
                    why = "turn_not_renderable"
                elif full[:len(p)] != p or end not in tail:
                    why = "turn_not_a_suffix"
                else:
                    tail = tail[:len(tail) - tail[::-1].index(end)]
                    if len(tail) != usage.get("completion_tokens"):
                        why = "completion_tokens_differ"
                    else:
                        gen = tail
        if cur and p[:len(cur)] == cur:
            cur = cur + p[len(cur):]
            st["requests_chained"] += 1
        else:
            if cur and spans:
                yield cur, spans
            cur, spans = list(p), []
            st["chains"] += 1
        if gen is None:
            st[f"unscored:{why}"] += 1
            continue
        spans.append([len(cur), len(cur) + len(gen)])
        cur = cur + gen
        st["turns_scored"] += 1
        st["gen_tokens"] += len(gen)
        if ns is not None:
            sus = turn_stats(p, gen, ns, st)
            if sus is not None and suspects is not None:
                suspects.append({"run": rdir.name, "request": rf.name, **sus})
    if cur and spans:
        yield cur, spans


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="omk_qad.ids_trajectory")
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="p2")
    ap.add_argument("--render-kwargs", type=json.loads,
                    default={"reasoning_effort": "high", "preserve_thinking": True})
    ap.add_argument("--end", type=int, default=248046)
    ap.add_argument("--think-open", type=int, default=248068)
    ap.add_argument("--think-close", type=int, default=248069)
    ap.add_argument("--call-open", type=int, default=248058)
    ap.add_argument("--call-close", type=int, default=248059)
    ap.add_argument("--suspect-r20", type=float, default=0.30)
    ap.add_argument("--suspect-r50", type=float, default=0.10)
    ap.add_argument("--suspect-tool-r50", type=float, default=0.60)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    st, per_run, suspects = Counter(), {}, []
    out = Path(a.out)
    with open(out.with_suffix(".tmp"), "w") as w:
        for ln in Path(a.tasks).open():
            if not ln.strip():
                continue
            run, task = ln.rstrip("\n").split("\t")[:2]
            rdir = Path(a.runs) / f"run-{run}"
            if not rdir.is_dir():
                st["runs_missing"] += 1
                continue
            st["runs"] += 1
            before = Counter(st)
            seqs = run_sequences(tok, rdir, a.render_kwargs, a.end, st, a, suspects)
            for k, (ids, spans) in enumerate(seqs):
                st["sequences"] += 1
                st["tokens"] += len(ids)
                w.write(json.dumps({"id": f"{run}/{k}", "part": a.part, "category": task, "run": run, "ids": ids,
                                    "spans": spans}) + "\n")
            per_run[run] = {"task": task, **{k: v - before[k] for k, v in st.items() if v != before[k]}}
            print(f"TRAJ_RUN {run} {task} {per_run[run]}", flush=True)
    out.with_suffix(".tmp").replace(out)
    for sus in suspects:
        sus["part"], sus["category"] = a.part, per_run.get(sus["run"].removeprefix("run-"), {}).get("task")
    Path(str(out) + ".suspects.jsonl").write_text("".join(json.dumps(x) + "\n" for x in suspects))
    by_task: dict[str, Counter] = {}
    for r in per_run.values():
        by_task.setdefault(r["task"], Counter()).update({k: v for k, v in r.items() if k != "task"})
    stats = {"total": dict(st), "by_task": {t: dict(c) for t, c in sorted(by_task.items())}, "runs": per_run,
             "args": vars(a)}
    Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=1))
    print("TRAJ_DONE", dict(st))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
