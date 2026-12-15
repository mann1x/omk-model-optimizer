"""omk_qad.ids_trajectory: prefix chains, the server-count checks, an unscored turn stays context."""
import json
from collections import Counter
from types import SimpleNamespace

from omk_qad.ids_trajectory import capped_tail, parse_response, run_sequences, turn_stats

END = 9


class Tok:
    """One id per character; a turn is opener (1 assistant, 2 other) + characters + END; the generation prompt is 1."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, **kw):
        """Token ids of the messages."""
        ids = []
        for m in messages:
            text = (m.get("reasoning_content") or "") + (m.get("content") or "")
            ids += [1 if m["role"] == "assistant" else 2] + [ord(c) for c in text] + [END]
        return {"input_ids": ids + ([1] if add_generation_prompt else [])}


def _write(d, k, messages, answer, prompt_tokens, completion_tokens, finish="stop"):
    (d / f"{k:04d}.json").write_text(json.dumps({"body": {"messages": messages}}))
    body = {"choices": [{"message": {"content": answer}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}}
    (d / f"{k:04d}.response.json").write_text(json.dumps({"complete": True, "status": 200, "body": json.dumps(body)}))


def test_sse_and_json_bodies_parse_alike():
    """A stream of deltas gives the message, the finish reason and the usage."""
    sse = "\n\n".join(["data: " + json.dumps({"choices": [{"delta": {"reasoning": "r"}}]}),
                       "data: " + json.dumps({"choices": [{"delta": {"content": "c"}, "finish_reason": "stop"}],
                                              "usage": {"prompt_tokens": 3}}), "data: [DONE]", ""])
    m, fin, usage = parse_response(sse)
    assert (m["reasoning_content"], m["content"], fin, usage["prompt_tokens"]) == ("r", "c", "stop", 3)


def test_chain_and_checks(tmp_path):
    """Two chained requests are one sequence; a turn whose token count differs from the server's is not scored."""
    d = tmp_path / "run-x"
    d.mkdir()
    u1 = [{"role": "user", "content": "ab"}]
    _write(d, 1, u1, "cd", 5, 3)  # prompt [2 a b 9 1] = 5; turn [c d 9] = 3
    u2 = [*u1, {"role": "assistant", "content": "cd"}, {"role": "user", "content": "e"}]
    _write(d, 2, u2, "f", 12, 99)  # the server's completion count differs from the render's 2: context only
    st = Counter()
    seqs = list(run_sequences(Tok(), d, {}, END, st))
    assert len(seqs) == 1 and seqs[0][1] == [[5, 8]] and len(seqs[0][0]) == 12
    assert st["turns_scored"] == 1 and st["unscored:completion_tokens_differ"] == 1 and st["requests_chained"] == 1


def test_wrong_prompt_count_is_not_scored(tmp_path):
    """A prompt whose rendered length is not the server's prompt_tokens scores nothing."""
    d = tmp_path / "run-y"
    d.mkdir()
    _write(d, 1, [{"role": "user", "content": "ab"}], "cd", 6, 3)
    st = Counter()
    assert not list(run_sequences(Tok(), d, {}, END, st)) and st["unscored:prompt_tokens_differ"] == 1


def test_turn_stats_classes_and_suspect():
    """A turn is counted by class; a turn that repeats one 60-token block inside its answer is a suspect."""
    a = SimpleNamespace(think_open=68, think_close=69, call_open=58, call_close=59, end=END, suspect_r20=0.3,
                        suspect_r50=0.1)
    st = Counter()
    assert turn_stats([5, 68], [1, 2, 69, 3, 58, 4, 59, END], a, st) is None
    assert (st["gen_thinking"], st["gen_answer"], st["gen_tool"], st["gen_end"]) == (3, 1, 3, 1)
    assert st["thinking_open"] == 1 and st["empty_thinking"] == 0 and st["tool_call_turns"] == 1
    block = list(range(100, 160))
    sus = turn_stats([5, 68], [69, *block, *block, *block, END], a, st)
    assert sus and sus["repeat50"] > 0.5 and st["suspects"] == 1 and st["empty_thinking"] == 1


def test_edit_call_is_not_a_loop_but_a_tripled_block_is():
    """An edit call carrying the old text next to the new one is by design; the same block three times is not."""
    a = SimpleNamespace(think_open=68, think_close=69, call_open=58, call_close=59, end=END, suspect_r20=0.3,
                        suspect_r50=0.1, suspect_tool_r50=0.6)
    block = list(range(100, 200))
    assert turn_stats([5, 68], [69, 58, *block, 7, *block, 59, END], a, Counter()) is None
    sus = turn_stats([5, 68], [69, 58, *block, *block, *block, *block, 59, END], a, Counter())
    assert sus and sus["where"] == "tool"


def test_capped_tail_needs_the_servers_count():
    """A turn cut in its thinking is kept up to the closing tag the render added, only at the server's count."""
    tail = [1, 2, 3, 69, END]
    assert capped_tail(tail, {"content": ""}, 3, END, 69) == [1, 2, 3]
    assert capped_tail(tail, {"content": ""}, 4, END, 69) is None
    assert capped_tail([1, 69, 2, 3, END], {"content": "x"}, 4, END, 69) == [1, 69, 2, 3]
    assert capped_tail(tail, {"content": "", "tool_calls": [{}]}, 3, END, 69) is None


class Picky(Tok):
    """Refuses any message containing '!', as the reference encoding refuses a tool call with broken arguments."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, **kw):
        """Token ids, or ValueError."""
        if any("!" in (m.get("content") or "") for m in messages):
            raise ValueError("tool arguments not valid JSON")
        return super().apply_chat_template(messages, tools, add_generation_prompt, **kw)


def test_unrenderable_turn_and_request(tmp_path):
    """A turn the encoding refuses is context only; a request it refuses ends the chain; the rest is still built."""
    d = tmp_path / "run-z"
    d.mkdir()
    u1 = [{"role": "user", "content": "ab"}]
    _write(d, 1, u1, "cd", 5, 3)
    u2 = [*u1, {"role": "assistant", "content": "cd"}, {"role": "user", "content": "e"}]
    _write(d, 2, u2, "f!", 12, 3)  # the turn cannot be rendered back: not scored
    u3 = [*u2, {"role": "assistant", "content": "f!"}, {"role": "user", "content": "g"}]
    _write(d, 3, u3, "h", 18, 2)   # the request itself cannot be rendered: ends the chain
    _write(d, 4, [{"role": "user", "content": "xy"}], "z", 5, 2)
    st = Counter()
    seqs = list(run_sequences(Picky(), d, {}, END, st))
    assert [s[1] for s in seqs] == [[[5, 8]], [[5, 7]]]
    assert st["unscored:turn_not_renderable"] == 1 and st["requests_not_renderable"] == 1 and st["turns_scored"] == 2
