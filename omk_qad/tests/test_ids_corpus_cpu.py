"""omk_qad.ids_corpus: token classes, repeat share, card counts from a capture with exact ids."""
import json
from types import SimpleNamespace

from omk_qad.ids_corpus import classes, main, repeat_share

A = SimpleNamespace(think_open=90, think_close=91, call_open=92, call_close=93, end=99, image=80)


def test_classes_follow_the_ids():
    """Thinking until the close id, tool call between its ids, the end id apart."""
    c = classes([1, 2, 90], [5, 6, 91, 7, 92, 8, 8, 93, 99], A)
    assert (c["thinking"], c["answer"], c["tool"], c["end"]) == (3, 1, 4, 1)
    assert classes([1, 2], [5, 99], A)["answer"] == 1  # no open think: the turn starts as an answer


def test_repeat_share():
    """No repeats in a ramp, almost all in a short cycle."""
    assert repeat_share(list(range(100)), 10) == 0.0
    assert repeat_share([1, 2, 3, 4, 5] * 40, 10) > 0.9


def _resp(prompt, gen, finish="stop", tool=False):
    msg = {"content": "x", "tool_calls": [{}] if tool else None}
    body = {"prompt_token_ids": prompt, "choices": [{"finish_reason": finish, "token_ids": gen, "message": msg}],
            "usage": {"completion_tokens": len(gen)}}
    return {"complete": True, "status": 200, "body": json.dumps(body)}


def test_card_counts(tmp_path):
    """Answered / error / missing rows and the per-class counts of a small capture."""
    cap = tmp_path / "cap"
    (cap / "a").mkdir(parents=True)
    prompts = tmp_path / "p.jsonl"
    prompts.write_text("".join(json.dumps({"id": f"a/{i}", "category": "a"}) + "\n" for i in range(5)))
    (cap / "a" / "0.response.json").write_text(json.dumps(_resp([1, 80, 80, 90], [5, 91, 6, 99])))
    (cap / "a" / "1.response.json").write_text(json.dumps(_resp([1, 90], [91, 92, 7, 93, 99], "tool_calls", True)))
    (cap / "a" / "2.response.json").write_text(json.dumps(_resp([1, 90], [5] * 30, "length")))
    (cap / "a" / "3.response.json").write_text(json.dumps({"complete": False, "status": None, "body": ""}))
    out = tmp_path / "out"
    args = ["--part", f"x={cap}={prompts}", "--out", str(out), "--think-open", "90", "--think-close", "91",
            "--call-open", "92", "--call-close", "93", "--end", "99", "--image", "80"]
    assert main(args) == 0
    t = json.loads((out / "card.json").read_text())["parts"]["x"]["total"]
    assert (t["rows"], t["answered"], t["error"], t["missing"]) == (5, 3, 1, 1)
    assert t["image_tokens"] == 2 and t["empty_thinking"] == 1 and t["capped"] == 1 and t["tool_call_turns"] == 1
    assert t["gen_tool"] == 3 and t["no_end_token"] == 0
    rows = [json.loads(ln) for ln in (out / "seqs.x.jsonl").open()]
    assert [r["id"] for r in rows] == ["a/0", "a/1", "a/2"] and rows[0]["gen_ids"] == [5, 91, 6, 99]
