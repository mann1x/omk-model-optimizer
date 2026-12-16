# SPDX-License-Identifier: Apache-2.0
"""ids_windows: exact-id sequences -> the trainer's ``.roles.jsonl`` windows (no model, no tokenizer)."""

import json
import subprocess
import sys

import numpy as np

from omk_qad.ids_windows import GroupPacker, build, seq_roles


def _rows():
    """Two answered prompts, one long one, one trajectory, one image row, one with nothing generated."""
    return [
        {"id": "a/1", "part": "p1", "category": "chat", "prompt_ids": [1, 2, 3], "gen_ids": [4, 5]},
        {"id": "a/2", "part": "p1", "category": "chat", "prompt_ids": [6], "gen_ids": [7, 8, 9]},
        {"id": "c/1", "part": "p3", "category": "go", "prompt_ids": list(range(100, 110)),
         "gen_ids": list(range(200, 230))},
        {"id": "r/0", "part": "p2", "category": "task", "run": "r", "ids": list(range(300, 312)),
         "spans": [[2, 5], [8, 12]]},
        {"id": "i/1", "part": "pimg", "category": "chart", "prompt_ids": [1, 248056, 2], "gen_ids": [3]},
        {"id": "e/1", "part": "p1", "category": "chat", "prompt_ids": [1, 2], "gen_ids": []},
    ]


def test_roles_of_both_schemas():
    """Generated tokens are role 1, prompt and context tokens role 0."""
    ids, roles = seq_roles(_rows()[0])
    assert ids == [1, 2, 3, 4, 5] and roles.tolist() == [0, 0, 0, 1, 1]
    ids, roles = seq_roles(_rows()[3])
    assert roles.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1]


def test_packer_separates_sequences_and_pads():
    """Two short sequences share a window, the separator is context."""
    p = GroupPacker(12, 0, 99)
    assert p.add("x", [1, 2], np.array([0, 1], np.int8)) == []
    assert p.add("y", [3, 4, 5], np.array([0, 1, 1], np.int8)) == []
    ((name, ids, roles),) = p.flush()
    assert name == "x+y" and ids == [1, 2, 99, 3, 4, 5, 0, 0, 0, 0, 0, 0]
    assert roles.tolist() == [0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]


def test_every_generated_token_is_scored_exactly_once(tmp_path):
    """Windows of 16: packing, a long sequence cut with overlap, drops; the scored tokens are the generated ones."""
    src = tmp_path / "seqs.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    got = []
    stats = build([str(src)], lambda g, n, x, r: got.append((g, n, x, r)), 16, 8, 0, 0, {248056})
    assert stats["dropped"] == {"media_tokens": 1, "nothing_generated": 1} and stats["sequences"] == 4
    assert stats["groups"] == {"p1/chat": 1, "p2": 1, "p3/go": len([1 for g, *_ in got if g == "p3/go"])}
    scored = sorted(t for _, _, x, r in got for t, q in zip(x, r.tolist()) if q == 1)
    want = sorted([4, 5, 7, 8, 9, *range(200, 230), 302, 303, 304, 308, 309, 310, 311])
    assert scored == want and all(len(x) == 16 and len(r) == 16 for _, _, x, r in got)
    assert stats["tokens_by_role"][1] == len(want)


def test_cli_writes_shuffled_windows_and_stats(tmp_path):
    """The file and its stats agree (window count, sha256); the seed fixes the order."""
    import hashlib

    src = tmp_path / "seqs.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    outs = []
    for name in ("a", "b"):
        out = tmp_path / f"{name}.roles.jsonl"
        cmd = [sys.executable, "-m", "omk_qad.ids_windows", "--seqs", str(src), "--out", str(out), "--seq", "16",
               "--pad", "0"]
        subprocess.run(cmd, check=True, capture_output=True)
        stats = json.loads(out.with_suffix(".stats.json").read_text())
        data = out.read_bytes()
        assert stats["complete"] and stats["windows"] == data.count(b"\n")
        assert stats["sha256"] == hashlib.sha256(data).hexdigest()
        outs.append(data)
    assert outs[0] == outs[1]


def test_cuts_drop_the_loop_of_an_answered_prompt(tmp_path):
    """``cuts`` keeps a turn's generated tokens up to the cut: the rest is neither scored nor context."""
    import pytest

    src = tmp_path / "seqs.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    got = []
    stats = build([str(src)], lambda g, n, x, r: got.append((n, x, r)), 64, 32, 0, 0, {248056}, {"p3/c/1": 4})
    assert stats["cut"] == 1 and stats["cut_tokens"] == 26
    ids = [t for _, x, _ in got for t in x]
    assert {200, 201, 202, 203} <= set(ids) and not set(range(204, 230)) & set(ids)
    assert sum(int(r.sum()) for _, _, r in got) == 2 + 3 + 4 + 7  # a/1, a/2, the cut c/1, the trajectory
    stats = build([str(src)], lambda *_: None, 64, 32, 0, 0, {248056}, {"p3/c/1": 4, "p9_eval/x/1": 7})
    assert stats["cut"] == 1  # an id of a part that is not being built is not this build's business
    for bad in ({"p3/c/9": 4}, {"p3/c/1": 31}, {"p2/r/0": 2}):  # unknown id, beyond the turn, a trajectory
        with pytest.raises(ValueError, match="--cuts"):
            build([str(src)], lambda *_: None, 64, 32, 0, 0, {248056}, bad)
