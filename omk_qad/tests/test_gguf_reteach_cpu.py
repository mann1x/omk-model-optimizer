# SPDX-License-Identifier: Apache-2.0
"""gguf_reteach: the same windows with another model's top-K as the teacher (no engine: a fake teacher)."""

import pytest
import torch

from omk_qad import gguf_reteach as R

K, TOPK, SEQ, ROWS = 3, 5, 12, 7


class Fake:
    """Top-K of a position = (token + j) with log-probs -j, for j < TOPK; counts its calls."""

    def __init__(self):
        """No engine."""
        self.calls = 0

    def __call__(self, x, want):
        """The GGUFTeacher answer for one row."""
        self.calls += 1
        s = x.shape[1]
        idx = (x[0, :-1, None] + torch.arange(TOPK)[None]).int()[None]
        val = (-torch.arange(TOPK).float())[None, None].expand(1, s - 1, TOPK).half()
        assert want.shape == (1, s - 1)
        return idx, val, 0.0


@pytest.fixture
def ev(tmp_path):
    """A 7-row eval set: row r scores r + 1 positions, row 5 none."""
    torch.manual_seed(0)
    role = torch.zeros(ROWS, SEQ, dtype=torch.int8)
    for r in range(ROWS):
        role[r, 3 : 4 + r] = 1 + r % 4  # row r scores r + 1 positions, the last at 3 + r
    role[5] = 0  # a row with nothing to score
    d = {"x": torch.randint(0, 100, (ROWS, SEQ), dtype=torch.int32), "role": role,
         "idx": torch.zeros(ROWS, SEQ - 1, K, dtype=torch.int32), "val": torch.zeros(ROWS, SEQ - 1, K).half(),
         "families": ["a", "b"], "family": torch.arange(ROWS) % 2}
    f = tmp_path / "eval.pt"
    torch.save(d, f)
    return d, str(f), tmp_path


def test_rows_follow_the_scorer(ev):
    """Same row choice as gguf_score for stride / order / max-rows."""
    d, _, _ = ev
    assert R.chosen_rows(d["role"], 3, "index", 0) == [0, 3, 6]
    assert R.chosen_rows(d["role"], 1, "scored", 2) == [6, 4]


def test_reteach_keeps_tokens_and_takes_the_reference_topk(ev):
    """Tokens and roles are the source's; idx / val are the reference's top-K at scored positions only."""
    d, f, tmp = ev
    fake = Fake()
    res = R.reteach("ref.gguf", f, str(tmp / "out.pt"), str(tmp / "parts"), stride=2, topk=TOPK, teacher=fake)
    assert res["out"] and res["rows"] == 4 and res["missing"] == 0 and fake.calls == 4
    new = torch.load(tmp / "out.pt", weights_only=False)
    assert new["source_rows"] == [0, 2, 4, 6] and new["families"] == ["a", "b"] and new["teacher_gguf"] == "ref.gguf"
    assert new["family"].tolist() == [0, 0, 0, 0] and new["idx"].shape == (4, SEQ - 1, K)
    for i, r in enumerate(new["source_rows"]):
        assert torch.equal(new["x"][i], d["x"][r]) and torch.equal(new["role"][i], d["role"][r])
        want = d["role"][r, 1:] > 0
        assert torch.equal(new["idx"][i][want], (d["x"][r, :-1, None] + torch.arange(K)[None]).int()[want])
        assert torch.equal(new["val"][i][want], (-torch.arange(K).float()).half().expand(int(want.sum()), K))
        assert not new["idx"][i][~want].any() and not new["val"][i][~want].any()
    assert res["scored"] == int((d["role"][[0, 2, 4, 6], 1:] > 0).sum())


def test_resume_shards_and_a_row_without_scored_positions(ev):
    """Shards share the parts; a finished row is never computed again; the last run assembles."""
    _, f, tmp = ev
    a, b = Fake(), Fake()
    r0 = R.reteach("ref.gguf", f, str(tmp / "o.pt"), str(tmp / "p"), topk=TOPK, shard=(0, 2), teacher=a)
    assert not r0["out"] and r0["missing"] == 3 and not (tmp / "o.pt").exists()
    r1 = R.reteach("ref.gguf", f, str(tmp / "o.pt"), str(tmp / "p"), topk=TOPK, shard=(1, 2), teacher=b)
    # shard 1 takes every second of the rows still to do when it starts (3 are left: it takes 1)
    assert r1["missing"] == 2 and a.calls == 4 and b.calls == 1
    c = Fake()
    r2 = R.reteach("ref.gguf", f, str(tmp / "o.pt"), str(tmp / "p"), topk=TOPK, teacher=c)
    assert r2["out"] and r2["rows"] == ROWS and c.calls == 1  # row 5 has nothing to score: no engine call
    d = Fake()
    r3 = R.reteach("ref.gguf", f, str(tmp / "o2.pt"), str(tmp / "p"), topk=TOPK, stride=3, teacher=d)
    assert r3["out"] and d.calls == 0  # every row comes from the parts
    assert not torch.load(tmp / "o.pt", weights_only=False)["idx"][5].any()


def test_topk_below_the_sets_k_is_refused(ev):
    """The engine must return at least the set's K."""
    _, f, tmp = ev
    with pytest.raises(SystemExit, match="GGUF_RETEACH"):
        R.reteach("ref.gguf", f, str(tmp / "o.pt"), str(tmp / "p"), topk=2, teacher=Fake())
