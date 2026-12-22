"""bm-926 (owner 2026-12-22): a one-file roles eval set reports per-source families from its row ids."""

import json

import torch

from omk_qad.train import families_from_row_ids, family_of_row_id


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_family_of_row_id():
    """A row id names its source; capture-session ids group as sessions."""
    assert family_of_row_id("code_go/9d211be5") == "code_go"
    assert family_of_row_id("20261218-035434-e1db19/abc") == "sessions"
    assert family_of_row_id("opencode") == "opencode"


def test_families_from_row_ids_matches_rows(tmp_path):
    """Rows matched by tokens get their sources as families, largest first."""
    ids = ["swe/a", "code_go/b", "swe/c", "20261218-035434-e1db19/d"]
    xs = [[i, i + 1, i + 2] for i in range(4)]
    f = tmp_path / "eval.roles.jsonl"
    _write(f, [{"id": i, "ids": x, "role": [1, 1, 1]} for i, x in zip(ids, xs, strict=True)])
    ev = {"x": torch.tensor(xs, dtype=torch.int32), "family": torch.zeros(4, dtype=torch.int32),
          "families": ["eval.roles"]}
    out = families_from_row_ids(ev, [str(f)])
    assert out["families"] == ["swe", "code_go", "sessions"]
    assert [out["families"][k] for k in out["family"].tolist()] == ["swe", "code_go", "swe", "sessions"]


def test_families_from_row_ids_refuses_mismatch(tmp_path):
    """A row whose tokens differ from the file leaves the eval set unchanged."""
    f = tmp_path / "eval.roles.jsonl"
    _write(f, [{"id": "swe/a", "ids": [1, 2, 3], "role": [1, 1, 1]}])
    ev = {"x": torch.tensor([[9, 9, 9]], dtype=torch.int32), "family": torch.zeros(1, dtype=torch.int32),
          "families": ["eval.roles"]}
    said = []
    assert families_from_row_ids(ev, [str(f)], said.append) is ev
    assert "not row 0" in said[0]


def test_families_from_row_ids_leaves_multi_file_sets(tmp_path):
    """Eval sets with one family per file are left as they are."""
    ev = {"x": torch.zeros(2, 3, dtype=torch.int32), "family": torch.tensor([0, 1], dtype=torch.int32),
          "families": ["code", "tech"]}
    assert families_from_row_ids(ev, ["a.roles.jsonl", "b.roles.jsonl"]) is ev
