"""omk_qad.gguf_swap on tiny GGUFs: the named tensors carry the donor's bytes, every other byte is unchanged."""

from __future__ import annotations

import gguf
import numpy as np
import pytest

from omk_qad.gguf_swap import swap


def _write(path, tensors):
    w = gguf.GGUFWriter(str(path), arch="qwen35")
    w.add_string("general.name", "tiny")
    for name, arr in tensors.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_swap_replaces_only_the_matched_tensors(tmp_path):
    """ssm_a from the donor; the rest byte-identical to ours; refusals for overwrite / shape / no match."""
    rng = np.random.default_rng(0)
    ours = {f"blk.{i}.ssm_a": rng.standard_normal(8).astype(np.float32) for i in range(3)}
    ours |= {f"blk.{i}.attn_qkv.weight": rng.standard_normal((4, 32)).astype(np.float32) for i in range(3)}
    donor = {k: (v + 1.0 if k.endswith("ssm_a") else v * 0) for k, v in ours.items()}
    donor["blk.1.ssm_a"] = ours["blk.1.ssm_a"].copy()  # one tensor already equal
    _write(tmp_path / "ours.gguf", ours)
    _write(tmp_path / "donor.gguf", donor)
    rep = swap(tmp_path / "ours.gguf", tmp_path / "donor.gguf", tmp_path / "out.gguf", [r"blk\.[0-9]+\.ssm_a"])
    assert rep["n_swapped"] == 3 and rep["n_changed"] == 2
    r = gguf.GGUFReader(str(tmp_path / "out.gguf"))
    got = {t.name: np.asarray(t.data).reshape(-1) for t in r.tensors}
    for k, v in ours.items():
        want = donor[k] if k.endswith("ssm_a") else v
        assert np.array_equal(got[k], want.reshape(-1)), k
    a, b = (tmp_path / "ours.gguf").read_bytes(), (tmp_path / "out.gguf").read_bytes()
    assert len(a) == len(b) and 0 < sum(x != y for x, y in zip(a, b, strict=True)) <= 2 * 8 * 4  # 2 tensors x 8 f32
    with pytest.raises(SystemExit, match="never overwritten"):
        swap(tmp_path / "ours.gguf", tmp_path / "donor.gguf", tmp_path / "out.gguf", [r"blk\.0\.ssm_a"])
    _write(tmp_path / "bad.gguf", ours | {"blk.0.ssm_a": np.zeros(16, np.float32)})
    with pytest.raises(SystemExit, match="type/shape"):
        swap(tmp_path / "ours.gguf", tmp_path / "bad.gguf", tmp_path / "o2.gguf", [r"blk\.0\.ssm_a"])
    with pytest.raises(SystemExit, match="no tensor"):
        swap(tmp_path / "ours.gguf", tmp_path / "donor.gguf", tmp_path / "o3.gguf", ["nope"])
