"""omk_qad.gguf_unmerge on a tiny synthetic qwen35-style GGUF: the merged rows come out as byte slices."""

from __future__ import annotations

import gguf
import numpy as np
import pytest

from omk_qad.gguf_unmerge import unmerge


def _write(path, tensors, arch="qwen35", d_state=2, n_group=1, n_v=3):
    w = gguf.GGUFWriter(str(path), arch=arch)
    w.add_uint32(f"{arch}.ssm.state_size", d_state)
    w.add_uint32(f"{arch}.ssm.group_count", n_group)
    w.add_uint32(f"{arch}.ssm.time_step_rank", n_v)
    w.add_string("general.name", "tiny")
    for name, arr in tensors.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_unmerge_splits_rows_and_keeps_everything_else(tmp_path):
    """Merged rows become byte slices under the old names; other tensors unchanged; never overwrites."""
    rng = np.random.default_rng(0)
    key_dim, value_dim, n_v, emb = 2 * 1, 2 * 3, 3, 4
    qkvg = rng.standard_normal((2 * key_dim + 2 * value_dim, emb)).astype(np.float32)
    ba = rng.standard_normal((2 * n_v, emb)).astype(np.float32)
    other = rng.standard_normal((5, emb)).astype(np.float32)
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    _write(src, {"blk.0.attn_qkv_gate.weight": qkvg, "blk.0.ssm_beta_alpha.weight": ba, "blk.0.ffn_up.weight": other})

    line = unmerge(str(src), str(dst))
    assert line.startswith("UNMERGE_OK 2 split, tensors 3 -> 5")
    got = {t.name: np.asarray(t.data) for t in gguf.GGUFReader(str(dst)).tensors}
    cut = 2 * key_dim + value_dim
    assert np.array_equal(got["blk.0.attn_qkv.weight"], qkvg[:cut])
    assert np.array_equal(got["blk.0.attn_gate.weight"], qkvg[cut:])
    assert np.array_equal(got["blk.0.ssm_beta.weight"], ba[:n_v])
    assert np.array_equal(got["blk.0.ssm_alpha.weight"], ba[n_v:])
    assert np.array_equal(got["blk.0.ffn_up.weight"], other)
    assert not any("qkv_gate" in n or "beta_alpha" in n for n in got)
    assert not (tmp_path / "out.gguf.partial").exists()

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        unmerge(str(src), str(dst))
