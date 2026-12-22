"""omk_qad.gguf_merge on a tiny synthetic qwen4exp-style GGUF.

Merged tensors are the byte concatenation of their halves, everything else is copied verbatim, a type-mismatched
pair stays split, and gguf_unmerge inverts the qwen35 merges.
"""

from __future__ import annotations

import gguf
import numpy as np
import pytest

from omk_qad.gguf_merge import merge_layout, verify, write_merged
from omk_qad.gguf_unmerge import unmerge


def _write(path, tensors, arch="qwen35"):
    w = gguf.GGUFWriter(str(path), arch=arch)
    w.add_uint32(f"{arch}.ssm.state_size", 2)
    w.add_uint32(f"{arch}.ssm.group_count", 1)
    w.add_uint32(f"{arch}.ssm.time_step_rank", 3)
    w.add_string("general.name", "tiny")
    for name, (arr, qt) in tensors.items():
        if qt is None:
            w.add_tensor(name, arr)
        else:
            q = gguf.quants.quantize(arr, qt)
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _tensors(path):
    return {t.name: (t.tensor_type, np.asarray(t.data).copy()) for t in gguf.GGUFReader(str(path)).tensors}


def test_merge_rejoins_bytes_and_keeps_the_rest(tmp_path):
    """Three pairs merge byte-for-byte, the mixed-type pair stays split, the rest is unchanged."""
    rng = np.random.default_rng(0)
    q8 = gguf.GGMLQuantizationType.Q8_0
    emb = 64
    t = {
        "blk.0.attn_qkv.weight": (rng.standard_normal((10, emb)).astype(np.float32), q8),
        "blk.0.attn_gate.weight": (rng.standard_normal((6, emb)).astype(np.float32), q8),
        "blk.0.ssm_beta.weight": (rng.standard_normal((3, emb)).astype(np.float32), None),
        "blk.0.ssm_alpha.weight": (rng.standard_normal((3, emb)).astype(np.float32), None),
        # 1-row halves: padding (up to 31 bytes) exceeds the row count, sizes must come from the block table
        "blk.0.hc_attn_down.weight": (rng.standard_normal((1, emb)).astype(np.float32), q8),
        "blk.0.hc_attn_inject.weight": (rng.standard_normal((1, emb)).astype(np.float32), q8),
        # a pair of different types stays split
        "blk.0.hc_ffn_down.weight": (rng.standard_normal((2, emb)).astype(np.float32), q8),
        "blk.0.hc_ffn_inject.weight": (rng.standard_normal((2, emb)).astype(np.float32), None),
        "blk.0.ffn_up.weight": (rng.standard_normal((5, emb)).astype(np.float32), q8),
        "output_norm.weight": (rng.standard_normal(emb).astype(np.float32), None),
    }
    src = tmp_path / "split.gguf"
    _write(src, t)
    before = _tensors(src)
    work = tmp_path / "work.gguf"
    work.write_bytes(src.read_bytes())

    rep = merge_layout(work)
    assert rep["merged"] == {"attn_qkv_gate": 1, "ssm_beta_alpha": 1, "hc_attn_down_inject": 1}
    assert len(rep["kept_split"]) == 1 and "hc_ffn_down" in rep["kept_split"][0]
    assert not (tmp_path / "work.gguf.merging").exists()

    got = _tensors(work)
    for a, b, m in (("attn_qkv", "attn_gate", "attn_qkv_gate"), ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
                    ("hc_attn_down", "hc_attn_inject", "hc_attn_down_inject")):
        ta, tb = before[f"blk.0.{a}.weight"], before[f"blk.0.{b}.weight"]
        tm = got.pop(f"blk.0.{m}.weight")
        assert tm[0] == ta[0] == tb[0]
        assert tm[1].tobytes() == ta[1].tobytes() + tb[1].tobytes()
        assert f"blk.0.{a}.weight" not in got and f"blk.0.{b}.weight" not in got
    for n in ("blk.0.hc_ffn_down.weight", "blk.0.hc_ffn_inject.weight", "blk.0.ffn_up.weight", "output_norm.weight"):
        assert got.pop(n)[1].tobytes() == before[n][1].tobytes()
    assert not got

    # the qwen35 merges round-trip through gguf_unmerge back to the split tensors
    back = tmp_path / "back.gguf"
    unmerge(str(work), str(back))
    rt = _tensors(back)
    for n in ("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"):
        assert rt[n][1].tobytes() == before[n][1].tobytes()


def test_verify_catches_a_changed_byte(tmp_path):
    """One flipped byte in the merged data fails the verify."""
    rng = np.random.default_rng(1)
    q8 = gguf.GGMLQuantizationType.Q8_0
    src = tmp_path / "split.gguf"
    _write(src, {"blk.0.attn_qkv.weight": (rng.standard_normal((4, 32)).astype(np.float32), q8),
                 "blk.0.attn_gate.weight": (rng.standard_normal((2, 32)).astype(np.float32), q8)})
    dst = tmp_path / "merged.gguf"
    write_merged(src, dst)
    assert verify(src, dst) == 1
    raw = bytearray(dst.read_bytes())
    raw[-40] ^= 0xFF
    dst.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="MERGE_VERIFY_FAIL"):
        verify(src, dst)
