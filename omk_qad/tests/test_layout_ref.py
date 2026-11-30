"""omk_qad.layout --ref: per-tensor types read from a published GGUF.

bm-903, owner 2026-11-30: "the layout is known for all quants".
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from omk_qad.layout import ref_types

LC = Path("/opt/llama.cpp")


def _gguf(path, names):
    sys.path.insert(0, str(LC / "gguf-py"))
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "qwen35")
    for name in names:
        w.add_tensor(name, np.zeros((32, 32), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.fixture
def need_gguf():
    """Skip without llama.cpp's gguf-py."""
    if not (LC / "gguf-py").exists():
        pytest.skip("no llama.cpp gguf-py")


def test_split_names_map_onto_merged(need_gguf, tmp_path):
    """attn_qkv + attn_gate -> attn_qkv_gate, ssm_beta + ssm_alpha -> ssm_beta_alpha, the rest by name."""
    f = tmp_path / "r.gguf"
    _gguf(f, ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight",
              "blk.0.ffn_down.weight"])
    names = ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.0.ffn_down.weight"]
    assert ref_types(f, LC, names) == dict.fromkeys(names, "F32")


def test_unused_or_missing_tensors_are_refused(need_gguf, tmp_path):
    """A --ref layout reproduces the whole file or is not made."""
    f = tmp_path / "r.gguf"
    _gguf(f, ["blk.0.ffn_down.weight", "blk.0.ffn_up.weight"])
    with pytest.raises(SystemExit, match="RUN_REFUSED"):
        ref_types(f, LC, ["blk.0.ffn_down.weight"])
    with pytest.raises(SystemExit, match="RUN_REFUSED"):
        ref_types(f, LC, ["blk.0.ffn_down.weight", "blk.0.ffn_up.weight", "blk.0.ffn_gate.weight"])
