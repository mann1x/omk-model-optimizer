"""omk_qad.imatrix.from_gguf: a split QAD target reads the fused llama.cpp tensor's statistics (bm-903, qwen35)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from omk_qad.imatrix import from_gguf, fused_name

LLAMA_CPP = Path("/opt/llama.cpp")


def test_fused_name():
    """Only the four qwen35 split stems map to a fused name."""
    assert fused_name("blk.3.attn_qkv.weight") == "blk.3.attn_qkv_gate.weight"
    assert fused_name("blk.3.attn_gate.weight") == "blk.3.attn_qkv_gate.weight"
    assert fused_name("blk.7.ssm_alpha.weight") == "blk.7.ssm_beta_alpha.weight"
    assert fused_name("blk.3.attn_q.weight") is None and fused_name("output.weight") is None


@pytest.mark.skipif(not (LLAMA_CPP / "gguf-py").is_dir(), reason="needs llama.cpp gguf-py")
def test_split_targets_read_the_fused_entry(tmp_path):
    """An AC imatrix written with fused names weights every split target; both halves get the same statistics."""
    sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
    import gguf

    cols = 8
    sums = np.arange(1, cols + 1, dtype=np.float32)[None]
    w = gguf.GGUFWriter(str(tmp_path / "ac.gguf"), arch="imatrix")
    w.add_type("imatrix")
    w.add_tensor("blk.0.attn_qkv_gate.weight.in_sum2", sums)
    w.add_tensor("blk.0.attn_qkv_gate.weight.counts", np.array([5.0], dtype=np.float32))
    w.add_tensor("blk.0.attn_q.weight.in_sum2", 2 * sums)
    w.add_tensor("blk.0.attn_q.weight.counts", np.array([5.0], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tg = {"blk.0.attn_qkv.weight": "model.layers.0.linear_attn.in_proj_qkv.weight",
          "blk.0.attn_gate.weight": "model.layers.0.linear_attn.in_proj_z.weight",
          "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj.weight"}
    layout = {"targets": {g: {"src": p, "colperm": None} for g, p in tg.items()}}
    rec = from_gguf(tmp_path / "ac.gguf", layout, LLAMA_CPP)
    assert set(rec["entries"]) == set(tg.values()) and rec["unmapped"] == 0
    for p in ("model.layers.0.linear_attn.in_proj_qkv.weight", "model.layers.0.linear_attn.in_proj_z.weight"):
        assert torch.equal(rec["entries"][p]["sums"].float(), torch.from_numpy(sums))



@pytest.mark.skipif(not (LLAMA_CPP / "gguf-py").is_dir(), reason="needs llama.cpp gguf-py")
def test_the_trainer_loads_a_gguf_imatrix_through_the_layout(tmp_path):
    """bm-903 2026-11-30: build_student / export read --imatrix with load_any; a bare .gguf crashed in torch.load."""
    import inspect

    from omk_qad import train
    from omk_qad.imatrix import load_any

    test_split_targets_read_the_fused_entry(tmp_path)  # writes tmp_path / "ac.gguf"
    tg = {"blk.0.attn_qkv.weight": "model.layers.0.linear_attn.in_proj_qkv.weight",
          "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj.weight"}
    layout = {"targets": {g: {"src": p, "colperm": None} for g, p in tg.items()}}
    rec = load_any(tmp_path / "ac.gguf", layout, LLAMA_CPP)
    assert set(rec["entries"]) == set(tg.values()) and rec["unmapped"] == 0
    for fn in (train.build_student, train.phase_export):
        src = inspect.getsource(fn)
        assert "load_any(Path(a.imatrix)" in src and "load_imatrix(Path(a.imatrix))" not in src
