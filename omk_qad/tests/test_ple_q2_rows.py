# SPDX-License-Identifier: Apache-2.0
"""bm-926: the Q2_0 n-gram table held during training (ple_table.Q2Rows) serves exactly ggml's Q2_0 values."""

import json

import numpy as np
import torch

from omk_qad import ple_q2_0, ple_table


def _table(rows: int = 257, dim: int = 128, seed: int = 0) -> tuple[np.ndarray, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows * dim // 64, 64, generator=g) * 0.05
    x[::7] = 0.0  # all-zero groups: d = 0
    codes, d = ple_q2_0.encode(x, search=True)
    raw = ple_q2_0.pack(codes, d).reshape(rows, dim // 64 * ple_q2_0.BLOCK_BYTES)
    return raw, x


def test_lookup_equals_ggml_decode():
    """A lookup returns ggml's dequantize_row_q2_0 of the stored bytes, in float32 and as bf16."""
    raw, _ = _table()
    mod = ple_table.Q2Rows(torch.from_numpy(raw.copy()), 128, dtype=torch.float32)
    ids = torch.tensor([[0, 5, 256], [3, 3, 100]])
    got = mod(ids)
    ref = ple_q2_0.decode(raw[ids.flatten().numpy()]).reshape(2, 3, 128)
    assert torch.equal(got, torch.from_numpy(ref))
    assert mod(ids).dtype == torch.float32
    bf = ple_table.Q2Rows(torch.from_numpy(raw.copy()), 128)(ids)
    assert torch.equal(bf, torch.from_numpy(ref).to(torch.bfloat16))


def test_read_q2_table_and_install(tmp_path):
    """read_q2_table returns the file's bytes as uint8 [rows, 36] with its metadata."""
    raw, _ = _table(rows=64)
    p = tmp_path / "t.ple_q2_0.raw"
    raw.tofile(p)
    meta = {"format": "omk_ple_q2_0_v1", "rows": 64, "row_bytes": 36, "table": "m.ngram"}
    (tmp_path / "t.ple_q2_0.raw.json").write_text(json.dumps(meta))
    back, m = ple_table.read_q2_table(p)
    assert back.dtype == torch.uint8 and tuple(back.shape) == (64, 36) and np.array_equal(back.numpy(), raw)
    assert m["rows"] == 64


def test_gguf_q2_0_registered():
    """register_gguf_types adds GGML Q2_0 (42, 64 values / 18 bytes) for the export and its read-back."""
    import os
    from pathlib import Path

    import pytest

    llama_cpp = Path(os.environ.get("OMK_LLAMA_CPP", "/opt/llama.cpp"))
    if not (llama_cpp / "gguf-py").is_dir():
        pytest.skip(f"no llama.cpp tree at {llama_cpp}")
    from omk_qad.fakequant import Codec
    from omk_qad.ternary import register_gguf_types

    gguf = Codec(llama_cpp).gguf  # llama.cpp's own gguf-py, as the export uses (never a pip gguf)
    register_gguf_types(gguf)
    qt = gguf.GGMLQuantizationType["Q2_0"]
    assert int(qt) == 42 and gguf.GGML_QUANT_SIZES[qt] == (64, 18)


def test_q2_table_is_a_held_table():
    """A Q2Rows table is no trainable parameter and keeps its shape in param_shapes (the RUN_REFUSED gate)."""
    raw, _ = _table(rows=32)
    ple = torch.nn.Module()
    ple.ple_embedding = torch.nn.Module()
    ple.ple_embedding.ngram_embedding = torch.nn.Embedding(32, 128)
    model = torch.nn.Module()
    model.ple = ple
    assert ple_table.trainable_tables(model) == ["ple.ple_embedding.ngram_embedding"]
    ple.ple_embedding.ngram_embedding = ple_table.Q2Rows(torch.from_numpy(raw.copy()), 128)
    assert ple_table.trainable_tables(model) == []
    assert ple_table.param_shapes(model)["ple.ple_embedding.ngram_embedding.weight"] == [32, 128]


def test_seed_census_skips_the_ngram_table():
    """A warm-start GGUF's n-gram table (not a layout target) is kept, not fatal and not a KeyError (bm-926 run5g)."""
    from omk_qad.train import ternary_census

    index = {"blk.0.ffn_up_exps.weight": {"type": 143, "shape": [128, 4]},
             "per_layer_token_embd.weight": {"type": 143, "shape": [128, 10]}}
    layout = {"targets": {"blk.0.ffn_up_exps.weight": {"type": "PTQ1_0", "shape": [4, 128]}}}
    c = ternary_census(index, layout)
    assert c["file_ternary_kept_nonternary"] == {"per_layer_token_embd.weight": "not in layout"}
    assert c["ternary"] == 1
