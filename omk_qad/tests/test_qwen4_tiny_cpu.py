# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE (bm-926): the tiny checkpoint has the real model's layout, and the trainer's loader reads it whole.

Layout facts the trainer depends on: the checkpoint is the multimodal class (text weights nested under
``model.language_model.``), the n-gram table is stored as ``shard_N`` tensors and lives in the model as one tensor, the
hash constants are int64 buffers, the vision tower is not part of the text model, the tokenizer files are in
``tokenizer-compat/``.
"""

import json
import struct

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip(
        "this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True
    )

from omk_qad.ptq import load_text_causal_lm  # noqa: E402
from omk_qad.tiny import make_tiny  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """One tiny Qwen4 checkpoint for the module."""
    return make_tiny("qwen4_moe", tmp_path_factory.mktemp("qwen4") / "m")


def _header(path):
    """The safetensors header of ``path``."""
    with open(path, "rb") as f:
        return json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))


def test_checkpoint_layout_is_the_real_models(tiny):
    """Nested text weights, sharded table, fused experts, vision tower, tokenizer-compat/."""
    keys = [k for k in _header(tiny / "model.safetensors") if k != "__metadata__"]
    shards = [k for k in keys if ".ngram_embedding.shard_" in k]
    assert len(shards) == 4 and all(
        k.startswith("model.language_model.layers.1.ple.") for k in shards
    )
    assert any(k.startswith("model.visual.") for k in keys)
    assert any(
        k.endswith("mlp.experts.gate_up_proj") for k in keys
    )  # fused experts, one tensor a layer
    assert any(".attn_hyper_connection." in k for k in keys) and any(".indexer." in k for k in keys)
    assert (tiny / "tokenizer-compat" / "tokenizer.json").exists() and not (
        tiny / "tokenizer.json"
    ).exists()


def test_loader_reads_every_text_weight_and_matches_the_multimodal_forward(tiny):
    """``load_text_causal_lm`` gives the text model: no missing weight, the whole table, the same logits."""
    from transformers import Qwen4MoeForConditionalGeneration

    model, tok = load_text_causal_lm(str(tiny), "cpu")
    assert type(model).__name__ == "Qwen4MoeForCausalLM" and len(tok) > 200000
    table = model.model.layers[1].ple.ple_embedding.ngram_embedding.weight
    head = _header(tiny / "model.safetensors")
    rows = sum(
        head[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"][
            "shape"
        ][0]
        for i in range(4)
    )
    assert table.shape == (rows, 128)
    bufs = dict(model.model.layers[1].ple.ple_embedding.named_buffers())
    assert all(
        bufs[k].dtype == torch.int64
        for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
    )
    full = Qwen4MoeForConditionalGeneration.from_pretrained(str(tiny), dtype=torch.bfloat16).eval()
    assert torch.equal(
        full.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight, table
    )
    torch.manual_seed(0)
    x = torch.randint(0, 200000, (1, 96))
    with torch.no_grad():
        a = model(input_ids=x).logits.float()
        b = full(input_ids=x).logits.float()
    assert torch.equal(a.argmax(-1), b.argmax(-1)) and float((a - b).abs().max()) < 1e-3
