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


def _llama_cpp_with_qwen4():
    """A built llama.cpp whose library knows the ``qwen4exp`` architecture, or None."""
    import os
    from pathlib import Path

    for cand in (os.environ.get("OMK_LLAMA_CPP"), "/shared/dev/llama.cpp-q4test", "/mnt/sdc/ml/llama.cpp-b12386"):
        lib = Path(cand or "/nonexistent") / "build/bin/libllama.so"
        if lib.exists() and b"qwen4exp" in lib.read_bytes() and (lib.parent / "llama-quantize").exists():
            return Path(cand)
    return None


def test_census_names_the_qwen4_blocks(tiny):
    """Indexer, hyper-connection and PLE weights are their own classes, not attention / other / small_proj."""
    from omk_qad.layout import meta_text_model, param_classes

    model, _ = meta_text_model(tiny, mtp=False)
    classes = param_classes(model)
    by = {}
    for name, cls in classes.items():
        by.setdefault(cls, []).append(name)
    assert all(".indexer." in n for n in by["indexer"]) and by["indexer"]
    assert all("hyper_connection" in n for n in by["hyper_conn"]) and len(by["hyper_conn"]) >= 5
    assert any(n.endswith("ple.key_proj.weight") for n in by["ple"])
    assert any(n.endswith("ple.ple_embedding.ngram_embedding.weight") for n in by["ple"])
    assert not [n for n in by["attention"] if "indexer" in n]
    assert not [n for n in by.get("other", []) if "hyper_connection" in n or ".ple." in n]


_LAYOUT_SNIPPET = """
import json, sys
from pathlib import Path
from omk_qad.layout import build_layout, summary
tiny, llama_cpp, work, over = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4])
tern = dict.fromkeys(("routed_experts", "shared_experts", "dense_mlp"), "PQ2_0")
lay = build_layout(tiny, llama_cpp, "Q8_0", fixed=tern, overrides=over, work=work, mtp=False)
out = {"summary": summary(lay), "targets": sorted(lay["targets"]), "by_param": sorted(lay["by_param"])}
print("LAYOUT_JSON " + json.dumps(out, default=str))
"""


def _plan(tiny, llama_cpp, work, over):
    """``build_layout`` in its own process (one process can import only one llama.cpp tree's gguf-py)."""
    import subprocess
    import sys

    args = [str(tiny), str(llama_cpp), str(work), json.dumps(over)]
    cmd = [sys.executable, "-W", "ignore", "-c", _LAYOUT_SNIPPET, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("LAYOUT_JSON ")), None)
    return (json.loads(line[len("LAYOUT_JSON "):]) if line else None), proc.stdout[-2000:] + proc.stderr[-4000:]


def test_ternary_layout_plans_and_leaves_the_table_out(tiny, tmp_path):
    """Experts + attention + linear attention + embedding + head plan as PQ2_0; the n-gram table is no target.

    The converter is driven under its ``Qwen4Exp*`` class name, with the tokenizer of ``tokenizer-compat/`` and the
    checkpoint's hash constants; hyper-connection weights are refused as ternary (the runtime does not fold them).
    """
    llama_cpp = _llama_cpp_with_qwen4()
    if llama_cpp is None:
        pytest.skip("no built llama.cpp with the qwen4exp architecture (set OMK_LLAMA_CPP)")
    over = dict.fromkeys(("attention", "linear_attn", "embedding", "lm_head"), "PQ2_0")
    lay, log = _plan(tiny, llama_cpp, tmp_path / "lay", over)
    assert lay is not None, log
    s = lay["summary"]
    assert s["per_class"]["routed_experts"] == {"PQ2_0": 12} and s["per_class"]["shared_experts"] == {"PQ2_0": 12}
    assert s["per_class"]["attention"] == {"PQ2_0": 4} and s["per_class"]["linear_attn"] == {"PQ2_0": 9}
    assert s["per_class"]["embedding"] == {"PQ2_0": 1} and s["per_class"]["lm_head"] == {"PQ2_0": 1}
    assert set(s["per_class"]["hyper_conn"]) == {"Q8_0"} and not s["unsupported_quantized"]
    assert "per_layer_token_embd.weight" not in lay["targets"]
    assert not [p for p in lay["by_param"] if "ngram_embedding" in p]
    refused, log = _plan(tiny, llama_cpp, tmp_path / "lay2", {**over, "hyper_conn": "PQ2_0"})
    assert refused is None and "does not fold" in log, log


def test_ternary_rows_is_the_per_row_optimum_and_packs():
    """The row rule beats every other support size; pack / unpack round-trips."""
    from omk_qad.ple_table import pack, ternary_rows, unpack

    x = torch.randn(64, 16, generator=torch.Generator().manual_seed(0))
    x[3] = 0
    trits, scale = ternary_rows(x)
    got = ((trits.float() * scale.float().unsqueeze(1) - x) ** 2).sum(1)
    srt = x.abs().sort(dim=1, descending=True).values
    for k in range(1, 17):  # keep the k largest magnitudes at their mean
        s = srt[:, :k].mean(1, keepdim=True)
        q = torch.where(x.abs() >= srt[:, k - 1:k], torch.sign(x) * s, torch.zeros_like(x))
        assert (got <= ((q - x) ** 2).sum(1) + 1e-3).all()
    assert trits.dtype == torch.int8 and scale.dtype == torch.float16 and not trits[3].any()
    assert (unpack(pack(trits)) == trits).all()


def test_table_policies(tiny, tmp_path):
    """The host table is the dense model exactly; tern equals a built file; no policy leaves a parameter."""
    from omk_qad.ple_table import FrozenRows, TernaryRows, build, check, table_modules

    out = tmp_path / "table.safetensors"
    info = build(tiny, out, log=lambda *_: None)
    (name, stats), = info.items()
    assert name == "model.layers.1.ple.ple_embedding.ngram_embedding" and stats["dim"] == 128 and stats["shards"] == 4
    assert 0.3 < stats["rel_err"] < 0.6  # Gaussian rows: the ternary optimum leaves ~44 % relative error
    assert check(tiny, out, rows=4000)[name]["mismatch"] == 0

    ids = torch.randint(0, 248000, (1, 24), generator=torch.Generator().manual_seed(1))
    policies = ("dense", "host", "tern", str(out))
    models = {p: load_text_causal_lm(str(tiny), "cpu", torch.float32, p)[0] for p in policies}
    logits = {p: m(input_ids=ids).logits for p, m in models.items()}
    assert torch.equal(logits["dense"], logits["host"])
    assert torch.equal(logits["tern"], logits[str(out)]) and not torch.equal(logits["tern"], logits["dense"])
    for policy, kind in (("host", FrozenRows), ("tern", TernaryRows), (str(out), TernaryRows)):
        (parent, attr), = table_modules(models[policy]).values()
        assert isinstance(getattr(parent, attr), kind)
        assert not [n for n, _ in models[policy].named_parameters() if "ngram_embedding" in n]
        assert not [n for n in models[policy].state_dict() if "ngram_embedding" in n and "heads" not in n]
    dense = models["dense"].model.layers[1].ple.ple_embedding.ngram_embedding.weight
    table = models["tern"].model.layers[1].ple.ple_embedding.ngram_embedding
    rows = torch.tensor([0, 5, 16000])
    err = (table(rows) - dense[rows]).norm() / dense[rows].norm()
    assert abs(float(err) - stats["rel_err"]) < 0.05


def test_lean_indexer_scores_are_the_vendors(tiny):
    """The re-compiled indexer forward (one bmm, no per-query copy of the keys) selects what the vendor's does."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mod

    from omk_qad import ptq

    cls = mod.Qwen4MoeTextQSAIndexer
    model, _ = load_text_causal_lm(str(tiny), "cpu", torch.float32, "tern")
    assert cls._omk_lean_scores and ptq.qwen4_lean_indexer()
    lean = cls.forward
    x = torch.randint(1000, 200000, (2, 300), generator=torch.Generator().manual_seed(11))  # > budget 64: it selects
    picked = []
    hook = model.model.layers[3].self_attn.indexer.register_forward_hook(lambda _m, _a, out: picked.append(out))
    with torch.no_grad():
        got = model(input_ids=x).logits
        cls.forward = cls._omk_vendor_forward
        try:
            want = model(input_ids=x).logits
        finally:
            cls.forward = lean
    hook.remove()
    assert torch.equal(picked[0], picked[1]) and picked[0].shape[-1] < 300
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5), float((got - want).abs().max())
