# SPDX-License-Identifier: Apache-2.0
"""omk_qad.kfac on a tiny random hybrid Qwen3.5 dense model (CPU; the OmniMerge v6 / qwen3_5 path, no experts).

* instrumented logits == the untouched model's (no softcap on Qwen: head_logits must not need the attribute);
* the dense gate/up/down gradient hooks reproduce autograd: Σ_t g_t x_tᵀ == dL/dW for gate_proj, up_proj, down_proj;
* a dense-only LayerAcc saves the dense_* factors (and no expert keys) that kfac_round's ``dense`` stems read.
"""
# ruff: noqa: D103, N806

import pytest
import torch

transformers = pytest.importorskip("transformers")
qwen = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402

from omk_qad import kfac  # noqa: E402


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = qwen.Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                                 linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
                                 linear_value_head_dim=16, linear_conv_kernel_dim=4,
                                 layer_types=["linear_attention", "linear_attention", "linear_attention",
                                              "full_attention"], max_position_embeddings=128)
    m = Qwen3_5ForCausalLM(cfg).float().eval()
    from omk_qad.ptq import use_torch_kernels
    use_torch_kernels(m)  # causal-conv1d / fla bind whenever CUDA is visible; this model is on the CPU
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.08)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _prep(m):
    m.model.embed_tokens.register_forward_hook(lambda mod, i, o: o.requires_grad_(True))
    return kfac.instrument(m)


def _acc(layer):
    return kfac.LayerAcc(kfac.moe_of(layer), layer.mlp, "cpu", "diag", True)


def test_dense_instrumented_logits_equal_original():
    m = tiny()
    x = torch.randint(0, 128, (1, 24))
    with torch.no_grad():
        ref = m(input_ids=x, use_cache=False).logits.float()
    layers = _prep(m)
    assert all(kfac.moe_of(ly) is None for ly in layers)
    kfac.attach(layers, {i: _acc(layers[i]) for i in range(len(layers))})
    with torch.no_grad():
        got = kfac.head_logits(m, m.model(input_ids=x, use_cache=False).last_hidden_state)
    assert torch.allclose(got, ref, atol=1e-4), (got - ref).abs().max()


@pytest.mark.parametrize("li", [0, 3])  # a linear-attention layer and the full-attention one
def test_dense_G_matches_autograd_gradient(li):
    m = tiny(2)
    x = torch.randint(0, 128, (1, 20))
    role = torch.ones(1, 20, dtype=torch.int8)
    layers = _prep(m)
    mlp = layers[li].mlp
    rec_g, rec_x = {}, {}
    for name in ("gate_proj", "up_proj", "down_proj"):
        lin = getattr(mlp, name)
        lin.weight.requires_grad_(True)

        def fwd(mod, args, out, _n=name):
            rec_x[_n] = args[0].detach().reshape(-1, args[0].shape[-1]).clone()
            out.register_hook(lambda g, _n=_n: rec_g.__setitem__(_n, g.detach().reshape(-1, g.shape[-1]).clone()))
        lin.register_forward_hook(fwd)
    acc = _acc(layers[li])
    kfac.attach(layers, {li: acc})
    n = kfac.fisher_backward(m, x, role, torch.Generator().manual_seed(3))
    assert n == 19 and acc.pending == 0
    for name, key in (("gate_proj", "gate_G"), ("up_proj", "up_G"), ("down_proj", "down_G")):
        g, xi = rec_g[name].float(), rec_x[name].float()
        w = getattr(mlp, name).weight.grad
        assert torch.allclose(g.T @ xi, w.float(), atol=1e-5), (name, (g.T @ xi - w).abs().max())
        assert torch.allclose(acc.dense[key], g.T @ g, atol=1e-6), name
    assert torch.allclose(acc.dense["mlp_in_A"], rec_x["gate_proj"].T @ rec_x["gate_proj"], atol=1e-6)
    assert acc.dense["n"] == 20


def test_dense_save_has_dense_keys_only(tmp_path):
    m = tiny(3)
    layers = _prep(m)
    acc = _acc(layers[1])
    kfac.attach(layers, {1: acc})
    kfac.fisher_backward(m, torch.randint(0, 128, (1, 24)), torch.ones(1, 24, dtype=torch.int8),
                         torch.Generator().manual_seed(1))
    kfac.attach(layers, {})
    p = tmp_path / "layer_01.pt"
    info = kfac._save_layer(acc, p, {"layer": 1, "scored": 23})
    d = torch.load(p)
    assert not any(k in d for k in kfac.FACTOR_KEYS)
    assert d["dense_n"] == 24 and info["tokens_routed"] == 0
    for k in ("mlp_in_A", "gate_G", "up_G", "down_A", "down_G"):
        want = acc.dense[k] / 24
        got = d["dense_" + k].float() * d["dense_" + k + "_scale"]
        assert torch.allclose(got, want, rtol=2e-3, atol=1e-7 * want.abs().max()), k
    from omk_qad.kfac_round import STEM_SETS, factors_of
    fac = factors_of(p, "cpu", STEM_SETS["dense"])
    assert fac["dense_n"] == 24
