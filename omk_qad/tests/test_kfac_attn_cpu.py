# SPDX-License-Identifier: Apache-2.0
"""omk_qad.kfac --groups attn on a tiny random hybrid Qwen3.5 (CPU), and kfac_round's attention mapping.

* the attention gradient hooks reproduce autograd (Σ g xᵀ == dL/dW per projection) and the fused-pair G of the
  linear attention (in_proj_qkv ‖ in_proj_z, in_proj_b ‖ in_proj_a) keeps the cross terms;
* an attention-only pass applies the same drop-grow cut the dense MLP measures, and saves no MLP factors;
* hf_perm recovers a row permutation exactly and refuses a missing row; to_gguf_order keeps tr(Δ A Δᵀ G).
"""
# ruff: noqa: D103

import types

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

from omk_qad import kfac  # noqa: E402
from omk_qad.kfac_round import (  # noqa: E402
    STEM_SETS,
    factors_of,
    hf_perm,
    loss_terms,
    to_gguf_order,
)
from omk_qad.tests.test_kfac_dense_cpu import tiny  # noqa: E402

PROJ = {0: ("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")),
        3: ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj"))}


def _args(grow=0.0, groups="attn"):
    return types.SimpleNamespace(down_g="diag", dense=False, drop_grow=grow, groups=groups)


def _record(m, layers, li):
    mod_name, names = PROJ[li]
    mod = getattr(layers[li], mod_name)
    rec_g, rec_x = {}, {}
    for name in names:
        lin = getattr(mod, name)
        lin.weight.requires_grad_(True)

        def fwd(_m, args, out, _n=name):
            rec_x[_n] = args[0].detach().reshape(-1, args[0].shape[-1]).clone()
            out.register_hook(lambda g, _n=_n: rec_g.__setitem__(_n, g.detach().reshape(-1, g.shape[-1]).clone()))
        lin.register_forward_hook(fwd)
    return mod, rec_g, rec_x


@pytest.mark.parametrize("li", [0, 3])
def test_attn_g_matches_autograd(li):
    m = tiny(4)
    m.model.embed_tokens.register_forward_hook(lambda mod, i, o: o.requires_grad_(True))
    layers = kfac.instrument(m)
    mod, rec_g, rec_x = _record(m, layers, li)
    acc = kfac.new_acc(layers[li], "cpu", _args())
    assert acc.attn_kind == ("linear" if li == 0 else "full") and acc.dense == {"n": 0} and not acc.f
    kfac.attach(layers, {li: acc})
    kfac.fisher_backward(m, torch.randint(0, 128, (1, 20)), torch.ones(1, 20, dtype=torch.int8),
                         torch.Generator().manual_seed(5))
    assert acc.pending == 0
    for name in PROJ[li][1]:  # the hooks see the true per-position gradients
        g, x = rec_g[name], rec_x[name]
        assert torch.allclose(g.T @ x, getattr(mod, name).weight.grad, atol=1e-5), name
    cat = lambda *ns: torch.cat([rec_g[n] for n in ns], -1)  # noqa: E731
    if li == 0:
        want = {"qkvz_G": cat("in_proj_qkv", "in_proj_z"), "ba_G": cat("in_proj_b", "in_proj_a"),
                "out_G": rec_g["out_proj"]}
        xin, xo = rec_x["in_proj_qkv"], rec_x["out_proj"]
    else:
        want = {"q_G": rec_g["q_proj"], "k_G": rec_g["k_proj"], "v_G": rec_g["v_proj"], "out_G": rec_g["o_proj"]}
        xin, xo = rec_x["q_proj"], rec_x["o_proj"]
    for k, g in want.items():
        assert torch.allclose(acc.attn[k], g.T @ g, atol=1e-6), k
    assert torch.allclose(acc.attn["in_A"], xin.T @ xin, atol=1e-6)
    assert torch.allclose(acc.attn["out_A"], xo.T @ xo, atol=1e-6)
    assert acc.attn["n"] == 20


def test_attn_only_applies_the_mlp_cut_and_saves_no_mlp(tmp_path):
    m = tiny(6)
    m.model.embed_tokens.register_forward_hook(lambda mod, i, o: o.requires_grad_(True))
    layers = kfac.instrument(m)
    mod, rec_g, _ = _record(m, layers, 0)
    mlp_g = {}
    for name in ("gate_proj", "up_proj"):
        def fwd(_m, a, o, _n=name):  # returns None: a forward hook's return value would replace the output
            o.register_hook(lambda g: mlp_g.__setitem__(_n, g.detach().reshape(-1, g.shape[-1]).clone()))
        getattr(layers[0].mlp, name).register_forward_hook(fwd)
    x, role, gen = torch.randint(0, 128, (1, 24)), torch.ones(1, 24, dtype=torch.int8), torch.Generator()
    kfac.fisher_backward(m, x, role, gen.manual_seed(7))  # a first pass only to place the cut at the median
    grow = float(torch.cat([mlp_g["gate_proj"], mlp_g["up_proj"]], -1).norm(dim=-1).median())
    acc = kfac.new_acc(layers[0], "cpu", _args(grow))
    kfac.attach(layers, {0: acc})
    kfac.fisher_backward(m, x, role, gen.manual_seed(7))
    kfac.attach(layers, {})
    keep = torch.cat([mlp_g["gate_proj"], mlp_g["up_proj"]], -1).norm(dim=-1) <= grow
    assert 0 < int((~keep).sum()) < len(keep) and acc.dense_rows_dropped == int((~keep).sum())
    g = torch.cat([rec_g["in_proj_qkv"], rec_g["in_proj_z"]], -1)[keep]
    assert torch.allclose(acc.attn["qkvz_G"], g.T @ g, atol=1e-6)
    o = rec_g["out_proj"][keep]
    assert torch.allclose(acc.attn["out_G"], o.T @ o, atol=1e-6)
    p = tmp_path / "layer_00.pt"
    kfac._save_layer(acc, p, {"layer": 0, "scored": 23})
    d = torch.load(p)
    assert not any(k.startswith("dense_") for k in d) and d["attn_kind"] == "linear" and d["attn_n"] == 24
    fac = factors_of(p, "cpu", ["attn_qkv_gate", "ssm_beta_alpha", "ssm_out"])
    assert fac["attn_n"] == 24
    want = acc.attn["qkvz_G"] / 24
    assert torch.allclose(fac["attn_qkvz_G"][0], want, rtol=2e-3, atol=1e-6 * want.abs().max())
    with pytest.raises(SystemExit, match="attn_q_G"):
        factors_of(p, "cpu", ["attn_q"])  # a linear layer has no full-attention factors
    assert set(STEM_SETS["attn"]) >= {"attn_qkv_gate", "ssm_out", "attn_q", "attn_output"}


def test_hf_perm_exact_and_refuses_a_missing_row():
    torch.manual_seed(0)
    h = torch.randn(40, 16).to(torch.bfloat16).float()
    p = torch.randperm(40)
    assert torch.equal(hf_perm(h[p], h), p)
    bad = h[p].clone()
    bad[3, 0] += 1.0
    with pytest.raises(SystemExit, match="no exact HF match"):
        hf_perm(bad, h)


class _Hf:
    def __init__(self, t):
        self.t = t

    def get(self, layer, name):
        return self.t[name]


def test_to_gguf_order_keeps_the_quadratic():
    torch.manual_seed(1)
    qkv, z, out = (torch.randn(r, c).to(torch.bfloat16).float() for r, c in ((12, 8), (6, 8), (8, 6)))
    hf = _Hf({"linear_attn.in_proj_qkv": qkv, "linear_attn.in_proj_z": z, "linear_attn.out_proj": out})
    rp, cp = torch.randperm(18), torch.randperm(6)
    w_qkvz = torch.cat([qkv, z])[rp]  # the GGUF tensor: HF rows reordered
    w_out = out[:, cp]  # the GGUF ssm_out: HF input columns reordered
    sp = lambda n: (lambda x: x @ x.T)(torch.randn(n, n + 3))  # noqa: E731
    a_in, g_qkvz, a_o, g_o = sp(8), sp(18), sp(6), sp(8)
    a1, g1, moved = to_gguf_order("attn_qkv_gate", w_qkvz, hf, 0, a_in, g_qkvz)
    d_hf = torch.randn(18, 8)
    assert moved > 0 and a1 is a_in
    assert loss_terms(d_hf[rp], a1, g1)[0] == pytest.approx(loss_terms(d_hf, a_in, g_qkvz)[0], rel=1e-5)
    a2, g2, _ = to_gguf_order("ssm_out", w_out, hf, 0, a_o, g_o)
    d_hf = torch.randn(8, 6)
    assert g2 is g_o
    assert loss_terms(d_hf[:, cp], a2, g2)[0] == pytest.approx(loss_terms(d_hf, a_o, g_o)[0], rel=1e-5)


def test_split_halves_take_the_matching_blocks_of_the_fused_g():
    torch.manual_seed(2)
    qkv, z = torch.randn(12, 8).to(torch.bfloat16).float(), torch.randn(6, 8).to(torch.bfloat16).float()
    hf = _Hf({"linear_attn.in_proj_qkv": qkv, "linear_attn.in_proj_z": z})
    rp = torch.cat([torch.randperm(12), 12 + torch.randperm(6)])  # the converter reorders heads within each half
    w = torch.cat([qkv, z])[rp]
    g = (lambda x: x @ x.T)(torch.randn(18, 21))
    a = torch.eye(8)
    _, g_full, _ = to_gguf_order("attn_qkv_gate", w, hf, 7, a, g)
    _, g0, _ = to_gguf_order("attn_qkv_gate", w, hf, 7, a, g, slice(0, 12))
    _, g1, _ = to_gguf_order("attn_qkv_gate", w, hf, 7, a, g, slice(12, 18))
    assert torch.equal(g0, g_full[:12, :12]) and torch.equal(g1, g_full[12:, 12:])
    assert torch.equal(g0, g[rp[:12]][:, rp[:12]])
