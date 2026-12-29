# SPDX-License-Identifier: Apache-2.0
"""bm-935: the Qwen4 indexer loss (omk_qad.indexer_loss) and --lr-by-type, on the tiny Qwen4 (CPU).

1. ``indexer_group_logits`` scores the key groups exactly as ``Qwen4MoeTextQSAIndexer.forward``: its top groups at
   every sampled query are the groups the module itself selects.
2. The loss gives the indexer weights (and only them) a gradient, and a few SGD steps on them lower it.
3. ``parse_lr_by_type`` / ``apply_lr_by_type`` set each latent's step multiplier from its GGUF type.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True)

from omk_qad.indexer_loss import (  # noqa: E402
    IndexerLoss,
    attention_group_target,
    indexer_blocks,
    indexer_group_logits,
)
from omk_qad.tiny import make_tiny  # noqa: E402

SEQ = 320  # > indexer_budget 64 of the tiny config: the indexer really selects


def _model(tmp_path):
    from omk_qad.ptq import load_text_causal_lm

    m, _ = load_text_causal_lm(make_tiny("qwen4_moe", tmp_path / "m"), "cpu", torch.float32, "tern")
    return m


def _block_inputs(model, x):
    rec = []
    def hook(mod, a, k, o):
        rec.append((mod, k.get("hidden_states", a[0] if a else None),
                    k.get("position_embeddings", a[1] if len(a) > 1 else None), k.get("attention_mask"), o))

    hooks = [m.register_forward_hook(hook, with_kwargs=True) for _, m in indexer_blocks(model)]
    sel = []
    ih = [m.indexer.register_forward_hook(lambda mod, a, k, o: sel.append(o), with_kwargs=True)
          for _, m in indexer_blocks(model)]
    with torch.no_grad():
        model(x)
    for h in hooks + ih:
        h.remove()
    return rec, sel


def test_group_scores_match_the_indexer_selection(tmp_path):
    """Our group scores pick the groups the module itself selects."""
    model = _model(tmp_path)
    torch.manual_seed(0)
    x = torch.randint(0, model.config.vocab_size, (1, SEQ))
    rec, sel = _block_inputs(model, x)
    assert rec and len(rec) == len(sel)
    import importlib

    rope = importlib.import_module(type(rec[0][0]).__module__).apply_rotary_pos_emb
    for (mod, hs, pe, _, _), chosen in zip(rec, sel, strict=True):
        idx = mod.indexer
        g, budget = idx.compress_ratio, idx.token_budget
        qpos = torch.tensor([budget + 7, 150, 222, SEQ - 1])
        with torch.no_grad():
            lg = indexer_group_logits(idx, hs[0], pe[0][0], pe[1][0], qpos, rope)
        for j, t in enumerate(qpos.tolist()):
            n_ok = (t + 1) // g  # complete groups at query t
            row = chosen.reshape(-1, chosen.shape[-1])[t] if chosen.dim() > 1 else chosen
            theirs = {int(v) // g for v in row[row >= 0].tolist() if int(v) < n_ok * g}
            assert len(theirs) == min(budget // g, n_ok)
            # same selection up to ties (relu scores are often exactly 0): every group the module picked scores at
            # least as high, by our scoring, as every group it left out
            sc = lg[j, :n_ok]
            out = [k for k in range(n_ok) if k not in theirs]
            if out:
                assert float(sc[sorted(theirs)].min()) >= float(sc[out].max()) - 1e-5, (t, sorted(theirs), out)


def test_loss_trains_only_the_indexer(tmp_path):
    """Gradient only on indexer weights; SGD on them lowers the loss; no-grad records nothing."""
    model = _model(tmp_path)
    for p in model.parameters():
        p.requires_grad_(True)
    torch.manual_seed(1)
    x = torch.randint(0, model.config.vocab_size, (1, SEQ))
    ixl = IndexerLoss(model, 1.0, n_query=32, seed=3)
    ix_params = [p for _, m in ixl.blocks for p in m.indexer.parameters()]
    ix_ids = {id(p) for p in ix_params}
    opt = torch.optim.SGD(ix_params, lr=0.5)
    vals = []
    for _ in range(6):
        model.zero_grad(set_to_none=True)
        model(x)  # grad enabled: the hooks record
        vals.append(ixl.backward())
        assert ixl.last["indexer/terms"] == len(ixl.blocks)
        got = [n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
        assert got and all(id(dict(model.named_parameters())[n]) in ix_ids for n in got), got[:5]
        opt.step()
    assert vals[-1] < vals[0] * 0.9, vals
    with torch.no_grad():
        model(x)
    assert ixl.rec == []  # no-grad forwards record nothing
    # the model's own selection forward builds no graph on the indexer weights (only backward() trains them)
    model.zero_grad(set_to_none=True)
    model(x).logits.float().sum().backward()
    ixl.clear()
    assert all(p.grad is None for p in ix_params)


def test_attention_target_rows_sum_to_one(tmp_path):
    """The attention target is a distribution over complete causal groups."""
    model = _model(tmp_path)
    x = torch.randint(0, model.config.vocab_size, (1, SEQ))
    rec, _ = _block_inputs(model, x)
    import importlib

    rope = importlib.import_module(type(rec[0][0]).__module__).apply_rotary_pos_emb
    mod, hs, pe, _, _ = rec[0]
    qpos = torch.tensor([70, 200, SEQ - 1])
    with torch.no_grad():
        tgt, valid = attention_group_target(mod, hs[0], pe[0][0], pe[1][0], qpos, mod.indexer.compress_ratio, rope)
    assert torch.allclose(tgt.sum(-1), torch.ones(3), atol=1e-5)
    assert (tgt[~valid] == 0).all()


def test_lr_by_type():
    """Per-latent multipliers from the GGUF type; the smallest wins; unknown types refuse."""
    from types import SimpleNamespace

    from omk_qad.train import apply_lr_by_type, parse_lr_by_type

    assert parse_lr_by_type("Q6_K=0.1, Q8_0=0.03") == {"Q6_K": 0.1, "Q8_0": 0.03}
    with pytest.raises(SystemExit):
        parse_lr_by_type("Q6_K=0")
    lat = {n: SimpleNamespace(lr_scale=1.0, frozen=False, segments=[], param=torch.zeros(4, 4))
           for n in ("a", "b", "c", "d")}
    layout = {"by_param": {"a": ["ga"], "b": ["gb"], "c": ["gc1", "gc2"]},
              "targets": {"ga": {"type": "PTQ1_0"}, "gb": {"type": "Q6_K"}, "gc1": {"type": "Q8_0"},
                          "gc2": {"type": "Q6_K"}}}
    out = []
    apply_lr_by_type(SimpleNamespace(lr_by_type="Q6_K=0.1,Q8_0=0.03,F16=0.2", lr=1e-5), layout, lat, out.append)
    assert lat["a"].lr_scale == 1.0 and lat["b"].lr_scale == 0.1 and lat["c"].lr_scale == 0.03
    assert lat["d"].lr_scale == 0.2  # not in by_param, no quantized segments: a float (F16) export
    assert out and out[0].startswith("LR_BY_TYPE")
    with pytest.raises(SystemExit):
        apply_lr_by_type(SimpleNamespace(lr_by_type="IQ2_XXS=0.5", lr=1e-5), layout, lat, out.append)


def test_gain_offsets_and_rms_groups(tmp_path):
    """Qwen4's ``1 + weight`` norms get offset 1 (their rms scale is rms(1 + w)); other parameters 0."""
    from omk_qad.recovery import fp_param_groups
    from omk_qad.train import gain_offsets

    model = _model(tmp_path)
    named = dict(model.named_parameters())
    qn = [n for n, m in model.named_modules() if type(m).__name__ == "Qwen4MoeTextRMSNorm"]
    assert qn
    params = [named[f"{qn[0]}.weight"], named["model.layers.0.mlp.gate.weight"]]
    off = gain_offsets(model, params)
    assert off == [1.0, 0.0]
    with torch.no_grad():
        params[0].zero_()  # a fresh 1 + w norm: rms(w) = 0 would refuse, rms(1 + w) = 1
    g = fp_param_groups(params, 1e-3, "rms", off)
    assert abs(g[0]["base"] - 1e-3) < 1e-9
