# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MTP (draft) head in the trainer (bm-926): omk_qad.mtp.Qwen4MTPHead against the runtime's graph.

transformers' Qwen4 classes do not carry the head, so the trainer builds it from the trunk's module classes. The
reference is llama.cpp ``llama_model_qwen4exp::graph_mtp``: per-stream RMS norm of the residual streams taken BEFORE
the trunk's mixer, one projection ``eh_proj`` over [normed embedding ; normed stream] (the converter writes it as
``cat([fc_embedding, fc_hidden], dim=1)``), one indexed-attention block, the head's own mixer, the trunk's output head.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True)

from omk_qad.mtp import (  # noqa: E402
    Qwen4MTPHead,
    attach,
    checkpoint_mtp_keys,
    has_streams,
    load_weights,
    mtp_layers,
)
from omk_qad.ptq import load_text_causal_lm  # noqa: E402
from omk_qad.tiny import make_tiny  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """One tiny Qwen4 checkpoint with a random MTP head for the module."""
    return make_tiny("qwen4_moe", tmp_path_factory.mktemp("qwen4mtp") / "m", mtp=True)


@pytest.fixture(scope="module")
def model(tiny):
    """The text model with its head attached and loaded."""
    m, _ = load_text_causal_lm(str(tiny), "cpu", torch.float32, "tern")
    attach(m)
    assert load_weights(m, tiny) == 31
    return m


def test_checkpoint_carries_the_vendor_names(tiny):
    """31 ``mtp.*`` tensors named as Qwen4-35B-A3B ships them (fused experts, two projections, no final norm)."""
    keys = set(checkpoint_mtp_keys(tiny))
    assert len(keys) == 31
    assert {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight", "mtp.hyper_connection_mixer.hc_norm.weight",
            "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj",
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"} <= keys
    assert not [k for k in keys if k.startswith("mtp.norm") or k == "mtp.fc.weight"]


def test_config_declares_one_layer_under_either_name(model):
    """The config class renames ``mtp_num_hidden_layers`` to ``num_mtp_layers``; both must count."""
    cfg = model.config
    assert mtp_layers(cfg) == 1 and has_streams(cfg) and isinstance(model.mtp, Qwen4MTPHead)
    assert cfg.mtp_layer_types == ["indexed_attention"]


def test_forward_is_the_runtime_graph(model):
    """Same numbers as graph_mtp written out literally: eh_proj over the concatenation, per stream."""
    x = torch.randint(1000, 200000, (2, 20), generator=torch.Generator().manual_seed(3))
    body, head = model.get_decoder(), model.mtp
    seen = {}
    hook = body.hyper_connection_mixer.register_forward_pre_hook(lambda _m, a: seen.update(streams=a[0]))
    with torch.no_grad():
        h = body(input_ids=x).last_hidden_state
        hook.remove()
        emb = model.get_input_embeddings()(x[:, 1:])
        z = head(emb, h[:, :-1], body.rotary_emb)
        n, hc = head.h, head.hc
        assert seen["streams"].shape == (2, 20, hc * n) and z.shape == (2, 19, n)
        streams = seen["streams"][:, :-1].unflatten(-1, (hc, n))
        g = 1.0 + head.pre_fc_norm_hidden.weight.view(hc, n)
        h_norm = streams * torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + model.config.rms_norm_eps) * g
        e_norm = head.pre_fc_norm_embedding(emb).unsqueeze(-2).expand(-1, -1, hc, -1)
        eh_proj = torch.cat([head.fc_embedding.weight, head.fc_hidden.weight], dim=1)  # the converter's merge
        res = (torch.cat([e_norm, h_norm], dim=-1) @ eh_proj.T).flatten(-2)
        pos = (torch.arange(19) + 1).view(1, -1).expand(2, -1)
        mask = head._mask(config=head._cfg, inputs_embeds=emb, attention_mask=None, cache=None)
        res = head.layers[0](res, position_embeddings=body.rotary_emb(res, pos[None].expand(3, 2, 19)),
                             attention_mask=mask)
        want = head.hyper_connection_mixer(res)
    assert torch.allclose(z, want, atol=1e-5, rtol=1e-4), float((z - want).abs().max())
    assert torch.isfinite(model.get_output_embeddings()(z)).all()


def test_head_refuses_streams_of_another_batch(model):
    """The streams come from the trunk's last forward: a head call on other tokens is an error, not a wrong number."""
    body = model.get_decoder()
    with torch.no_grad():
        body(input_ids=torch.randint(1000, 200000, (1, 12)))
        emb = model.get_input_embeddings()(torch.randint(1000, 200000, (1, 30)))
        with pytest.raises(RuntimeError, match="residual streams"):
            model.mtp(emb, None, body.rotary_emb)


def test_head_does_not_push_the_trunk(model):
    """A loss on the head leaves no gradient on any trunk parameter (the streams are detached)."""
    x = torch.randint(1000, 200000, (1, 16), generator=torch.Generator().manual_seed(5))
    body = model.get_decoder()
    for p in model.parameters():
        p.requires_grad_(p.is_floating_point())
        p.grad = None
    h = body(input_ids=x).last_hidden_state
    z = model.mtp(model.get_input_embeddings()(x[:, 1:]).detach(), h[:, :-1], body.rotary_emb)
    z.float().pow(2).mean().backward()
    trunk = [n for n, p in model.named_parameters() if not n.startswith("mtp.") and p.grad is not None
             and float(p.grad.abs().sum()) > 0]
    head = [n for n, p in model.mtp.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert not trunk, trunk[:4]
    assert len(head) >= 20


def test_first_row_is_the_drafters_pairing(model):
    """``first_row``: one row per token, row 0 from a zero hidden; causal, so row 0 is the one-token result."""
    x = torch.randint(1000, 200000, (1, 14), generator=torch.Generator().manual_seed(7))
    body, emb = model.get_decoder(), model.get_input_embeddings()
    with torch.no_grad():
        h = body(input_ids=x).last_hidden_state
        rows = model.mtp(emb(x), h, body.rotary_emb, first_row=True)
        train = model.mtp(emb(x[:, 1:]), h[:, :-1], body.rotary_emb)
        body(input_ids=x[:, :1])
        one = model.mtp(emb(x[:, :1]), None, body.rotary_emb, first_row=True)
    assert rows.shape == (1, 14, model.mtp.h) and train.shape == (1, 13, model.mtp.h)
    assert torch.allclose(rows[:, 0], one[:, 0], atol=1e-5), float((rows[:, 0] - one[:, 0]).abs().max())
    assert not torch.allclose(rows[:, 1:], train, atol=1e-5)  # row 0 is in the attention context of the others
