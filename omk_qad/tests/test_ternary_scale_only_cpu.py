# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""--ternary-scale-only (bm-935): a trit x scale latent trains its per-128-group scales and never a trit.

Through the real ``Latent.update`` (Adafactor, unit-RMS clip, fp16 latent) of a folded ternary latent with an imatrix:
after every one of many updates the encoder's trits (``ternarize`` top:86 with the latent's own importance: what the
trainer serves and exports) are bit-identical to the seed's, the latent is still exactly trits x one magnitude per
group, the scales do move, and the served weight is exactly unfold(seed trits x trained scales). A group with a tie at
the top-86 threshold (87 equal kept values, which ternarize keeps) keeps all 87. The same updates without the flag DO
flip trits, so the check can see a flip. A group driven below zero is held at SCALE_FLOOR with its signs, and
``set_scale_only`` refuses a latent that is not exactly trits x scale. Device: OMK_TEST_DEVICE (default cpu).
"""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from omk_qad.fakequant import (
    SCALE_FLOOR,
    Codec,
    Control,
    Latent,
    Segment,
    expert_chunks,
    scale_only_new,
    set_scale_only,
)
from omk_qad.ternary import G, decode, ternarize

DEV = os.environ.get("OMK_TEST_DEVICE", "cpu")
E, R, C = 4, 8, 512  # experts, rows per expert, columns (Hadamard block 256)


def _latent(seed: int) -> Latent:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(E, R, C, generator=g) * 0.02
    rows = torch.arange(E * R)
    seg = Segment("blk.0.ffn_gate_up_exps.weight", "PTQ1_0", slice(0, E * R), None, None, E * R)
    seg.chunks = expert_chunks(rows, [E, R, C])
    codec = object.__new__(Codec)
    codec.ternary_method = "top:86"
    ctl = Control(hadamard_block=256, track_move=False)
    lat = Latent("model.layers.0.mlp.experts.gate_up_proj", nn.Parameter(w.to(DEV)), [seg], ctl, codec,
                 torch.float16)
    msq = torch.rand(E, C, generator=g) ** 4
    lat.set_imatrix(msq.to(DEV), folded=True)
    return lat


def _trits(lat: Latent):
    """The encoder's (trits, scales) per expert, as served: ternarize top:86 with the latent's importance."""
    seg = lat.segments[0]
    w = lat.param.data.reshape(E, R, C)
    out = [ternarize(w[e].float(), "top:86", importance=lat.importance(seg, e)) for e in range(E)]
    return torch.stack([t for t, _ in out]), torch.stack([d for _, d in out])


def _seed_trit_scale(lat: Latent, tie: bool = False):
    """Write the latent as exactly its own trits x scales (what kfac_round --polish saves).

    ``tie``: one group gets an 87th kept value equal to the others (a tie at the top-86 threshold, kept by ternarize).
    """
    t, d = _trits(lat)
    if tie:
        z = (t[0, 0, :G] == 0).nonzero()[0, 0]
        t[0, 0, z] = 1
    x = torch.stack([decode(t[e], d[e]) for e in range(E)])
    lat.param.data.copy_(x.reshape(lat.shape).to(lat.param.dtype))
    lat.touch()
    t2, d2 = _trits(lat)
    assert torch.equal(t2, t) and torch.equal(d2, d)
    if tie:
        assert int(t2[0, 0, :G].abs().sum()) == 87
    return t, d


def _grads(seed: int, n: int):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(E, R, C, generator=g).to(DEV) for _ in range(n)]


def _exact_form(lat: Latent) -> bool:
    a = lat.param.data.float().abs().reshape(-1, G)
    lo = torch.where(a > 0, a, torch.full_like(a, float("inf"))).amin(-1)
    return bool(((a.amax(-1) == lo) | (a.amax(-1) == 0)).all())


@pytest.mark.parametrize("tie", [False, True])
def test_scale_only_never_flips_a_trit_and_trains_the_scales(tie):
    lat = _latent(1)
    t0, d0 = _seed_trit_scale(lat, tie)
    say = []
    set_scale_only({lat.name: lat}, r"\.experts\.", "top:86", say=say.append)
    assert lat.scale_only and say[0].startswith("TERNARY_SCALE_ONLY 1 latents checked exactly trit x scale")
    lat.ctl.lr = 2e-3  # ~0.1 of the latent rms per step: the unprojected update flips trits at once (next test)
    torch.manual_seed(0)
    for i, g in enumerate(_grads(2, 60)):
        lat.update(g)
        t, _ = _trits(lat)
        assert torch.equal(t, t0), f"update {i}: a trit changed"
        assert _exact_form(lat), f"update {i}: the latent is no longer exactly trits x scale"
    t, d = _trits(lat)
    moved = ((d - d0).abs() / d0.clamp_min(1e-12))[d0 > 0]
    assert moved.mean() > 1e-2, f"the scales did not train (mean relative change {moved.mean():.2e})"
    # the served scale IS the group's stored magnitude, and the served weight is unfold(seed trits x trained scales)
    mag = lat.param.data.float().abs().reshape(E, R, C // G, G).amax(-1)
    assert torch.equal(d, mag)
    want = torch.stack([lat._to_model(decode(t0[e], d[e])) for e in range(E)]).reshape(lat.shape)
    assert torch.equal(lat.served(torch.float32), want.to(torch.float32))
    set_scale_only({lat.name: lat}, r"\.experts\.", "top:86", say=say.append)  # a resume re-checks: still exact
    assert lat.ctl.stats.get("scale_floor_groups", 0) == 0


def test_the_same_updates_without_the_flag_flip_trits():
    lat = _latent(1)
    t0, _ = _seed_trit_scale(lat)
    lat.ctl.lr = 2e-3
    torch.manual_seed(0)
    for g in _grads(2, 60):
        lat.update(g)
    flips = (_trits(lat)[0] != t0).float().mean()
    assert flips > 0.01, f"only {flips:.4f} of trits flipped: the check above could not see a flip"


def test_a_group_driven_below_zero_is_held_at_the_floor_with_its_signs():
    t = torch.zeros(2, 2 * G)
    t[:, :86] = 1.0
    t[:, 100:110] = -1.0
    w = t * 0.01
    new, low = scale_only_new(w, torch.full_like(w, 1.0), torch.float16)  # delta = mean(step * t) > m
    assert torch.equal(torch.sign(new), torch.sign(w))
    assert (new.abs()[w != 0] >= torch.tensor(SCALE_FLOOR, dtype=torch.float16).float()).all()
    assert (new[w == 0] == 0).all() and int(low) == 2  # the first group of each row (the second is all zero)
    assert torch.equal(new, new.half().float())  # exactly representable: written without another rounding


def test_set_scale_only_refuses_what_is_not_trit_x_scale():
    def fake(x):
        b, r, c = x.shape
        return SimpleNamespace(name="e.experts.x", basis=object(), frozen=False, shape=(b, r, c), rows=b * r,
                               cols=c, param=SimpleNamespace(data=x, ndim=3), dev=x.device, scale_only=False)

    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, 4, 2 * G, generator=g)
    x86 = x.clone()
    x86.view(2, 4, 2, G).scatter_(-1, x.view(2, 4, 2, G).abs().topk(42, dim=-1, largest=False)[1], 0.0)
    with pytest.raises(SystemExit, match="differ in magnitude"):  # 86 kept values, but not one magnitude
        set_scale_only({"e.experts.x": fake(x86)}, r"experts", "top:86", say=print)
    x85 = torch.sign(x86) * 0.02
    v = x85.view(2, 4, 2, G)
    v[0, 0, 0, (v[0, 0, 0] != 0).nonzero()[0, 0]] = 0.0  # one group with 85 kept values
    with pytest.raises(SystemExit, match="fewer than 86"):
        set_scale_only({"e.experts.x": fake(x85)}, r"experts", "top:86", say=print)
    tx = torch.sign(x86) * 0.02
    assert set_scale_only({"e.experts.x": fake(tx)}, r"experts", "top:86", say=print) == ["e.experts.x"]
    with pytest.raises(SystemExit, match="matches no latent"):
        set_scale_only({"e.experts.x": fake(tx)}, r"nothing", "top:86", say=print)
    with pytest.raises(SystemExit, match="top:K"):
        set_scale_only({"e.experts.x": fake(tx)}, r"experts", "opt", say=print)
