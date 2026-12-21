# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""A ternary latent served in batches of chunks (bm-930) serves the bits of the chunk-by-chunk path.

Experts of one tensor are encoded + unfolded in one call. Checked against the previous path (SERVE_BATCH_ELEMS = 0):
served weight, cached payloads and the encode count, with and without an imatrix, with a column permutation, for a
fresh encode and for a cache hit, at several batch sizes (one chunk, part of the segment, the whole segment).
Device: OMK_TEST_DEVICE (default cpu), so the same test runs on a GPU -- where the batched path uses the CUDA kernels
of omk_qad.tern_cuda, so both it and the torch batched path (kernels off) are held to the chunk path's bits; the
one-kernel encode + serve-dtype unfold of OMK_QAD_TERNARY_FUSED=1 (bm-934) too, served as float32 and as bfloat16.
"""

import os

import pytest
import torch
import torch.nn as nn

from omk_qad import fakequant, tern_cuda
from omk_qad.fakequant import Codec, Control, Latent, Segment, expert_chunks
from omk_qad.ternary import G, clamped_importance, ternarize

DEV = os.environ.get("OMK_TEST_DEVICE", "cpu")
E, R, C = 6, 8, 512  # experts, rows per expert, columns (Hadamard block 256)


def _latent(seed: int, weighted: bool, permuted: bool, dtype=torch.float16) -> Latent:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(E, R, C, generator=g) * 0.02
    w[1, 2, :G] = 0.0  # a group of zeros: scale 0
    w[3, 0, G : 2 * G] = 0.01  # ties at the top-K threshold
    rows = torch.arange(E * R)
    perm = torch.randperm(C, generator=g) if permuted else None
    seg = Segment("blk.0.ffn_gate_up_exps.weight", "PQ2_0", slice(0, E * R), perm,
                  torch.argsort(perm) if permuted else None, E * R)
    seg.chunks = expert_chunks(rows, [E, R, C])
    codec = object.__new__(Codec)
    codec.ternary_method = "top:86"
    ctl = Control(hadamard_block=256, track_move=False)
    lat = Latent("model.layers.0.mlp.experts.gate_up_proj", nn.Parameter(w.to(DEV)), [seg], ctl, codec, dtype)
    if lat.basis is None:
        lat._init_folded()
    if weighted:
        msq = torch.rand(E, C, generator=g) ** 4
        msq[2, :5] = 0.0
        lat.set_imatrix(msq.to(DEV), folded=True)
    return lat


def _serve(lat: Latent, elems: int, monkeypatch):
    monkeypatch.setattr(fakequant, "SERVE_BATCH_ELEMS", elems)
    lat.touch()
    n0 = lat.ctl.stats["encodes"]
    fresh = lat.served(torch.float32).clone()
    payload = torch.cat([p for ps in lat.payloads().values() for p in ps]).clone()
    hit = lat.served(torch.float32).clone()  # every chunk is current now: the decode-only path
    return fresh, payload, hit, lat.ctl.stats["encodes"] - n0


@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_batched_serving_is_the_chunk_path_bit_for_bit(weighted, permuted, monkeypatch):
    lat = _latent(7, weighted, permuted)
    assert len(lat.segments[0].chunks) == E
    ref = _serve(lat, 0, monkeypatch)
    assert ref[3] == E and torch.equal(ref[0], ref[2])
    monkeypatch.setattr(tern_cuda, "_checked", {"calls": 0, "values": 0})
    monkeypatch.setattr(tern_cuda, "VERIFY", 5)  # the in-process cross-check runs on the first kernel calls
    for kernel, fused in ((True, False), (True, True), (False, False)):  # fused: OMK_QAD_TERNARY_FUSED (bm-934)
        monkeypatch.setattr(tern_cuda, "ENABLED", kernel)
        monkeypatch.setattr(tern_cuda, "FUSED", fused)
        for elems in (R * C, 2 * R * C, 4 * R * C + 1, 1 << 25):  # 1, 2, 4 chunks a call, the whole segment
            got = _serve(lat, elems, monkeypatch)
            assert got[3] == E, (kernel, fused, elems)
            for a, b in zip(ref[:3], got[:3], strict=True):
                assert a.dtype == b.dtype and torch.equal(a.view(torch.int32) if a.is_floating_point() else a,
                                                          b.view(torch.int32) if b.is_floating_point() else b), elems


def test_ternarize_blocks_equal_their_separate_results():
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(4 * 5, 3 * G, generator=g) * 0.05).to(DEV)
    imps = [(torch.rand(3 * G, generator=g) ** 3).to(DEV) for _ in range(4)]
    sep = [ternarize(x[i * 5 : (i + 1) * 5], "top:86", imps[i]) for i in range(4)]
    ready = torch.stack([clamped_importance(v, 5, 3 * G, DEV) for v in imps])[:, None]
    trits, d = ternarize(x, "top:86", ready=ready, batch=4)
    assert torch.equal(trits, torch.cat([t for t, _ in sep])) and torch.equal(d, torch.cat([s for _, s in sep]))
    with pytest.raises(ValueError, match="equal blocks"):
        ternarize(x[:19], "top:86", ready=ready, batch=4)


def test_track_move_keeps_the_chunk_path(monkeypatch):
    lat = _latent(1, True, False)
    lat.ctl.track_move = True
    monkeypatch.setattr(lat, "_served_folded_batched", lambda *a: (_ for _ in ()).throw(AssertionError("batched")))
    lat.served(torch.float32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_serve_in_the_compute_dtype(dtype, monkeypatch):
    """OMK_QAD_TERNARY_FUSED=1 serving bf16 / fp16 (the unfold rounds in the kernel) == the default path's."""
    lat = _latent(9, True, True)
    monkeypatch.setattr(fakequant, "SERVE_BATCH_ELEMS", 1 << 25)
    monkeypatch.setattr(tern_cuda, "FUSED", False)
    lat.touch()
    ref = lat.served(dtype).clone()
    monkeypatch.setattr(tern_cuda, "FUSED", True)
    lat.touch()
    got = lat.served(dtype)
    hit = lat.served(dtype)
    assert got.dtype == ref.dtype == dtype
    assert torch.equal(ref.view(torch.int16), got.view(torch.int16)) and torch.equal(got.view(torch.int16),
                                                                                       hit.view(torch.int16))
