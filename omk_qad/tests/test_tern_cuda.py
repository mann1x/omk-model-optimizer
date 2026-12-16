# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""omk_qad.tern_cuda: the ternary serve kernels give the torch path's BITS (bm-930). CUDA only.

``encode`` against ``pack("PQ2_0", *ternarize(...))`` and ``unfold`` against ``HadamardBasis.unfold(decode(unpack))``
with the column gather, compared as bit patterns (``torch.equal`` would let -0.0 pass for 0.0): random and adversarial
groups (ties at the threshold, zero groups, scales that round to 0 or overflow fp16, one-signed groups, K = 1 and 128),
with and without importance, one and several stacked blocks, every Hadamard block size, with and without a column
permutation, and payloads no encoder writes (code 3).
"""

import math
import os

import pytest
import torch

from omk_qad import tern_cuda
from omk_qad.ternary import G, HadamardBasis, clamped_importance, decode, pack, ternarize, unpack

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
DEV = os.environ.get("OMK_TEST_DEVICE", "cuda:0")
if not DEV.startswith("cuda"):
    DEV = "cuda:0"


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.uint8)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _x(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, generator=g) * 0.02
    x[0, :G] = 0.0  # a group of zeros: scale 0, all codes 1
    x[1, :G] = 0.01  # all equal: every value ties at the threshold
    x[2, :G] = torch.where(torch.arange(G) % 3 == 0, 0.5, 0.25)  # ties below the threshold's rank
    x[3, :G] = x[3, :G].abs()  # one-signed
    x[4, :G] = 1e-9  # scale below fp16's smallest subnormal: rounds to 0, the codes become 1
    x[5, :G] = 1e30  # scale above fp16's largest: inf
    x[6, :G] = torch.where(torch.arange(G) < 3, -7.0, 0.0)  # fewer nonzero values than K: zeros at the threshold
    x[7, :G] = (torch.arange(G) - 64).float() * 2.0 ** -20  # an exact +-ramp through 0
    return x.to(DEV)


@pytest.mark.parametrize("method", ["top:86", "top:1", "top:64", "top:128"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(("rows", "cols", "batch"), [(8, 128, 1), (16, 512, 1), (24, 2048, 4), (64, 1024, 8),
                                                    (4096, 2048, 4)])
def test_encode_is_pack_of_ternarize(method, weighted, rows, cols, batch):
    x = _x(rows, cols, rows + cols)
    ready = None
    if weighted:
        g = torch.Generator().manual_seed(batch)
        imps = [torch.rand(cols, generator=g) ** 4 for _ in range(batch)]
        imps[0][:9] = 0.0  # zero importance: floored
        ready = torch.stack([clamped_importance(v.to(DEV), rows // batch, cols, DEV) for v in imps])[:, None]
    ref = pack("PQ2_0", *ternarize(x, method, ready=ready, batch=batch))
    got = tern_cuda.encode(x, method, ready, batch)
    assert _same(ref, got), f"{int((ref != got).sum())} of {ref.numel()} bytes differ"


def test_encode_takes_fp16_latents_as_the_torch_path():
    x = _x(32, 2048, 5).half()
    ref = pack("PQ2_0", *ternarize(x.float(), "top:86"))
    assert _same(ref, tern_cuda.encode(x.float(), "top:86"))


@pytest.mark.parametrize("block", [128, 256, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("permuted", [False, True])
def test_unfold_is_decode_hadamard_signs_gather(block, permuted):
    cols, rows = max(block, 512) * 2, 37
    x = _x(rows, cols, block)
    payload = pack("PQ2_0", *ternarize(x, "top:86"))
    g = torch.Generator().manual_seed(block)
    signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float().to(DEV)
    perm = torch.randperm(cols, generator=g).to(DEV) if permuted else None
    basis = HadamardBasis(cols, DEV, signs=signs, block=block)
    ref = basis.unfold(decode(*unpack("PQ2_0", payload, cols)))
    if permuted:
        ref = ref[:, torch.argsort(perm)]
    got = tern_cuda.unfold(payload, rows, cols, block, signs, perm)
    assert _same(ref, got), f"{int((_bits(ref) != _bits(got)).sum())} of {ref.numel()} values differ"
    assert math.isfinite(float(got[8:].abs().max()))  # rows 0-7 hold the adversarial groups (one scale is inf)


def test_unfold_of_any_pq2_payload():
    """Bytes no encoder writes: code 3 (decoded as +2, as unpack) and arbitrary finite fp16 scales."""
    rows, cols, block = 19, 1024, 512
    g = torch.Generator().manual_seed(9)
    raw = torch.randint(0, 256, (rows, cols // G, 34), generator=g, dtype=torch.uint8)
    d = (torch.randn(rows, cols // G, generator=g) * 3).half()
    raw[..., :2] = d.view(torch.uint8).reshape(rows, cols // G, 2)
    payload = raw.reshape(rows, -1).to(DEV)
    signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float().to(DEV)
    ref = HadamardBasis(cols, DEV, signs=signs, block=block).unfold(decode(*unpack("PQ2_0", payload, cols)))
    assert _same(ref, tern_cuda.unfold(payload, rows, cols, block, signs))


def test_round_trip_of_the_two_kernels_is_the_torch_serve():
    """What the trainer runs per batch: latent -> payload -> served bf16 weight."""
    rows, cols, block, batch = 1024, 2048, 1024, 4
    x = _x(rows + 8, cols, 77)[8:].half()  # without the adversarial rows: finite values only
    g = torch.Generator().manual_seed(1)
    ready = torch.stack([clamped_importance((torch.rand(cols, generator=g) ** 4).to(DEV), rows // batch, cols, DEV)
                         for _ in range(batch)])[:, None]
    signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float().to(DEV)
    perm = torch.randperm(cols, generator=g).to(DEV)
    trits, d = ternarize(x.float(), "top:86", ready=ready, batch=batch)
    ref = HadamardBasis(cols, DEV, signs=signs, block=block).unfold(decode(trits, d))[:, torch.argsort(perm)]
    payload = tern_cuda.encode(x.float(), "top:86", ready, batch)
    assert _same(pack("PQ2_0", trits, d), payload)
    got = tern_cuda.unfold(payload, rows, cols, block, signs, perm)
    assert _same(ref.to(torch.bfloat16).float(), got.to(torch.bfloat16).float()) and _same(ref, got)


def test_arguments_are_checked():
    x = _x(8, 256, 0)
    with pytest.raises(ValueError, match="top:K"):
        tern_cuda.encode(x, "top:129")
    with pytest.raises(ValueError, match="multiple"):
        tern_cuda.encode(x[:, :100], "top:86")
    assert not tern_cuda.usable("cpu", "top:86") and not tern_cuda.usable(DEV, "opt")
    payload = tern_cuda.encode(x, "top:86")
    with pytest.raises(RuntimeError, match="payload holds"):
        tern_cuda.unfold(payload, 9, 256, 256, torch.ones(256, device=DEV))


def test_verify_counts_and_raises(monkeypatch, capsys):
    monkeypatch.setattr(tern_cuda, "VERIFY", 2)
    monkeypatch.setattr(tern_cuda, "_checked", {"calls": 0, "values": 0})
    a = torch.zeros(4, device=DEV)
    assert tern_cuda.verifying()
    tern_cuda.check("x", a, a.clone())
    with pytest.raises(RuntimeError, match="1 of 4 elements differ"):
        tern_cuda.check("x", a, -a + torch.tensor([0.0, 0.0, 0.0, 1.0], device=DEV))
    with pytest.raises(RuntimeError, match="differ"):
        tern_cuda.check("x", a, -a)  # -0.0 is not 0.0
    tern_cuda.check("x", a, a.clone())
    assert not tern_cuda.verifying() and "TERN_KERNEL_VERIFIED 2 kernel calls" in capsys.readouterr().out
