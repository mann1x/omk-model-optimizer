# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3_0 CUDA prototype (CUDA only).

Dequant / mat-vec against the numpy reference; fused r15 rounding == the torch grid_quant(table="r15") bit for bit.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA kernels", allow_module_level=True)

from omk_qad import ktq3_codec as k
from omk_qad import ktq3_cuda as kc
from omk_qad.ternary import G, _table_quant, clamped_importance, grid_quant

DEV = torch.device("cuda")
GOLD = Path(__file__).parent / "data" / "ktq3_0_golden.npz"
SEEDS = Path(os.environ.get("OMK_KTQ3_SEEDS", "/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/"
                            "backup_models/ktq3_4b/seeds/r15"))


def _ref_dot(w_vals: np.ndarray, y: torch.Tensor, k_: int) -> np.ndarray:
    """float64 dot of decoded weights with the dequantized q8 activation (what the int8 kernel computes exactly)."""
    yb = y.cpu().numpy().reshape(-1, 36)
    d = yb[:, :2].copy().view("<f2")[:, 0].astype(np.float64)
    q = yb[:, 4:].view(np.int8).astype(np.float64)
    a = (q * d[:, None]).reshape(k_)
    return w_vals.astype(np.float64) @ a


def test_golden_q8_dequant_and_mmv():
    """The golden activation quantizes to the golden q8 bytes; dequant == fp16(decode); mmv == dot_ref."""
    g = np.load(GOLD)
    y = kc.quantize_q8x(torch.from_numpy(g["x"]).to(DEV)).cpu().numpy().reshape(-1, 36)
    assert np.array_equal(y[:, 4:].view(np.int8).reshape(-1), g["xq"])
    assert np.array_equal(y[:, :2].copy().view("<f2")[:, 0].astype(np.float32), g["xd"])
    assert np.array_equal(y[:, 2:4].copy().view("<i2")[:, 0], g["xs"])
    raw = torch.from_numpy(g["raw"]).to(DEV)
    deq = kc.dequant(raw).cpu().numpy()
    assert np.array_equal(deq.view(np.uint16), g["values"].astype(np.float16).view(np.uint16))
    yt = torch.from_numpy(np.ascontiguousarray(y).reshape(-1)).to(DEV)
    for lpr in (8, 16, 32):
        out = kc.mmv("KTQ3_0", raw, yt, lpr).cpu().numpy()
        np.testing.assert_allclose(out, g["dot_ref"], rtol=2e-6, atol=1e-6 * float(np.abs(g["dot_ref"]).max()))


@pytest.mark.parametrize(("rows", "kk"), [(64, 4096), (37, 2560), (16, 9728)])
def test_mmv_all_formats_match_reference(rows, kk):
    """KTQ3_0 / PTQ1_0 / Q4_0 mat-vec == the float64 reference to fp32 accumulation error; dequant exact."""
    x = torch.randn(kk, device=DEV)
    x[5] = 9.0
    y = kc.quantize_q8x(x)
    for fmt in kc.FMT:
        w = kc._rand_rows(fmt, rows, kk, DEV)
        raw = w.cpu().numpy()
        if fmt == "KTQ3A":
            ref_w = kc._rand_rows("KTQ3_0", rows, kk, DEV)  # same codes / scales, the 54 B layout
            assert torch.equal(kc.mmv(fmt, w, y), kc.mmv("KTQ3_0", ref_w, y))
            continue
        if fmt == "KTQ3_0":
            vals = k.decode(raw, kk)
            assert np.array_equal(kc.dequant(w).cpu().numpy().view(np.uint16),
                                  vals.astype(np.float16).view(np.uint16))
        elif fmt == "PTQ1_0":
            from omk_qad.ternary import decode, unpack

            vals = decode(*unpack("PTQ1_0", raw, kk)).numpy()
        else:
            b = raw.reshape(rows, -1, 18)
            d = b[..., :2].copy().view("<f2")[..., 0].astype(np.float32)
            lo, hi = (b[..., 2:] & 15).astype(np.float32) - 8, (b[..., 2:] >> 4).astype(np.float32) - 8
            vals = (np.concatenate([lo, hi], -1) * d[..., None]).reshape(rows, kk)
        ref = _ref_dot(vals, y, kk)
        got = kc.mmv(fmt, w, y).cpu().numpy()
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * float(np.abs(ref).max()), err_msg=fmt)


def _assert_same(x, ready, iters=4):
    q0, d0 = _table_quant(x, "r15", ready, iters, True)
    q1, d1 = kc.table_quant_r15(x, ready, iters, True)
    assert torch.equal(d0.view(torch.int32), d1.view(torch.int32))
    assert torch.equal(q0, q1)
    v0 = _table_quant(x, "r15", ready, iters, False)
    v1 = kc.table_quant_r15(x, ready, iters, False)
    assert torch.equal(v0.view(torch.int32), v1.view(torch.int32))


@pytest.mark.parametrize("weighted", [False, True])
def test_fused_r15_equals_torch_random(weighted):
    """Random + edge groups (zero, fp16-underflow scale, ties, outliers), several shapes, bit for bit."""
    g = torch.Generator(device=DEV).manual_seed(7)
    for rows, n in ((7, 128), (64, 1024), (300, 2560)):
        x = torch.randn(rows, n, generator=g, device=DEV) * 0.02
        x[0, :G] = 0.0
        if rows > 1:
            x[1, :G] *= 1e-7
        if rows > 2:
            x[2, :G] = torch.tensor([0.5, 1.5, 2.5, 4.0] * 32, device=DEV) * 0.01  # exact midpoints at d = 0.01
        if rows > 3:
            x[3, 5] = 3.0
        ready = clamped_importance(torch.rand(n, generator=g, device=DEV) ** 4, rows, n, DEV) if weighted else None
        _assert_same(x, ready)


def test_fused_r15_equals_torch_real_shape_and_batched_ready():
    """2560 x 9728 fp16 latent (the 4B ffn_down shape) and the serve's batched [b*n, ng, 128] importance."""
    g = torch.Generator(device=DEV).manual_seed(8)
    x = (torch.randn(2560, 9728, generator=g, device=DEV) * 0.02).half().float()
    _assert_same(x, clamped_importance(torch.rand(9728, generator=g, device=DEV) + 0.05, 2560, 9728, DEV))
    imps = [clamped_importance(torch.rand(1024, generator=g, device=DEV), 64, 1024, DEV) for _ in range(3)]
    ready = torch.stack(imps)[:, None].expand(3, 64, 8, G).reshape(192, 8, G)
    _assert_same(torch.randn(192, 1024, generator=g, device=DEV), ready)


def test_grid_quant_env_switch(monkeypatch):
    """OMK_QAD_GRID_KERNEL=1 routes grid_quant(table r15) on CUDA through the fused path; values unchanged."""
    x = torch.randn(32, 512, device=DEV)
    ref = grid_quant(x, 0, None, table="r15")
    monkeypatch.setenv("OMK_QAD_GRID_KERNEL", "1")
    assert torch.equal(grid_quant(x, 0, None, table="r15"), ref)


@pytest.mark.skipif(not SEEDS.is_dir(), reason="no 4B r15 seed latents here")
def test_fused_r15_equals_torch_on_real_4b_seed_latents():
    """The 4B r15 arm's own K-FAC seed latents (folded, fp16): fused == torch, bit for bit."""
    files = sorted(SEEDS.glob("layer_0[0-1].*.pt"))[:4]
    assert files
    for f in files:
        w = torch.load(f, map_location="cpu", weights_only=False)["latent"]
        x = w.float().reshape(-1, w.shape[-1]).to(DEV)
        _assert_same(x, None)
