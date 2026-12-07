# SPDX-License-Identifier: Apache-2.0
"""HadamardBasis.fold / unfold in row slices == one pass, bit for bit (2026-12-07 v6 ternary head-grad OOM fix)."""

import torch

from omk_qad import ternary


def _ref_fold(b, w):
    return ternary.fwht(w.float() * b.signs, b.block)


def _ref_unfold(b, y):
    return ternary.fwht(y.float(), b.block) * b.signs


def test_fold_unfold_chunked_bit_identical(monkeypatch):
    """Partial last slice included; result dtype/shape unchanged."""
    torch.manual_seed(0)
    b = ternary.HadamardBasis(1024)
    w = torch.randn(37, 1024, dtype=torch.bfloat16)
    ref_f, ref_u = _ref_fold(b, w), _ref_unfold(b, w)
    monkeypatch.setattr(ternary, "FOLD_CHUNK", 5 * 1024)  # 5 rows per slice, last slice partial
    f, u = b.fold(w), b.unfold(w)
    assert f.dtype == torch.float32 and f.shape == w.shape
    assert torch.equal(f, ref_f) and torch.equal(u, ref_u)
    assert torch.allclose(b.unfold(f), w.float(), atol=1e-2)  # still an orthogonal pair


def test_fold_keeps_3d_shape(monkeypatch):
    """Leading dims are flattened into rows and restored."""
    b = ternary.HadamardBasis(512)
    w = torch.randn(3, 7, 512)
    monkeypatch.setattr(ternary, "FOLD_CHUNK", 2 * 512)
    assert torch.equal(b.fold(w), _ref_fold(b, w.reshape(-1, 512)).reshape(w.shape))
