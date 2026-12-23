"""bm-926 export speedups (owner 2026-12-23): the blocked-GEMM Hadamard and the byte-level verify helpers."""
import numpy as np
import torch

from omk_qad.qad_export import SAMPLE_STRIDE, _quant_sha, _sample_rows
from omk_qad.ternary import HadamardBasis, fwht, fwht_matmul


def test_fwht_matmul_matches_butterfly():
    torch.manual_seed(0)
    for block in (256, 512, 1024):
        x = torch.randn(37, 2 * block)
        a, b = fwht(x, block), fwht_matmul(x, block)
        assert torch.allclose(a, b, atol=1e-5, rtol=0)
        assert torch.allclose(fwht_matmul(b, block), x, atol=1e-5, rtol=0)  # its own inverse


def test_unfold_fast_close_to_exact():
    torch.manual_seed(1)
    basis = HadamardBasis(2048, block=1024)
    y = torch.randn(64, 2048)
    assert torch.allclose(basis.unfold(y), basis.unfold(y, fast=True), atol=1e-5, rtol=0)
    assert torch.equal(basis.unfold(y), basis.unfold(y, fast=False))  # default path unchanged


def test_quant_sha_bytes_and_sampled_rows():
    rng = np.random.default_rng(2)
    raw = rng.integers(0, 256, (300, 28), dtype=np.uint8)
    dec = rng.standard_normal((300, 128)).astype(np.float32)
    sb, sd = _quant_sha(raw, dec)
    assert _quant_sha(raw.copy(), dec.copy()) == (sb, sd)
    raw2 = raw.copy()
    raw2[1, 0] ^= 1  # a byte outside the sampled rows still changes the byte sha
    assert _quant_sha(raw2, dec)[0] != sb
    dec2 = dec.copy()
    dec2[SAMPLE_STRIDE, 3] += 1  # a sampled row's decoded value changes the sampled sha
    assert _quant_sha(raw, dec2)[1] != sd
    assert list(_sample_rows(130)) == [0, 64, 128]
