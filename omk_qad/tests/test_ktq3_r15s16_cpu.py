# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3 r15s16 grid (CPU): r15's levels with fp16 D per 256 x 3-bit k per 16 (d_j = D k_j / 8), 3.5 bpw.

``grid_quant(table="r15s16")`` is the trainer's serve of a ``--grid-table r15s16`` latent; ``kfac_round``'s R15S16
encoder (GridNative) must decode to the same values; the stored scales are exactly fp16 D x k/8; the weighted error is
not above r15's (same levels, finer scales); r15 itself is untouched (test_ktq3_r15_cpu.py).
"""

import os
from pathlib import Path

import pytest
import torch

from omk_qad.ternary import (
    GRID_TABLES,
    SUBSCALE_TABLES,
    _subscale_quant,
    clamped_importance,
    grid_quant,
)


def _data(rows=48, cols=1024, seed=0, heavy=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, generator=g)
    if heavy:  # Student-t-like tails: a few large weights per row
        x = x / torch.rand(rows, cols, generator=g).clamp_min(0.05).sqrt()
    imp = torch.rand(cols, generator=g) + 0.1
    return x, imp


def _err(x, v, ready):
    r = ready.reshape(1, -1).expand(x.shape[0], -1)
    return float((r * (v - x) ** 2).sum())


def test_values_codes_and_scale_storage():
    """Codes on +-r15, d = fp16 D x k / 8 with k in 1..8 per 16 and one D per 256; values == q * d."""
    x, imp = _data()
    ready = clamped_importance(imp, x.shape[0], x.shape[1])
    q, d, big, k = _subscale_quant(x, "r15s16", ready, 4)
    sup, sub, bits = SUBSCALE_TABLES["r15s16"]
    assert set(q.abs().unique().tolist()) <= set(GRID_TABLES["r15s16"])
    assert torch.equal(big, big.half().float()) and (big > 0).all()
    assert int(k.min()) >= 1 and int(k.max()) <= 2 ** bits
    rows, cols = x.shape
    dd = (big[..., None] * k.reshape(rows, cols // sup, sup // sub) / 2 ** bits).reshape(rows, cols // sub)
    assert torch.equal(d, dd)
    v = grid_quant(x, 0, ready, table="r15s16")
    assert torch.equal(v, (q * d[..., None]).reshape(rows, cols))
    q2, d2 = grid_quant(x, 0, ready, return_qd=True, table="r15s16")
    assert torch.equal(q2, q) and torch.equal(d2, d)


def test_gridnative_round_trip_is_the_serve():
    """The seeder's payload (int8 codes + float32 per-16 scales) decodes to exactly the trainer's served values."""
    from omk_qad.kfac_round import GridNative

    x, imp = _data(rows=16, cols=512, seed=3)
    p = GridNative.encode("R15S16", x, imp)
    assert p.shape == (16, 2, 256 + 64)
    ready = clamped_importance(imp, x.shape[0], x.shape[1])
    assert torch.equal(GridNative.decode("R15S16", p, 16, 512), grid_quant(x, 0, ready, table="r15s16"))


@pytest.mark.parametrize("heavy", [False, True])
def test_error_not_above_r15(heavy):
    """Same levels, finer scales: the weighted error is below r15's on Gaussian and heavy-tailed rows."""
    x, imp = _data(rows=128, cols=1024, seed=5, heavy=heavy)
    ready = clamped_importance(imp, x.shape[0], x.shape[1])
    e16 = _err(x, grid_quant(x, 0, ready, table="r15s16"), ready)
    e15 = _err(x, grid_quant(x, 0, ready, table="r15"), ready)
    assert e16 < e15 * 0.9, (e16, e15)


def test_rows_not_multiple_of_256_refused():
    """A row length that is not a whole number of super-groups is refused."""
    x, _ = _data(rows=4, cols=384)
    with pytest.raises(ValueError):
        grid_quant(x, 0, None, table="r15s16")


REAL = Path(os.environ.get("OMK_TEST_4B", "/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/"
                                          "ktq3_4b/models/Qwen3.5-4B"))


@pytest.mark.skipif(not REAL.is_dir(), reason="Qwen3.5-4B checkpoint not on this host")
def test_error_not_above_r15_on_a_real_tensor():
    """A real Qwen3.5-4B MLP weight (first 256 rows): r15s16 beats r15 unweighted."""
    from safetensors import safe_open

    for f in sorted(REAL.glob("*.safetensors")):
        with safe_open(str(f), "pt") as fh:
            keys = [k for k in fh.keys() if k.endswith("layers.3.mlp.down_proj.weight")]  # noqa: SIM118
            if keys:
                x = fh.get_slice(keys[0])[:256].float()
                break
    else:
        pytest.skip("no layers.3.mlp.down_proj.weight")
    ones = torch.ones(x.shape[1] // 128, 128)
    e16 = _err(x, grid_quant(x, 0, None, table="r15s16"), ones)
    e15 = _err(x, grid_quant(x, 0, None, table="r15"), ones)
    assert e16 < e15, (e16, e15)
