# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3_0 r15 grid (CPU): fixed level table {0,+-1,+-2,+-3,+-5} x d per 128-group, folded basis.

``ternary.grid_quant(table="r15")`` is the trainer's serve of a ``--grid-table r15`` latent; ``kfac_round``'s R15
encoder (GridNative) must give the same values, so a K-FAC seed re-serves to its rounding; GPTQ on R15 beats RTN under
a correlated A; the served (unfolded) weight is exactly the table values in the folded basis.
"""

import torch

from omk_qad.ternary import GRID_TABLES, G, clamped_importance, grid_quant


def _data(rows=32, groups=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, groups * G, generator=g)
    imp = torch.rand(groups * G, generator=g) + 0.1
    return x, imp


def test_r15_values_on_the_table_and_ls_scale():
    """Codes on +-{0,1,2,3,5}, fp16 scales, and the scale is a weighted LS optimum for the kept codes."""
    x, imp = _data()
    ready = clamped_importance(imp, x.shape[0], x.shape[1])
    q, d = grid_quant(x, 0, ready, return_qd=True, table="r15")
    assert set(q.abs().unique().tolist()) <= set(GRID_TABLES["r15"])
    assert int(q.abs().max()) == 5  # the outer level is used
    assert torch.equal(d, d.half().float()) and (d > 0).all()
    assert torch.equal(grid_quant(x, 0, ready, table="r15"), (q * d[..., None]).reshape(x.shape))
    # fixed integers: the fp16 LS scale is (to fp16 rounding) the weighted optimum -> perturbing it costs error
    w = x.reshape(q.shape)
    r = ready.expand_as(w)
    base = (r * (q * d[..., None] - w) ** 2).sum()
    for f in (0.98, 1.02):
        assert (r * (q * d[..., None] * f - w) ** 2).sum() > base


def test_r15_between_tied_and_uniform_9_levels_on_gaussian():
    """r15 (9 levels, non-uniform) fits a Gaussian better than ternary and at least as well as uniform {-4..4}."""
    x, imp = _data(rows=256, groups=4, seed=1)
    ready = clamped_importance(imp, x.shape[0], x.shape[1])

    r = ready.reshape(1, -1).expand_as(x)

    def err(y):
        return float((r * (y - x) ** 2).sum())

    e1 = err(grid_quant(x, 1, ready))
    e4 = err(grid_quant(x, 4, ready))
    er = err(grid_quant(x, 0, ready, table="r15"))
    assert er < 0.25 * e1
    assert er <= e4 * 1.02  # Lloyd-like table vs uniform: the screen measured +0.4 dB for r15 over tied


def test_kfac_round_r15_encoder_matches_the_trainer_serve_and_gptq_helps():
    """GridNative == the trainer serve; GPTQ < RTN under A; the fp16 latent re-serves to the GPTQ values."""
    from omk_qad.kfac_round import GridNative, gptq_expert, native

    assert native("R15") is GridNative
    x, imp = _data(rows=16, groups=4, seed=2)
    p = GridNative.encode("R15", x, imp)
    assert p.dtype == torch.uint8 and tuple(p.shape) == (16, 4, G + 2)
    ready = clamped_importance(imp, x.shape[0], x.shape[1])
    assert torch.equal(GridNative.decode("R15", p, 16, 4 * G), grid_quant(x, 0, ready, table="r15"))
    # GPTQ under a correlated A (128-column groups, as the ternary rounding): lower tr(dA d^T) than RTN
    g = torch.Generator().manual_seed(3)
    m = torch.randn(4 * G, 4 * G, generator=g) / (4 * G) ** 0.5
    a = m @ m.T + 0.05 * torch.eye(4 * G)
    imp_a = a.diagonal().clone()
    q_rtn = GridNative.decode("R15", GridNative.encode("R15", x, imp_a), 16, 4 * G)
    _, q_g, latent, _ = gptq_expert(x, a, imp_a, "R15", 0.01, torch.float16, G)

    def loss(q):
        dlt = q - x
        return float(torch.einsum("rc,cd,rd->", dlt, a, dlt))

    assert loss(q_g) < loss(q_rtn)
    # the saved fp16 latent re-encodes to the GPTQ values (what the trainer serves at step 0)
    q_re = GridNative.decode("R15", GridNative.encode("R15", latent.float(), imp_a), 16, 4 * G)
    assert torch.allclose(q_re, q_g)
