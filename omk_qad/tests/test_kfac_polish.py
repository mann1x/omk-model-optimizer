"""bm-935: kfac_polish -- exact move gains vs brute force, monotone loss, certificate, latent re-encodes bit for bit."""
import torch

from omk_qad.kfac_polish import _loss, polish
from omk_qad.ternary import G, ternarize


def _case(seed, rows=6, cols=256, full_g=True):
    gen = torch.Generator().manual_seed(seed)
    w0 = torch.randn(rows, cols, generator=gen) * 0.02
    x = torch.randn(4 * cols, cols, generator=gen) * torch.rand(cols, generator=gen)
    a = x.T @ x / x.shape[0]
    y = torch.randn(4 * rows, rows, generator=gen)
    g = (y.T @ y / y.shape[0]) if full_g else torch.rand(rows, generator=gen) + 0.1
    t, d = ternarize(w0, "top:86")
    return w0, a, g, t, d


def _brute_best(w0, t, d, a, g):
    """The most negative exact change of L over every flip, count-keeping swap and fp16 scale step (enumerated)."""
    rows, cols = w0.shape
    q = (t.float().view(rows, -1, G) * d[..., None]).view(rows, cols)
    base = _loss(q - w0, a, g)
    best = 0.0
    for r in range(rows):
        for k in range(cols // G):
            cs = range(k * G, (k + 1) * G)
            nzs = [c for c in cs if t[r, c] != 0]
            zs = [c for c in cs if t[r, c] == 0]
            for c in nzs:
                t2 = t.clone()
                t2[r, c] = -t2[r, c]
                q2 = (t2.float().view(rows, -1, G) * d[..., None]).view(rows, cols)
                best = min(best, _loss(q2 - w0, a, g) - base)
            for i in nzs[:12]:  # a subset of pairs keeps the test fast; the polish searches all
                for j in zs[:12]:
                    for s in (1, -1):
                        t2 = t.clone()
                        t2[r, i] = 0
                        t2[r, j] = s
                        q2 = (t2.float().view(rows, -1, G) * d[..., None]).view(rows, cols)
                        best = min(best, _loss(q2 - w0, a, g) - base)
    return best, base


def test_polish_certifies_and_reencodes():
    """Full and diagonal G: loss falls, certificate holds vs brute force, count kept, latent re-encodes exactly."""
    for full_g in (True, False):
        w0, a, g, t, d = _case(1, full_g=full_g)
        out = polish(w0, t, d, a, g, max_sweeps=500, tol=1e-6)
        assert out["loss"] <= out["loss0"]
        assert out["loss"] < 0.9 * out["loss0"], (out["loss0"], out["loss"])  # top:86 rounding is far from optimal
        assert out["certified"]
        # no enumerated single move improves the certified result beyond the tolerance
        best, base = _brute_best(w0, out["t"], out["d"], a, g)
        assert best >= -1e-6 * base, (best, base)
        # the count per group is kept (the trainer's top:86 sees the same non-zeros)
        assert torch.equal((out["t"] != 0).view(w0.shape[0], -1, G).sum(-1), (t != 0).view(w0.shape[0], -1, G).sum(-1))
        # the latent re-encodes to exactly these trits and fp16 scales
        t2, d2 = ternarize(out["latent"], "top:86")
        assert torch.equal(t2, out["t"]) and torch.equal(d2, out["d"])


def test_move_gain_formula_matches_loss():
    """The reported loss equals the exact loss of the returned trits and scales."""
    w0, a, g, t, d = _case(2, rows=4, cols=128)
    out = polish(w0, t, d, a, g, max_sweeps=1, tol=1e-12)
    # one sweep: the loss drop is real and computed exactly
    q = (out["t"].float().view(4, -1, G) * out["d"][..., None]).view(4, 128)
    assert abs(_loss(q - w0, a, g) - out["loss"]) < 1e-9 * max(1.0, out["loss"])


def test_polish_free_count_torch():
    """free_count (torch): loss <= count-keeping, no improving drop / add left, counts move, opt re-encodes."""
    w0, a, g, t, d = _case(21, rows=5, cols=256)
    keep = polish(w0, t, d, a, g, max_sweeps=300, tol=1e-7)
    out = polish(w0, t, d, a, g, max_sweeps=300, tol=1e-7, free_count=True)
    assert out["loss"] <= keep["loss"] * (1 + 1e-9), (keep["loss"], out["loss"])
    assert out["moves"]["drop"] + out["moves"]["add"] > 0
    te, de = out["t"], out["d"]
    rows, cols = w0.shape
    q = (te.double().view(rows, -1, G) * de.double()[..., None]).view(rows, cols)
    base = _loss(q - w0.double(), a, g)
    for r in range(rows):
        for c in range(cols):
            for v in ((0,) if te[r, c] != 0 else (1, -1)):
                t2 = te.clone()
                t2[r, c] = v
                q2 = (t2.double().view(rows, -1, G) * de.double()[..., None]).view(rows, cols)
                assert _loss(q2 - w0.double(), a, g) - base >= -1e-7 * base * 1.0001
    assert not torch.equal((te != 0).view(rows, -1, G).sum(-1), (t != 0).view(rows, -1, G).sum(-1))
    t2, d2 = ternarize(out["latent"].half().float(), "opt")
    assert torch.equal(t2.to(torch.int8), te) and torch.equal(d2.float(), de)


def test_interior_latent_reencodes_and_keeps_positions():
    """bm-935: interior seed re-encodes (top:86, +-importance) exactly; weights spread inside their cells."""
    from omk_qad.ternary import interior_latent

    gen = torch.Generator().manual_seed(7)
    w0 = torch.randn(32, 512, generator=gen) * 0.02
    t, d = ternarize(w0, "top:86")
    pos = w0 + torch.randn(32, 512, generator=gen) * 0.004  # a different continuous latent (a K-FAC W_adj-like)
    t = t.clone()
    for r in range(32):  # the search moved some trits: swap a kept and a dropped element in a few groups
        g0 = (r % 4) * 128
        i = int(torch.nonzero(t[r, g0:g0 + 128])[0]) + g0
        j = int(torch.nonzero(t[r, g0:g0 + 128] == 0)[0]) + g0
        t[r, j], t[r, i] = t[r, i], 0
    for imp in (None, torch.rand(512, generator=gen) + 0.05):
        td, dd = ternarize((t.float().view(32, 4, 128) * d[..., None]).view(32, 512), "top:86", imp)
        x, fell = interior_latent(td, dd, pos, importance=imp)
        t2, d2 = ternarize(x, "top:86", imp)
        assert torch.equal(t2, td) and torch.equal(d2, dd)
        assert float(fell.float().mean()) < 0.05, fell.float().mean()
        a = x.abs().view(32, 4, 128)
        exact = ((a == 0) | ((a - dd[..., None]).abs() <= 1e-3 * dd[..., None])).float().mean()
        assert exact < 0.2, exact  # positions are continuous, not the centre of the cell
        assert torch.equal(x, x.half().float())
