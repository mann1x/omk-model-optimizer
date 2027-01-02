"""bm-935: batched CUDA polish -- best_move kernel vs exhaustive exact enumeration, polish_batched certificate."""
import pytest
import torch

from omk_qad.kfac_polish import _loss
from omk_qad.ternary import G, ternarize

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")


def _case(seed, rows=6, cols=256, full_g=True):
    gen = torch.Generator().manual_seed(seed)
    w0 = torch.randn(rows, cols, generator=gen) * 0.02
    x = torch.randn(4 * cols, cols, generator=gen) * torch.rand(cols, generator=gen)
    a = x.T @ x / x.shape[0]
    y = torch.randn(4 * rows, rows, generator=gen)
    g = (y.T @ y / y.shape[0]) if full_g else torch.rand(rows, generator=gen) + 0.1
    t, d = ternarize(w0, "top:86")
    return w0, a, g, t, d


def _q(t, d):
    r, c = t.shape
    return (t.double().view(r, -1, G) * d.double()[..., None]).view(r, c)


def _enum_best(w0, t, d, a, g, only_rows=None, free_count=False):
    """Exact best change of L per (row, group) over every flip, count-keeping swap, fp16 scale step (+ drop / add)."""
    rows, cols = w0.shape
    base = _loss(_q(t, d) - w0.double(), a, g)
    out = torch.full((rows, cols // G), float("inf"), dtype=torch.float64)
    for r in (range(rows) if only_rows is None else only_rows):
        for k in range(cols // G):
            cs = range(k * G, (k + 1) * G)
            nzs = [c for c in cs if t[r, c] != 0]
            zs = [c for c in cs if t[r, c] == 0]
            cands = []
            for c in nzs:
                t2 = t.clone()
                t2[r, c] = -t2[r, c]
                cands.append((t2, d))
            for i in nzs:
                for j in zs:
                    for s in (1, -1):
                        t2 = t.clone()
                        t2[r, i] = 0
                        t2[r, j] = s
                        cands.append((t2, d))
            if free_count:
                for c in nzs:
                    t2 = t.clone()
                    t2[r, c] = 0
                    cands.append((t2, d))
                for c in zs:
                    for s in (1, -1):
                        t2 = t.clone()
                        t2[r, c] = s
                        cands.append((t2, d))
            best = min(_loss(_q(t2, d2) - w0.double(), a, g) - base for t2, d2 in cands)
            # the scale step: exact 1-D optimum rounded to fp16, as the kernel
            tg = t[r, k * G:(k + 1) * G].double()
            grad = (_grad64(_q(t, d) - w0.double(), a, g))[r, k * G:(k + 1) * G]
            gd = g[r, r] if g.dim() == 2 else g[r]
            den = float(gd) * float(tg @ a.double()[k * G:(k + 1) * G, k * G:(k + 1) * G] @ tg)
            num = float(grad @ tg)
            if den > 0:
                dn = float(torch.tensor(float(d[r, k]) - num / den, dtype=torch.float64).half())
                if dn > 0 and dn != float(d[r, k]):
                    d2 = d.clone()
                    d2[r, k] = dn
                    best = min(best, _loss(_q(t, d2) - w0.double(), a, g) - base)
            out[r, k] = best
    return out


def _grad64(delta, a, g):
    da = delta @ a.double()
    return g.double() @ da if g.dim() == 2 else da * g.double()[:, None]


@pytest.mark.parametrize("full_g", [True, False])
def test_best_move_kernel_is_the_exhaustive_best(full_g):
    """Every (row, group): the kernel's gain (float64) == the exhaustive exact best; float32 within 1e-4 of L."""
    from omk_qad.kfac_polish_cuda import _ext
    from omk_qad.kfac_polish_cuda import _q as qb

    cases = [_case(s, rows=5, cols=256, full_g=full_g) for s in (3, 4)]
    w0 = torch.stack([c[0] for c in cases]).cuda()
    a = torch.stack([c[1] for c in cases]).cuda().float().contiguous()
    g = torch.stack([c[2] for c in cases]).cuda().float().contiguous()
    t = torch.stack([c[3] for c in cases]).cuda().to(torch.int8).contiguous()
    d = torch.stack([c[4] for c in cases]).cuda().float().contiguous()
    gd = g.diagonal(dim1=1, dim2=2).contiguous() if full_g else g
    delta = (qb(t, d) - w0).double()
    da = torch.bmm(delta, a.double())
    grad = torch.bmm(g.double(), da) if full_g else da * g.double()[..., None]
    for dtype in (torch.float64, torch.float32):
        gain, _, _ = _ext().best_move(grad.to(dtype).contiguous(), t, d, gd.to(dtype).contiguous(), a, 64)
        for e, (w0c, ac, gc, tc, dc) in enumerate(cases):
            ref = _enum_best(w0c, tc, dc, ac, gc)
            base = _loss(_q(tc, dc) - w0c.double(), ac, gc)
            tolv = 1e-9 * base if dtype == torch.float64 else 1e-4 * base
            assert torch.allclose(gain[e].double().cpu(), ref, atol=tolv, rtol=0), (dtype, gain[e], ref)


@pytest.mark.parametrize("full_g", [True, False])
def test_polish_batched_certifies_and_reencodes(full_g):
    """Loss falls, float64 certificate holds vs exhaustive enumeration, count kept, latent re-encodes exactly."""
    from omk_qad.kfac_polish_cuda import polish_batched

    cases = [_case(s, rows=6, cols=256, full_g=full_g) for s in (5, 6, 7)]
    st = [torch.stack([c[i] for c in cases]).cuda() for i in range(5)]
    out = polish_batched(st[0], st[3], st[4], st[1], st[2], max_sweeps=500, tol=1e-6, k_cand=64, check_every=5, psd=0)
    assert bool((out["loss"] < 0.9 * out["loss0"]).all()), (out["loss0"], out["loss"])
    assert bool(out["certified"].all()), out["best_gain"]
    for e, (w0, a, g, t, _d) in enumerate(cases):
        te, de = out["t"][e].cpu(), out["d"][e].cpu()
        best = _enum_best(w0, te, de, a, g, only_rows=(e % 6, (e + 3) % 6)).min()  # 2 rows: the kernel test
        # enumerates every row-group; this checks the certificate the batched search ends on
        assert best >= -1e-6 * float(out["loss"][e]), (best, out["loss"][e])
        assert torch.equal((te != 0).view(6, -1, G).sum(-1), (t != 0).view(6, -1, G).sum(-1))
        t2, d2 = ternarize(out["latent"][e].cpu(), "top:86")
        assert torch.equal(t2.to(torch.int8), te) and torch.equal(d2.float(), de)
        assert abs(_loss(_q(te, de) - w0.double(), a, g) - float(out["loss"][e])) <= 1e-9 * float(out["loss0"][e])


@pytest.mark.parametrize("full_g", [True, False])
def test_best_move_kernel_free_count_is_the_exhaustive_best(full_g):
    """free_count: the kernel's best over flip / swap / scale / DROP / ADD == exhaustive exact enumeration."""
    from omk_qad.kfac_polish_cuda import _ext, polish_batched
    from omk_qad.kfac_polish_cuda import _q as qb

    cases = [_case(s, rows=4, cols=256, full_g=full_g) for s in (13, 14)]
    w0 = torch.stack([c[0] for c in cases]).cuda()
    a = torch.stack([c[1] for c in cases]).cuda().float().contiguous()
    g = torch.stack([c[2] for c in cases]).cuda().float().contiguous()
    # start from the count-keeping optimum (flips / swaps used up), where a drop / add must be the best move
    keep = polish_batched(w0, torch.stack([c[3] for c in cases]).cuda(), torch.stack([c[4] for c in cases]).cuda(),
                          a, g, max_sweeps=500, tol=1e-9, k_cand=64, check_every=5, psd=0)
    t, d = keep["t"].contiguous(), keep["d"].contiguous()
    cases = [(c[0], c[1], c[2], t[e].cpu(), d[e].cpu()) for e, c in enumerate(cases)]
    gd = g.diagonal(dim1=1, dim2=2).contiguous() if full_g else g
    delta = (qb(t, d) - w0).double()
    da = torch.bmm(delta, a.double())
    grad = torch.bmm(g.double(), da) if full_g else da * g.double()[..., None]
    gain, code, _ = _ext().best_move(grad.contiguous(), t, d, gd.double().contiguous(), a, 64, True)
    gain0, _, _ = _ext().best_move(grad.contiguous(), t, d, gd.double().contiguous(), a, 64, False)
    assert bool((gain <= gain0).all())
    assert bool(((code & 7) >= 3).any()), "no drop / add move best at the count-keeping optimum"
    for e, (w0c, ac, gc, tc, dc) in enumerate(cases):
        ref = _enum_best(w0c, tc, dc, ac, gc, free_count=True)
        base = _loss(_q(tc, dc) - w0c.double(), ac, gc)
        assert torch.allclose(gain[e].cpu(), ref, atol=1e-9 * base, rtol=0), (gain[e], ref)


@pytest.mark.parametrize("full_g", [True, False])
def test_polish_batched_free_count(full_g):
    """free_count: loss <= count-keeping, 5-move certificate, counts change, latent re-encodes under ternarize(opt)."""
    from omk_qad.kfac_polish_cuda import polish_batched

    cases = [_case(s, rows=6, cols=256, full_g=full_g) for s in (5, 6, 7)]
    st = [torch.stack([c[i] for c in cases]).cuda() for i in range(5)]
    kw = {"max_sweeps": 500, "tol": 1e-6, "k_cand": 64, "check_every": 5, "psd": 0}
    keep = polish_batched(st[0], st[3], st[4], st[1], st[2], **kw)
    out = polish_batched(st[0], st[3], st[4], st[1], st[2], free_count=True, **kw)
    assert bool((out["loss"] <= keep["loss"] * (1 + 1e-9)).all()), (keep["loss"], out["loss"])
    assert bool(out["certified"].all()), out["best_gain"]
    assert int(out["moves"][:, 3:].sum()) > 0
    changed = 0
    for e, (w0, a, g, t, _d) in enumerate(cases):
        te, de = out["t"][e].cpu(), out["d"][e].cpu()
        best = _enum_best(w0, te, de, a, g, only_rows=(e % 6,), free_count=True).min()
        assert best >= -1e-6 * float(out["loss"][e]), (best, out["loss"][e])
        changed += int(((te != 0).view(6, -1, G).sum(-1) != (t != 0).view(6, -1, G).sum(-1)).sum())
        for imp in (None, torch.rand(256) + 0.05):
            t2, d2 = ternarize(out["latent"][e].cpu().half().float(), "opt", imp)
            assert torch.equal(t2.to(torch.int8), te) and torch.equal(d2.float(), de)
        assert abs(_loss(_q(te, de) - w0.double(), a, g) - float(out["loss"][e])) <= 1e-9 * float(out["loss0"][e])
    assert changed > 0, "free_count never changed a group's count"
