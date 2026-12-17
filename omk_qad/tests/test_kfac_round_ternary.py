"""kfac_round's ternary path (bm-926 v2): K-FAC / GPTQ rounding of experts to PTQ1_0 in the folded basis."""

import pytest
import torch

from omk_qad import kfac_round
from omk_qad.ternary import HadamardBasis, decode, ternarize


def _problem(seed: int, rows: int = 16, cols: int = 512):
    g = torch.Generator().manual_seed(seed)
    w0 = torch.randn(rows, cols, generator=g) * 0.05
    mix = torch.eye(cols) + 0.5 * torch.randn(cols, cols, generator=g) / cols ** 0.5  # correlated inputs: GPTQ's case
    xs = torch.randn(8192, cols, generator=g) @ mix
    a = xs.T @ xs / xs.shape[0]
    gg = torch.randn(rows, rows, generator=g)
    return w0, a, gg @ gg.T / rows + torch.eye(rows)


@pytest.mark.parametrize("qtype", ["PTQ1_0", "PQ2_0"])
def test_ternary_encode_decode_is_the_trainers_rounding(qtype):
    """Payload [rows, cols/128, block bytes]; decode == ternarize's served values (same method + importance)."""
    w0, a, _ = _problem(0)
    imp = a.diagonal().clone()
    m = kfac_round.native(qtype)
    p = m.encode(qtype, w0, imp)
    assert p.dtype == torch.uint8 and p.shape[:2] == (16, 4)
    t, d = ternarize(w0, "top:86", imp)
    assert torch.equal(m.decode(qtype, p, 16, 512), decode(t, d))
    # a 256-column GPTQ group encodes to the bytes of the same columns of the whole row (groups are independent)
    half = torch.cat([m.encode(qtype, w0[:, s:s + 256], imp[s:s + 256]) for s in (0, 256)], 1)
    assert torch.equal(half, p)


def test_folded_quadratic_is_the_model_basis_quadratic():
    """tr(Δ A Δᵀ G) is unchanged by the fold: the rounding may run in the latent's basis."""
    w0, a, gm = _problem(1)
    basis = HadamardBasis(512, block=512)
    dq = torch.randn_like(w0) * 0.01
    af = kfac_round.fold_factor(a, basis)
    lhs = kfac_round.loss_terms(dq, a, gm)[0]
    rhs = kfac_round.loss_terms(basis.fold(dq), af, gm)[0]
    assert rhs == pytest.approx(lhs, rel=1e-4)
    assert torch.allclose(af, af.T, atol=1e-4 * float(af.abs().max()))


def test_ternary_gptq_beats_rtn_and_its_fp16_latent_reencodes():
    """GPTQ + STE in the folded basis lowers the quadratic; the fp16 seed re-encodes to the saved payload."""
    w0, a, gm = _problem(2)
    basis = HadamardBasis(512, block=512)
    wf, af = basis.fold(w0), kfac_round.fold_factor(a, basis)
    imp = af.diagonal().clone()
    _, q_rtn, _ = kfac_round.rtn_expert(wf, imp, "PTQ1_0")
    p, q, latent, _ = kfac_round.gptq_expert(wf, af, imp, "PTQ1_0", 0.01, torch.float16, group=128)
    p256, q256, _, _ = kfac_round.gptq_expert(wf, af, imp, "PTQ1_0", 0.01, torch.float16, group=256)
    r = kfac_round.loss_terms(q_rtn - wf, af, gm)[0]
    k = kfac_round.loss_terms(q - wf, af, gm)[0]
    k256 = kfac_round.loss_terms(q256 - wf, af, gm)[0]
    print(f"rtn {r:.4f} gptq128 {k:.4f} gptq256 {k256:.4f}")
    assert k < 0.95 * r and k256 < r, (k, k256, r)
    assert torch.equal(latent, latent.half().float())
    again = torch.cat([kfac_round.encode_decode("PTQ1_0", latent[:, s:s + 128], imp[s:s + 128])[0]
                       for s in range(0, 512, 128)], 1)
    assert torch.equal(again, p)
    p_s, q_s, full_s, step, x_s = kfac_round.ste_refine(latent, wf, af, gm, imp, "PTQ1_0", 20, 0.2)
    assert full_s <= k + 1e-12
    assert torch.equal(kfac_round.encode_decode("PTQ1_0", x_s, imp)[0], p_s)  # the iterate IS the payload's latent


def test_ternary_qtype_refuses_a_gguf_swap_and_needs_the_layout():
    """A ternary rounding is a trainer seed: no --out, and the folded basis comes from --ternary-layout."""
    class A:
        ternary_layout = ""
        method = "gptq"
        save_latents = "x"
        report = ""
    with pytest.raises(SystemExit, match="--ternary-layout"):
        kfac_round.ternary_setup(A())
