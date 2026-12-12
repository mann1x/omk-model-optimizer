"""bm-905: fp_exact_seed nudges a seeded fp param until the training forward reproduces the file's float32 (CPU).

File values are what a converter wrote from some float32 parameter (``fl(1 + w)``, ``-exp(A_log)`` from numpy), so a
preimage exists for every norm; the plain inverse ``y - 1`` / ``log(-y)`` can still miss it by an ulp. A value with
no float32 preimage is reported, never looped on.
"""
import numpy as np
import torch

from omk_qad.delta_seed import FP_FORWARD, fp_exact_seed


def test_plus_one_norm_reaches_every_converter_value():
    """Every fl(1 + w) a converter wrote is reached."""
    g = torch.Generator().manual_seed(1)
    w0 = torch.cat([torch.empty(20000).uniform_(-1.0, 7.0, generator=g), torch.tensor([1e-8, -1e-8, 0.0])])
    target = 1.0 + w0  # what the converter wrote
    w, _, ulps, still = fp_exact_seed("+1", target - 1, target, torch.device("cpu"))
    assert still == 0 and ulps <= 1
    assert torch.equal(FP_FORWARD["+1"](w), target)


def test_minus_exp_reaches_values_a_torch_exp_produced():
    """Every -exp(A_log) torch produced is reached."""
    g = torch.Generator().manual_seed(0)
    a0 = torch.empty(20000).uniform_(-4.0, 5.0, generator=g)
    target = -torch.exp(a0)
    w, _, _, still = fp_exact_seed("-exp", torch.log(-target), target, torch.device("cpu"))
    assert still == 0
    assert torch.equal(-w.float().exp(), target)


def test_minus_exp_values_from_another_exp_may_have_no_preimage_and_are_reported():
    """Misses are counted."""
    # numpy's float32 exp (PrismML's converter) and torch's differ in the last bit for some inputs; such a value can
    # sit between two consecutive torch exp outputs. The helper must count it, not claim success.
    g = np.random.default_rng(3)
    target = torch.from_numpy(-np.exp(g.uniform(-4.0, 5.0, 50000).astype(np.float32)))
    w, _, _, still = fp_exact_seed("-exp", torch.log(-target), target, torch.device("cpu"))
    assert still == int((-w.float().exp() != target).sum())


def test_no_preimage_is_reported():
    """A value no float32 w reaches is reported, not looped on."""
    target = torch.tensor([1e-3], dtype=torch.float32)  # 1 + w is a multiple of 2**-24 near 0: 1e-3 is not
    _, _, _, still = fp_exact_seed("+1", target - 1, target, torch.device("cpu"))
    assert still == 1
