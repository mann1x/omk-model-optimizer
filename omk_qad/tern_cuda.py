# SPDX-License-Identifier: Apache-2.0
"""CUDA kernels of the ternary serve path (bm-930): the torch path's bits, several times faster.

A full QAD to ternary re-encodes every weight each step (twice under gradient checkpointing: encode, then decode +
unfold again in the recompute) and decodes + unfolds all of them for every eval window. In torch that is ~40 passes
over the values per call (``omk_qad.ternary``: ternarize, pack, decode, the 10 stacks of ``fwht``, signs, the column
gather). Two kernels (``kernels/tern.cu``) do the passes -- comparisons, counts, single correctly rounded products and
the butterflies in ``fwht``'s order, none of which can round differently; what stays in torch is what only torch can
reproduce:

* the two sums of the scale ``d = sum(imp * |x| * m) / sum(imp * m)``: a float32 sum depends on its order, so the
  kernel writes the terms and torch's own ``sum`` adds them (unweighted, the denominator is the count: exact);
* the fp16 rounding of ``d`` and the PQ2_0 byte layout (two small tensor ops).

:func:`encode` returns the payload ``ternary.pack("PQ2_0", *ternary.ternarize(...))`` returns; :func:`unfold` returns
``HadamardBasis.unfold(ternary.decode(*ternary.unpack(...)))[:, inv]``. Both are checked bit for bit against those in
``tests/test_tern_cuda.py`` (CUDA only). ``OMK_QAD_TERNARY_KERNEL=0`` keeps the torch path; a CPU device always does.

``OMK_QAD_TERNARY_KERNEL_VERIFY=N``: the first N kernel calls of the process are repeated in torch on the same data
and compared bit for bit (:func:`check`; a difference raises), then one ``TERN_KERNEL_VERIFIED`` line is printed --
the gate on a run's real weights, importance and shapes when the kernels are switched on in a running training.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch

from .ternary import BLOCK_BYTES, G

ENABLED = os.environ.get("OMK_QAD_TERNARY_KERNEL", "1") != "0"
VERIFY = int(os.environ.get("OMK_QAD_TERNARY_KERNEL_VERIFY", "0"))
_checked = {"calls": 0, "values": 0}
NBYTES = BLOCK_BYTES["PQ2_0"]
_TINY = torch.finfo(torch.float32).tiny


def _ext():
    """The CUDA extension (built on first use); raises if it cannot be built."""
    if not hasattr(_ext, "mod"):
        from modelopt.torch.utils.cpp_extension import load_cpp_extension

        here = Path(__file__).parent / "kernels"
        _ext.mod = load_cpp_extension(
            name="omk_cuda_ext_tern",
            sources=[here / "tern.cpp", here / "tern.cu"],
            cuda_version_specifiers=">=11.8",
            fail_msg="omk_qad ternary CUDA kernels are unavailable (OMK_QAD_TERNARY_KERNEL=0 uses the torch path).",
            extra_cuda_cflags=["-O3", "--fmad=false"],
            raise_if_failed=True,
        )
    return _ext.mod


def verifying() -> bool:
    """True while this process still owes torch cross-checks of its kernel calls."""
    return _checked["calls"] < VERIFY


def check(what: str, ref: torch.Tensor, got: torch.Tensor, log=print) -> None:
    """One cross-check of a kernel result against the torch path's: equal bit patterns, or RuntimeError."""
    if ref.dtype != got.dtype or ref.shape != got.shape:
        raise RuntimeError(f"ternary kernel {what}: {got.dtype} {tuple(got.shape)}, torch gives "
                           f"{ref.dtype} {tuple(ref.shape)}")
    a, b = (t.contiguous().view(torch.int32) if t.dtype == torch.float32 else t for t in (ref, got))
    bad = int((a != b).sum())
    if bad:
        raise RuntimeError(f"ternary kernel {what}: {bad} of {ref.numel()} elements differ from the torch path "
                           "(OMK_QAD_TERNARY_KERNEL=0 serves with torch)")
    _checked["calls"] += 1
    _checked["values"] += ref.numel()
    if _checked["calls"] == VERIFY:
        log(f"TERN_KERNEL_VERIFIED {VERIFY} kernel calls equal the torch path bit for bit "
            f"({_checked['values']} elements, pid {os.getpid()})", flush=True)


def usable(device: torch.device, method: str) -> bool:
    """The kernels serve ``top:K`` ternarization on a CUDA device (and can be switched off)."""
    return ENABLED and torch.device(device).type == "cuda" and method.startswith("top:")


def encode(x: torch.Tensor, method: str, ready: torch.Tensor | None = None, batch: int = 1) -> torch.Tensor:
    """PQ2_0 payload uint8 [rows, cols // 128 * 34] of float32 CUDA ``x`` [rows, cols] (``top:K``, fp16 scales).

    ``ready`` / ``batch`` as :func:`omk_qad.ternary.ternarize`: ``batch`` equal row blocks, each with its floored
    importance [batch, 1, cols // 128, 128], or None.
    """
    rows, n = x.shape
    k = int(method.split(":")[1])
    if not 0 < k <= G:
        raise ValueError(f"top:K needs 0 < K <= {G}")
    if n % G or rows % batch:
        raise ValueError(f"[{rows}, {n}]: columns must be a multiple of {G} and rows {batch} equal blocks")
    x = x.detach().contiguous()
    groups = rows * (n // G)
    imp = x.new_empty(0) if ready is None else ready.to(x.device).reshape(batch, n).contiguous()
    t1, t2, cnt, codes = _ext().tern_mask(x, imp, rows // batch, k)
    shape = (batch, rows // batch, n // G, G)  # the shape ternarize() sums: torch's reduction sees the same tensor
    num = t1.reshape(shape).sum(-1)
    den = cnt.reshape(shape[:-1]).float() if ready is None else t2.reshape(shape).sum(-1)
    d = (num / den.clamp_min(_TINY)).half().reshape(groups)
    out = torch.empty(groups, NBYTES, dtype=torch.uint8, device=x.device)
    out[:, :2] = d.view(torch.uint8).reshape(groups, 2)  # little-endian fp16
    out[:, 2:] = torch.where((d == 0)[:, None], torch.full_like(codes, 0x55), codes)  # a zero scale: all trits 0
    return out.reshape(rows, n // G * NBYTES)


def unfold(payload: torch.Tensor, rows: int, cols: int, block: int, signs: torch.Tensor,
           perm: torch.Tensor | None = None) -> torch.Tensor:
    """Served float32 [rows, cols] of a PQ2_0 ``payload``: decode, ``H`` over ``block`` columns, ``* signs``.

    ``perm`` (int64 [cols], the segment's ``colperm``): the value of folded column ``c`` lands in column ``perm[c]``,
    which is ``unfolded[:, argsort(perm)]``.
    """
    recip = float(np.float32(1.0 / math.sqrt(block)))  # torch's `x / sqrt(block)` is x * float32(1 / sqrt(block))
    empty = torch.empty(0, dtype=torch.int64, device=payload.device)
    return _ext().tern_unfold(payload.reshape(-1).contiguous(), rows, cols, block, signs.contiguous(),
                              empty if perm is None else perm.contiguous(), recip)
