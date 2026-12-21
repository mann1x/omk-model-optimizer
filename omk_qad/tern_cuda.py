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

``OMK_QAD_TERNARY_FUSED=1`` (bm-934: the KTQ3_0 kernel work ported to PTQ1_0 / PQ2_0; default off) makes the encode ONE
kernel (``tern_encode``): the threshold by a bitwise radix select (31 warp ballots instead of a 128 x 128 count), the
codes, both scale sums, the division, the fp16 scale and the PQ2_0 block, read straight from the latent's own dtype
(fp16 / bf16 / fp32: exact conversions, no float32 copy) -- no t1 / t2 temporaries, no torch sums. The sums are formed
in the order torch's reduction kernel uses for a [groups, 128] float32 sum (see ``kernels/tern.cu``; measured by
``python -m omk_qad.tern_cuda order``), so the payload is STILL the torch path's bits (``tests/test_tern_cuda.py``,
``python -m omk_qad.tern_cuda identity --seeds DIR`` on real seed latents), at every group count (measured from 1;
:data:`FUSED_MIN_GROUPS` is the switch if a torch build ever differs for small calls). With it the unfold writes the
serve dtype directly (one rounding of the same float32 value, == ``.to(dtype)``), and the PTQ1_0 export repack
(:func:`omk_qad.fakequant.Codec.to_bytes`) runs on the payload's device (integer ops: the same bytes). The unfold of a
Hadamard block of 128..1024 runs one warp a (row, block) in registers + shuffles (the same butterflies).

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
FUSED = os.environ.get("OMK_QAD_TERNARY_FUSED", "0") == "1"
FUSED_MIN_GROUPS = 1  # smallest call for tern_encode (torch's order holds from 1 group up: `order`, the tests)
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
            name="omk_cuda_ext_tern2",  # 2: + tern_encode, unfold out_kind (bm-934); a new name, no stale reload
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
    bits = {torch.float32: torch.int32, torch.float16: torch.int16, torch.bfloat16: torch.int16}
    a, b = (t.contiguous().view(bits[t.dtype]) if t.dtype in bits else t for t in (ref, got))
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


_KIND = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def encode(x: torch.Tensor, method: str, ready: torch.Tensor | None = None, batch: int = 1,
           fused: bool | None = None) -> torch.Tensor:
    """PQ2_0 payload uint8 [rows, cols // 128 * 34] of CUDA ``x`` [rows, cols] (``top:K``, fp16 scales).

    ``ready`` / ``batch`` as :func:`omk_qad.ternary.ternarize`: ``batch`` equal row blocks, each with its floored
    importance [batch, 1, cols // 128, 128], or None. ``fused`` (default :data:`FUSED`): the one-kernel encode, which
    takes ``x`` as float32 / float16 / bfloat16 as it is; otherwise ``x`` is converted to float32 (exact) first.
    """
    rows, n = x.shape
    k = int(method.split(":")[1])
    if not 0 < k <= G:
        raise ValueError(f"top:K needs 0 < K <= {G}")
    if n % G or rows % batch:
        raise ValueError(f"[{rows}, {n}]: columns must be a multiple of {G} and rows {batch} equal blocks")
    groups = rows * (n // G)
    if (FUSED if fused is None else fused) and groups >= FUSED_MIN_GROUPS:
        x = x.detach()
        x = (x if x.dtype in _KIND else x.float()).contiguous()
        imp = x.new_empty(0, dtype=torch.float32) if ready is None else ready.to(x.device, torch.float32).reshape(
            batch, n).contiguous()
        return _ext().tern_encode(x, imp, rows // batch, k)
    x = x.detach().float().contiguous()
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
           perm: torch.Tensor | None = None, out_dtype: torch.dtype = torch.float32,
           warp: bool | None = None) -> torch.Tensor:
    """Served [rows, cols] of a PQ2_0 ``payload``: decode, ``H`` over ``block`` columns, ``* signs``.

    ``perm`` (int64 [cols], the segment's ``colperm``): the value of folded column ``c`` lands in column ``perm[c]``,
    which is ``unfolded[:, argsort(perm)]``. ``out_dtype`` float32 / float16 / bfloat16: the float32 result rounded
    once in the kernel (== ``unfold(...).to(out_dtype)``). ``warp`` (default :data:`FUSED`): the one-warp kernel for
    Hadamard blocks 128..1024 (registers + shuffles instead of shared memory; the same values).
    """
    recip = float(np.float32(1.0 / math.sqrt(block)))  # torch's `x / sqrt(block)` is x * float32(1 / sqrt(block))
    empty = torch.empty(0, dtype=torch.int64, device=payload.device)
    return _ext().tern_unfold(payload.reshape(-1).contiguous(), rows, cols, block, signs.contiguous(),
                              empty if perm is None else perm.contiguous(), recip, _KIND[out_dtype],
                              FUSED if warp is None else warp)


# ---------------------------------------------------------------- real-tensor identity check and benchmark (bm-934)
def _seed_latents(seeds: Path, files: int = 0):
    """(name, CUDA latent [experts, rows, cols] in its stored dtype, Hadamard block) of every seed file."""
    paths = sorted(seeds.glob("*.pt"))
    for f in paths[:files] if files else paths:
        d = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
        lat = d["latent"]
        lat = lat if lat.dim() == 3 else lat.reshape(1, -1, lat.shape[-1])
        yield f.stem, lat.to("cuda"), int(d.get("block") or 0)


def _serve_calls(lat: torch.Tensor, weighted: bool, seed: int = 0):
    """The serve's batched calls over one latent: (x [b * rows, cols], ready [b, 1, nb, 128] or None, b).

    As ``Latent._served_folded_batched``: one chunk per expert, adjoining chunks batched up to SERVE_BATCH_ELEMS
    values, each expert with its own floored importance (a fixed heavy-tailed one per expert when ``weighted``).
    """
    from .fakequant import SERVE_BATCH_ELEMS
    from .ternary import clamped_importance

    e, rows, cols = lat.shape
    per = max(1, SERVE_BATCH_ELEMS // (rows * cols))
    for e0 in range(0, e, per):
        b = min(per, e - e0)
        ready = None
        if weighted:
            imps = []
            for i in range(e0, e0 + b):
                g = torch.Generator().manual_seed(seed * 1000003 + i * 7919 + cols)
                imps.append(clamped_importance((torch.rand(cols, generator=g) ** 4).to(lat.device), rows, cols,
                                               lat.device))
            ready = torch.stack(imps)[:, None]
        yield lat[e0 : e0 + b].reshape(b * rows, cols), ready, b


def sum_order(groups=(1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 64, 1000, 4096, 1 << 16), seed: int = 0) -> dict:
    """Does torch's float32 ``[groups, 128].sum(-1)`` on this GPU add in ``tern_encode``'s order? Per group count.

    The order: 32 lanes a group, lane l sums elements 4 l .. 4 l + 3 left to right, then the halving tree (lane i +
    lane i + 16, + 8, .., + 1). Emulated with torch adds on [groups, k] columns (each add is one rounding, as the
    kernel's). Returns the share of groups whose sum has the same bits, per count.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for n in groups:
        x = torch.rand(n, G, device="cuda", generator=g) * torch.rand(n, 1, device="cuda", generator=g)
        e = x.reshape(n, 32, 4)
        v = ((e[..., 0] + e[..., 1]) + e[..., 2]) + e[..., 3]
        while v.shape[1] > 1:
            h = v.shape[1] // 2
            v = v[:, :h] + v[:, h:]
        out[n] = float((v[:, 0].view(torch.int32) == x.sum(-1).view(torch.int32)).float().mean())
    return out


def identity(seeds: Path, files: int = 0, method: str = "top:86") -> dict:
    """Bit-identity of the fused encode (and the dtype unfold) with the torch path on every seed latent.

    Per serve call (plain and weighted): ``tern_encode`` == ``pack("PQ2_0", *ternarize(...))`` == the two-kernel
    path, and the unfold (shared-memory and one-warp kernels, float32 / float16 / bfloat16 out) ==
    ``unfold(float32).to(out_dtype)`` of the bm-930 kernel.
    """
    from .ternary import pack, seeded_signs, ternarize

    out = {"tensors": 0, "weights": 0, "calls": 0, "groups": 0, "mismatch": []}
    for name, lat, block in _seed_latents(seeds, files):
        out["tensors"] += 1
        out["weights"] += lat.numel()
        cols = lat.shape[-1]
        signs = seeded_signs(cols, lat.device)
        for weighted in (False, True):
            for x, ready, b in _serve_calls(lat, weighted):
                ref = pack("PQ2_0", *ternarize(x.float(), method, ready=ready, batch=b))
                two = encode(x, method, ready, b, fused=False)
                one = encode(x, method, ready, b, fused=True)
                out["calls"] += 1
                out["groups"] += x.numel() // G
                if not (torch.equal(ref, two) and torch.equal(ref, one)):
                    out["mismatch"].append({"tensor": name, "weighted": weighted, "two_kernel_bytes": int(
                        (ref != two).sum()), "fused_bytes": int((ref != one).sum())})
                if block and not weighted:
                    u32 = unfold(one, x.shape[0], cols, block, signs, warp=False)
                    if not torch.equal(u32.view(torch.int32), unfold(one, x.shape[0], cols, block, signs,
                                                                     warp=True).view(torch.int32)):
                        out["mismatch"].append({"tensor": name, "unfold": "float32 warp"})
                    for dt in (torch.float16, torch.bfloat16):
                        for wp in (False, True):
                            if not torch.equal(u32.to(dt).view(torch.int16), unfold(
                                    one, x.shape[0], cols, block, signs, None, dt, wp).view(torch.int16)):
                                out["mismatch"].append({"tensor": name, "unfold": f"{dt} warp={wp}"})
    out["bit_identical"] = not out["mismatch"]
    return out


def bench(seeds: Path, files: int = 0, method: str = "top:86", out_dtype=torch.bfloat16, reps: int = 3,
          torch_path: bool = True) -> dict:
    """Seconds per full pass (encode, unfold) over the seed latents in serve calls: torch / two-kernel / fused.

    torch = ``ternarize`` + ``pack`` (encode) and ``decode`` + ``HadamardBasis.unfold`` + ``.to(out_dtype)`` (unfold),
    two-kernel = the bm-930 default (float32 copy, ``tern_mask`` + torch sums; float32 unfold + ``.to``), fused =
    ``OMK_QAD_TERNARY_FUSED=1`` (``tern_encode`` on the stored dtype; the one-warp unfold straight to ``out_dtype``).
    Each call: the least of ``reps`` CUDA-event timings after a warm-up (torch: one timing).
    """
    from .ternary import HadamardBasis, decode, pack, seeded_signs, ternarize, unpack

    secs: dict[str, float] = {}
    weights = 0

    def timed(key, fn, n):
        r = fn()
        best = float("inf")
        for _ in range(n):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            r = fn()
            e1.record()
            e1.synchronize()
            best = min(best, e0.elapsed_time(e1) / 1e3)
        secs[key] = secs.get(key, 0.0) + best
        return r

    for _, lat, block in _seed_latents(seeds, files):
        weights += lat.numel()
        cols = lat.shape[-1]
        signs = seeded_signs(cols, lat.device)
        basis = HadamardBasis(cols, lat.device, signs=signs, block=block)
        for weighted in (False, True):
            tag = "weighted" if weighted else "plain"
            for x, ready, b in _serve_calls(lat, weighted):
                r = x.shape[0]
                if torch_path:
                    p = timed(f"torch:{tag}:encode",
                              lambda x=x, ready=ready, b=b: pack("PQ2_0", *ternarize(x.float(), method, ready=ready,
                                                                                         batch=b)), 1)
                    timed(f"torch:{tag}:unfold",
                          lambda p=p: basis.unfold(decode(*unpack("PQ2_0", p, cols))).to(out_dtype), 1)
                p = timed(f"two_kernel:{tag}:encode", lambda x=x, ready=ready, b=b: encode(x, method, ready, b,
                                                                                          fused=False), reps)
                timed(f"two_kernel:{tag}:unfold", lambda p=p, r=r: unfold(p, r, cols, block, signs,
                                                                           warp=False).to(out_dtype), reps)
                p = timed(f"fused:{tag}:encode", lambda x=x, ready=ready, b=b: encode(x, method, ready, b, fused=True),
                          reps)
                timed(f"fused:{tag}:unfold", lambda p=p, r=r: unfold(p, r, cols, block, signs, None, out_dtype, True),
                      reps)
        del lat
    return {"device": torch.cuda.get_device_name(), "weights": weights, "out_dtype": str(out_dtype),
            "seconds": {k: round(v, 4) for k, v in sorted(secs.items())},
            "gweights_per_s": {k: round(weights / v / 1e9, 2) for k, v in sorted(secs.items())}}


def main(argv=None) -> None:
    """``python -m omk_qad.tern_cuda {order | identity --seeds DIR | bench --seeds DIR} [--files N] [--json OUT]``."""
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="omk_qad.tern_cuda")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("order", help="torch's [groups, 128] sum order vs tern_encode's, per group count")
    for name in ("identity", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", required=True, help="dir of seed latents (*.pt with key 'latent', 'block')")
        p.add_argument("--files", type=int, default=0, help="first N files only (0 = all)")
        p.add_argument("--method", default="top:86")
        p.add_argument("--json", default="")
        if name == "bench":
            p.add_argument("--reps", type=int, default=3)
            p.add_argument("--no-torch", action="store_true", help="skip the (slow) torch path")
    a = ap.parse_args(argv)
    if a.cmd == "order":
        res = sum_order()
    elif a.cmd == "identity":
        res = identity(Path(a.seeds), a.files, a.method)
    else:
        res = bench(Path(a.seeds), a.files, a.method, reps=a.reps, torch_path=not a.no_torch)
    print(json.dumps(res, indent=1))
    if getattr(a, "json", ""):
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
