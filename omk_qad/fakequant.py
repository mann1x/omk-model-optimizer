# SPDX-License-Identifier: Apache-2.0
"""Training-time fake quantization driven by a layout (omk_qad.layout), with the update done in backward.

Every large weight is a *latent* (float16 on GPU, 2 bytes/weight; stochastic rounding on write). Its *served*
value is built when its module runs: for each GGUF tensor the layout maps to it, the latent rows the GGUF
tensor holds are gathered in GGUF column order (so the GGML blocks are exactly the GGUF's), encoded to the
planned type, decoded and scattered back. Encoders: omk_qad.iq4 / iq3 / iq2 / q8 (CUDA, byte-identical to
llama-quantize) for IQ4_XS/IQ4_NL/IQ3_XXS/IQ3_S/IQ2_XXS/IQ2_XS/IQ2_S/Q8_0, ModelOpt (torch/CUDA) for IQ1_S/IQ1_M,
libggml (the code llama-quantize runs) for everything else (K-quants, ...). Export
re-encodes the final latent with the same encoder, so the GGUF holds the blocks training served.

The gradient of the served weight is the latent's gradient (straight-through). It is captured in the
backward of ``_Served`` and applied at once (momentum-free Adafactor, per expert for 3-D tensors), so no
gradient of the whole model is ever held -- the ternary bonsai27 recipe, made model-agnostic.

Served weights are swapped into ``module._parameters`` by a forward pre-hook and restored by a forward
hook, so they exist for one module call at a time (gradient-checkpoint recompute runs the hooks again;
the packed encoding is cached per latent version, so a recompute only decodes). The version is the
latent's own counter, bumped by every write (``Latent.touch``): writes go through ``.data``, whose version
counter is separate from the parameter's. ``Control.refresh`` / ``ggml_refresh`` let an optimizer update
keep a payload for N steps (re-encoded at most every N steps); a write outside the optimizer
(``touch``) always drops it. Checkpoints carry the payloads, so a resume serves what the straight run did.
"""

from __future__ import annotations

import importlib
import itertools
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODELOPT_PRELOAD = ("modelopt.torch.utils.cpp_extension", "modelopt.torch.quantization.ggml")


def preload_modelopt() -> None:
    """Import ModelOpt now, from the caller's (shallow) frame, before any forward runs (bm-903, 2026-11-30).

    Importing ``modelopt.torch`` pulls in pulp, which keeps its optional-solver ModuleNotFoundErrors (cplex, copt) with
    their tracebacks on classes for the life of the process; through ``f_back`` those tracebacks pin EVERY caller frame
    of the first import. The encoders import ModelOpt lazily (kquant / iq2 / iq3 / iq4 / q8 ``_ext``, ggml registry),
    so without this the first import runs inside the first forward. A fresh run does that forward in its no-grad init
    eval (little to pin); a resume skips the init eval, so it was the first train_step, whose served head and
    activations stayed resident (+3.5 GiB at seq 16384, OOM one step later). Call it where a fresh run would first
    import (after the student is built, before the loop) and NOT from a frame holding big locals (``load_state`` holds
    the CPU checkpoint): that frame is pinned for good. Not at module import: ModelOpt imports the pip ``gguf``, which
    ``gguf_export`` refuses when llama.cpp's gguf-py has to come first.
    """
    # Never fatal: where ModelOpt cannot import (absent, or a broken dep such as omegaconf's antlr4 runtime mismatch,
    # which raises a plain Exception) the run goes on and the encoders that need ModelOpt raise as before.
    try:
        for m in MODELOPT_PRELOAD:
            importlib.import_module(m)
    except Exception as e:  # see above; said loudly, not swallowed
        print(f"OMK_PRELOAD_SKIPPED modelopt preload failed ({type(e).__name__}: {str(e)[:200]}); a lazy ModelOpt "
              "import inside a forward may pin that step's memory (bm-903)", file=sys.stderr, flush=True)


MODELOPT_TYPES = {"IQ1_S", "IQ1_M"}  # neither is llama-quantize's search (bm-900 probe, 2026-11-19); ports pending
# omk_qad's own CUDA encoders, byte-identical to llama-quantize (no CPU fallback on a CUDA device). IQ2_XXS / IQ2_S
# moved here from ModelOpt on 2026-11-16 (bm-896): ModelOpt's IQ2_XXS scored 31 % worse than llama-quantize's.
# Q8_0 on 2026-11-19 (bm-900): ModelOpt's CUDA packer zeroed the low byte of every fp16 block scale (bug-966).
# IQ2_XS on 2026-11-19 (bm-900 step 2): ModelOpt's search produced none of llama-quantize's blocks.
# K-quants + legacy block-32 on 2026-11-19 (bm-901): omk_qad.kquant; on the CPU its encode IS libggml (Codec's tree).
NATIVE_TYPES = {"IQ4_XS": "iq4", "IQ4_NL": "iq4", "IQ3_XXS": "iq3", "IQ3_S": "iq3",
                "IQ2_XXS": "iq2", "IQ2_XS": "iq2", "IQ2_S": "iq2", "Q8_0": "q8",
                "Q2_K": "kquant", "Q3_K": "kquant", "Q4_K": "kquant", "Q5_K": "kquant", "Q6_K": "kquant",
                "Q4_0": "kquant", "Q4_1": "kquant", "Q5_0": "kquant", "Q5_1": "kquant"}  # type -> omk_qad module
GPU_TYPES = MODELOPT_TYPES | set(NATIVE_TYPES)  # encoded on the training device (``refresh``); the rest by libggml
FLOAT_TYPES = {"F32", "F16", "BF16"}
TERNARY_TYPES = {"PQ2_0", "PTQ1_0", "KTQ3_0"}  # Bonsai 2 (omk_qad.ternary) + KTQ3_0; latent in the folded basis
# bm-934 KTQ3_0 v2 (omk_qad.ktq3_codec, 2026-12-22): the r15s16 grid (two trit planes, fp16 D / 256, 3-bit k / 16);
# served only as a --grid-table r15s16 latent. The r15 54 B v1 block is retired (omk_qad.ktq3_r15_codec, no writer).
CHUNK_ELEMS = 64 * 2**20  # rows are encoded / updated in chunks of about this many values
# Ternary latents: consecutive chunks of a segment (the experts of one tensor) are encoded and unfolded in one call of
# about this many values. One chunk is one expert (~2M values, ~60 torch ops): 24k chunks a step made a full QAD spend
# half of every step launching small kernels at 30-45 % GPU load (bm-930). The values served are the same bits.
# 8M is the measured optimum on an RTX PRO 6000 (192 x 1024 x 2048: 0.137 s a tensor per chunk, 0.067 s at 8M, 0.085 s
# at 16M, 0.139 s at 128M; cache hit 0.072 -> 0.032 s): larger calls only move more memory. 0 = one call per chunk
# (the previous path).
SERVE_BATCH_ELEMS = int(os.environ.get("OMK_QAD_SERVE_BATCH_ELEMS", 1 << 23))


LLAMA_WEIGHT_TYPES: set[str] = set()  # ModelOpt types encoded with llama.cpp's per-value weights (--iq2-llama-weights)


def use_llama_weights(types) -> set[str]:
    """Encode ModelOpt ``types`` with llama.cpp's per-value weights.

    The search weights value i by ``imatrix[i] * sqrt(sigma2 + x_i^2)`` (llama.cpp's IQ2_XXS weight) instead
    of the imatrix alone. Only IQ2_XXS implements it. Mutated in place, like :func:`force_ggml`.
    """
    want = {t.upper() for t in types if t}
    bad = want - {"IQ2_XXS"}
    if bad:
        raise ValueError(f"--iq2-llama-weights: only IQ2_XXS implements llama.cpp weights, not {sorted(bad)}")
    LLAMA_WEIGHT_TYPES.update(want)
    return set(LLAMA_WEIGHT_TYPES)


def force_ggml(types) -> set[str]:
    """Encode ``types`` (GPU types) with libggml -- llama-quantize's own search, on the CPU -- in training and export.

    ModelOpt's IQ1/IQ2 encoders predict the block scale and weight the error by the imatrix alone; llama.cpp
    searches the scale and weights it by ``imatrix * sqrt(sigma2 + x^2)``. On gemma-4-26B the ModelOpt dense
    ffn_up/ffn_gate cost KL 0.258 -> 0.326 against llama-quantize (bm-892). A native type (omk_qad's own kernels,
    byte-identical to libggml) can be forced too, as the A/B control. The sets are mutated in place so every
    importer (imatrix.importance_for, the refresh split) sees the change. Returns the forced set.
    """
    forced = {t.upper() for t in types if t}
    bad = forced - GPU_TYPES
    if bad:
        raise ValueError(f"--ggml-encode: {sorted(bad)} are not GPU-encoded types {sorted(GPU_TYPES)}")
    MODELOPT_TYPES.difference_update(forced)
    for t in forced:
        NATIVE_TYPES.pop(t, None)
    GPU_TYPES.difference_update(forced)
    return forced


def _native(qtype: str):
    """The omk_qad module (iq4 / iq3 / iq2) that encodes and decodes a native type."""
    import importlib

    return importlib.import_module(f".{NATIVE_TYPES[qtype]}", __package__)


class Codec:
    """Encode/decode 2-D float32 row blocks to one GGML type with the encoder export will also use."""

    def __init__(self, llama_cpp: Path, ternary_method: str = "top:86"):
        """``llama_cpp`` provides libggml (non-ModelOpt types) and gguf-py's type enum.

        Ternary types (PQ2_0 / PTQ1_0, omk_qad.ternary) use ``ternary_method``; their payload is always the PQ2_0
        packing (2.125 bpw, the same trits as PTQ1_0), repacked at :meth:`to_bytes` when the target is PTQ1_0.
        """
        from .gguf_export import _import_llama_cpp

        self.gguf = _import_llama_cpp(Path(llama_cpp))[0]
        self.llama_cpp = Path(llama_cpp)
        self._ggml = None
        from . import kquant

        kquant.set_llama_cpp(self.llama_cpp)  # the K-quant / legacy CPU path encodes with this tree's libggml
        self.ternary_method = ternary_method

    @property
    def ggml(self):
        """The libggml binding, loaded on first use."""
        if self._ggml is None:
            from .ggml_lib import GGMLLib

            self._ggml = GGMLLib(self.llama_cpp)
        return self._ggml

    def qtype(self, name: str):
        """gguf-py GGMLQuantizationType of ``name``."""
        return self.gguf.GGMLQuantizationType[name]

    def encode(self, qtype: str, x: torch.Tensor, importance: torch.Tensor | None = None):
        """Packed payload of float32 ``x`` [rows, cols]: uint8 torch tensor (ModelOpt) or numpy array (ggml).

        ``importance`` is the encoder-convention vector from :func:`omk_qad.imatrix.importance_for` (or None).
        """
        if qtype == "KTQ3_0":  # bm-934 v2: the r15s16 grid (the --grid-table r15s16 serve's encoder), packed as KTQ3_0
            from .ktq3_codec import from_trainer
            from .ktq3_codec import pack as ktq3_pack
            from .ternary import clamped_importance, subscale_full

            rows, cols = x.shape
            ready = None if importance is None else clamped_importance(importance, rows, cols, x.device)
            return torch.from_numpy(ktq3_pack(*from_trainer(*subscale_full(x.float(), "r15s16", ready))))
        if qtype in TERNARY_TYPES:
            from .ternary import pack, ternarize

            return pack("PQ2_0", *ternarize(x.float(), self.ternary_method, importance))
        if qtype in MODELOPT_TYPES:
            from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY

            kw = {} if importance is None else {"importance": importance.to(x.device)}
            if importance is not None and qtype in LLAMA_WEIGHT_TYPES:
                kw["llama_weights"] = True  # importance * sqrt(sigma2 + x^2), as llama-quantize (bm-892)
            packed, _ = GGML_FORMAT_REGISTRY[qtype.lower()].quantize(x.float().contiguous(), **kw)
            return packed
        if qtype in NATIVE_TYPES:  # CUDA kernel on a CUDA device (raises rather than fall back), torch on CPU
            return _native(qtype).encode(qtype, x.float().contiguous(), importance)
        imat = None if importance is None else importance.detach().float().cpu().numpy()
        return self.ggml.quantize(int(self.qtype(qtype)), x.detach().float().cpu().numpy(), imat)

    def encode_decode_ternary(self, x: torch.Tensor, ready: torch.Tensor | None, batch: int):
        """(payload, served float32) of ``batch`` stacked row blocks ``x``: :meth:`encode` + :meth:`decode` per block.

        ``ready``: the blocks' ``ternary.clamped_importance`` [batch, 1, cols // 128, 128] or None. The served values
        come straight from the trits and scales that are packed (unpack is their exact inverse).
        """
        from .ternary import decode, pack, ternarize

        trits, d = ternarize(x.float(), self.ternary_method, ready=ready, batch=batch)
        return pack("PQ2_0", trits, d), decode(trits, d)

    def decode(self, qtype: str, packed, rows: int, cols: int, device, dtype=torch.float32) -> torch.Tensor:
        """Inverse of :meth:`encode`, as a [rows, cols] tensor on ``device``."""
        if qtype == "KTQ3_0":
            from .ktq3_codec import decode as ktq3_decode

            raw = packed.cpu().numpy() if isinstance(packed, torch.Tensor) else np.asarray(packed)
            return torch.from_numpy(ktq3_decode(raw.reshape(rows, -1), cols)).to(device=device, dtype=dtype)
        if qtype in TERNARY_TYPES:
            from .ternary import decode, unpack

            return decode(*unpack("PQ2_0", packed, cols)).to(device=device, dtype=dtype)
        if qtype in MODELOPT_TYPES:
            from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY

            shape = torch.tensor([rows, cols], dtype=torch.int64)
            # ModelOpt dequantizes on the payload's device; honour ``device`` like the other branches
            # (export encodes on the GPU and decodes to CPU for its numpy verification).
            out = GGML_FORMAT_REGISTRY[qtype.lower()].dequantize(packed, shape, dtype=dtype)
            return out.reshape(rows, cols).to(device=device)
        if qtype in NATIVE_TYPES:
            if isinstance(packed, np.ndarray):  # libggml's bytes of this type (a checkpoint written while the type
                # went through --ggml-encode, e.g. IQ2 before bm-896): the same blocks, in the kernel's torch layout
                packed = torch.from_numpy(np.ascontiguousarray(packed)).to(device)
            return _native(qtype).decode(qtype, packed, rows, cols, dtype).to(device=device)
        out = self.ggml.dequantize(int(self.qtype(qtype)), packed, cols)
        return torch.from_numpy(out).to(device=device, dtype=dtype)

    def to_bytes(self, qtype: str, packed, rows: int) -> np.ndarray:
        """Payload as numpy uint8 [rows, row_bytes] (GGUF row layout)."""
        if qtype == "PTQ1_0":
            from . import tern_cuda
            from .ternary import pack, unpack

            # OMK_QAD_TERNARY_FUSED=1 (bm-934): repack where the payload lives (integer ops: the same bytes on any
            # device; on the GPU the 27B export's ~25 G weights stop costing minutes of CPU)
            src = packed if tern_cuda.FUSED and isinstance(packed, torch.Tensor) else packed.cpu()
            packed = pack("PTQ1_0", *unpack("PQ2_0", src, packed.shape[-1] // 34 * 128))
        arr = packed.detach().cpu().numpy() if isinstance(packed, torch.Tensor) else packed
        return np.ascontiguousarray(arr, dtype=np.uint8).reshape(rows, -1)


@dataclass
class Segment:
    """Rows of a latent's 2-D view that one GGUF tensor holds, in GGUF column order, at one type."""

    gguf: str
    qtype: str
    rows: slice | torch.Tensor
    colperm: torch.Tensor | None
    inv: torch.Tensor | None
    n_rows: int
    chunks: list = field(default_factory=list)  # (rows, n, expert): never crosses an expert boundary


def _as_slice(rows: torch.Tensor) -> slice | torch.Tensor:
    r0 = int(rows[0])
    if torch.equal(rows, torch.arange(r0, r0 + len(rows), dtype=rows.dtype)):
        return slice(r0, r0 + len(rows))
    return rows


def _chunk(rows: slice | torch.Tensor, n: int, cols: int) -> list[slice | torch.Tensor]:
    step = max(1, CHUNK_ELEMS // max(1, cols))
    if isinstance(rows, slice):
        return [slice(r, min(r + step, rows.stop)) for r in range(rows.start, rows.stop, step)]
    return [rows[i : i + step] for i in range(0, n, step)]


def sr_cast(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """float32 -> ``dtype`` with stochastic rounding (fp16/bf16), so sub-ulp updates survive on average."""
    if dtype == torch.float32:
        return x
    if dtype == torch.float16:  # dithered round-to-nearest == stochastic rounding (bonsai_tern_lib.sr16)
        _, e = torch.frexp(x.abs().clamp(min=6.2e-5))
        ulp = torch.ldexp(torch.ones_like(x), e - 11)
        return (x + (torch.rand_like(x) - 0.5) * ulp).to(torch.float16)
    if dtype == torch.bfloat16:  # add 16 random low bits, truncate
        bits = x.contiguous().view(torch.int32)
        noise = torch.randint_like(bits, 0, 1 << 16)
        return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)
    raise ValueError(f"no stochastic rounding for {dtype}")


# --ternary-scale-only (bm-935, owner 2027-01-02 "check first, you need to be 100% sure"): a seeded ternary latent
# holds exactly trits x scale (kfac_round --polish verifies it re-encodes to itself): in each 128-group the kept values
# share ONE magnitude m and the others are exactly 0. The optimizer step becomes one scalar per group (the mean of the
# step along the trit pattern); the group's new magnitude is stochastically rounded to the latent dtype ONCE and
# written to every kept value, the zeros are not touched. So the latent is exactly trits x m' after every update:
# the top-K mask (ties at the threshold are kept, so a group may hold more than K equal values), every sign, and the
# served scale (the importance-weighted mean of equal magnitudes = m') are fixed by construction, not by luck. A
# per-element rounding (sr_cast) would leave the kept values ulps apart and drop one of a tied group's trits at once.
SCALE_FLOOR = 1e-4  # a kept magnitude never goes below this (a group driven to zero would flip every sign)


def scale_only_new(w: torch.Tensor, step: torch.Tensor, dtype: torch.dtype,
                   group: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """The next value of a trit x scale latent: every 128-group of ``w`` moves only along its own trit pattern.

    ``w`` (exactly trits x one magnitude per group, as float32), ``step``: [..., cols] (folded basis, GGUF column
    order). Returns (new float32, exactly representable in ``dtype``; number of groups held at SCALE_FLOOR).
    ``new = t * m'``, t = sign(w), m' = round_dtype((m - delta).clamp(SCALE_FLOOR)), m = the group's magnitude,
    delta = mean over the kept values of ``step * t``.
    """
    shp = w.shape
    wg = w.reshape(*shp[:-1], shp[-1] // group, group)
    t = torch.sign(wg)
    n = t.abs().sum(-1, keepdim=True)
    m = wg.abs().amax(-1, keepdim=True)
    delta = (step.reshape(wg.shape) * t).sum(-1, keepdim=True) / n.clamp(min=1)
    mag = m - delta
    low = (mag < SCALE_FLOOR) & (n > 0)
    mag = sr_cast(mag.clamp(min=SCALE_FLOOR), dtype).float()  # one rounding per group, every kept value gets it
    mag = torch.maximum(mag, torch.tensor(SCALE_FLOOR, dtype=dtype).float())  # fp16(1e-4) rounds below 1e-4
    return (t * mag).reshape(shp), low.sum()


@torch.no_grad()
def check_trit_scale(lat, k: int) -> None:
    """Refuse a latent that is not exactly trits x one magnitude per 128-group with >= K (top:K) kept values.

    Fewer than K nonzero values would let top:K pick zeros (their served scale then averages in zeros); unequal
    magnitudes would make the top-K set depend on the next update.
    """
    b = lat.shape[0] if lat.param.ndim == 3 else 1
    w3 = lat.param.data.reshape(b, lat.rows // b, lat.cols // 128, 128)
    for e in range(b):
        a = w3[e].to(lat.dev).float().abs()
        nz = (a > 0).sum(-1)
        if not bool(((nz >= k) | (nz == 0)).all()):
            raise SystemExit(f"--ternary-scale-only {lat.name}[{e}]: a 128-group holds fewer than {k} nonzero values "
                             f"(min {int(nz[nz > 0].min())}): not a trit x scale latent")
        lo = torch.where(a > 0, a, torch.full_like(a, float("inf"))).amin(-1)
        if not bool(((a.amax(-1) == lo) | (nz == 0)).all()):
            raise SystemExit(f"--ternary-scale-only {lat.name}[{e}]: the kept values of a group differ in magnitude: "
                             "not exactly trits x scale (seed it with kfac_round --polish)")


@torch.no_grad()
def set_scale_only(latents: dict, pattern: str, method: str, say) -> list[str]:
    """Mark the ternary latents whose name matches ``pattern`` as scale-only, after :func:`check_trit_scale`.

    The check runs on a fresh run (right after seeding) and on a resume alike: an update keeps the form exactly.
    """
    import re

    kind, _, k = method.partition(":")
    if kind != "top" or not k.isdigit():
        raise SystemExit(f"--ternary-scale-only needs a top:K ternarizer, not {method!r}")
    k, rx = int(k), re.compile(pattern)
    names = [n for n in latents if rx.search(n)]
    if not names:
        raise SystemExit(f"--ternary-scale-only {pattern!r} matches no latent")
    for n in names:
        lat = latents[n]
        if lat.basis is None or lat.frozen:
            raise SystemExit(f"--ternary-scale-only {n}: not a trained ternary latent")
        b = lat.shape[0] if lat.param.ndim == 3 else 1
        if (lat.rows // b) * lat.cols > CHUNK_ELEMS:
            raise SystemExit(f"--ternary-scale-only {n}: one matrix above CHUNK_ELEMS (not supported)")
        check_trit_scale(lat, k)
        lat.scale_only = True
    say(f"TERNARY_SCALE_ONLY {len(names)} latents checked exactly trit x scale (top:{k}, >= {k} equal kept values "
        f"per group): trits fixed, one scale per 128-group trains: {names[:2]}{' ...' if len(names) > 2 else ''}")
    return names


@dataclass
class Control:
    """Run-wide switches shared by every latent."""

    compute_dtype: torch.dtype = torch.float32
    lr: float = 0.0
    beta2: float = 0.999
    clip: float = 1.0
    eps: float = 1e-30
    bypass: bool = False  # serve the latent unquantized (lossless gate)
    step: int = 0
    ggml_refresh: int = 1  # re-encode libggml segments every N steps (1 = every change)
    refresh: int = 1  # re-encode ModelOpt segments (IQ1/IQ2/Q8_0) every N steps (1 = every change)
    hadamard_block: int | None = None  # the model's one Hadamard block (layout["hadamard_block"]) for ternary latents
    accum: int = 1  # micro-batches per update: their gradients sum in Latent.gacc, one update on the last
    apply: bool = True  # this micro-batch ends an update (False: gradients only accumulate)
    beta1: float = 0.0  # Adafactor momentum on the normalised, clipped update (0 = momentum-free)
    state_dtype: torch.dtype = torch.float32  # storage of the accumulation buffer and the momentum
    state_device: str = "gpu"  # "cpu": the beta1 momentum in pinned host RAM (bm-935: 24 B experts x bf16 = 48 GB)
    dummy: torch.Tensor = field(default_factory=lambda: torch.zeros((), requires_grad=True))
    stats: dict = field(default_factory=lambda: {"encodes": 0, "updates": 0, "undelivered": 0})
    opt: dict = field(default_factory=dict)  # per weight class: device sums of this step's updates (opt_metrics)
    track_move: bool = True  # compare every re-encoded payload with the one it replaces (move_metrics)
    move: dict = field(default_factory=dict)  # per weight class: device sums of served-weight movement (move_metrics)
    dp: object = None  # omk_qad.dp.GradReducer of a data-parallel run: gradients go through it (None: one process)
    grid_levels: int = 1  # bm-926 --grid-levels: ternary latents served on {-L..L} x d (1 = the ternary codec)
    grid_table: str | None = None  # bm-934 --grid-table: a fixed level table (ternary.GRID_TABLES, e.g. r15) instead


def weight_class(name: str) -> str:
    """Telemetry class of a trained weight: experts | router | attn | mlp | head | other."""
    n = name.lower()
    if "experts" in n:
        return "experts"
    if "router" in n or "gate_inp" in n or re.search(r"(^|\.)gate\.weight$", n):
        return "router"
    if "attn" in n or "attention" in n:
        return "attn"
    if "mlp" in n or "ffn" in n:
        return "mlp"
    if "embed" in n or "lm_head" in n:
        return "head"
    return "other"


def opt_metrics(ctl: Control) -> dict:
    """This step's gradient / update telemetry per weight class (one device sync), then reset the sums.

    Per class ``c`` (units = matrices, or experts of a 3-D weight; only active units count, i.e. units whose
    gradient is not all zero): ``opt/c/grad_rms`` raw gradient RMS, ``opt/c/update_rms`` RMS of the applied step
    (lr x normalised update), ``opt/c/update_ratio`` ||step|| / ||weight||, ``opt/c/clip_frac`` share of active
    units whose normalised update hit the RMS clip, ``opt/c/u_rms`` their mean pre-clip RMS, ``opt/c/active_frac``
    active units / units. Totals: ``opt/grad_norm`` (L2 of every latent gradient) and ``opt/update_ratio``.
    """
    out, tot = {}, {"gsq": 0.0, "dsq": 0.0, "wsq": 0.0}
    for c, d in sorted(ctl.opt.items()):
        v = {k: float(x) for k, x in d.items()}
        n, act = max(v.get("n", 0.0), 1.0), max(v.get("active", 0.0), 1.0)
        out[f"opt/{c}/grad_rms"] = math.sqrt(v.get("gsq", 0.0) / n)
        out[f"opt/{c}/update_rms"] = math.sqrt(v.get("dsq", 0.0) / n)
        out[f"opt/{c}/update_ratio"] = math.sqrt(v.get("dsq", 0.0) / max(v.get("wsq", 0.0), 1e-30))
        out[f"opt/{c}/clip_frac"] = v.get("clipped", 0.0) / act
        out[f"opt/{c}/u_rms"] = v.get("u_rms", 0.0) / act
        out[f"opt/{c}/active_frac"] = v.get("active", 0.0) / max(v.get("units", 0.0), 1.0)
        for k in tot:
            tot[k] += v.get(k, 0.0)
    if ctl.opt:
        out["opt/grad_norm"] = math.sqrt(tot["gsq"])
        out["opt/update_ratio"] = math.sqrt(tot["dsq"] / max(tot["wsq"], 1e-30))
    ctl.opt = {}
    return out


def _bytes_changed(a, b) -> tuple[torch.Tensor, int]:
    """(number of differing bytes, total bytes) of two payloads of the same chunk (torch uint8 or numpy)."""
    ta = torch.from_numpy(np.ascontiguousarray(a)) if isinstance(a, np.ndarray) else a
    tb = torch.from_numpy(np.ascontiguousarray(b)) if isinstance(b, np.ndarray) else b
    ta = ta.reshape(-1).view(torch.uint8) if ta.dtype != torch.uint8 else ta.reshape(-1)
    tb = tb.reshape(-1).view(torch.uint8) if tb.dtype != torch.uint8 else tb.reshape(-1)
    if ta.numel() != tb.numel():
        return torch.tensor(float(max(ta.numel(), tb.numel()))), max(ta.numel(), tb.numel())
    return (ta != tb.to(ta.device)).sum(), ta.numel()


def move_metrics(ctl: Control) -> dict:
    """Movement of the SERVED (quantized) weights since the last call, per weight class, then reset the sums.

    Every re-encode of a payload chunk is compared with the payload it replaces (owner 2026-12-05, bm-903: the latent
    update_ratio says how far the trainable latents travel, not whether the model a user downloads changes -- a latent
    can move and still round to the same grid point). Per class ``c``: ``move/c/changed_frac`` share of compared
    weights whose dequantized value changed, ``move/c/rel_l2`` ||served_new - served_old|| / ||served_old||,
    ``move/c/byte_frac`` share of payload bytes that changed, ``move/c/reencodes`` chunks compared. Totals without the
    class. Cumulative counts go to ``ctl.stats`` (``moved_weights`` / ``compared_weights``, saved in checkpoints).
    A chunk refreshed every N steps (``ggml_refresh``) reports the N steps of movement at once.
    """
    out, tot = {}, {"chg": 0.0, "n": 0.0, "dsq": 0.0, "wsq": 0.0, "bchg": 0.0, "bytes": 0.0, "enc": 0.0}
    for c, d in sorted(ctl.move.items()):
        v = {k: float(x) for k, x in d.items()}
        n = max(v.get("n", 0.0), 1.0)
        out[f"move/{c}/changed_frac"] = v.get("chg", 0.0) / n
        out[f"move/{c}/rel_l2"] = math.sqrt(v.get("dsq", 0.0) / max(v.get("wsq", 0.0), 1e-30))
        out[f"move/{c}/byte_frac"] = v.get("bchg", 0.0) / max(v.get("bytes", 0.0), 1.0)
        out[f"move/{c}/reencodes"] = v.get("enc", 0.0)
        for k in tot:
            tot[k] += v.get(k, 0.0)
    if ctl.move:
        out["move/changed_frac"] = tot["chg"] / max(tot["n"], 1.0)
        out["move/rel_l2"] = math.sqrt(tot["dsq"] / max(tot["wsq"], 1e-30))
        out["move/byte_frac"] = tot["bchg"] / max(tot["bytes"], 1.0)
        ctl.stats["moved_weights"] = int(ctl.stats.get("moved_weights", 0) + tot["chg"])
        ctl.stats["compared_weights"] = int(ctl.stats.get("compared_weights", 0) + tot["n"])
    ctl.move = {}
    return out


class Latent:
    """One trained weight: latent storage, its layout segments and its Adafactor state."""

    def __init__(self, name: str, param: nn.Parameter, segments: list[Segment], ctl: Control, codec: Codec,
                 latent_dtype: torch.dtype):
        """Convert ``param`` in place to ``latent_dtype`` storage; it no longer requires grad."""
        self.name, self.param, self.segments, self.ctl, self.codec = name, param, segments, ctl, codec
        self.kind = weight_class(name)
        param.requires_grad_(False)
        self.shape = tuple(param.shape)
        self.cols = self.shape[-1]
        self.rows = param.numel() // self.cols
        self.latent_dtype = latent_dtype
        self.basis = None  # ternary: the latent is H(s * W) in GGUF column order (omk_qad.ternary.HadamardBasis)
        self.colperm = self.inv = None
        self.frozen = False  # --train-classes: fixed at its seed (served without autograd, never updated; bm-905)
        # --ternary-scale-only (bm-935): the trits stay the seed's, only each 128-group's scale trains (set_scale_only)
        self.scale_only = False
        # --lr-by-type (bm-935, owner 2026-12-29 "they can't be the same for all"): step = ctl.lr x lr_scale
        self.lr_scale = 1.0
        self.offloaded = False  # a frozen ternary latent's storage lives on the CPU once its payloads are cached
        self.dev = param.device
        if any(seg.qtype in TERNARY_TYPES for seg in segments):
            self._init_folded()
        else:
            param.data = param.data.to(latent_dtype)
        b = self.shape[0] if param.ndim == 3 else 1
        dev = param.device
        self.r = torch.zeros(b, self.rows // b, device=dev)
        self.c = torch.zeros(b, self.cols, device=dev)
        self.t = torch.zeros(b, device=dev)
        self.uses = 0
        self.version = 0  # bumped by every write; param._version cannot be used: updates go through .data
        self.gbuf: torch.Tensor | None = None
        self.gacc: torch.Tensor | None = None  # gradient sum over the micro-batches of one update (accum > 1)
        self.m: torch.Tensor | None = None  # momentum of the update (beta1 > 0), created at the first update
        self._cache: dict[int, tuple] = {}  # chunk id -> (latent version, step encoded, payload)
        self.msq: torch.Tensor | None = None  # imatrix E[x^2] per expert [E, C] (set_imatrix)
        self._imp: dict = {}
        self._imp_ready: dict = {}  # (segment, expert, rows) -> ternary.clamped_importance of that chunk
        self._kernel_args: tuple | None = None  # (signs, colperm) on the serving device, for omk_qad.tern_cuda
        # --eval-ckpt --protect (bm-926): served unquantized. True = the latent itself, a tensor = that model-basis
        # weight (the teacher's). Never set in a training run: no gradient reaches a protected latent's encoding.
        self.protect: bool | torch.Tensor | None = None
        self._protected: tuple | None = None  # (latent version, dtype, weight)

    def _init_folded(self) -> None:
        """Ternary weight: every row is in a ternary segment sharing one column order; store the folded latent."""
        from .ternary import HadamardBasis

        segs = self.segments
        if any(seg.qtype not in TERNARY_TYPES for seg in segs):
            raise ValueError(f"{self.name}: ternary and non-ternary segments in one weight are not supported")
        perms = {None if seg.colperm is None else tuple(seg.colperm.tolist()) for seg in segs}
        if len(perms) != 1:
            raise ValueError(f"{self.name}: ternary segments with different column orders")
        if sum(seg.n_rows for seg in segs) != self.rows:
            raise ValueError(f"{self.name}: a ternary weight must be covered by its segments row for row")
        if not self.ctl.hadamard_block:  # a per-width block would train a basis the runtime cannot serve
            raise ValueError(f"{self.name}: ternary layout without hadamard_block (plan it with plan_layout / retype)")
        self.colperm, self.inv = segs[0].colperm, segs[0].inv
        self.basis = HadamardBasis(self.cols, self.param.device, block=self.ctl.hadamard_block)
        w = self.param.data.float().reshape(self.rows, self.cols)
        if self.colperm is not None:
            w = w[:, self.colperm.to(w.device)]
        self.param.data = self.basis.fold(w).reshape(self.shape).to(self.latent_dtype)

    def _to_model(self, y: torch.Tensor, fast: bool = False) -> torch.Tensor:
        """Folded rows [n, cols] (GGUF column order) -> model basis in the model's column order (float32)."""
        u = self.basis.unfold(y, fast=fast)
        return u[:, self.inv.to(u.device)] if self.inv is not None else u

    def _to_latent(self, g: torch.Tensor) -> torch.Tensor:
        """Model-basis gradient [rows, cols] -> folded basis (orthogonal: the exact latent gradient)."""
        g = g.float()
        if self.colperm is not None:
            g = g[:, self.colperm.to(g.device)]
        return self.basis.fold(g)

    @torch.no_grad()
    def set_model_weight(self, w: torch.Tensor) -> None:
        """Write a model-basis weight (e.g. another format's checkpoint) into this latent, folding if ternary."""
        w = w.to(self.param.device).float().reshape(self.rows, self.cols)
        if self.basis is not None:
            if self.colperm is not None:
                w = w[:, self.colperm.to(w.device)]
            w = self.basis.fold(w)
        self.param.data.copy_(w.reshape(self.shape).to(self.param.dtype))
        self.touch()

    @torch.no_grad()
    def model_weight(self, fast: bool = False) -> torch.Tensor:
        """The latent in the model's basis and layout, float32 (what a converter / checkpoint writer must see).

        ``fast``: unfold with the blocked GEMM (not bit-identical): only for values nobody quantizes or stores.
        """
        if self.basis is None:
            return self.param.data.float()
        return self._to_model(self.param.data.reshape(self.rows, self.cols), fast=fast).reshape(self.shape)

    @torch.no_grad()
    def _served_folded(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.param.data.reshape(self.rows, self.cols)
        dev = self.dev  # == w.device unless the frozen storage was offloaded to the CPU
        if self.ctl.bypass:
            return self._to_model(w.to(dev)).to(dtype).reshape(self.shape)
        out = torch.empty(self.rows, self.cols, dtype=dtype, device=dev)
        if self.ctl.grid_levels > 1:  # bm-926 progressive test: a wider nested grid, recomputed at every serve
            return self._served_grid(w, out, dtype).reshape(self.shape)
        if any(seg.qtype == "KTQ3_0" for seg in self.segments):
            raise ValueError(f"{self.name}: KTQ3_0 latents are served on the r15s16 grid only (--grid-table r15s16)")
        if SERVE_BATCH_ELEMS and not self.ctl.track_move:
            return self._served_folded_batched(w, out, dtype).reshape(self.shape)
        k = 0
        for seg in self.segments:
            for rows, n, expert in seg.chunks:
                hit = self._cache.get(k)
                if hit is not None and hit[0] == self.version:
                    payload = hit[2]
                else:
                    payload = self.codec.encode(seg.qtype, w[rows].to(dev).float(), self.importance(seg, expert))
                    self._cache[k] = (self.version, self.ctl.step, payload)
                    self.ctl.stats["encodes"] += 1
                d = self.codec.decode(seg.qtype, payload, n, self.cols, dev)
                if hit is not None and hit[2] is not payload and self.ctl.track_move:
                    self._track_move(seg.qtype, hit[2], payload, d)
                out[rows] = self._to_model(d).to(dtype)
                k += 1
        return out.reshape(self.shape)

    @torch.no_grad()
    def grid_payloads(self) -> dict[str, list]:
        """KTQ3_0 v2 bytes of every chunk per GGUF tensor, from the values the grid serve computes (bm-934 export).

        The (codes, D, k) are those of :meth:`_served_grid` on the current latent (``ternary.subscale_full``: the same
        kernel / torch path as the serve, with its batching and its importance), so the bytes decode to exactly the
        served values (folded basis). Needs ``--grid-table r15s16``; an r15 latent has no GGUF block (v1 retired).
        """
        from .ktq3_codec import from_trainer
        from .ktq3_codec import pack as ktq3_pack

        if self.ctl.grid_table != "r15s16" or self.basis is None:
            raise ValueError(f"{self.name}: KTQ3_0 payloads need a folded latent served on --grid-table r15s16 "
                             f"(got {self.ctl.grid_table!r}; the r15 54 B block is retired)")
        out: dict[str, list] = {}

        def sink(seg, sizes, q, d, big, k):
            q, d, big, k = (v.reshape(v.shape[0], -1) for v in (q, d, big, k))
            a = 0
            for n in sizes:
                c = from_trainer(q[a : a + n], d[a : a + n], big[a : a + n], k[a : a + n])
                out.setdefault(seg.gguf, []).append(torch.from_numpy(ktq3_pack(*c)))
                a += n

        w = self.param.data.reshape(self.rows, self.cols)
        self._served_grid(w, None, torch.float32, sink=sink)
        return out

    @torch.no_grad()
    def _served_grid(self, w: torch.Tensor, out: torch.Tensor | None, dtype: torch.dtype,
                     sink=None) -> torch.Tensor | None:
        """``--grid-levels``: every chunk on {-L..L} x d (:func:`ternary.grid_quant`), adjoining equal chunks batched.

        No payload, no cache: a pure function of the latent, so the served weight always follows the latest update.
        Each chunk keeps its own importance (the 128-groups are solved alone), so batching changes no value.
        ``sink(seg, chunk_rows, q, d, D, k)``: called with each batch's codes / scales (``ternary.subscale_full``, the
        r15s16 grid) instead of writing ``out`` (:meth:`grid_payloads`); grid_quant's values are q * d of that call.
        """
        from .ternary import grid_quant, subscale_full

        dev, lv, tbl = self.dev, self.ctl.grid_levels, self.ctl.grid_table
        cap = max(1, SERVE_BATCH_ELEMS // self.cols)

        def flush(seg: Segment, pend: list) -> None:
            n, b = pend[0][1], len(pend)
            rows = pend[0][0] if b == 1 else slice(pend[0][0].start, pend[-1][0].stop)
            imps = [self._ready_importance(seg, e, n) for _, _, e in pend]
            ready = None if imps[0] is None else torch.stack(imps)[:, None].expand(b, n, *imps[0].shape).reshape(
                b * n, *imps[0].shape)
            if sink is not None:
                sink(seg, [p[1] for p in pend], *subscale_full(w[rows].to(dev), tbl, ready))
                return
            out[rows] = self._to_model(grid_quant(w[rows].to(dev), lv, ready, table=tbl)).to(dtype)

        for seg in self.segments:
            pend: list = []
            for rows, n, expert in seg.chunks:
                if pend:
                    last = pend[-1]
                    joins = (isinstance(rows, slice) and isinstance(last[0], slice) and last[0].stop == rows.start
                             and last[1] == n and (len(pend) + 1) * n <= cap)
                    if not joins:
                        flush(seg, pend)
                        pend = []
                pend.append((rows, n, expert))
            if pend:
                flush(seg, pend)
        return out

    @torch.no_grad()
    def _served_folded_batched(self, w: torch.Tensor, out: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """:meth:`_served_folded` with consecutive chunks of a segment handled in one call (same bits, same cache).

        A batch is a run of chunks with equal row counts, adjoining row slices and the same cache state (all to
        encode, or all current), of at most SERVE_BATCH_ELEMS values.
        """
        from . import tern_cuda

        dev, k, cap = self.dev, 0, max(1, SERVE_BATCH_ELEMS // self.cols)
        kernel = tern_cuda.usable(dev, self.codec.ternary_method)  # CUDA: two kernels, the torch path's bits
        fused = kernel and tern_cuda.FUSED and dtype in (torch.float32, torch.float16, torch.bfloat16)
        if kernel and self._kernel_args is None:
            self._kernel_args = (self.basis.signs.to(dev), None if self.colperm is None else self.colperm.to(dev))

        def flush(seg: Segment, pend: list) -> None:
            n, b = pend[0][2], len(pend)
            rows = pend[0][1] if b == 1 else slice(pend[0][1].start, pend[-1][1].stop)
            d = None
            if pend[0][4] is None:
                imps = [self._ready_importance(seg, e, n) for _, _, _, e, _ in pend]
                ready = None if imps[0] is None else torch.stack(imps)[:, None]
                if kernel:  # fused (OMK_QAD_TERNARY_FUSED=1): the latent's own dtype, one kernel, the same bytes
                    x = w[rows].to(dev) if fused else w[rows].to(dev).float()
                    payload = tern_cuda.encode(x, self.codec.ternary_method, ready, b)
                    if tern_cuda.verifying():
                        tern_cuda.check(f"encode {self.name}",
                                        self.codec.encode_decode_ternary(w[rows].to(dev), ready, b)[0], payload)
                else:
                    payload, d = self.codec.encode_decode_ternary(w[rows].to(dev), ready, b)
                for i, item in enumerate(pend):
                    self._cache[item[0]] = (self.version, self.ctl.step, payload[i * n : (i + 1) * n])
                self.ctl.stats["encodes"] += b
            else:
                payload = pend[0][4] if b == 1 else torch.cat([item[4] for item in pend])
                if not kernel:
                    d = self.codec.decode(seg.qtype, payload, b * n, self.cols, dev)
            if kernel:
                od = dtype if fused else torch.float32  # fused: rounded to the serve dtype in the kernel (== .to)
                u = tern_cuda.unfold(payload, b * n, self.cols, self.basis.block, *self._kernel_args, out_dtype=od)
                if tern_cuda.verifying():
                    tern_cuda.check(f"unfold {self.name}", self._to_model(
                        self.codec.decode(seg.qtype, payload, b * n, self.cols, dev)).to(od), u)
                out[rows] = u.to(dtype)
            else:
                out[rows] = self._to_model(d).to(dtype)

        for seg in self.segments:
            pend: list = []
            for rows, n, expert in seg.chunks:
                hit = self._cache.get(k)
                cur = hit[2] if hit is not None and hit[0] == self.version else None
                if pend:
                    last = pend[-1]
                    joins = (isinstance(rows, slice) and isinstance(last[1], slice) and last[1].stop == rows.start
                             and last[2] == n and (last[4] is None) == (cur is None) and (len(pend) + 1) * n <= cap)
                    if not joins:
                        flush(seg, pend)
                        pend = []
                pend.append((k, rows, n, expert, cur))
                k += 1
            if pend:
                flush(seg, pend)
        return out

    def _ready_importance(self, seg: Segment, expert: int, n: int) -> torch.Tensor | None:
        """``ternary.clamped_importance`` of one chunk (``n`` rows of ``expert``), kept until the imatrix changes."""
        imp = self.importance(seg, expert)
        if imp is None:
            return None
        key = (seg.gguf, expert, n)
        if key not in self._imp_ready:
            from .ternary import clamped_importance

            self._imp_ready[key] = clamped_importance(imp, n, self.cols, self.dev)
        return self._imp_ready[key]

    @torch.no_grad()
    def _track_move(self, qtype: str, old, new, d_new: torch.Tensor) -> None:
        """Add one re-encode's movement (payload ``old`` -> ``new``, ``d_new`` = decode(new)) to ``ctl.move``."""
        d_old = self.codec.decode(qtype, old, d_new.shape[0], d_new.shape[1], d_new.device)
        s = self.ctl.move.setdefault(self.kind, {})
        diff = d_new.float() - d_old.float()
        bchg, nbytes = _bytes_changed(old, new)
        for k, x in (("chg", (diff != 0).sum()), ("n", d_new.numel()), ("dsq", diff.square().sum()),
                     ("wsq", d_old.float().square().sum()), ("bchg", bchg), ("bytes", nbytes), ("enc", 1)):
            s[k] = s.get(k, 0) + (x.to(d_new.device) if isinstance(x, torch.Tensor) else x)

    def set_imatrix(self, msq: torch.Tensor | None, folded: bool = False) -> None:
        """E[x^2] [E, C] of this weight's inputs (omk_qad.imatrix.mean_sq); invalidates cached encodings.

        A ternary (folded) latent takes only the folded statistic (``folded=True``: E[(H s x)^2], GGUF column
        order); the model-basis diagonal is not the folded one (the rotation mixes columns) and is ignored.
        """
        if msq is not None and msq.shape[-1] != self.cols:
            raise ValueError(f"{self.name}: imatrix width {msq.shape[-1]} != {self.cols}")
        if folded and self.basis is None:
            raise ValueError(f"{self.name}: a folded-basis imatrix for a model-basis latent")
        if self.basis is not None and not folded:
            msq = None
        self.msq, self._imp, self._imp_ready, self._cache = msq, {}, {}, {}

    def importance(self, seg: Segment, expert: int) -> torch.Tensor | None:
        """Encoder importance for one expert's rows of ``seg`` (columns in GGUF order)."""
        if self.msq is None:
            return None
        key = (seg.gguf, expert)
        if key not in self._imp:
            from .imatrix import importance_for

            m = self.msq[expert if self.msq.shape[0] > 1 else 0]
            if seg.colperm is not None and self.basis is None:  # a folded statistic is already in GGUF order
                m = m[seg.colperm]
            self._imp[key] = importance_for(seg.qtype, m)
        return self._imp[key]

    # ---------------------------------------------------------------- served weight
    @torch.no_grad()
    def served(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """The weight the model runs with: latent with every quantized segment encoded/decoded."""
        dtype = dtype or self.ctl.compute_dtype
        if self.protect is not None:
            hit = self._protected
            if hit is None or hit[0] != self.version or hit[1] != dtype:
                w = self.model_weight() if self.protect is True else self.protect.to(self.param.device)
                hit = self._protected = (self.version, dtype, w.reshape(self.shape).to(dtype))
            return hit[2]
        if self.basis is not None:
            out = self._served_folded(dtype)
            if self.frozen and not self.ctl.bypass:
                self.offload()  # every chunk is cached now: the storage is only needed to re-encode after a write
            return out
        lat = self.param.data
        if self.ctl.bypass or not self.segments:
            return lat.to(dtype)
        out = lat.to(dtype).clone().reshape(self.rows, self.cols)
        w = lat.reshape(self.rows, self.cols)
        version = self.version
        k = 0
        for seg in self.segments:
            for rows, _, expert in seg.chunks:
                x = w[rows].float()
                if seg.colperm is not None:
                    x = x[:, seg.colperm.to(x.device)]
                hit = self._cache.get(k)
                every = self.ctl.refresh if seg.qtype in GPU_TYPES else self.ctl.ggml_refresh
                fresh = hit is not None and (hit[0] == version or self.ctl.step - hit[1] < every)
                if fresh:
                    payload = hit[2]
                else:
                    payload = self.codec.encode(seg.qtype, x, self.importance(seg, expert))
                    self._cache[k] = (version, self.ctl.step, payload)
                    self.ctl.stats["encodes"] += 1
                d = self.codec.decode(seg.qtype, payload, x.shape[0], self.cols, x.device)
                if not fresh and hit is not None and self.ctl.track_move:
                    self._track_move(seg.qtype, hit[2], payload, d)
                if seg.inv is not None:
                    d = d[:, seg.inv.to(d.device)]
                out[rows] = d.to(dtype)
                k += 1
        return out.reshape(self.shape)

    def freeze(self) -> None:
        """Fix this latent at its current value: no gradient, no update, its payloads encoded once (bm-905)."""
        self.frozen = True

    def offload(self) -> None:
        """A frozen ternary latent serves from its cached payloads (2.1 bpw): keep its fp16/fp32 storage on the CPU.

        A later write (checkpoint load) drops the cache; the next serve re-encodes from the CPU copy, chunk by chunk.
        """
        if self.frozen and self.basis is not None and not self.offloaded and self.param.device.type != "cpu":
            self.param.data = self.param.data.cpu()
            self.offloaded = True

    def payloads(self) -> dict[str, list]:
        """Current encoded payload chunks per GGUF tensor (re-encoded if stale); for tests/inspection."""
        self.served()
        out, k = {}, 0
        for seg in self.segments:
            for _ in seg.chunks:
                out.setdefault(seg.gguf, []).append(self._cache[k][2])
                k += 1
        return out

    def touch(self) -> None:
        """Mark the latent as written (any write outside :meth:`update`, e.g. a checkpoint load).

        Drops every cached payload: a refresh window only defers re-encoding across optimizer steps.
        """
        self.version += 1
        self._cache = {}

    def cache_state(self) -> dict:
        """Cached payloads {chunk: (step encoded, payload on CPU, encoded from the current latent)}."""
        return {k: (s, p.cpu() if isinstance(p, torch.Tensor) else p, v == self.version)
                for k, (v, s, p) in self._cache.items()}

    def load_cache(self, state: dict) -> None:
        """Restore :meth:`cache_state` after the latent itself was loaded (and touched).

        Only a payload that was current stays current; a stale one gets a version no write reaches, so the
        refresh window alone decides when it is re-encoded, as it did before the checkpoint.
        """
        dev = self.param.device  # copy=True: on a CPU latent `.to` would keep the checkpoint's (maybe mapped) tensor
        self._cache = {k: (self.version if cur else -1, s, p.to(dev, copy=True) if isinstance(p, torch.Tensor) else p)
                       for k, (s, p, cur) in state.items()}

    # ---------------------------------------------------------------- gradient delivery + update
    def add_use(self) -> None:
        """One more pending gradient this step (data parallel: the first use also fixes its collective order)."""
        self.uses += 1
        if self.ctl.dp is not None and not self.frozen:  # a frozen latent never delivers: never reduced
            self.ctl.dp.record(self)

    def on_grad(self, g: torch.Tensor) -> None:
        """Gradient of one use of the served weight; the update runs when the last pending use arrives."""
        g = g.detach().float().reshape(self.shape)
        if self.basis is not None:
            g = self._to_latent(g.reshape(self.rows, self.cols)).reshape(self.shape)
        self.gbuf = g if self.gbuf is None else self.gbuf.add_(g)
        self.uses -= 1
        if self.uses <= 0:
            self.uses = 0
            self._deliver(self.gbuf)
            self.gbuf = None

    def flush(self) -> None:
        """End of micro-batch: deliver what is pending, and apply an accumulated update on its last micro-batch.

        A partially delivered gradient is a use whose output never reached the loss.
        """
        if self.uses:
            self.ctl.stats["undelivered"] += self.uses
            self.uses = 0
        if self.gbuf is not None:
            self._deliver(self.gbuf)
            self.gbuf = None
        if self.ctl.apply and self.gacc is not None:
            if self.ctl.dp is not None:  # data parallel: the reducer sums the ranks and applies sum / (accum * W)
                g, self.gacc = self.gacc.float(), None
                self.ctl.dp.submit(self, g)
                return
            g = self.gacc.float().div_(self.ctl.accum)
            self.gacc = None
            self.update(g)

    def _deliver(self, g: torch.Tensor) -> None:
        """A finished gradient of this micro-batch: update at once (accum 1), else add it to the sum.

        Data parallel (``ctl.dp``): the update waits for the all-reduce over the ranks (``omk_qad.dp.GradReducer``).
        """
        if self.ctl.accum <= 1:
            if self.ctl.dp is not None:
                self.ctl.dp.submit(self, g)
            else:
                self.update(g)
        elif self.gacc is None:
            self.gacc = g.to(self.ctl.state_dtype)
        else:
            self.gacc.add_(g)

    def _momentum(self, u: torch.Tensor, rows: tuple, active: torch.Tensor | None = None) -> torch.Tensor:
        """``u`` through the momentum EMA (beta1 > 0) at ``rows`` of the [B, R/B, C] view.

        Inactive experts keep their momentum and do not move.
        """
        ctl = self.ctl
        if not ctl.beta1:
            return u
        host = ctl.state_device == "cpu"
        if self.m is None:
            self.m = (torch.zeros(self.shape, dtype=ctl.state_dtype, pin_memory=self.param.is_cuda) if host
                      else torch.zeros(self.shape, dtype=ctl.state_dtype, device=self.param.device))
        b = self.r.shape[0]
        m = self.m.view(b, self.rows // b, self.cols)[rows]
        mg = m.to(u.device) if host else m  # host: this slice to the GPU, the same arithmetic there, back below
        mu = ctl.beta1 * mg.float() + (1 - ctl.beta1) * u
        if active is not None:
            mu = torch.where(active[:, None, None], mu, mg.float())
        m.copy_(sr_cast(mu, m.dtype))
        return mu

    def _opt(self, **sums) -> None:
        """Add this update's telemetry sums (device scalars or numbers) to its weight class (``opt_metrics``)."""
        d = self.ctl.opt.setdefault(self.kind, {})
        for k, v in sums.items():
            d[k] = d[k] + v if k in d else v

    @torch.no_grad()
    def update(self, grad: torch.Tensor) -> None:
        """Momentum-free Adafactor step (factored 2nd moments, unit-RMS clip), per expert for 3-D weights."""
        ctl = self.ctl
        b = self.r.shape[0]
        g3 = grad.reshape(b, self.rows // b, self.cols)
        lat3 = self.param.data.reshape(b, self.rows // b, self.cols)
        if g3[0].numel() > CHUNK_ELEMS:  # one matrix above a chunk (a 2-D embedding/head): rows in chunks
            for e in range(b):
                self._update_big(e, g3[e], lat3[e])
            self.version += 1
            ctl.stats["updates"] += 1
            return
        per = max(1, CHUNK_ELEMS // max(1, g3[0].numel()))
        for s0 in range(0, b, per):
            sl = slice(s0, min(s0 + per, b))
            g = g3[sl]
            active = g.flatten(1).abs().amax(1) > 0
            self._opt(units=active.numel())
            if not active.any():
                continue
            g2 = g.square() + ctl.eps
            a = active.float()
            b2 = ctl.beta2
            self.r[sl] = torch.where(active[:, None], b2 * self.r[sl] + (1 - b2) * g2.mean(-1), self.r[sl])
            self.c[sl] = torch.where(active[:, None], b2 * self.c[sl] + (1 - b2) * g2.mean(-2), self.c[sl])
            self.t[sl] += a
            bc = (1 - ctl.beta2 ** self.t[sl].clamp(min=1))[:, None]
            rh, ch = self.r[sl] / bc, self.c[sl] / bc
            # (rh / mean) * ch, never rh * ch / mean: rh ~ 1e-30 (the eps floor) times ch < 1e-8 is an fp32
            # SUBNORMAL (< 1.2e-38) with 0-7 significant bits -- on a 248k-row head 90 % of the products were
            # subnormal and 13 % flushed to 0, so the step of a tail row was rounding noise (bug-978, 2026-11-19).
            v = (rh / rh.mean(-1).clamp(min=1e-30)[:, None])[:, :, None] * ch[:, None, :]
            u = g / v.sqrt().clamp(min=1e-15)
            rms = u.square().mean((1, 2)).sqrt()
            u /= (rms / ctl.clip).clamp(min=1.0)[:, None, None]
            u = self._momentum(u, (sl,), active)
            w = lat3[sl].float()
            step = ctl.lr * self.lr_scale * u * a[:, None, None]
            new = None
            if self.scale_only:  # written as is: already rounded once per group (scale_only_new), no sr_cast
                new, n_low = scale_only_new(w, step, self.param.dtype)
                step = w - new
                ctl.stats["scale_floor_groups"] = ctl.stats.get("scale_floor_groups", 0) + int(n_low)
            self._opt(gsq=g.square().sum(), dsq=step.square().sum(), wsq=(w.square() * a[:, None, None]).sum(),
                      n=a.sum() * g[0].numel(), active=a.sum(), clipped=((rms > ctl.clip) & active).sum(),
                      u_rms=(rms * a).sum())
            lat3[sl] = sr_cast(w - step, self.param.dtype) if new is None else new.to(self.param.dtype)
        self.version += 1
        ctl.stats["updates"] += 1

    def _update_big(self, e: int, g: torch.Tensor, lat: torch.Tensor) -> None:
        """The :meth:`update` step of one [R, C] matrix, CHUNK_ELEMS rows at a time (bonsai27 ``Store.update``).

        Three passes keep the result the whole-matrix step: second moments, then the unit-RMS norm of the
        update over every chunk, then the write. Done whole, a 636M-weight tied head held ~10 float32 copies
        at once (46 GiB peak for a 4B model).
        """
        ctl = self.ctl
        if self.scale_only:  # set_scale_only refuses such a latent; this path never projects
            raise ValueError(f"{self.name}: --ternary-scale-only on a matrix above CHUNK_ELEMS is not supported")
        n_r = g.shape[0]
        step = max(1, CHUNK_ELEMS // self.cols)
        spans = [(r0, min(r0 + step, n_r)) for r0 in range(0, n_r, step)]
        self._opt(units=1)
        if not any(bool(g[r0:r1].abs().amax() > 0) for r0, r1 in spans):
            return
        b2 = ctl.beta2
        csum = torch.zeros_like(self.c[e])
        for r0, r1 in spans:
            g2 = g[r0:r1].square() + ctl.eps
            self.r[e, r0:r1] = b2 * self.r[e, r0:r1] + (1 - b2) * g2.mean(-1)
            csum += g2.sum(0)
        self.c[e] = b2 * self.c[e] + (1 - b2) * csum / n_r
        self.t[e] += 1
        bc = 1 - ctl.beta2 ** self.t[e].clamp(min=1)
        rh, ch = self.r[e] / bc, self.c[e] / bc
        rn = rh / rh.mean().clamp(min=1e-30)  # divided FIRST: rh * ch underflows fp32 on tail rows (bug-978)

        def u_of(r0: int, r1: int) -> torch.Tensor:
            return g[r0:r1] / (rn[r0:r1, None] * ch[None, :]).sqrt().clamp(min=1e-15)

        sq = torch.zeros((), device=g.device)
        for r0, r1 in spans:
            sq += u_of(r0, r1).square().sum()
        rms = (sq / g.numel()).sqrt()
        scale = (rms / ctl.clip).clamp(min=1.0)
        gsq, dsq, wsq = (torch.zeros((), device=g.device) for _ in range(3))
        for r0, r1 in spans:
            u = self._momentum((u_of(r0, r1) / scale)[None], (slice(e, e + 1), slice(r0, r1)))[0]
            w = lat[r0:r1].float()
            gsq += g[r0:r1].float().square().sum()
            dsq += (ctl.lr * self.lr_scale * u).square().sum()
            wsq += w.square().sum()
            lat[r0:r1] = sr_cast(w - ctl.lr * self.lr_scale * u, self.param.dtype)
        self._opt(gsq=gsq, dsq=dsq, wsq=wsq, n=g.numel(), active=1, clipped=(rms > ctl.clip).float(), u_rms=rms)


class _Served(torch.autograd.Function):
    """Served weight of a latent; backward hands the gradient to the latent and passes nothing on."""

    @staticmethod
    def forward(ctx, dummy, lat):
        ctx.lat = lat
        return lat.served()

    @staticmethod
    def backward(ctx, grad):
        ctx.lat.on_grad(grad)
        return torch.zeros_like(ctx.lat.ctl.dummy), None


def served_tensor(lat: Latent) -> torch.Tensor:
    """Served weight inside the autograd graph; counts a pending gradient when called in a forward pass."""
    if lat.frozen:  # fixed at its seed: no gradient for it, the input gradient still flows through the module
        return lat.served()
    if torch.is_grad_enabled() and torch._C._current_graph_task_id() == -1:
        lat.add_use()  # recompute during backward (checkpointing) is not a new use
    return _Served.apply(lat.ctl.dummy, lat)


def build_segments(layout: dict, name: str, train_types: bool = True) -> list[Segment]:
    """Quantized segments of parameter ``name`` from the layout (none for float targets)."""
    from .ternary import fold_colperm

    segs = []
    for g in layout["by_param"].get(name, []):
        t = layout["targets"][g]
        if t["type"] in FLOAT_TYPES or not train_types:
            continue
        rows = t["rows"].long()
        perm = fold_colperm(layout, g) if t["type"] in TERNARY_TYPES else t["colperm"]  # ternary: the folded order
        perm = perm.long() if perm is not None else None
        inv = torch.argsort(perm) if perm is not None else None
        seg = Segment(g, t["type"], _as_slice(rows), perm, inv, len(rows))
        seg.chunks = expert_chunks(rows, layout["params"][name])
        segs.append(seg)
    return segs


def expert_chunks(rows: torch.Tensor, shape: list[int]) -> list[tuple]:
    """(rows, n, expert) chunks of a segment: split where the expert changes (3-D weights) and by size."""
    cols = shape[-1]
    per_expert = shape[1] if len(shape) == 3 else None
    eid = rows // per_expert if per_expert else torch.zeros_like(rows)
    cut = [0, *(torch.nonzero(eid[1:] != eid[:-1]).flatten() + 1).tolist(), len(rows)]
    out = []
    for a, b in itertools.pairwise(cut):
        part = _as_slice(rows[a:b])
        out.extend((r, _len(r), int(eid[a])) for r in _chunk(part, b - a, cols))
    return out


def _len(rows: slice | torch.Tensor) -> int:
    return rows.stop - rows.start if isinstance(rows, slice) else len(rows)


def install(model: nn.Module, latents: dict[str, Latent], skip: set[str] = frozenset()) -> list:
    """Serve every latent (except ``skip``) through forward hooks on its owning module; returns the handles."""
    owners: dict[nn.Module, list[tuple[str, Latent]]] = {}
    for name, lat in latents.items():
        if name in skip:
            continue
        mod_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
        owners.setdefault(model.get_submodule(mod_name), []).append((attr, lat))

    handles = []
    for mod, items in owners.items():
        def pre(module, args, items=items):
            del args
            for attr, lat in items:
                module._parameters[attr] = served_tensor(lat)

        def post(module, args, output, items=items):
            del args
            for attr, lat in items:
                module._parameters[attr] = lat.param
            return output

        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))
    return handles


def adafactor_state(latents: dict[str, Latent]) -> dict:
    """Optimizer state of every latent (CPU), for checkpoints."""
    return {n: (lat.r.cpu(), lat.c.cpu(), lat.t.cpu()) + (() if lat.m is None else (lat.m.cpu(),))
            for n, lat in latents.items()}


def load_adafactor_state(latents: dict[str, Latent], state: dict) -> None:
    """Inverse of :func:`adafactor_state`."""
    for n, (r, c, t, *m) in state.items():
        lat = latents[n]
        lat.r.copy_(r)
        lat.c.copy_(c)
        lat.t.copy_(t)
        if m:
            if lat.ctl.state_device == "cpu":  # pinned host copy (never the checkpoint's own, maybe mapped, tensor)
                lat.m = m[0].to("cpu", copy=True)
                lat.m = lat.m.pin_memory() if lat.param.is_cuda else lat.m
            else:
                lat.m = m[0].to(lat.param.device, copy=True)  # never the checkpoint's own (maybe mapped) tensor


def cosine_lr(step: int, total: int, lr: float, min_lr: float, warmup: int, decay_start: int = 0) -> float:
    """Linear warmup then cosine from ``lr`` to ``min_lr`` over ``total`` steps (Bolt: 1e-5 -> 1e-7).

    ``step`` is 0-based. ``decay_start`` N > 0 (bm-898 a2h, warmup-stable-decay): the rate holds at ``lr`` through
    1-based step N and the cosine runs from step N+1 to exactly ``min_lr`` at the last step. 0 = the plain cosine.
    """
    if step < warmup:
        return lr * (step + 1) / warmup
    if decay_start > 0:
        if step < decay_start:
            return lr
        frac = min(1.0, (step - decay_start + 1) / max(1, total - decay_start))
        return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * frac))
    frac = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * frac))
