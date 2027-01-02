# SPDX-License-Identifier: Apache-2.0
"""H-aware rounding of the routed experts' gate_up with the K-FAC factors (bm-895 step 3).

For every decoder layer and expert e, the gate_up weight W0_e [out, in] (read from the BF16 base GGUF, the tensor
the factors were collected on) is rounded to a GGUF type so that the curvature-weighted error

    L_e(Δ) = ½ tr(Δ A_e Δᵀ G_e),   Δ = Q(W) − W0_e

is small, where A_e = E[x xᵀ] (the layer input) and G_e = E[g gᵀ] (the sampled-label Fisher of the gate_up output)
come from :mod:`omk_qad.kfac` (``factors_w512_s2048_g10``). The encoders are the project's own CUDA kernels
(:mod:`omk_qad.iq2` / :mod:`omk_qad.iq3` / :mod:`omk_qad.iq4` / :mod:`omk_qad.q8`: IQ2_XXS / IQ2_XS / IQ2_S, IQ3_XXS /
IQ3_S, IQ4_XS / IQ4_NL, Q8_0), byte-identical to llama-quantize's, and for IQ1_S / IQ1_M, the K-quants and the legacy
types libggml itself through :mod:`omk_qad.ggml_lib` (``--llama-cpp``: the exact code llama-quantize runs, on the
CPU), all fed the same imatrix (``E[x²]`` per column, 1 where an expert saw no token), so

  * ``rtn``  reproduces llama-quantize's PTQ codes exactly (the ``--ref`` GGUF's payload is compared byte for byte:
    ENCODER_MATCH); it is the floor every other method has to beat;
  * ``gptq`` is GPTQ at the encoder's block granularity (one 256-column super-block of every row quantized jointly
    with the real encoder, its error folded into the later columns through the Cholesky factor of the damped
    inverse of A_e -- the OBQ update is the same for any G, see the plan), the standard A-only error feedback;
  * ``--ste K`` refines the latent after GPTQ with K straight-through steps on the full quadratic (gradient
    G_e Δ A_e, the only place the output-side curvature G enters), keeping the best iterate.

Only the gate_up payloads are written: ``--out`` is a byte copy of ``--ref`` (a llama-quantize PTQ GGUF of the same
layout) with each ``blk.N.ffn_gate_up_exps.weight`` replaced in place, so the GGUF-side score differs from the
PTQ arm's by the rounding alone. Per layer and method the three predictions of :mod:`omk_qad.kfac_validate`
(kfac / diag / plain Σ Δ²), as per-scored-token means, go to ``--report`` (comparable to validate_arms_*.json).

Usage:
  python -m omk_qad.kfac_round --factors DIR --base BF16.gguf --imatrix imatrix.gguf --qtype IQ4_XS
         [--ref PTQ.gguf --out OUT.gguf] [--report R.json] [--layers all|0,15-17] [--method gptq|rtn]
         [--damp 0.01] [--ste 0 --lr 0.2] [--experts N] [--device cuda:0] [--llama-cpp DIR  (IQ2 types)]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .kfac_validate import Gguf, quad

STEM = "ffn_gate_up_exps"
BLOCK = 256  # the GPTQ group where the input width allows: the K-quant / IQ super-block (8 blocks of a block-32 type)
GROUPS = (256, 128, 64, 32)  # the GPTQ group is the largest of these dividing the input width (704 -> 64, 2112 -> 64)
# A 256 group is the super-block of the K-quant / IQ types, whose imatrix weighting (sigma2) is per super-block, so a
# group encodes to the bytes llama-quantize gives the same values. IQ4_NL and Q8_0 blocks are independent too. The
# legacy Q4_0/Q4_1/Q5_0/Q5_1 weight every block with the ROW's sigma2: a GPTQ group of them takes the group's
# sigma2 instead (a valid payload, a slightly different imatrix weighting); ``rtn`` always encodes whole rows.
# GGUF stem -> (A factor key, G factor key, routed). A = E[x xᵀ] of the tensor's input, G = the output Fisher; the
# dense MLP keys carry the ``dense_`` prefix in the factor files (omk_qad.kfac --dense), gate and up share one input.
STEMS = {
    "ffn_gate_up_exps": ("gu_A", "gu_G", True),
    "ffn_down_exps": ("dn_A", "dn_G", True),
    "ffn_gate": ("dense_mlp_in_A", "dense_gate_G", False),
    "ffn_up": ("dense_mlp_in_A", "dense_up_G", False),
    "ffn_down": ("dense_down_A", "dense_down_G", False),
    # Qwen3.5-MoE (qwen35moe, bm-909): llama.cpp writes the routed gate and up as two tensors (HF gate_up_proj rows
    # [0, I) and [I, 2I), same order) -> A is the shared gu_A, G the matching diagonal block of the fused gu_G
    # (EXPERT_G_HALF); the shared expert is the "dense" MLP of omk_qad.kfac (dense_mlp_of -> shared_expert)
    "ffn_gate_exps": ("gu_A", "gu_G", True),
    "ffn_up_exps": ("gu_A", "gu_G", True),
    "ffn_gate_shexp": ("dense_mlp_in_A", "dense_gate_G", False),
    "ffn_up_shexp": ("dense_mlp_in_A", "dense_up_G", False),
    "ffn_down_shexp": ("dense_down_A", "dense_down_G", False),
    # attention (omk_qad.kfac --groups attn; 2026-11-29): factors in HF order, mapped to GGUF order by hf_perm.
    # Linear attention (Qwen3.5 GatedDeltaNet) in linear layers, full attention in the others; a stem a layer does
    # not have is skipped for that layer.
    "attn_qkv_gate": ("attn_in_A", "attn_qkvz_G", False),
    "ssm_beta_alpha": ("attn_in_A", "attn_ba_G", False),
    "ssm_out": ("attn_out_A", "attn_out_G", False),
    "attn_q": ("attn_in_A", "attn_q_G", False),
    "attn_k": ("attn_in_A", "attn_k_G", False),
    "attn_v": ("attn_in_A", "attn_v_G", False),
    "attn_output": ("attn_out_A", "attn_out_G", False),
    # the split names older loaders / the published v6 files use (v6_unmerge.py: a byte slice of whole rows, so each
    # half can carry its own type): W0, the imatrix and the permutation come from the merged tensor, G is the
    # matching block of the fused G (the cross terms between the halves are not seen by a separate rounding)
    "attn_qkv": ("attn_in_A", "attn_qkvz_G", False),
    "attn_gate": ("attn_in_A", "attn_qkvz_G", False),
    "ssm_beta": ("attn_in_A", "attn_ba_G", False),
    "ssm_alpha": ("attn_in_A", "attn_ba_G", False),
}
ATTN_STEMS = ["attn_qkv_gate", "ssm_beta_alpha", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output",
              "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"]
# split stem -> (merged GGUF stem, which half); the first half's row count is read from the --ref tensor
SPLIT_OF = {"attn_qkv": ("attn_qkv_gate", 0), "attn_gate": ("attn_qkv_gate", 1),
            "ssm_beta": ("ssm_beta_alpha", 0), "ssm_alpha": ("ssm_beta_alpha", 1)}
SPLIT_FIRST = {"attn_qkv_gate": "attn_qkv", "ssm_beta_alpha": "ssm_beta"}
SPLIT_HALVES = {"attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}
# routed stems whose G is one half of the fused gate_up G: 0 = rows [0, I) (gate), 1 = [I, 2I) (up); I = the tensor's
# own row count (the fused G must be exactly 2I wide -- checked)
EXPERT_G_HALF = {"ffn_gate_exps": 0, "ffn_up_exps": 1}
QWEN_MOE_STEMS = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"]
# GGUF stem -> (which axis llama.cpp may have permuted, the HF projections concatenated along it, in order)
HF_SOURCES = {"attn_qkv_gate": ("rows", ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]),
              "ssm_beta_alpha": ("rows", ["linear_attn.in_proj_b", "linear_attn.in_proj_a"]),
              "ssm_out": ("cols", ["linear_attn.out_proj"]),
              "attn_q": ("rows", ["self_attn.q_proj"]), "attn_k": ("rows", ["self_attn.k_proj"]),
              "attn_v": ("rows", ["self_attn.v_proj"]), "attn_output": ("cols", ["self_attn.o_proj"])}
STEM_SETS = {"gate_up": ["ffn_gate_up_exps"], "routed": ["ffn_gate_up_exps", "ffn_down_exps"],
             "qwen_routed": ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"],  # Qwen3.5 / Qwen4 MoE (bm-926 v2)
             "all": [st for st in STEMS if st not in QWEN_MOE_STEMS],  # Gemma-4 / dense names (as before bm-909)
             "down_dense": ["ffn_down_exps", "ffn_gate", "ffn_up", "ffn_down"],  # on top of a gate_up-rounded --ref
             "dense": ["ffn_gate", "ffn_up", "ffn_down"],  # a dense / hybrid model (Qwen3.5-3.8 qwen35): no experts
             "attn": ATTN_STEMS,  # the attention projections (factors from omk_qad.kfac --groups attn)
             "dense_attn": ["ffn_gate", "ffn_up", "ffn_down", *ATTN_STEMS],  # bm-934: a dense hybrid's ternary seed
             "qwen_moe": QWEN_MOE_STEMS,  # Qwen3.5-MoE routed + shared expert (factors need --dense)
             "qwen_moe_attn": QWEN_MOE_STEMS + ATTN_STEMS}  # both in one pass (factors from --groups mlp,attn --dense)
METHODS = ("rtn", "gptq")
# Encoded by libggml (ggml_quantize_chunk, the code llama-quantize runs); need --llama-cpp: IQ1_S / IQ1_M only.
# Every other llama.cpp type a published ladder puts on an MLP tensor has a project CUDA kernel, byte-identical to
# llama-quantize: IQ2_XXX / IQ2_S since bm-896 (2026-11-16 -- before that libggml on the CPU, ~200 s per refresh);
# IQ4_NL, Q8_0 and IQ2_XS since 2026-11-19 (bm-900); the K-quants Q2_K..Q6_K and the legacy block-32 types Q4_0 /
# Q4_1 / Q5_0 / Q5_1 since 2026-11-19 too (bm-901, omk_qad.kquant -- llama-quantize puts Q5_0 / Q5_1 / Q4_0 on the
# 1408-wide expert down projections of Gemma-4's K-quant tiers). kquant's CPU path IS libggml (the tree given here).
GGML_TYPES = ("IQ1_S", "IQ1_M")
KERNEL_TYPES = ("IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q8_0",
                "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1")  # project kernels
TERNARY_TYPES = ("PTQ1_0", "PQ2_0")  # bm-926 v2: rounded in the folded (Hadamard) basis, see TernaryNative
GRID_TYPES = ("R15", "R15S16")  # bm-934: fixed-table grids of a ternary target (R15S16 ships as KTQ3_0 v2), GridNative
FOLDED_TYPES = (*TERNARY_TYPES, *GRID_TYPES)  # rounded in the student layout's folded basis, saved as folded seeds
QTYPES = (*KERNEL_TYPES, *GGML_TYPES, *FOLDED_TYPES)
AUTO = "auto"  # --qtype auto: each layer takes the type its --ref gate_up tensor carries (a mixed ladder tier)
_GGML: dict[str, GgmlNative | None] = {"mod": None}
_TERN: dict = {"method": "top:86"}  # --ternary-method: the trainer's (identity ternary_method)


class TernaryNative:
    """PTQ1_0 / PQ2_0 with the ``encode`` / ``decode`` contract, for a weight ALREADY in the folded basis.

    The trits and scales are :func:`omk_qad.ternary.ternarize` -- the trainer's and the exporter's own rounding (method
    ``--ternary-method``, the importance a folded statistic) -- so ``rtn`` is the ternary student's step-0 weight. Every
    128-column group is solved alone, so a 256-column GPTQ group encodes to the bytes the whole row would.
    """

    @staticmethod
    def encode(qtype: str, x: torch.Tensor, importance: torch.Tensor | None = None) -> torch.Tensor:
        """uint8 [rows, cols / 128, block bytes] of float32 ``x`` [rows, cols] (folded basis)."""
        from .ternary import G, pack, ternarize

        t, d = ternarize(x.float(), _TERN["method"], importance)
        return pack(qtype, t, d).reshape(x.shape[0], x.shape[1] // G, -1)

    @staticmethod
    def decode(qtype: str, packed: torch.Tensor, rows: int, cols: int,
               dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """[rows, cols] served values (folded basis) of a payload."""
        from .ternary import decode, unpack

        t, d = unpack(qtype, packed.reshape(rows, -1), cols)
        return decode(t, d).to(dtype)


class GridNative:
    """``omk_qad.train --grid-table`` grids (bm-934: R15 = {0,+-1,+-2,+-3,+-5} x d) with the encode / decode contract.

    The values are :func:`omk_qad.ternary.grid_quant` with the table -- the trainer's own serve of a grid latent, the
    importance clamped as ``Latent._ready_importance`` does -- so ``rtn`` is the grid student's step-0 weight and a
    saved GPTQ latent re-serves to the rounding's values. Payload per 128-group: 128 int8 codes + fp16 d (130 B; a
    rounding-internal container, never written to a GGUF).
    """

    @staticmethod
    def encode(qtype: str, x: torch.Tensor, importance: torch.Tensor | None = None) -> torch.Tensor:
        """uint8 [rows, cols / 128, 130] of float32 ``x`` [rows, cols] (folded basis)."""
        from .ternary import SUBSCALE_TABLES, G, clamped_importance, grid_quant

        rows, cols = x.shape
        ready = None if importance is None else clamped_importance(importance, rows, cols, x.device)
        q, d = grid_quant(x.float(), 0, ready, return_qd=True, table=qtype.lower())
        if qtype.lower() in SUBSCALE_TABLES:  # per super-group: int8 codes + the float32 per-sub scales (exact)
            sup = SUBSCALE_TABLES[qtype.lower()][0]
            codes = q.reshape(rows, cols // sup, sup).to(torch.int8).view(torch.uint8)
            dd = d.float().contiguous().view(torch.uint8).reshape(rows, cols // sup, -1)
            return torch.cat([codes, dd], -1)
        codes = q.to(torch.int8).view(torch.uint8)  # [rows, cols / G, G]
        dd = d.half().contiguous().view(torch.uint8).reshape(rows, cols // G, 2)
        return torch.cat([codes, dd], -1)

    @staticmethod
    def decode(qtype: str, packed: torch.Tensor, rows: int, cols: int,
               dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """[rows, cols] served values (folded basis) of a payload."""
        from .ternary import SUBSCALE_TABLES, G

        if qtype.lower() in SUBSCALE_TABLES:
            sup, sub, _ = SUBSCALE_TABLES[qtype.lower()]
            p = packed.reshape(rows, cols // sup, sup + 4 * (sup // sub))
            q = p[..., :sup].contiguous().view(torch.int8).float().reshape(rows, cols // sup, sup // sub, sub)
            d = p[..., sup:].contiguous().view(torch.float32).reshape(rows, cols // sup, sup // sub, 1)
            return (q * d).reshape(rows, cols).to(dtype)
        p = packed.reshape(rows, cols // G, G + 2)
        q = p[..., :G].contiguous().view(torch.int8).float()
        d = p[..., G:].contiguous().view(torch.float16).float()  # [rows, cols / G, 1]
        return (q * d).reshape(rows, cols).to(dtype)


def fold_factor(a: torch.Tensor, basis) -> torch.Tensor:
    """Tᵀ A T for the folded basis y = x T (``basis.fold`` maps each row x to x T; T orthogonal)."""
    return basis.fold(basis.fold(a).T.contiguous())


class GgmlNative:
    """Any libggml type with the same ``encode`` / ``decode`` contract as :mod:`omk_qad.iq3`, through libggml.

    ``ggml_quantize_chunk`` is the code llama-quantize runs, so ``rtn`` stays byte-identical to the ``--ref`` GGUF
    (the ENCODER_MATCH check keeps its meaning). It runs on the CPU, row-parallel; tensors are moved per call and the
    payload comes back on the input's device, so the GPTQ loop is unchanged.
    """

    def __init__(self, llama_cpp: str | Path):
        """Bind ``<llama_cpp>/build/bin/libggml-base.so``."""
        from .ggml_lib import GGMLLib
        from .gguf_export import _import_llama_cpp

        self.lib = GGMLLib(Path(llama_cpp))
        # the TREE's gguf-py, never a pip gguf: importing another gguf first makes every later Codec / export refuse
        # ("a different gguf is already imported", bug-973 -- a test-order trap until 2026-11-19)
        self.gguf = _import_llama_cpp(Path(llama_cpp))[0]

    def _id(self, qtype: str) -> int:
        return int(self.gguf.GGMLQuantizationType[qtype])

    def encode(self, qtype: str, x: torch.Tensor, importance: torch.Tensor | None = None) -> torch.Tensor:
        """uint8 payload [rows, cols / block, block bytes] of float32 ``x`` [rows, cols]; ``importance`` = E[x²] [cols]."""  # noqa: E501
        blck = self.lib._traits(self._id(qtype))[0]
        if x.dim() != 2 or x.shape[1] % blck:
            raise ValueError(f"{qtype} needs [rows, cols] with cols a multiple of its block {blck}, got "
                             f"{tuple(x.shape)}")
        if importance is not None and (importance.dim() != 1 or importance.numel() != x.shape[1]):
            raise ValueError(f"importance must be [cols={x.shape[1]}], got {tuple(importance.shape)}")
        rows, cols = x.shape
        imp = None if importance is None else importance.detach().float().cpu().numpy()
        p = self.lib.quantize(self._id(qtype), x.detach().float().cpu().numpy(), imp)  # [rows, row bytes]
        return torch.from_numpy(p).reshape(rows, cols // blck, -1).to(x.device)

    def decode(self, qtype: str, packed: torch.Tensor, rows: int, cols: int,
               dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """[rows, cols] values of a payload (the type's ``to_float``), on the payload's device."""
        p = packed.detach().cpu().numpy().reshape(rows, -1)
        return torch.from_numpy(self.lib.dequantize(self._id(qtype), p, cols)).to(device=packed.device, dtype=dtype)


def group_of(cols: int) -> int:
    """The GPTQ group for an input width: the largest of GROUPS dividing it."""
    for g in GROUPS:
        if cols % g == 0:
            return g
    raise SystemExit(f"KFACR_FAIL input width {cols} is not a multiple of 32")


def native(qtype: str):
    """The encoder/decoder module of ``qtype`` (a libggml type needs ``--llama-cpp`` to have been given)."""
    if qtype in ("IQ4_XS", "IQ4_NL"):
        from . import iq4 as m
    elif qtype == "Q8_0":
        from . import q8 as m
    elif qtype in ("IQ3_XXS", "IQ3_S"):
        from . import iq3 as m
    elif qtype in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
        from . import iq2 as m
    elif qtype in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1"):
        from . import kquant as m
    elif qtype in TERNARY_TYPES:
        return TernaryNative
    elif qtype in GRID_TYPES:
        return GridNative
    elif qtype in GGML_TYPES:
        if _GGML["mod"] is None:
            raise ValueError(f"{qtype} is encoded by libggml: pass --llama-cpp <llama.cpp tree with "
                             "build/bin/libggml-base.so>")
        return _GGML["mod"]
    else:
        raise ValueError(f"{qtype}: not a supported type ({', '.join(QTYPES)})")
    return m


def layer_qtypes(qtype: str, ref: Gguf | None, layers: list[int], stems: list[str] | None = None) -> dict:
    """The type each (layer, stem) is rounded to: ``--qtype`` for all, or with ``auto`` the ``--ref`` tensor's own.

    A single named type only makes sense for one stem (the gate_up); several stems need ``auto`` -- except a ternary
    type, which is one type for every routed stem (the student layout is checked per tensor).
    """
    stems = stems or [STEM]
    if qtype in FOLDED_TYPES:  # one ternary type for every stem; --ternary-layout confirms each tensor is ternary
        return {(j, st): qtype for j in layers for st in stems}
    if qtype != AUTO:
        if stems != [STEM]:
            raise SystemExit("KFACR_FAIL rounding more than the gate_up needs --qtype auto (each tensor's --ref type)")
        return {(j, STEM): qtype for j in layers}
    if ref is None:
        raise SystemExit("KFACR_FAIL --qtype auto needs --ref (the layout whose per-layer types are followed)")
    out = {}
    for j in layers:
        for stem in stems:
            if f"blk.{j}.{stem}.weight" not in ref.t and stem in ATTN_STEMS:
                continue  # linear vs full attention: the other kind's stems are absent from this layer
            t = ref.t[f"blk.{j}.{stem}.weight"].tensor_type.name
            if t not in QTYPES:
                raise SystemExit(f"KFACR_FAIL --ref layer {j} {stem} is {t}: not a type this rounder encodes "
                                 f"({QTYPES})")
            out[(j, stem)] = t
    return out


def load_imatrix(path: str, layers: list[int], stems: list[str] | None = None) -> dict:
    """E[x²] per expert and input column [E, C] of each (layer, stem) (1 where an expert saw no token; dense: E=1)."""
    import gguf

    r = gguf.GGUFReader(path)
    t = {x.name: x for x in r.tensors}
    out = {}
    for j in layers:
        for stem in stems or [STEM]:
            name = SPLIT_OF.get(stem, (stem,))[0]  # a split half reads its merged tensor's entry (one shared input)
            if f"blk.{j}.{name}.weight.counts" not in t:
                name = stem  # a GGUF converted with the split names (Qwen3.5-MoE): the half has its own entry
            if f"blk.{j}.{name}.weight.counts" not in t and stem in ATTN_STEMS:
                continue
            c = np.asarray(t[f"blk.{j}.{name}.weight.counts"].data, dtype=np.float64).reshape(-1, 1)  # [E, 1]
            s = np.asarray(t[f"blk.{j}.{name}.weight.in_sum2"].data, dtype=np.float64).reshape(c.shape[0], -1)
            m = s / np.maximum(c, 1.0)  # [E, C]; the dense tensors have E = 1
            m[(c == 0)[:, 0]] = 1.0
            out[(j, stem)] = torch.from_numpy(m.astype(np.float32))
    return out


def factors_of(path: Path, device, stems: list[str] | None = None) -> dict:
    """The A [E, C, C] and G ([E, R, R] or diagonal [E, R]) of each stem (fp32, scale applied) on ``device``.

    Dense tensors come back with an expert axis of 1; ``n`` [E] are the routed experts' token counts, ``dense_n``
    the positions the dense factors sum over; ``meta`` the layer meta.
    """
    f = torch.load(path, map_location="cpu", weights_only=False)
    out = {"n": f["n"].double(), "meta": f["meta"], "dense_n": f.get("dense_n"), "attn_n": f.get("attn_n")}
    for stem in stems or [STEM]:
        for k in STEMS[stem][:2]:
            if k in out:
                continue
            if k not in f:
                raise SystemExit(f"KFACR_FAIL {path.name} has no {k} (collect with omk_qad.kfac --dense for the "
                                 f"dense MLP, --groups attn for the attention; the routed down needs dn_A)")
            t = f[k].to(device).float()
            s = f[k + "_scale"].to(device).float()
            if STEMS[stem][2]:  # routed: scale per expert, G may be diagonal [E, R]
                out[k] = t * s.view(-1, *([1] * (t.dim() - 1)))
            else:
                out[k] = t[None] * s
    return out


class HfWeights:
    """The HF checkpoint the factors were collected on (its safetensors index), one tensor at a time."""

    def __init__(self, model_dir: str):
        """Index ``model_dir``'s safetensors shards."""
        self.dir = Path(model_dir)
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            self.map = json.loads(idx.read_text())["weight_map"]
        else:
            from safetensors import safe_open

            with safe_open(str(self.dir / "model.safetensors"), "pt") as fh:
                self.map = dict.fromkeys(fh.keys(), "model.safetensors")

    def get(self, layer: int, name: str) -> torch.Tensor:
        """float32 ``…layers.<layer>.<name>.weight`` (the text model's: a vision tower's layers are skipped)."""
        from safetensors import safe_open

        suf = f"layers.{layer}.{name}.weight"
        keys = [k for k in self.map
                if k.endswith(suf) and (k == suf or k[: -len(suf)].endswith(".")) and "visual" not in k]
        if len(keys) != 1:
            raise SystemExit(f"KFACR_FAIL {self.dir}: {len(keys)} tensors end in {suf}: {keys[:4]}")
        with safe_open(str(self.dir / self.map[keys[0]]), "pt") as fh:
            return fh.get_tensor(keys[0]).float()


def hf_perm(w_gguf: torch.Tensor, w_hf: torch.Tensor) -> torch.Tensor:
    """Idx [R] with ``w_gguf[i] == w_hf[idx[i]]`` bit for bit: the row permutation llama.cpp's converter applied.

    The BF16 GGUF holds the very bf16 values of the checkpoint, so every row has exactly one exact match; anything
    else (a missing row, two GGUF rows on one HF row) is refused rather than guessed.
    """
    if w_gguf.shape != w_hf.shape:
        raise SystemExit(f"KFACR_FAIL hf_perm: GGUF {tuple(w_gguf.shape)} vs HF {tuple(w_hf.shape)}")
    g = w_gguf.contiguous().numpy().view(np.uint8).reshape(w_gguf.shape[0], -1)
    h = w_hf.contiguous().numpy().view(np.uint8).reshape(w_hf.shape[0], -1)
    pos = {h[i].tobytes(): i for i in range(h.shape[0])}
    if len(pos) != h.shape[0]:
        raise SystemExit("KFACR_FAIL hf_perm: the HF tensor has duplicate rows (permutation ambiguous)")
    idx = [pos.get(g[i].tobytes(), -1) for i in range(g.shape[0])]
    if min(idx) < 0 or len(set(idx)) != len(idx):
        raise SystemExit(f"KFACR_FAIL hf_perm: {sum(i < 0 for i in idx)} GGUF rows have no exact HF match")
    return torch.tensor(idx, dtype=torch.long)


_PERM: dict = {}  # (id(hf), layer, merged stem) -> idx: both halves of a split tensor share one match


def to_gguf_order(stem: str, w0: torch.Tensor, hf: HfWeights, layer: int, a: torch.Tensor, g: torch.Tensor,
                  rows: slice | None = None):
    """The attention factors of ``stem`` (HF order) reordered to the GGUF tensor ``w0`` [R, C]: (A, G, moved).

    ``stem`` is a merged / unsplit GGUF stem and ``w0`` its whole tensor; ``rows`` selects a split half's rows (its G
    is then the matching block of the fused G).
    """
    axis, parts = HF_SOURCES[stem]
    key = (id(hf), layer, stem)
    if key not in _PERM:
        w_hf = torch.cat([hf.get(layer, p) for p in parts], 0)
        if len(_PERM) > 8:
            _PERM.clear()
        # the output projection: its INPUT columns (value heads) are the reordered axis
        _PERM[key] = hf_perm(w0, w_hf) if axis == "rows" else hf_perm(w0.T, w_hf.T)
    idx = _PERM[key]
    if axis == "rows":
        start = rows.start if rows is not None else 0
        if rows is not None:
            idx = idx[rows]
        moved = int((idx != torch.arange(start, start + len(idx))).sum())
        idx = idx.to(g.device)
        return a, g[idx][:, idx], moved
    if rows is not None:
        raise SystemExit(f"KFACR_FAIL {stem}: a column-permuted stem has no split halves")
    moved = int((idx != torch.arange(len(idx))).sum())
    idx = idx.to(a.device)
    return a[idx][:, idx], g, moved


def encode_decode(qtype: str, x: torch.Tensor, imp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Payload uint8 [R, cols/block, nbytes] and dequantised float32 [R, cols] of ``x`` [R, cols], cols % block == 0."""
    m = native(qtype)
    p = m.encode(qtype, x.contiguous(), imp)
    return p, m.decode(qtype, p, x.shape[0], x.shape[1])


def rtn_expert(w0: torch.Tensor, imp: torch.Tensor, qtype: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """llama-quantize's rounding of one expert: payload, Q, and the latent that encodes to it (W0 itself)."""
    p, q = encode_decode(qtype, w0, imp)
    return p, q, w0


def gptq_expert(w0: torch.Tensor, a: torch.Tensor, imp: torch.Tensor, qtype: str, damp: float, latent_dtype=None,
                group: int = BLOCK):
    """GPTQ with the encoder's 256-column block as the group: payload, Q, and the error-fed latent W_adj.

    ``a`` is the per-token input second moment E[x xᵀ] [C, C] (the GPTQ Hessian up to a factor). Columns the data
    never excites (zero diagonal) get a unit diagonal and keep their weights. The latent returned is the weight each
    block was quantised from (W0 plus the folded errors of the earlier blocks): encoding it block by block gives
    exactly this payload, so it is the start point of the STE refinement.

    ``latent_dtype`` (e.g. torch.float16): every block is rounded to that storage type BEFORE it is encoded, and
    the fed-back error is taken against the rounded block, so the returned latent is exactly representable in that
    dtype and a trainer storing it so (omk_qad.train --latent-dtype fp16 --init-latents) re-encodes to this very
    payload. Without it the fp16 copy of an fp32-encoded W_adj flips ~0.3 % of the IQ2_XXS bytes (bm-892).
    """
    rows, cols = w0.shape
    u, floored = inverse_cholesky(a, damp)
    w = w0.clone()
    adj = w0.clone()
    pay = []
    for s0 in range(0, cols, group):
        s1 = s0 + group
        blk = w[:, s0:s1] if latent_dtype is None else w[:, s0:s1].to(latent_dtype).float()
        adj[:, s0:s1] = blk
        p, q = encode_decode(qtype, blk, imp[s0:s1])
        pay.append(p)
        if s1 < cols:
            err = torch.linalg.solve_triangular(u[s0:s1, s0:s1], blk - q, upper=True, left=False)
            w[:, s1:].addmm_(err, u[s0:s1, s1:], alpha=-1.0)
        w[:, s0:s1] = q
    return torch.cat(pay, 1), w, adj, floored


def inverse_cholesky(a: torch.Tensor, damp: float, floor: float = 1e-6) -> tuple[torch.Tensor, int]:
    """U (float32) with Uᵀ U = (A + damp·mean(diag A)·I)⁻¹, and the number of eigenvalues that had to be floored.

    The factors are stored in fp16 (per-expert scale), and Gemma's hidden states have a few huge dimensions, so the
    fp16 rounding of the large entries leaves A indefinite by ~1e-3 of its top eigenvalue: a plain Cholesky fails
    (layer 0, leading minor 922). A is symmetrised and its eigenvalues floored at ``floor``·λ_max before the damping.
    Columns the data never excites (zero diagonal) get a unit diagonal and keep their weights.
    """
    h = a.double()
    h = 0.5 * (h + h.T)
    d = h.diagonal().clone()
    dead = d == 0
    if dead.any():
        h = h.clone()
        h.diagonal()[dead] = 1.0
        d[dead] = 1.0
    ev, vec = torch.linalg.eigh(h)
    lo = floor * ev[-1].clamp_min(1e-300)
    floored = int((ev < lo).sum())
    if floored:
        h = (vec * ev.clamp_min(lo)) @ vec.T
        h = 0.5 * (h + h.T)
    h.diagonal().add_(damp * d.mean())
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    return torch.linalg.cholesky(hinv, upper=True).float(), floored


def loss_terms(delta: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> tuple[float, float, float]:
    """tr(Δ A Δᵀ G), Σ Δ² G_ii A_jj, Σ Δ² of one expert (float64 Python floats)."""
    full, dg, sq = quad(delta[None], a[None], g[None])
    return full.double().item(), dg.double().item(), sq.double().item()


def ste_refine(latent: torch.Tensor, w0: torch.Tensor, a: torch.Tensor, g: torch.Tensor, imp: torch.Tensor,
               qtype: str, steps: int, lr: float):
    """Straight-through descent of ½ tr(Δ A Δᵀ G) on the latent; returns the best (payload, Q, loss, step, latent).

    The latent returned encodes to the payload returned (it is the iterate that produced it).
    """
    p, q = encode_decode(qtype, latent, imp)
    best = (p, q, loss_terms(q - w0, a, g)[0], 0, latent.clone())
    rms_q = (q - w0).square().mean().sqrt().clamp_min(1e-12)  # the quantisation error scale sets the step
    x = latent.clone()
    for it in range(1, steps + 1):
        delta = q - w0
        grad = (g @ delta if g.dim() == 2 else g[:, None] * delta) @ a  # ∂/∂Q of ½ tr(Δ A Δᵀ G) (G full or diagonal)
        x.add_(grad, alpha=-(lr * rms_q / grad.square().mean().sqrt().clamp_min(1e-30)).item())
        p, q = encode_decode(qtype, x, imp)
        full = loss_terms(q - w0, a, g)[0]
        if full < best[2]:
            best = (p, q, full, it, x.clone())
    return best


class HfExperts(HfWeights):
    """``--base-hf``: a Qwen MoE's routed expert tensors from the HF checkpoint, in GGUF row order (bm-926 v2)."""

    def key(self, layer: int, name: str) -> str:
        """The one name ``…layers.<layer>.mlp.experts.<name>`` of the text model (no vision tower, no MTP head)."""
        suf = f"layers.{layer}.mlp.experts.{name}"
        keys = [k for k in self.map if k.endswith(suf) and k[: -len(suf)].endswith(".") and "visual" not in k
                and "mtp" not in k[: -len(suf)]]
        if len(keys) != 1:
            raise SystemExit(f"KFACR_FAIL {self.dir}: {len(keys)} tensors end in {suf}: {keys[:4]}")
        return keys[0]

    def get_fused(self, layer: int, name: str) -> torch.Tensor:
        """float32 ``…layers.<layer>.mlp.experts.<name>`` (a parameter without ``.weight``)."""
        from safetensors import safe_open

        k = self.key(layer, name)
        with safe_open(str(self.dir / self.map[k]), "pt") as fh:
            return fh.get_tensor(k).float()

    def dequant(self, layer: int, stem: str) -> np.ndarray:
        """[E, R, C] float32 of ``blk.<layer>.<stem>`` for the three routed stems."""
        if stem == "ffn_down_exps":
            return self.get_fused(layer, "down_proj").numpy()
        if stem not in ("ffn_gate_exps", "ffn_up_exps"):
            raise SystemExit(f"KFACR_FAIL --base-hf holds only the routed experts, not {stem} (use --base)")
        gu = self.get_fused(layer, "gate_up_proj")
        half = gu.shape[1] // 2
        return (gu[:, :half] if stem == "ffn_gate_exps" else gu[:, half:]).contiguous().numpy()

    @property
    def t(self) -> dict:
        """No merged GGUF names: merged_rows reads every routed stem through :meth:`dequant`."""
        return {}


class CkptExperts(HfExperts):
    """``--base-ckpt``: the routed experts of an ``omk_qad.train`` checkpoint (its latents) instead of the HF weights.

    bm-926 progressive test: a student trained on a wider grid (``--grid-levels``) or another type is re-rounded to
    ternary from what it learned. A model-basis latent is read as it is; a folded (Hadamard) latent is unfolded back to
    the model basis, which needs the checkpoint's own layout to be ``--ternary-layout`` (same block, same signs: the
    rounding folds it again). The checkpoint is memory-mapped, so only the experts read are paged in.
    """

    def __init__(self, path: str, ternary_layout: str = ""):
        """Map ``path`` (``last.pt`` / ``final.pt`` / ``ckpt_stepN.pt``)."""
        self.dir = Path(path)
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        self.lat, self.step = ck["latents"], ck.get("step")
        self.map = dict.fromkeys(self.lat, path)
        self.folded = {k: b for k, b in ck.get("folded", {}).items() if ".experts." in k}
        if self.folded:
            mine = (ck.get("args") or {}).get("layout", "")
            if not ternary_layout or not mine or Path(mine).resolve() != Path(ternary_layout).resolve():
                raise SystemExit(f"KFACR_FAIL {path}: its expert latents are folded in the basis of layout {mine!r}; "
                                 f"--ternary-layout must be that file (given {ternary_layout!r})")
        print(f"KFACR_BASE_CKPT {path}: step {self.step}, {len(self.lat)} latents, "
              f"{len(self.folded)} expert latents folded (unfolded to the model basis here)", flush=True)

    def get_fused(self, layer: int, name: str) -> torch.Tensor:
        """float32 model-basis copy of the checkpoint's latent ``…layers.<layer>.mlp.experts.<name>``."""
        k = self.key(layer, name)
        t = self.lat[k].float().clone()
        if k in self.folded:  # the layout's signs are installed by ternary_setup before any layer is read
            from .ternary import HadamardBasis

            cols = t.shape[-1]
            t = HadamardBasis(cols, "cpu", block=self.folded[k]).unfold(t.reshape(-1, cols)).reshape(t.shape)
        return t


def merged_rows(base: Gguf, layer: int, stem: str) -> np.ndarray:
    """``base``'s dequantised ``blk.<layer>.<stem>``.

    A merged stem the file stores as its split halves (a GGUF converted with the split names, e.g. the Qwen3.5-MoE
    releases) is rebuilt as the halves' rows, first half first (bm-909).
    """
    if isinstance(base, HfExperts) or f"blk.{layer}.{stem}.weight" in base.t or stem not in SPLIT_HALVES:
        return base.dequant(layer, stem)
    return np.concatenate([base.dequant(layer, h) for h in SPLIT_HALVES[stem]], axis=0)


def ref_payload(ref: Gguf, layer: int, qtype: str, stem: str = STEM) -> np.ndarray:
    """The ``--ref`` GGUF's payload of ``blk.<layer>.<stem>`` as flat uint8 (its type must be ``qtype``)."""
    t = ref.t[f"blk.{layer}.{stem}.weight"]
    if t.tensor_type.name != qtype:
        raise SystemExit(f"KFACR_FAIL --ref layer {layer} {stem} is {t.tensor_type.name}, not {qtype}")
    return np.asarray(t.data).reshape(-1).view(np.uint8)


_OUT: dict = {}  # out_path -> (GGUFReader "r+", tensors by name): opened ONCE per run (see write_payload)


def _out_writer(out_path: str):
    """The output GGUF's writable reader, opened once and kept for the run.

    gguf.GGUFReader(out, "r+") takes ~17 s on a tier-sized file (it builds a view of every KV field and tensor,
    the 262k-token vocab included) and r.data.flush() msyncs the whole mapping. Re-opening it for each of the
    5 tensors x 30 layers a tier writes cost ~42 min of the 67 min Q6_K tier of 2026-11-19 (probe
    scripts/omk_encoder_probes/kfac_write_payload_probe.py: open 16.5 s, write 0.02 s, flush 0.01-10 s).
    """
    if out_path not in _OUT:
        import gguf

        r = gguf.GGUFReader(out_path, "r+")
        _OUT[out_path] = (r, {x.name: x for x in r.tensors})
    return _OUT[out_path]


def write_payload(out_path: str, layer: int, payload: np.ndarray, stem: str = STEM) -> None:
    """Replace ``blk.<layer>.<stem>.weight`` in the (already copied) output GGUF, in place (no flush: see
    ``flush_payloads``).
    """  # noqa: D205
    r, tensors = _out_writer(out_path)
    t = tensors[f"blk.{layer}.{stem}.weight"]
    view = np.asarray(t.data).reshape(-1).view(np.uint8)
    if view.size != payload.size:
        raise SystemExit(f"KFACR_FAIL layer {layer}: payload {payload.size} bytes, GGUF tensor {view.size}")
    view[:] = payload


def flush_payloads(out_path: str, close: bool = False) -> None:
    """Msync the output GGUF's written pages (once per layer); ``close`` drops the mapping at the end of the run."""
    if out_path in _OUT:
        r, _ = _OUT[out_path]
        r.data.flush()
        if close:
            del _OUT[out_path]
            del r


CACHE_VERSION = 1  # bump when the rounding of a tensor changes (method, encoder, factor use): old entries stop matching


def _file_id(path: str, full_hash: bool = False) -> str:
    """Identity of an input file: sha256 of its bytes (small files) or path + size + mtime (the 88 GB factor dirs)."""
    p = Path(path)
    if full_hash:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        return h.hexdigest()
    st = p.stat()
    return f"{p.resolve()}:{st.st_size}:{int(st.st_mtime)}"


def cache_scope(a, fdir: Path) -> tuple[str, dict]:
    """Hash of everything a tensor's rounding depends on except (layer, stem, type): factors, W0, imatrix, method knobs.

    Each layer's factors are collected once at W0 and every tensor is rounded against its own factors only (no layer
    sees another layer's quantized output), so the payload of (layer, stem, type) is the same in every ladder tier that
    carries that tensor at that type: a tier re-uses what an earlier tier already rounded (owner 2026-12-05 10:21).
    """
    ident = {"v": CACHE_VERSION, "factors_meta": _file_id(str(fdir / "meta.json"), True),
             "factors_dir": str(fdir.resolve()),
             "base": _file_id(a.base) if a.base else (_file_id(a.base_ckpt) if a.base_ckpt else str(a.base_hf)),
             "imatrix": _file_id(a.imatrix, True), "method": a.method, "damp": a.damp,
             "ste": a.ste, "lr": a.lr, "llama_cpp": str(a.llama_cpp)}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16], ident


def cache_get(cdir: Path | None, j: int, stem: str, qt: str, fdir: Path):
    """(payload, out_j, acc) of a cached (layer, stem, type), or None. The layer's factor file must be unchanged."""
    if cdir is None:
        return None
    meta = cdir / f"L{j:02d}.{stem}.{qt}.json"
    if not meta.exists():
        return None
    m = json.loads(meta.read_text())
    if m.get("factor_file") != _file_id(str(fdir / f"layer_{j:02d}.pt")):
        return None
    payload = np.load(cdir / f"L{j:02d}.{stem}.{qt}.npy")
    if hashlib.sha256(payload.tobytes()).hexdigest() != m["payload_sha256"]:
        raise SystemExit(f"KFACR_FAIL cache entry L{j:02d}.{stem}.{qt} is corrupt (payload sha256 mismatch)")
    return payload, m["out_j"], m["acc"]


def cache_put(cdir: Path | None, j: int, stem: str, qt: str, fdir: Path, payload: np.ndarray, out_j: dict,
              acc: dict) -> None:
    """Store a rounded (layer, stem, type): payload .npy first, then the .json that makes it visible (atomic)."""
    if cdir is None:
        return
    key = f"L{j:02d}.{stem}.{qt}"  # explicit names: Path.with_suffix would eat ".{qt}" as an extension
    tmp = cdir / f"{key}.tmp.npy"
    np.save(tmp, payload)
    os.replace(tmp, cdir / f"{key}.npy")
    m = {"factor_file": _file_id(str(fdir / f"layer_{j:02d}.pt")),
         "payload_sha256": hashlib.sha256(payload.tobytes()).hexdigest(), "out_j": out_j, "acc": acc}
    tj = cdir / f"{key}.tmp.json"
    tj.write_text(json.dumps(m))
    os.replace(tj, cdir / f"{key}.json")


def ternary_setup(a) -> dict:
    """The folded basis of a ternary rounding: the student layout's block and signs, the folded importance."""
    from .imatrix import mean_sq
    from .imatrix import set_convention as _conv
    from .ternary import install_layout_signs, sign_basis_tag

    if not a.ternary_layout:
        raise SystemExit("KFACR_FAIL a ternary --qtype needs --ternary-layout (the student's layout .pt)")
    if a.method == "gptq" and not a.save_latents and not a.report:
        raise SystemExit("KFACR_FAIL a ternary rounding writes nothing without --save-latents or --report")
    _TERN["method"] = a.ternary_method
    layout = torch.load(a.ternary_layout, weights_only=False)
    install_layout_signs(layout, lambda m: print(m, flush=True))
    msq = {}
    if a.imatrix_folded:
        rec = torch.load(a.imatrix_folded, map_location="cpu", weights_only=False)
        if rec.get("basis") != sign_basis_tag():
            raise SystemExit(f"KFACR_FAIL {a.imatrix_folded}: folded in basis {rec.get('basis')!r}, the layout folds "
                             f"with {sign_basis_tag()!r}")
        for n, e in rec["entries"].items():
            if e["block"] != layout["hadamard_block"]:
                raise SystemExit(f"KFACR_FAIL {a.imatrix_folded}: {n} block {e['block']} != layout "
                                 f"{layout['hadamard_block']}")
            msq[n] = mean_sq(e)
        _conv("msq")  # the trainer's convention for the folded statistic (identity imatrix_convention)
    print(f"KFACR_TERNARY method {a.ternary_method} block {layout['hadamard_block']} basis {sign_basis_tag()} "
          f"importance {'folded imatrix ' + a.imatrix_folded if msq else 'diag of the folded A'}", flush=True)
    return {"layout": layout, "block": layout["hadamard_block"], "msq": msq, "bases": {}}


def ternary_expert_inputs(tern: dict, j: int, stem: str, e: int, w0: torch.Tensor, a_e: torch.Tensor):
    """(W0, A, importance) of expert ``e`` in the folded basis of the student layout (columns in GGUF order)."""
    from .imatrix import importance_for
    from .ternary import HadamardBasis

    t = tern["layout"]["targets"].get(f"blk.{j}.{stem}.weight")
    if t is None or t["colperm"] is not None:
        raise SystemExit(f"KFACR_FAIL blk.{j}.{stem}: not a ternary layout target without a column permutation")
    if t["type"] not in TERNARY_TYPES:
        raise SystemExit(f"KFACR_FAIL blk.{j}.{stem} is {t['type']} in --ternary-layout, not ternary")
    cols = w0.shape[1]
    basis = tern["bases"].get(cols)
    if basis is None:
        basis = tern["bases"][cols] = HadamardBasis(cols, w0.device, block=tern["block"])
    a_f = fold_factor(a_e.float(), basis)
    m = tern["msq"].get(t["src"])
    if m is not None:
        imp = importance_for(t["type"], m[e if m.shape[0] > 1 else 0].to(w0.device))
    else:
        imp = a_f.diagonal().clamp_min(0).contiguous()
    return basis.fold(w0), a_f, imp


def parse_layers(spec: str, avail: list[int]) -> list[int]:
    """``all`` or ``0,3,15-17`` → the layers to process, restricted to those with a factor file."""
    if spec == "all":
        return avail
    keep = {j for part in spec.split(",") for j in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}
    return [j for j in avail if j in keep]


def main(argv=None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--factors", required=True)
    ap.add_argument("--base", default="", help="BF16 GGUF the factors were collected on (W0)")
    ap.add_argument("--base-hf", default="", help="instead of --base for the routed experts of a Qwen MoE "
                    "(ffn_gate/up/down_exps): W0 read from the HF checkpoint's fused gate_up_proj / down_proj (the "
                    "GGUF expert tensors are their rows in the same order)")
    ap.add_argument("--base-ckpt", default="", help="instead of --base-hf: the routed experts of an omk_qad.train "
                    "checkpoint (model-basis latents, or folded ones in --ternary-layout's basis, e.g. a --grid-levels "
                    "student) are the weights rounded; the factors stay the ones collected on --factors' model "
                    "(bm-926 progressive test)")
    ap.add_argument("--imatrix", required=True, help="llama.cpp imatrix GGUF the PTQ used (E[x²] per expert column)")
    ap.add_argument("--qtype", required=True, choices=(*QTYPES, AUTO),
                    help="gate_up type for every layer, or 'auto' = the type each layer carries in --ref (a ladder "
                         "tier whose rules mix types per layer)")
    ap.add_argument("--llama-cpp", help="llama.cpp tree whose build/bin/libggml-base.so encodes the IQ1/IQ2, K-quant "
                                        "and legacy types (llama-quantize's own encoder; required for them)")
    ap.add_argument("--ref", help="llama-quantize PTQ GGUF of the target layout (byte check + the output's template)")
    ap.add_argument("--out", help="output GGUF: a copy of --ref with the gate_up payloads replaced (never overwritten)")
    ap.add_argument("--report", help="JSON report path")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--stems", default="gate_up", choices=sorted(STEM_SETS),
                    help="which MLP tensors are rounded: gate_up (routed gate_up only, the default), routed (+ the "
                         "routed down, needs dn_A in the factors), all (+ the dense gate/up/down, needs --dense "
                         "factors); more than gate_up needs --qtype auto")
    ap.add_argument("--skip-stems", default="", help="comma list of stems of --stems NOT to round (bm-934: the "
                    "tensors a recipe protects at a llama type, e.g. ffn_down,attn_v,attn_output)")
    ap.add_argument("--method", default="gptq", choices=METHODS)
    ap.add_argument("--damp", type=float, default=0.01, help="GPTQ damping, fraction of mean diag(A)")
    ap.add_argument("--ste", type=int, default=0, help="STE refinement steps after the method (0 = none)")
    ap.add_argument("--polish", type=int, default=0, help="ternary: exact local search after the method / STE / "
                    "--score-latents (omk_qad.kfac_polish: every sign flip, count-keeping swap and fp16 scale step of "
                    "each 128-group tested on the exact quadratic, applied until none improves): max sweeps, 0 = off")
    ap.add_argument("--polish-batch", type=int, default=192, help="--polish on CUDA: experts searched together by the "
                    "batched kernels (omk_qad.kfac_polish_cuda); 0 = the per-expert torch search")
    ap.add_argument("--polish-cand", type=int, default=512, help="batched --polish: candidates per expert per sweep "
                    "(the exact interaction matrix is [experts, cand, cand])")
    ap.add_argument("--polish-free-count", action="store_true", help="--polish also searches each group's trit COUNT "
                    "(DROP a non-zero / ADD a ±1: kfac_polish free_count); needs --ternary-method opt, the ternarizer "
                    "that serves a latent of any count (bm-935 2027-01-02)")
    ap.add_argument("--interior-from", default="", help="with --score-latents + --save-latents: save each seed "
                    "with its trits and scales unchanged but every weight at its continuous position from these "
                    "latents (ternary.interior_latent; e.g. the K-FAC W_adj seeds the trits were searched from) "
                    "instead of the cell centre 0 / ±d, where no QAD step can move a trit (bm-935 2027-01-02)")
    ap.add_argument("--interior-margin", type=float, default=0.05, help="--interior-from: a weight the "
                    "position latent puts on the other side of the seed's trit sits this fraction of d inside the "
                    "boundary")
    ap.add_argument("--polish-tol", type=float, default=1e-6, help="--polish stops (certified) when no single move "
                    "lowers the expert's loss by more than this fraction of it")
    ap.add_argument("--lr", type=float, default=0.2, help="STE step as a fraction of the quantisation-error RMS")
    ap.add_argument("--experts", type=int, default=0, help="only the first N experts of each layer (smoke)")
    ap.add_argument("--save-latents", default="", help="directory for the per-layer error-fed latents W_adj (fp16 "
                    "[E, R, C] in GGUF tensor order, layer_NN.pt): the weight each block was encoded from, so "
                    "re-encoding it block by block reproduces the payload -- the seed of a QAD that starts at this "
                    "rounding instead of W0 (bm-892)")
    ap.add_argument("--ternary-layout", default="", help="PTQ1_0 / PQ2_0: the ternary student's layout (.pt): its "
                    "Hadamard block and sign table define the folded basis the rounding works in and the latents "
                    "are saved in (bm-926 v2)")
    ap.add_argument("--imatrix-folded", default="", help="PTQ1_0 / PQ2_0: the trainer's imatrix.folded.pt (the "
                    "ternary scales' importance, so rtn == the student's step-0 weight); unset: diag of the folded A")
    ap.add_argument("--ternary-method", default="top:86", help="PTQ1_0 / PQ2_0 ternarizer (the trainer's)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--score-latents", default="", help="no rounding: every expert's payload is the re-encoding of the "
                    "seed in this --save-latents dir (what train.seed_latents serves), scored as `final` under "
                    "--factors (and --score-factors). bm-926: the current seeds under the student's sequential A")
    ap.add_argument("--score-factors", default="", help="a second factor dir (same layers, same rows): every expert's "
                    "rtn and final rounding is also scored under ITS A and G (report ``under``, KFACR_UNDER lines). "
                    "bm-926: seeds rounded on the student's sequential A, scored under the BF16 factors, and back")
    ap.add_argument("--cache", default="", help="directory of rounded (layer, stem, type) payloads shared by the "
                    "tiers of a ladder: a tensor already rounded at this type with the same factors / W0 / imatrix / "
                    "method is re-used instead of re-rounded (scoped by a hash of those inputs; not with "
                    "--save-latents / --experts)")
    ap.add_argument("--control", default="", help="run-control file (run | pause | drain, or SIGUSR2 / SIGUSR1 / "
                    "SIGTERM): checked between layers. With --out the work goes to OUT.partial plus a per-layer "
                    "progress file OUT.partial.json, so a drained or killed run relaunched with the same command "
                    "resumes at the first unfinished layer; OUT appears only when every layer is done")
    a = ap.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(a.device)
    if a.llama_cpp:
        _GGML["mod"] = GgmlNative(a.llama_cpp)
        from . import kquant

        kquant.set_llama_cpp(a.llama_cpp)  # its CPU path (never taken on cuda) and the oracle use the same tree
    fdir = Path(a.factors)
    avail = sorted(int(p.stem.split("_")[1]) for p in fdir.glob("layer_*.pt"))
    layers = parse_layers(a.layers, avail)
    if not layers:
        raise SystemExit(f"KFACR_FAIL no layers in {fdir} match {a.layers}")
    if sum(map(bool, (a.base, a.base_hf, a.base_ckpt))) != 1:
        raise SystemExit("KFACR_FAIL give exactly one of --base (GGUF) / --base-hf (HF checkpoint) / --base-ckpt "
                         "(omk_qad.train checkpoint)")
    if a.base:
        base = Gguf(a.base)
    elif a.base_ckpt:
        base = CkptExperts(a.base_ckpt, a.ternary_layout)
    else:
        base = HfExperts(a.base_hf)
    ref = Gguf(a.ref) if a.ref else None
    stems = STEM_SETS[a.stems]
    skip = [x for x in getattr(a, "skip_stems", "").split(",") if x]  # bm-934 recipes: protected stems are not
    if sorted(set(skip) - set(stems)):  # rounded here (their layout type is a llama type, frozen in the QAD)
        raise SystemExit(f"KFACR_FAIL --skip-stems {sorted(set(skip) - set(stems))} not in --stems {a.stems}")
    stems = [st for st in stems if st not in skip]
    qtypes = layer_qtypes(a.qtype, ref, layers, stems)
    for qt in sorted(set(qtypes.values())):
        native(qt)  # fail early on an unsupported type (or a libggml type without --llama-cpp)
    tern = None  # bm-926 v2: {layout, block, msq by HF param} when any stem is rounded to a ternary type
    if set(qtypes.values()) & set(FOLDED_TYPES):
        tern = ternary_setup(a)
        # bm-934 (dense hybrid Qwen3.5): only the (layer, stem) pairs the student layout holds as ternary targets
        # without a column permutation (linear vs full attention per layer; ssm_out is column-permuted: not seeded)
        tt = tern["layout"]["targets"]
        def plain(j: int, st: str) -> bool:
            t = tt.get(f"blk.{j}.{st}.weight")
            return t is not None and t["colperm"] is None and t["type"] in TERNARY_TYPES

        skipped = sorted(f"{j}.{st}" for (j, st) in qtypes if not plain(j, st))
        qtypes = {k: v for k, v in qtypes.items() if plain(*k)}
        if skipped:
            print(f"KFACR_TERNARY_SKIP {len(skipped)} (layer.stem) not plain ternary targets of the layout, e.g. "
                  f"{skipped[:6]}", flush=True)
    if a.out and set(qtypes.values()) & set(FOLDED_TYPES):
        raise SystemExit("KFACR_FAIL a ternary rounding is a trainer seed (--save-latents), not a GGUF payload swap")
    if a.out:
        if not a.ref:
            raise SystemExit("KFACR_FAIL --out needs --ref (the GGUF whose MLP payloads are replaced)")
        if Path(a.out).exists():
            raise SystemExit(f"KFACR_FAIL {a.out} exists (never overwritten)")
        if a.experts:
            raise SystemExit("KFACR_FAIL --experts is a smoke option; no --out with it")
    imat = load_imatrix(a.imatrix, layers, stems)
    cdir = None
    if a.cache:
        if a.save_latents or a.experts or a.score_latents:
            raise SystemExit("KFACR_FAIL --cache cannot be combined with --save-latents, --score-latents or --experts")
        scope, scope_ident = cache_scope(a, fdir)
        cdir = Path(a.cache) / scope
        cdir.mkdir(parents=True, exist_ok=True)
        if not (cdir / "scope.json").exists():
            (cdir / "scope.json").write_text(json.dumps(scope_ident, indent=1))
        print(f"KFACR_CACHE {cdir} ({len(list(cdir.glob('L*.json')))} entries)", flush=True)
    n_hit = 0
    hfw = None
    if any(st in ATTN_STEMS for st in stems):
        hfw = HfWeights(json.loads((fdir / "meta.json").read_text())["args"]["model"])
    meta0 = torch.load(fdir / f"layer_{layers[0]:02d}.pt", map_location="cpu", weights_only=False)["meta"]
    n_scored = float(meta0["scored"])
    sdir = Path(a.score_factors) if a.score_factors else None
    if a.interior_from and (not a.score_latents or not a.save_latents or a.polish or a.out
                            or not a.ternary_method.startswith("top:")):
        raise SystemExit("KFACR_REFUSED --interior-from re-stores --score-latents seeds: needs --save-latents and "
                         "--ternary-method top:K, no --polish / --out")
    if a.score_latents and (a.save_latents or a.out) and not a.polish and not a.interior_from:
        raise SystemExit("KFACR_REFUSED --score-latents scores existing seeds: no --save-latents / --out")
    if a.polish_free_count and (not a.polish or a.ternary_method != "opt"):
        raise SystemExit("KFACR_REFUSED --polish-free-count needs --polish and --ternary-method opt (top:K keeps K "
                         "non-zeros per group and could not serve a searched count)")
    if a.polish and a.qtype not in TERNARY_TYPES:
        raise SystemExit(f"KFACR_REFUSED --polish searches ternary trits: --qtype {a.qtype} is not {TERNARY_TYPES}")
    n_scored2 = 0.0
    if sdir is not None:
        if a.cache:
            raise SystemExit("KFACR_REFUSED --score-factors with --cache: a cached tensor has no second score")
        if any(st in ATTN_STEMS for st in stems):
            raise SystemExit("KFACR_REFUSED --score-factors scores routed / dense stems only")
        n_scored2 = float(torch.load(sdir / f"layer_{layers[0]:02d}.pt", map_location="cpu",
                                     weights_only=False)["meta"]["scored"])
    tot2 = {"rtn": [0.0, 0.0, 0.0], "final": [0.0, 0.0, 0.0]}
    tot2_stem = {st: {k: [0.0, 0.0, 0.0] for k in tot2} for st in stems}
    rep = {"factors": str(fdir), "base": a.base or a.base_ckpt or a.base_hf, "imatrix": a.imatrix, "qtype": a.qtype,
           "stems": stems, "method": a.method,
           "damp": a.damp, "ste": a.ste, "lr": a.lr, "n_scored": n_scored, "layers": layers, "per_layer": {}}
    if a.score_latents:
        rep["score_latents"] = a.score_latents
    print(f"KFACR_START {a.qtype} {a.method}{f'+ste{a.ste}' if a.ste else ''} stems {stems} layers {layers} "
          f"factors {fdir} "
          f"ref {a.ref} out {a.out}", flush=True)
    t_all = time.time()
    tot = {"rtn": [0.0, 0.0, 0.0], a.method: [0.0, 0.0, 0.0], "final": [0.0, 0.0, 0.0]}
    tot_stem = {st: {k: [0.0, 0.0, 0.0] for k in tot} for st in stems}
    work = a.out + ".partial" if a.out else None  # resumable: per-layer progress beside it, renamed to OUT at the end
    prog_path = Path(work + ".json") if work else None
    ident = {k: str(getattr(a, k)) for k in ("factors", "base", "imatrix", "qtype", "ref", "stems", "method", "damp",
                                              "ste", "lr", "layers")}
    if a.out:  # one process per OUT, taken before OUT.partial is read or written (bm-921)
        from .runctl import RunLock

        _lock = RunLock(f"{a.out}.lock", f"kfac_round {a.out}")
    done: set[int] = set()
    if work and Path(work).exists() and prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog.get("identity") != ident:
            raise SystemExit(f"KFACR_FAIL {work} belongs to another run: {prog.get('identity')} != {ident}")
        done = {int(j) for j in prog["done"]}
        rep["per_layer"] = {int(k): v for k, v in prog["per_layer"].items()}
        tot, tot_stem = prog["tot"], prog["tot_stem"]
        print(f"KFACR_RESUME {len(done)}/{len(layers)} layers already in {work}", flush=True)
    elif work:
        t0 = time.time()
        shutil.copyfile(a.ref, work)
        print(f"copied {a.ref} -> {work} in {time.time() - t0:.0f}s", flush=True)
    ctl = state = None
    if a.out:  # sidecars of OUT (bm-921): OUT.lock, OUT.control, OUT.state.json -- python -m omk_qad.runctl ... OUT
        from .runctl import Control as RunControl
        from .runctl import State

        ctl = RunControl(a.control or f"{a.out}.control", name=f"kfac_round {Path(a.out).name}",
                         log=lambda m: print(m, flush=True))
        state = State(f"{a.out}.state.json", tool="omk_qad.kfac_round", out=a.out, qtype=a.qtype)
        state.update(status="running", layers_done=len(done), layers=len(layers))
    elif a.control:
        from .runctl import Control as RunControl

        ctl = RunControl(a.control, name=f"kfac_round {a.qtype}", log=lambda m: print(m, flush=True))

    # --save-latents without --out (a trainer seed, bm-926): resumable per layer. A layer is finished when its
    # layer_NN.done.json (this run's identity + the layer's report and error sums) is on disk; a rerun skips it and
    # redoes a layer that has none (a crash mid-layer). A seed dir written before this (no identity file) keeps the old
    # rule: nothing in it is ever overwritten and there is no resume.
    lat_dir = Path(a.save_latents) if a.save_latents and not a.out else None
    lat_ident = None
    if lat_dir is not None:
        lat_ident = {k: str(getattr(a, k)) for k in ("factors", "base", "base_hf", "base_ckpt", "imatrix", "qtype",
                                                      "stems", "method", "damp", "ste", "lr", "ternary_layout",
                                                      "imatrix_folded", "ternary_method", "score_factors", "experts")}
        if a.polish:  # bm-935: a polished seed records its search and its start (identity of the seed it polished)
            lat_ident.update(polish=str(a.polish), polish_tol=str(a.polish_tol), score_latents=str(a.score_latents))
        if a.interior_from:
            lat_ident.update(score_latents=str(a.score_latents), interior_from=str(a.interior_from),
                             interior_margin=str(a.interior_margin))
            if a.polish_free_count:
                lat_ident["polish_free_count"] = "1"
        if a.base_ckpt:
            lat_ident["base_ckpt_id"] = _file_id(a.base_ckpt)
        idp = lat_dir / "kfacr_latents.identity.json"
        lat_dir.mkdir(parents=True, exist_ok=True)
        if idp.exists():
            if json.loads(idp.read_text()) != lat_ident:
                raise SystemExit(f"KFACR_FAIL {lat_dir} belongs to another rounding: {idp.read_text()} != {lat_ident}")
        elif any(lat_dir.glob("layer_*.pt")):
            print(f"KFACR_LATENTS_LEGACY {lat_dir} has seeds but no identity file: no resume, nothing overwritten",
                  flush=True)
            lat_ident = None
        else:  # the halves of one rounding share the dir: same content, atomic replace
            tmp = idp.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(lat_ident, sort_keys=True))
            os.replace(tmp, idp)

    def save_progress() -> None:
        if not work:
            return
        flush_payloads(work)  # the layer's tensors reach the disk before the progress file claims them
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"identity": ident, "done": sorted(done), "per_layer": rep["per_layer"],
                                   "tot": tot, "tot_stem": tot_stem}))
        os.replace(tmp, prog_path)

    for j in layers:
        if j in done:
            continue
        mark = lat_dir / f"layer_{j:02d}.done.json" if lat_ident is not None else None
        if mark is not None and mark.exists():  # finished by an earlier (drained / crashed) launch of this rounding
            rec = json.loads(mark.read_text())
            if rec["identity"] != lat_ident:
                raise SystemExit(f"KFACR_FAIL {mark}: another rounding's layer")
            rep["per_layer"][j] = rec["per_layer"]
            for tt, ts, key in ((tot, tot_stem, "acc"), (tot2, tot2_stem, "acc2")):
                for st, ac in rec[key].items():
                    for k in tt:
                        for i in range(3):
                            tt[k][i] += ac[k][i]
                            ts[st][k][i] += ac[k][i]
            done.add(j)
            print(f"KFACR_LAYER_RESUMED {j} (finished before: {mark.name})", flush=True)
            continue
        if ctl is not None and ctl.boundary() == "drain":
            print(f"KFACR_DRAINED {len(done)}/{len(layers)} layers in {work}; relaunch the same command to resume",
                  flush=True)
            if state is not None:
                state.update(status="drained", layers_done=len(done))
            sys.exit(75)
        lstems = [st for st in stems if (j, st) in qtypes]  # a hybrid layer has one attention kind
        hits = {st: cache_get(cdir, j, st, qtypes[(j, st)], fdir) for st in lstems}
        fac = None
        if any(h is None for h in hits.values()):  # the factors are loaded only when something is left to round
            fac = factors_of(fdir / f"layer_{j:02d}.pt", device, [st for st in lstems if hits[st] is None])
            if int(fac["meta"]["scored"]) != int(n_scored):
                raise SystemExit(f"KFACR_FAIL layer {j} scored {fac['meta']['scored']} != {int(n_scored)}")
        fac2 = factors_of(sdir / f"layer_{j:02d}.pt", device, lstems) if sdir is not None else None
        rep["per_layer"][j] = {"stems": {}}
        layer_acc: dict = {}
        layer_acc2: dict = {}
        for stem in lstems:
            t0 = time.time()
            qt = qtypes[(j, stem)]
            if hits[stem] is not None:
                payload, out_j, acc = hits[stem]
                if ref is not None and payload.size != ref_payload(ref, j, qt, stem).size:
                    raise SystemExit(f"KFACR_FAIL cached L{j:02d}.{stem}.{qt} has {payload.size} bytes, --ref "
                                     f"{ref_payload(ref, j, qt, stem).size}")
                out_j = dict(out_j, cached=True)
                rep["per_layer"][j]["stems"][stem] = out_j
                if stem == STEM:
                    rep["per_layer"][j].update(out_j)
                for k in tot:
                    for i in range(3):
                        tot[k][i] += acc[k][i]
                        tot_stem[stem][k][i] += acc[k][i]
                if a.out:
                    write_payload(work, j, payload, stem)
                n_hit += 1
                print(f"KFACR_LAYER {j} {stem} {qt} cached final {out_j['final']['kfac']:.5f}", flush=True)
                continue
            a_key, g_key, routed = STEMS[stem]
            merged, part = SPLIT_OF.get(stem, (stem, None))
            w0_all = torch.from_numpy(merged_rows(base, j, merged))  # [E, R, C] float32 (dense: [R, C])
            rows = None
            if part is not None:  # a split half: rows of the merged base tensor
                if ref is None and not (isinstance(base, Gguf) and f"blk.{j}.{SPLIT_FIRST[merged]}.weight" in base.t):
                    raise SystemExit(f"KFACR_FAIL {stem} (a split half) needs --ref for its row count")
                src_t = ref if ref is not None else base  # bm-934: a GGUF base stored split gives the row count too
                r1 = int(src_t.t[f"blk.{j}.{SPLIT_FIRST[merged]}.weight"].shape[1])
                rows = slice(0, r1) if part == 0 else slice(r1, w0_all.shape[0])
            w0_merged = w0_all
            if rows is not None:
                w0_all = w0_all[rows]
            if w0_all.dim() == 2:
                w0_all = w0_all[None]
            group = group_of(w0_all.shape[2])
            if qt in FOLDED_TYPES:  # every 128-column ternary group is solved alone: the finest exact error feedback
                from .ternary import SUBSCALE_TABLES
                from .ternary import G as TERN_G

                group = SUBSCALE_TABLES.get(qt.lower(), (TERN_G,))[0]  # a sub-scale grid: its fp16 super-group
            n_exp = w0_all.shape[0] if not a.experts else min(a.experts, w0_all.shape[0])
            if routed:
                w_e = (fac["n"] / n_scored).tolist()  # weight of each expert's quadratic in the per-scored-token mean
            elif stem in ATTN_STEMS:
                w_e = [float(fac["attn_n"] or n_scored) / n_scored]  # the attention sees every position too
            else:
                w_e = [float(fac["dense_n"] or n_scored) / n_scored]  # the dense MLP sees every position
            acc = {k: [0.0, 0.0, 0.0] for k in ("rtn", a.method, "final")}
            acc2 = {k: [0.0, 0.0, 0.0] for k in tot2}
            if fac2 is not None:
                w_e2 = ((fac2["n"] / n_scored2).tolist() if routed
                        else [float(fac2["dense_n"] or n_scored2) / n_scored2])
            payloads, match, ste_steps, ste_gain, floored = [], 0, [], 0.0, 0
            pol = {"loss0": 0.0, "loss": 0.0, "flip": 0, "swap": 0, "scale": 0, "drop": 0, "add": 0, "certified": 0,
                   "sweeps_max": 0, "worst_remaining_rel": 0.0, "cand": 0, "kept": 0, "applied": 0, "sweeps": 0}
            refp = ref_payload(ref, j, qt, stem) if ref is not None else None
            inter = {"groups": 0, "fell": 0, "centre": 0, "n": 0}
            per_exp = refp.size // w0_all.shape[0] if refp is not None else 0
            save_lat = bool(a.save_latents)  # every rounded stem: train.seed_latents maps it back through the layout
            lat_src = None
            if a.score_latents:  # the seed's own payload (re-encoded exactly as the trainer serves it), no rounding
                sp = Path(a.score_latents) / (f"layer_{j:02d}.pt" if stem == STEM else f"layer_{j:02d}.{stem}.pt")
                srec = torch.load(sp, map_location="cpu", weights_only=False, mmap=True)
                if srec.get("qtype") != qt or (qt in FOLDED_TYPES and (srec.get("basis") != "folded"
                                                                        or srec.get("block") != tern["block"])):
                    raise SystemExit(f"KFACR_FAIL {sp}: qtype {srec.get('qtype')} basis {srec.get('basis')} block "
                                     f"{srec.get('block')} vs {qt} folded {tern['block'] if tern else None}")
                lat_src = srec["latent"]
                pos_src = None
                if a.interior_from:
                    pp = Path(a.interior_from) / sp.name
                    prec = torch.load(pp, map_location="cpu", weights_only=False, mmap=True)
                    if prec.get("basis") != srec.get("basis") or prec.get("block") != srec.get("block"):
                        raise SystemExit(f"KFACR_FAIL {pp}: basis {prec.get('basis')} block {prec.get('block')} vs "
                                         f"the seed's {srec.get('basis')} {srec.get('block')}")
                    pos_src = prec["latent"]
                    if tuple(pos_src.shape) != tuple(lat_src.shape):
                        raise SystemExit(f"KFACR_FAIL {pp}: {tuple(pos_src.shape)} vs seed {tuple(lat_src.shape)}")
                if tuple(lat_src.shape[1:]) != tuple(w0_all.shape[1:]) or lat_src.shape[0] < n_exp:
                    raise SystemExit(f"KFACR_FAIL {sp}: latent {tuple(lat_src.shape)} vs tensor {tuple(w0_all.shape)}")
            lat_out = [] if save_lat else None
            latent_dtype = torch.float16 if save_lat else None  # a saved seed must re-encode to this very payload
            pend = [] if (a.polish and a.polish_batch and torch.device(device).type == "cuda") else None

            def _finish(e, w0, a_e, g_e, q_rtn, p_f, q_f, latent, a2_e, g2_e):
                terms = loss_terms(q_f - w0, a_e, g_e)
                for i in range(3):
                    acc["final"][i] += terms[i] * (w_e[e] if i < 2 else 1.0)
                if fac2 is not None:
                    for k, q in (("rtn", q_rtn), ("final", q_f)):
                        t2 = loss_terms(q - w0, a2_e, g2_e)
                        for i in range(3):
                            acc2[k][i] += t2[i] * (w_e2[e] if i < 2 else 1.0)
                payloads.append(p_f.reshape(-1).cpu().numpy())
                if lat_out is not None:  # the latent of the FINAL payload: W_adj after GPTQ, or the STE iterate's start
                    lat_out.append(latent.to(torch.float16).cpu())

            def _polish_pending(items):
                """bm-935: kfac_polish_cuda.polish_batched over the stem's experts (chunks of --polish-batch)."""
                from .kfac_polish_cuda import polish_batched

                for c0 in range(0, len(items), a.polish_batch):
                    ch = items[c0:c0 + a.polish_batch]
                    stk = [torch.stack([it[k].to(device).float() for it in ch]) for k in ("w0", "t", "d", "a_e", "g_e")]
                    po = polish_batched(stk[0], stk[1], stk[2], stk[3], stk[4], max_sweeps=a.polish, tol=a.polish_tol,
                                        k_cand=a.polish_cand, log=lambda m: print(f"{m} L{j} {stem}", flush=True),
                                        free_count=a.polish_free_count)
                    del stk
                    pol["sweeps_max"] = max(pol["sweeps_max"], po["sweeps32"] + po["sweeps64"])
                    pol["sweeps"] += (po["sweeps32"] + po["sweeps64"]) * len(ch)
                    pol["seconds"] = pol.get("seconds", 0.0) + po["seconds"]
                    pol["rolled_back"] = pol.get("rolled_back", 0) + int(po["rolled_back"].sum())
                    pol["psd_fixed_a"] = pol.get("psd_fixed_a", 0) + po["psd_fixed"][0]
                    pol["psd_fixed_g"] = pol.get("psd_fixed_g", 0) + po["psd_fixed"][1]
                    pol["cand"] += po["stat"]["cand"]
                    pol["applied"] += po["stat"]["accepted"]
                    pol["kept"] += po["stat"]["accepted"]
                    for b, it in enumerate(ch):
                        x_p = po["latent"][b]
                        x_p = x_p.to(latent_dtype).float() if latent_dtype is not None else x_p
                        p_p, q_p = encode_decode(qt, x_p, it["imp"])
                        if not torch.equal(q_p, po["latent"][b]):
                            raise SystemExit(f"KFACR_FAIL polish L{j} {stem} e{it['e']}: the polished latent does not "
                                             "re-encode to its trits / scales")
                        full_p = loss_terms(q_p - it["w0"], it["a_e"], it["g_e"])[0]
                        pol["loss0"] += 0.5 * it["full_f"] * w_e[it["e"]]
                        pol["loss"] += 0.5 * min(full_p, it["full_f"]) * w_e[it["e"]]
                        for k, nm in enumerate(("flip", "swap", "scale", "drop", "add")):
                            pol[nm] += int(po["moves"][b, k])
                        pol["certified"] += int(po["certified"][b])
                        lb = float(po["loss"][b])
                        pol["worst_remaining_rel"] = min(pol["worst_remaining_rel"],
                                                         float(po["best_gain"][b]) / max(lb, 1e-30))
                        if full_p < it["full_f"]:
                            it.update(p_f=p_p, q_f=q_p, latent=x_p)

            for e in range(n_exp):
                w0 = w0_all[e].to(device)
                a_e, g_e = fac[a_key][e], fac[g_key][e]
                if stem in EXPERT_G_HALF:
                    nr = w0.shape[0]
                    if g_e.shape[0] != 2 * nr:
                        raise SystemExit(f"KFACR_FAIL layer {j} {stem}: fused G is {g_e.shape[0]} wide, the tensor has "
                                         f"{nr} rows (expected 2x)")
                    sl = slice(nr * EXPERT_G_HALF[stem], nr * (EXPERT_G_HALF[stem] + 1))
                    g_e = g_e[sl] if g_e.dim() == 1 else g_e[sl, sl]
                if stem in ATTN_STEMS:
                    a_e, g_e, moved = to_gguf_order(merged, w0_merged, hfw, j, a_e, g_e, rows)
                    if moved:
                        print(f"KFACR_PERM layer {j} {stem}: {moved} rows/cols reordered HF -> GGUF", flush=True)
                imp = imat[(j, stem)][e].to(device)
                if fac2 is not None:
                    a2_e, g2_e = fac2[a_key][e], fac2[g_key][e]
                    if stem in EXPERT_G_HALF:
                        g2_e = g2_e[sl] if g2_e.dim() == 1 else g2_e[sl, sl]
                    if qt in FOLDED_TYPES:
                        _, a2_e, _ = ternary_expert_inputs(tern, j, stem, e, w0, a2_e)
                if qt in FOLDED_TYPES:  # all below in the folded basis; the loss is invariant (T orthogonal)
                    w0, a_e, imp = ternary_expert_inputs(tern, j, stem, e, w0, a_e)
                p_rtn, q_rtn, _ = rtn_expert(w0, imp, qt)
                terms = loss_terms(q_rtn - w0, a_e, g_e)
                for i in range(3):
                    acc["rtn"][i] += terms[i] * (w_e[e] if i < 2 else 1.0)
                if refp is not None:
                    mine = p_rtn.reshape(-1).cpu().numpy()
                    match += int(np.array_equal(mine, refp[e * per_exp:(e + 1) * per_exp]))
                if lat_src is not None:
                    latent = lat_src[e].to(device).float()
                    p_m, q_m = encode_decode(qt, latent, imp)
                    if pos_src is not None:  # bm-935: same trits / scales, every weight at its continuous position
                        from .ternary import interior_latent, unpack

                        t_m, d_m = unpack(qt, p_m.reshape(w0.shape[0], -1).cpu(), w0.shape[1])
                        x_i, fell = interior_latent(t_m.to(device), d_m.to(device), pos_src[e].to(device).float(),
                                                    int(a.ternary_method.split(":")[1]), imp, a.interior_margin)
                        p_i, q_i = encode_decode(qt, x_i, imp)
                        if not torch.equal(p_i, p_m):
                            raise SystemExit(f"KFACR_FAIL interior L{j} {stem} e{e}: the interior latent does not "
                                             "re-encode to the seed's payload")
                        a_x = x_i.abs().view(w0.shape[0], -1, 128)
                        d_x = d_m.to(device)[..., None]
                        inter["groups"] += fell.numel()
                        inter["fell"] += int(fell.sum())
                        inter["centre"] += int(((a_x == 0) | ((a_x - d_x).abs() <= 1e-3 * d_x)).sum())
                        inter["n"] += a_x.numel()
                        latent = x_i
                elif a.method == "gptq":
                    p_m, q_m, latent, fl = gptq_expert(w0, a_e, imp, qt, a.damp, latent_dtype, group)
                    floored += fl
                else:
                    p_m, q_m, latent = p_rtn, q_rtn, w0
                terms = loss_terms(q_m - w0, a_e, g_e)
                if a.method != "rtn":  # acc["rtn"] IS acc[a.method] then: it was counted twice (rtn 2x, final 0.5x)
                    for i in range(3):
                        acc[a.method][i] += terms[i] * (w_e[e] if i < 2 else 1.0)
                p_f, q_f, full_f = p_m, q_m, terms[0]
                if a.ste and lat_src is None:
                    p_s, q_s, full_s, step, x_s = ste_refine(latent, w0, a_e, g_e, imp, qt, a.ste, a.lr)
                    ste_steps.append(step)
                    if qt in FOLDED_TYPES and latent_dtype is not None and step:  # the saved seed IS the STE iterate:
                        x_s = x_s.to(latent_dtype).float()  # stored as the trainer will hold it, then re-encoded
                        p_s, q_s = encode_decode(qt, x_s, imp)
                        full_s = loss_terms(q_s - w0, a_e, g_e)[0]
                    if full_s < full_f:
                        ste_gain += (full_f - full_s) * w_e[e]
                        p_f, q_f, full_f = p_s, q_s, full_s
                        if qt in FOLDED_TYPES:
                            latent = x_s
                if a.polish and pend is not None:  # bm-935: batched CUDA polish of the whole stem after the loop
                    from .ternary import unpack

                    t_f, d_f = unpack(qt, p_f.reshape(w0.shape[0], -1).cpu(), w0.shape[1])
                    pend.append({"e": e, "w0": w0, "a_e": a_e, "g_e": g_e, "imp": imp, "q_rtn": q_rtn, "p_f": p_f,
                                 "q_f": q_f, "full_f": full_f, "latent": latent, "t": t_f, "d": d_f,
                                 "a2_e": a2_e if fac2 is not None else None,
                                 "g2_e": g2_e if fac2 is not None else None})
                    continue
                if a.polish:  # bm-935: exact local search from the final payload; the latent re-encodes to it
                    from .kfac_polish import polish as _polish
                    from .ternary import unpack

                    t_f, d_f = unpack(qt, p_f.reshape(w0.shape[0], -1).cpu(), w0.shape[1])
                    po = _polish(w0, t_f, d_f, a_e, g_e, a.polish, a.polish_tol, free_count=a.polish_free_count)
                    x_p = po["latent"].to(latent_dtype).float() if latent_dtype is not None else po["latent"]
                    p_p, q_p = encode_decode(qt, x_p, imp)
                    if not torch.equal(q_p, (po["t"].float().view(q_p.shape[0], -1, 128)
                                             * po["d"][..., None]).view(q_p.shape)):
                        raise SystemExit(f"KFACR_FAIL polish L{j} {stem} e{e}: the polished latent does not re-encode "
                                         "to its trits / scales")
                    full_p = loss_terms(q_p - w0, a_e, g_e)[0]
                    pol["loss0"] += 0.5 * full_f * w_e[e]
                    pol["loss"] += 0.5 * full_p * w_e[e]
                    for k in ("flip", "swap", "scale", "drop", "add"):
                        pol[k] += po["moves"][k]
                    pol["certified"] += int(po["certified"])
                    pol["sweeps"] += po["sweeps"]
                    for k in ("cand", "kept", "applied"):
                        pol[k] += po["profile"][k]
                    pol["sweeps_max"] = max(pol["sweeps_max"], po["sweeps"])
                    pol["worst_remaining_rel"] = min(pol["worst_remaining_rel"],
                                                     po["remaining_best_gain"] / max(po["loss"], 1e-30))
                    if full_p < full_f:
                        p_f, q_f, full_f, latent = p_p, q_p, full_p, x_p
                _finish(e, w0, a_e, g_e, q_rtn, p_f, q_f, latent, a2_e if fac2 is not None else None,
                        g2_e if fac2 is not None else None)
            if pend:  # bm-935: the batched CUDA polish of every pending expert, then each expert's bookkeeping
                _polish_pending(pend)
                for it in pend:
                    _finish(it["e"], it["w0"], it["a_e"], it["g_e"], it["q_rtn"], it["p_f"], it["q_f"], it["latent"],
                            it["a2_e"], it["g2_e"])
                pend.clear()
            out_j = {k: {"kfac": 0.5 * v[0], "diag": 0.5 * v[1], "sq": v[2]} for k, v in acc.items()}
            if fac2 is not None:
                out_j["under"] = {"factors": str(sdir), **{k: {"kfac": 0.5 * v[0], "diag": 0.5 * v[1], "sq": v[2]}
                                                          for k, v in acc2.items()}}
                layer_acc2[stem] = {k: list(acc2[k]) for k in tot2}
                for k in tot2:
                    for i in range(3):
                        tot2[k][i] += acc2[k][i]
                        tot2_stem[stem][k][i] += acc2[k][i]
                u = out_j["under"]
                print(f"KFACR_UNDER {j} {stem} {sdir.name} kfac rtn {u['rtn']['kfac']:.5f} final "
                      f"{u['final']['kfac']:.5f} ({u['final']['kfac'] / max(u['rtn']['kfac'], 1e-30):.3f}x)",
                      flush=True)
            out_j["qtype"] = qt
            out_j["group"] = group
            out_j["experts"] = n_exp
            out_j["eigenvalues_floored"] = floored
            if refp is not None:
                out_j["rtn_bytes_match"] = f"{match}/{n_exp}"
            if a.interior_from:
                out_j["interior"] = dict(inter)
                print(f"KFACR_INTERIOR {j} {stem} groups kept as t x d {inter['fell']}/{inter['groups']} "
                      f"({inter['fell'] / max(1, inter['groups']):.4f}) weights at 0 / ±d "
                      f"{inter['centre'] / max(1, inter['n']):.4f}", flush=True)
            if a.polish:
                out_j["polish"] = dict(pol, experts=n_exp)
                print(f"KFACR_POLISH {j} {stem} kfac {pol['loss0']:.6f} -> {pol['loss']:.6f} "
                      f"({pol['loss'] / max(pol['loss0'], 1e-30):.4f}x) moves flip {pol['flip']} swap {pol['swap']} "
                      f"scale {pol['scale']} drop {pol['drop']} add {pol['add']} "
                      f"certified {pol['certified']}/{n_exp} sweeps<= {pol['sweeps_max']} "
                      f"worst remaining {pol['worst_remaining_rel']:.2e} psd-fixed A {pol.get('psd_fixed_a', 0)} "
                      f"G {pol.get('psd_fixed_g', 0)} {pol.get('seconds', 0.0):.0f}s per sweep: "
                      + " ".join(f"{k} {pol[k] / max(1, pol['sweeps']):.0f}" for k in ("cand", "kept", "applied")),
                      flush=True)
            if a.ste:
                out_j["ste_best_step_mean"] = float(np.mean(ste_steps)) if ste_steps else 0.0
                out_j["ste_gain_kfac"] = 0.5 * ste_gain
            rep["per_layer"][j]["stems"][stem] = out_j
            if stem == STEM:
                rep["per_layer"][j].update(out_j)  # the gate_up keys at the top level, as before
            layer_acc[stem] = {k: list(acc[k]) for k in tot}
            for k in tot:
                for i in range(3):
                    tot[k][i] += acc[k][i]
                    tot_stem[stem][k][i] += acc[k][i]
            payload = np.concatenate(payloads)
            if a.out:
                write_payload(work, j, payload, stem)
            if refp is None or match == n_exp:  # never cache a tensor whose encoder check failed
                cache_put(cdir, j, stem, qt, fdir, payload, out_j, acc)
            if lat_out is not None:
                Path(a.save_latents).mkdir(parents=True, exist_ok=True)
                lp = Path(a.save_latents) / (f"layer_{j:02d}.pt" if stem == STEM else f"layer_{j:02d}.{stem}.pt")
                if lp.exists() and lat_ident is None:
                    raise SystemExit(f"KFACR_FAIL {lp} exists (never overwritten)")
                if lp.exists():  # this rounding's own unfinished layer (no done marker): a crashed launch's file
                    print(f"KFACR_REDO {lp.name}: layer {j} had no done marker, rounded again", flush=True)
                rec = {"stem": stem, "layer": j, "qtype": qt, "method": a.method, "ref": a.ref,
                       "latent": torch.stack(lat_out)}  # [E, R, C] fp16, GGUF tensor order
                if qt in FOLDED_TYPES:  # the latent as the trainer stores a ternary one: folded (seed_latents checks)
                    from .ternary import sign_basis_tag

                    rec.update(basis="folded", sign_tag=sign_basis_tag(), block=tern["block"],
                               ternary_method=a.ternary_method)
                tmp = lp.with_suffix(".pt.tmp")
                torch.save(rec, tmp)
                os.replace(tmp, lp)
            r, m, f = out_j["rtn"]["kfac"], out_j[a.method]["kfac"], out_j["final"]["kfac"]
            print(f"KFACR_LAYER {j} {stem} {qt} {time.time() - t0:.0f}s experts {n_exp} kfac rtn {r:.5f} {a.method} "
                  f"{m:.5f} ({m / max(r, 1e-30):.3f}x) final {f:.5f} ({f / max(r, 1e-30):.3f}x) sq rtn "
                  f"{out_j['rtn']['sq']:.1f} final {out_j['final']['sq']:.1f} eig floored {floored}"
                  + (f" rtn==ref {match}/{n_exp}" if refp is not None else "")
                  + (f" ste best@{out_j['ste_best_step_mean']:.1f}" if a.ste else ""), flush=True)
            if refp is not None and match != n_exp:
                print(f"KFACR_ENCODER_MISMATCH layer {j} {stem}: rtn payload == --ref for {match}/{n_exp} experts",
                      flush=True)
            del w0_all
        del fac
        torch.cuda.empty_cache()
        done.add(j)
        save_progress()
        if mark is not None:  # after every stem file of the layer is on disk
            tmp = mark.with_suffix(".tmp")
            tmp.write_text(json.dumps({"identity": lat_ident, "per_layer": rep["per_layer"][j], "acc": layer_acc,
                                       "acc2": layer_acc2}))
            os.replace(tmp, mark)
    rep["total"] = {k: {"kfac": 0.5 * v[0], "diag": 0.5 * v[1], "sq": v[2]} for k, v in tot.items()}
    rep["total_by_stem"] = {st: {k: {"kfac": 0.5 * v[0], "diag": 0.5 * v[1], "sq": v[2]} for k, v in ts.items()}
                            for st, ts in tot_stem.items()}
    for st, ts in rep["total_by_stem"].items():
        print(f"KFACR_STEM {st} kfac rtn {ts['rtn']['kfac']:.5f} final {ts['final']['kfac']:.5f} "
              f"({ts['final']['kfac'] / max(ts['rtn']['kfac'], 1e-30):.3f}x)", flush=True)
    if sdir is not None:
        rep["under"] = {"factors": str(sdir),
                        "total": {k: {"kfac": 0.5 * v[0], "diag": 0.5 * v[1], "sq": v[2]} for k, v in tot2.items()},
                        "total_by_stem": {st: {k: {"kfac": 0.5 * v[0], "diag": 0.5 * v[1], "sq": v[2]}
                                               for k, v in ts.items()} for st, ts in tot2_stem.items()}}
        for st, ts in rep["under"]["total_by_stem"].items():
            print(f"KFACR_UNDER_STEM {st} {sdir.name} kfac rtn {ts['rtn']['kfac']:.5f} final {ts['final']['kfac']:.5f} "
                  f"({ts['final']['kfac'] / max(ts['rtn']['kfac'], 1e-30):.3f}x)", flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    r, f = rep["total"]["rtn"]["kfac"], rep["total"]["final"]["kfac"]
    if a.out:
        flush_payloads(work, close=True)
        os.replace(work, a.out)  # complete: OUT appears only now
        prog_path.unlink(missing_ok=True)
        state.update(status="done", layers_done=len(layers))
    if cdir is not None:
        print(f"KFACR_CACHE_HITS {n_hit} tensors re-used from {cdir}", flush=True)
    print(f"KFACR_DONE {len(layers)} layers {time.time() - t_all:.0f}s kfac rtn {r:.5f} final {f:.5f} "
          f"({f / max(r, 1e-30):.3f}x) out {a.out}", flush=True)


if __name__ == "__main__":
    main()
