"""Loop-adapter building blocks, ported from upstream MLX ``looped_qwen38.py`` to PyTorch (bm-918).

Upstream: scratch-looped / LoopedQwen38 by Jason Titus (MIT licence, see LICENSE-loop-adapter in the OmnimergeLoop
repos). Same parameter names, shapes, dtypes (fp32) and zero-init as upstream, so an upstream ``ckpt_*.safetensors``
loads unchanged and a checkpoint trained here converts with opencoti's ``convert-looped-adapter.py`` as is.

Numerics follow upstream: the adapters compute in fp32 and cast back to the activation dtype; ``LoRALinear`` has
upstream's eval fast path (low-rank product in the activation dtype) unless ``fp32_eval``.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale ``src`` so its per-token RMS equals ``ref``'s (fp32), as upstream ``_rms_match``."""
    src_rms = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


class RMSNorm(nn.Module):
    """``mlx.nn.RMSNorm``: ``x * rsqrt(mean(x^2) + eps) * weight``, weight init 1 (not Qwen's ``1 + weight``)."""

    def __init__(self, dims: int, eps: float = 1e-5):
        """Weight of ``dims`` ones."""
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize over the last dim."""
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * self.weight.to(x.dtype)


def _slot(idx: int, n_slots: int, max_slot: int | None) -> int:
    """Clamp a pass/remaining index to the trained slots (upstream ``_clamp_slot``)."""
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


class LoRALinear(nn.Module):
    """Frozen linear + rank-r delta (``B = 0`` init) with per-pass rank gates ``1 + pass_delta[p] + rem_delta[r]``."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float = 32.0, max_extra_passes: int = 0,
                 fp32_eval: bool = False):
        """Wrap ``base`` (kept frozen by the caller)."""
        super().__init__()
        self.base = base
        in_dims, out_dims = base.in_features, base.out_features
        eff = min(rank, in_dims, out_dims) if rank > 0 else 0
        self.rank = eff
        self.scale = (alpha / float(eff)) if (eff > 0 and alpha > 0.0) else (1.0 if eff > 0 else 0.0)
        self.fp32_eval = bool(fp32_eval)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.randn(eff, in_dims, device=dev) / math.sqrt(in_dims))
        self.lora_b = nn.Parameter(torch.zeros(out_dims, eff, device=dev))
        self.has_pass_gates = bool(max_extra_passes > 0 and eff > 0)
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(max_extra_passes, eff, device=dev))
            self.rem_delta = nn.Parameter(torch.zeros(max_extra_passes, eff, device=dev))
        self.active = True
        self.p_idx: int | None = None
        self.rem_idx: int | None = None
        self.max_slot: int | None = None

    def set_pass_context(self, p_idx: int | None, rem_idx: int | None, max_slot: int | None = None) -> None:
        """Bind the pass of the next forward (re-bound inside every core step, so checkpoint recompute is exact)."""
        self.p_idx, self.rem_idx, self.max_slot = p_idx, rem_idx, max_slot

    def _gate(self) -> torch.Tensor | None:
        if not (self.has_pass_gates and self.p_idx is not None and self.rem_idx is not None):
            return None
        n = self.pass_delta.shape[0]
        pi, ri = _slot(self.p_idx, n, self.max_slot), _slot(self.rem_idx, n, self.max_slot)
        return 1.0 + self.pass_delta[pi] + self.rem_delta[ri]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``base(x) + scale * B (gate * (A x))``."""
        y = self.base(x)
        if not self.active or self.rank <= 0:
            return y
        gate = self._gate()
        if self.training or self.fp32_eval:
            h = x.float() @ self.lora_a.t()
            if gate is not None:
                h = h * gate
            delta = h @ self.lora_b.t()
            if self.scale != 1.0:
                delta = delta * self.scale
            return y + delta.to(y.dtype)
        dt = x.dtype  # upstream eval fast path: no fp32 upcast of wide activations
        h = x @ self.lora_a.to(dt).t()
        if gate is not None:
            h = h * gate.to(dt)
        return y + h @ (self.lora_b * self.scale).to(dt).t()


class WorkspaceEntry(nn.Module):
    """Anchor-grounded recurrent entry for pass p >= 1 (``gated_workspace``); identity at init (g = 0)."""

    def __init__(self, hidden: int, rank: int, max_extra_passes: int, delta_rms_match: bool = False):
        """Zero gates, random low-rank delta."""
        super().__init__()
        self.delta_rms_match = bool(delta_rms_match)
        self.norm_s = RMSNorm(hidden)
        self.norm_a = RMSNorm(hidden)
        r = min(rank, hidden)
        b_scale = (1.0 / math.sqrt(r)) if self.delta_rms_match else 1e-3
        self.entry_a = nn.Parameter(torch.randn(r, hidden * 2) / math.sqrt(hidden * 2))
        self.entry_b = nn.Parameter(torch.randn(hidden, r) * b_scale)
        self.g_state_base = nn.Parameter(torch.zeros(hidden))
        self.g_mix_base = nn.Parameter(torch.zeros(hidden))
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            for n in ("g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"):
                setattr(self, n, nn.Parameter(torch.zeros(max_extra_passes, hidden)))

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor, p_idx: int | None = None, rem_idx: int | None = None,
                max_slot: int | None = None, force_carry: bool = False) -> torch.Tensor:
        """``anchor + tanh(g_state) (rms_match(norm_s(s), anchor) - anchor) + g_mix * delta``."""
        af, sf = anchor.float(), s_prev.float()
        ns, na = self.norm_s(sf), self.norm_a(af)
        ref = af.detach() if self.delta_rms_match else af
        s_hat = rms_match(ns, ref)
        delta = (torch.cat([ns, na], dim=-1) @ self.entry_a.t()) @ self.entry_b.t()
        gs, gm = self.g_state_base, self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            n = self.g_state_pass.shape[0]
            pi, ri = _slot(p_idx, n, max_slot), _slot(rem_idx, n, max_slot)
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]
        gs_eff = torch.ones_like(gs) if force_carry else torch.tanh(gs)
        if self.delta_rms_match:
            out = af + gs_eff * (s_hat - af) + torch.tanh(gm) * rms_match(delta, ref)
        else:
            out = af + gs_eff * (s_hat - af) + gm * delta
        return out.to(anchor.dtype)


class CrossPassMixer(nn.Module):
    """Low-rank message from pass p-1 into each core layer's input; identity at init (gamma = delta_kappa = 0)."""

    def __init__(self, hidden: int, rank: int, max_extra_passes: int = 0, delta_rms_match: bool = False):
        """Zero gamma / delta_kappa, random low-rank message."""
        super().__init__()
        self.delta_rms_match = bool(delta_rms_match)
        self.norm = RMSNorm(hidden)
        r = min(rank, hidden)
        b_scale = (1.0 / math.sqrt(r)) if self.delta_rms_match else 1e-3
        self.mix_a = nn.Parameter(torch.randn(r, hidden) / math.sqrt(hidden))
        self.mix_b = nn.Parameter(torch.randn(hidden, r) * b_scale)
        self.gamma = nn.Parameter(torch.zeros(hidden))
        self.delta_kappa = nn.Parameter(torch.zeros(hidden))
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            for n in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                setattr(self, n, nn.Parameter(torch.zeros(max_extra_passes, hidden)))

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor, p_idx: int | None = None, rem_idx: int | None = None,
                max_slot: int | None = None) -> torch.Tensor:
        """``x + dk * x + g * B A norm(m_prev)`` (tanh-squashed + RMS-matched when ``delta_rms_match``)."""
        delta = (self.norm(m_prev.float()) @ self.mix_a.t()) @ self.mix_b.t()
        xf = x.float()
        g, dk = self.gamma, self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            n = self.gamma_pass.shape[0]
            pi, ri = _slot(p_idx, n, max_slot), _slot(rem_idx, n, max_slot)
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        if self.delta_rms_match:
            out = xf + torch.tanh(dk) * xf + torch.tanh(g) * rms_match(delta, xf.detach())
        else:
            out = xf + dk * xf + g * delta
        return out.to(x.dtype)
