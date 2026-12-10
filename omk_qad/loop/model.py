"""LoopedModel: upstream ``LoopedQwen38`` (MLX) re-implemented over the HF Qwen3.5 decoder omk_qad loads (bm-918).

Layer split (Qwen3.8-27B, 64 layers, 3 GatedDeltaNet : 1 full attention): prelude ``[0, core_start)`` once and frozen;
core ``[core_start, core_end)`` looped T times; coda ``[core_end, 64)`` once. ``compute_stem`` runs prelude + core
pass 0 with every adapter off and no grad -> ``(anchor, s0)``; ``forward_from_stem`` runs passes p = 1..T-1 (workspace
entry, then each core layer behind its cross-pass mixer with pass-conditioned LoRA) and the coda (coda LoRA on its first
``coda_lora_layers`` layers, active only for T > 1). The LoRA modules are installed in place on the HF projections;
``trainable_state`` / ``load_adapters`` use upstream's names (``core_steps.N.layer.*``, ``core_steps.N.mixer.*``,
``coda.N.*``, ``workspace_entry.*``) so checkpoints move between the two implementations unchanged.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .modules import CrossPassMixer, LoRALinear, WorkspaceEntry, rms_match

LINEAR_TARGETS = ("in_proj_qkv", "in_proj_qkvz", "in_proj_b", "in_proj_a", "in_proj_ba", "out_proj")
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("up_proj", "down_proj")


@dataclass
class LoopConfig:
    """Upstream ``LoopConfig`` (same field names and defaults)."""

    core_start: int = 24
    core_end: int = 40
    num_passes: int = 2
    mode: str = "gated_workspace"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"
    coda_lora_rank: int = 16
    coda_lora_layers: int = 12
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    enable_dflash_bridges: bool = False
    deep_supervision: bool = True
    grad_checkpoint: bool = True
    max_passes: int = 8
    t_max: int | None = None
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True
    delta_rms_match: bool = False
    anchor_dropout: float = 0.0
    control_t1: bool = False

    def __post_init__(self):
        """Upstream's checks; only ``gated_workspace`` is ported."""
        if not 0 < self.core_start < self.core_end:
            raise ValueError("require 0 < core_start < core_end")
        if self.mode != "gated_workspace":
            raise ValueError(f"mode {self.mode!r} not ported (only gated_workspace)")
        if self.lora_targets not in ("routing_and_out", "out_only"):
            raise ValueError(f"unknown lora_targets {self.lora_targets!r}")
        if not 1 <= self.num_passes <= self.max_passes or self.max_passes < 2:
            raise ValueError("need 1 <= num_passes <= max_passes and max_passes >= 2")

    @property
    def max_trained_slot(self) -> int | None:
        """Highest per-pass slot trained (``t_max - 2``), or None."""
        return max(0, int(self.t_max) - 2) if (self.t_max is not None and int(self.t_max) >= 2) else None

    @classmethod
    def from_metadata(cls, meta: dict, **overrides) -> LoopConfig:
        """From an upstream ``ckpt_*.json`` (v1 layout defaults when ``version`` < 2), as upstream."""
        raw = meta.get("loop_config")
        lc = dict(raw) if isinstance(raw, dict) else dict(meta)
        if meta.get("version", 1) < 2:
            lc.setdefault("lora_targets", "out_only")
            lc.setdefault("per_pass_conditioning", False)
            lc.setdefault("lora_alpha", 0.0)
            lc.setdefault("fp32_lora_eval", True)
        tmax = lc.pop("T_max", None) if "T_max" in lc else meta.get("T_max")
        if tmax is not None and lc.get("t_max") is None:
            lc["t_max"] = int(tmax)
        lc.update(overrides)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in lc.items() if k in names})


class LoopedModel(nn.Module):
    """Loop adapter around a frozen HF causal LM (``Qwen3_5ForCausalLM`` from ``omk_qad.ptq.load_text_causal_lm``)."""

    def __init__(self, lm: nn.Module, cfg: LoopConfig):
        """Freeze ``lm``, install the LoRA wraps and build the entry / mixers on the layers' device."""
        super().__init__()
        self.cfg = cfg
        self.lm = lm
        for p in lm.parameters():
            p.requires_grad_(False)
        self.decoder = lm.get_decoder()
        tcfg = lm.config.get_text_config() if hasattr(lm.config, "get_text_config") else lm.config
        self.text_config = tcfg
        layers = self.decoder.layers
        n = len(layers)
        interval = getattr(tcfg, "full_attention_interval", 4)
        if cfg.core_start % interval or cfg.core_end % interval or not cfg.core_end < n:
            raise ValueError(f"core [{cfg.core_start},{cfg.core_end}) must align to {interval} and end before {n}")
        hidden = tcfg.hidden_size
        dev = layers[0].mlp.down_proj.weight.device
        max_extra = (cfg.max_passes - 1) if cfg.per_pass_conditioning else 0
        self.workspace_entry = WorkspaceEntry(hidden, cfg.entry_rank, max_extra, cfg.delta_rms_match).to(dev)
        self.mixers = nn.ModuleList(
            CrossPassMixer(hidden, cfg.mixer_rank, max_extra, cfg.delta_rms_match).to(dev)
            for _ in range(cfg.core_start, cfg.core_end))
        self.core_loras: list[tuple[str, LoRALinear]] = []
        self.coda_loras: list[tuple[str, LoRALinear]] = []
        for i, li in enumerate(range(cfg.core_start, cfg.core_end)):
            self.core_loras += self._wrap(layers[li], f"core_steps.{i}.layer", cfg.lora_rank, max_extra)
        self.n_coda_lora = min(cfg.coda_lora_layers, n - cfg.core_end)
        for j in range(self.n_coda_lora):
            self.coda_loras += self._wrap(layers[cfg.core_end + j], f"coda.{j}", cfg.coda_lora_rank, 0)
        self.set_core_lora(False)
        self.set_coda_lora(False)

    # ------------------------------------------------------------------ setup / state
    def _wrap(self, layer: nn.Module, prefix: str, rank: int, max_extra: int) -> list[tuple[str, LoRALinear]]:
        out = []
        if rank <= 0:
            return out
        routing = self.cfg.lora_targets == "routing_and_out"
        if getattr(layer, "layer_type", "") == "linear_attention":
            owner, sub, names = layer.linear_attn, "linear_attn", LINEAR_TARGETS if routing else ("out_proj",)
        else:
            owner, sub, names = layer.self_attn, "self_attn", ATTN_TARGETS if routing else ("o_proj",)
        groups = [(owner, sub, names), (layer.mlp, "mlp", MLP_TARGETS if routing else ("down_proj",))]
        for mod, sname, attrs in groups:
            for attr in attrs:
                proj = getattr(mod, attr, None)
                if proj is None:
                    continue
                if isinstance(proj, LoRALinear):
                    proj = proj.base
                w = LoRALinear(proj, rank, self.cfg.lora_alpha, max_extra, self.cfg.fp32_lora_eval)
                setattr(mod, attr, w)
                out.append((f"{prefix}.{sname}.{attr}", w))
        return out

    def named_adapter_params(self) -> list[tuple[str, nn.Parameter]]:
        """Every trainable tensor under its upstream name."""
        out = [(f"workspace_entry.{k}", p) for k, p in self.workspace_entry.named_parameters()]
        for i, m in enumerate(self.mixers):
            out += [(f"core_steps.{i}.mixer.{k}", p) for k, p in m.named_parameters()]
        for pre, w in self.core_loras + self.coda_loras:
            out += [(f"{pre}.{k}", p) for k, p in w.named_parameters() if not k.startswith("base.")]
        return out

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Upstream-named state dict of the adapter (fp32)."""
        return {k: p.detach() for k, p in self.named_adapter_params()}

    def num_trainable_parameters(self) -> int:
        """Adapter parameter count (62.85M for the v4 Qwen3.8 config)."""
        return sum(p.numel() for _, p in self.named_adapter_params())

    def load_adapters(self, path: str | Path, strict: bool = True) -> dict:
        """Load an upstream (or our) ``ckpt_*.safetensors``; v1 ``mixer.kappa`` -> ``delta_kappa`` as upstream."""
        from safetensors.torch import load_file

        raw = load_file(str(path))
        cur = dict(self.named_adapter_params())
        w = {}
        for k, v in raw.items():
            if k.endswith(".mixer.kappa") and (k[:-5] + "delta_kappa") in cur:
                w[k[:-5] + "delta_kappa"] = v.float() - 1.0
            else:
                w[k] = v
        missing, unexpected = sorted(set(cur) - set(w)), sorted(set(w) - set(cur))
        bad = [k for k in set(cur) & set(w) if tuple(cur[k].shape) != tuple(w[k].shape)]
        if strict and (missing or unexpected or bad):
            raise ValueError(f"adapter mismatch: missing {missing[:5]} unexpected {unexpected[:5]} shape {bad[:5]}")
        with torch.no_grad():
            for k in set(cur) & set(w):
                if k not in bad:
                    cur[k].copy_(w[k].to(cur[k].device, torch.float32))
        return {"loaded": len(set(cur) & set(w)) - len(bad), "missing": missing, "unexpected": unexpected, "shape": bad}

    def save_adapters(self, path: str | Path, extra: dict | None = None) -> None:
        """``ckpt.safetensors`` + ``ckpt.json`` (``version 2``, ``loop_config``), upstream's format."""
        from safetensors.torch import save_file

        path = Path(path)
        save_file({k: v.contiguous().cpu() for k, v in self.trainable_state().items()}, str(path))
        meta = {"version": 2, "loop_config": asdict(self.cfg), **(extra or {})}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    def set_core_lora(self, active: bool) -> None:
        """Core LoRA on/off (off clears the pass context, as upstream)."""
        for _, w in self.core_loras:
            w.active = active
            if not active:
                w.set_pass_context(None, None)

    def set_coda_lora(self, active: bool) -> None:
        """Coda LoRA on/off."""
        for _, w in self.coda_loras:
            w.active = active

    # ------------------------------------------------------------------ forward pieces
    def context(self, ids: torch.Tensor) -> dict:
        """Embeddings, masks and rotary embeddings, built as ``Qwen3_5TextModel.forward`` builds them (no cache)."""
        from transformers.masking_utils import create_causal_mask

        h = self.decoder.embed_tokens(ids)
        b, n = ids.shape
        pos = torch.arange(n, device=ids.device).view(1, 1, -1).expand(4, b, -1)
        text_pos, rope_pos = pos[0], pos[1:]
        mask = create_causal_mask(config=self.text_config, inputs_embeds=h, attention_mask=None, past_key_values=None,
                                  position_ids=text_pos)
        pe = self.decoder.rotary_emb(h, rope_pos)
        return {"h": h, "mask": mask, "pe": pe, "text_pos": text_pos}

    def _layer(self, li: int, h: torch.Tensor, ctx: dict) -> torch.Tensor:
        layer = self.decoder.layers[li]
        lin = getattr(layer, "layer_type", "") == "linear_attention"
        return layer(h, position_embeddings=ctx["pe"], attention_mask=None if lin else ctx["mask"],
                     position_ids=ctx["text_pos"], past_key_values=None)

    def _run(self, h: torch.Tensor, lo: int, hi: int, ctx: dict, ckpt: bool) -> torch.Tensor:
        for li in range(lo, hi):
            if ckpt:
                h = checkpoint(self._layer, li, h, ctx, use_reentrant=False)
            else:
                h = self._layer(li, h, ctx)
        return h

    def _core_step(self, i: int, x: torch.Tensor, m_prev: torch.Tensor, p_idx: int, rem_idx: int,
                   max_slot: int | None, ctx: dict) -> torch.Tensor:
        # bind inside the step so checkpoint recompute restores this pass's (p_idx, rem_idx) exactly
        for pre, w in self.core_loras:
            if pre.startswith(f"core_steps.{i}."):
                w.set_pass_context(p_idx, rem_idx, max_slot)
        mixed = self.mixers[i](x, m_prev, p_idx, rem_idx, max_slot)
        return self._layer(self.cfg.core_start + i, mixed, ctx)

    def compute_stem(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Prelude + core pass 0, adapters off, no grad -> ``(anchor, s0, ctx)``."""
        with torch.no_grad():
            ctx = self.context(ids)
            anchor = self._run(ctx["h"], 0, self.cfg.core_start, ctx, ckpt=False)
            self.set_core_lora(False)
            s0 = self._run(anchor, self.cfg.core_start, self.cfg.core_end, ctx, ckpt=False)
        return anchor.detach(), s0.detach(), ctx

    def run_core_pass(self, anchor: torch.Tensor, m_prev: torch.Tensor, p: int, n_pass: int, ctx: dict, ckpt: bool,
                      force_carry: bool = False) -> torch.Tensor:
        """Core pass p >= 1 of ``n_pass``."""
        p_idx, rem_idx, ms = p - 1, n_pass - 1 - p, self.cfg.max_trained_slot
        if ckpt:
            x = checkpoint(self.workspace_entry, anchor, m_prev, p_idx, rem_idx, ms, force_carry, use_reentrant=False)
        else:
            x = self.workspace_entry(anchor, m_prev, p_idx, rem_idx, ms, force_carry)
        out = x
        for i in range(self.cfg.core_end - self.cfg.core_start):
            if ckpt:
                out = checkpoint(self._core_step, i, out, m_prev, p_idx, rem_idx, ms, ctx, use_reentrant=False)
            else:
                out = self._core_step(i, out, m_prev, p_idx, rem_idx, ms, ctx)
        return out

    def apply_loop_cd(self, core_outs: list[torch.Tensor], thinking: bool | None = None) -> torch.Tensor:
        """Optional inference-time LoopCD on the hidden before the coda (off when omega = 0), as upstream."""
        final = core_outs[-1]
        th = self.cfg.loop_cd_thinking if thinking is None else bool(thinking)
        if self.training or not th or len(core_outs) < 2 or self.cfg.loop_cd_omega == 0.0:
            return final
        ref = core_outs[0] if self.cfg.loop_cd_ref == "first" else core_outs[-2]
        mf, rf = final.float(), ref.float()
        h = mf + float(self.cfg.loop_cd_omega) * (mf - rf)
        if self.cfg.loop_cd_rms_match:
            h = rms_match(h, mf)
        return h.to(final.dtype)

    def head(self, h: torch.Tensor, ctx: dict, ckpt: bool, logit_slice: slice | torch.Tensor | None = None,
             skip_lm_head: bool = False) -> torch.Tensor:
        """Coda + final norm (+ lm_head unless ``skip_lm_head``) on ``h``; ``logit_slice`` cuts positions first."""
        h = self._run(h, self.cfg.core_end, len(self.decoder.layers), ctx, ckpt)
        if logit_slice is not None:
            h = h[:, logit_slice, :]
        normed = self.decoder.norm(h)
        return normed if skip_lm_head else self.lm.get_output_embeddings()(normed)

    def head_t1(self, s0: torch.Tensor, ctx: dict, logit_slice: slice | torch.Tensor | None = None,
                skip_lm_head: bool = False) -> torch.Tensor:
        """Stock T=1: coda on ``s0`` with coda LoRA off (the KL teacher and the baseline)."""
        self.set_coda_lora(False)
        return self.head(s0, ctx, ckpt=False, logit_slice=logit_slice, skip_lm_head=skip_lm_head)

    def forward_from_stem(self, anchor: torch.Tensor, s0: torch.Tensor, ctx: dict, num_passes: int | None = None,
                          deep_supervision: bool | None = None, logit_slice: slice | torch.Tensor | None = None,
                          skip_lm_head: bool = False, force_carry: bool = False):
        """Passes 1..T-1 + coda. Deep supervision returns one output per pass (pass 0 = from ``s0``)."""
        n_pass = self.cfg.num_passes if num_passes is None else num_passes
        if n_pass > self.cfg.max_passes:
            raise ValueError(f"T={n_pass} > max_passes={self.cfg.max_passes}")
        ds = self.cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and n_pass > 1)
        ckpt = bool(self.training and self.cfg.grad_checkpoint)
        core_outs, m_prev = [s0], s0
        if n_pass > 1:
            self.set_core_lora(True)
            for p in range(1, n_pass):
                m_prev = self.run_core_pass(anchor, m_prev, p, n_pass, ctx, ckpt, force_carry)
                core_outs.append(m_prev)
        self.set_coda_lora(n_pass > 1)
        if ds:
            return [self.head(o, ctx, ckpt, logit_slice, skip_lm_head) for o in core_outs]
        return self.head(self.apply_loop_cd(core_outs), ctx, ckpt, logit_slice, skip_lm_head)

    def forward_control_t1(self, anchor: torch.Tensor, ctx: dict, logit_slice: slice | torch.Tensor | None = None,
                           skip_lm_head: bool = False) -> torch.Tensor:
        """One pass with the same LoRA (core at slot 0, coda LoRA on), entry + mixers bypassed.

        The phase-B margin reference ("1-pass same-LoRA" control), as upstream.
        """
        ckpt = bool(self.training and self.cfg.grad_checkpoint)
        ms = self.cfg.max_trained_slot
        self.set_core_lora(True)

        def step(i: int, x: torch.Tensor) -> torch.Tensor:
            for pre, w in self.core_loras:
                if pre.startswith(f"core_steps.{i}."):
                    w.set_pass_context(0, 0, ms)
            return self._layer(self.cfg.core_start + i, x, ctx)

        out = anchor
        for i in range(self.cfg.core_end - self.cfg.core_start):
            out = checkpoint(step, i, out, use_reentrant=False) if ckpt else step(i, out)
        self.set_coda_lora(True)
        return self.head(out, ctx, ckpt, logit_slice, skip_lm_head)

    @torch.no_grad()
    def gate_diagnostics(self) -> dict[str, float]:
        """Inter-pass gate openness and LoRA-B RMS at pass slot 0, as upstream (phase-A gate: |tanh g_state|)."""
        we, drm = self.workspace_entry, self.cfg.delta_rms_match
        gs, gm = we.g_state_base.float(), we.g_mix_base.float()
        if we.has_pass_gates:
            gs = gs + we.g_state_pass[0] + we.g_state_rem[0]
            gm = gm + we.g_mix_pass[0] + we.g_mix_rem[0]
        tgs = torch.tanh(gs).abs()
        tgm = torch.tanh(gm).abs() if drm else gm.abs()
        out = {"mean_abs_tanh_gs": round(tgs.mean().item(), 5), "max_abs_tanh_gs": round(tgs.max().item(), 5),
               "mean_abs_gm": round(tgm.mean().item(), 5)}
        gam = []
        for m in self.mixers:
            g = m.gamma.float()
            if m.has_pass_gates:
                g = g + m.gamma_pass[0] + m.gamma_rem[0]
            gam.append((torch.tanh(g) if drm else g).abs().mean())
        out["mean_abs_gamma"] = round(torch.stack(gam).mean().item(), 5)
        lb = [w.lora_b.float().pow(2).mean().sqrt() for _, w in self.core_loras + self.coda_loras]
        if lb:
            out["mean_lora_b_rms"] = round(torch.stack(lb).mean().item(), 6)
        return out

    def forward(self, ids: torch.Tensor, num_passes: int | None = None,
                logit_slice: slice | torch.Tensor | None = None):
        """Full forward at T passes (T = 1 is the stock model) -> logits."""
        anchor, s0, ctx = self.compute_stem(ids)
        n_pass = self.cfg.num_passes if num_passes is None else num_passes
        if n_pass == 1:
            return self.head_t1(s0, ctx, logit_slice)
        return self.forward_from_stem(anchor, s0, ctx, n_pass, deep_supervision=False, logit_slice=logit_slice)
