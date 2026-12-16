# SPDX-License-Identifier: Apache-2.0
"""MTP (nextn) head of Qwen3.5/3.6-style checkpoints: build, load, run, train -- as llama.cpp runs it.

transformers' ForCausalLM has no MTP module, so the ``mtp.*`` tensors of the checkpoint are dropped on load and a
PTQ/QAD export would ship without a draft head. Here the head is rebuilt from the model's OWN full-attention
decoder-layer class and attached as ``model.mtp`` with the checkpoint's exact parameter names (``mtp.fc``,
``mtp.pre_fc_norm_embedding``, ``mtp.pre_fc_norm_hidden``, ``mtp.layers.0.*``, ``mtp.norm``), so the layout
probe, the trainer and llama.cpp's converter (``mtp.* -> blk.<n_layer>.nextn.* / blk.<n_layer>.*``) all see it.

Forward = llama.cpp ``llama_model_qwen35*::graph_mtp`` (src/models/qwen35.cpp):
    h_t      = trunk output after the final norm (``h_nextn``, = HF ``last_hidden_state``)
    z_t      = eh_proj( concat( enorm(embed(x_{t+1})), hnorm(h_t) ) )
    z        = one full-attention decoder layer over z (causal)
    logits_t = output( shared_head_norm(z_t) )            # predicts x_{t+2}
so its distillation target at t is the teacher's next-token distribution at position t+1.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn


def mtp_layers(config) -> int:
    """Number of MTP layers the (text) config declares.

    ``mtp_num_hidden_layers`` (Qwen3.5 / 3.6 configs) or ``num_mtp_layers`` (what transformers' Qwen4 config class
    turns the same checkpoint key into: reading only the first name would drop a Qwen4 head silently).
    """
    return int(getattr(config, "mtp_num_hidden_layers", 0) or getattr(config, "num_mtp_layers", 0) or 0)


def has_streams(config) -> bool:
    """Whether the model carries hyper-connection residual streams (Qwen4): its MTP head is :class:`Qwen4MTPHead`."""
    return int(getattr(config, "hc_count", 0) or 0) > 1 and hasattr(config, "hc_lowrank")


class MTPHead(nn.Module):
    """``mtp.*`` of a Qwen3.5/3.6-style checkpoint, built from the trunk's own module classes."""

    def __init__(self, model: nn.Module):
        """Build (uninitialised) from ``model`` (the text causal LM the head belongs to)."""
        super().__init__()
        cfg = model.config
        body = model.get_decoder()
        if mtp_layers(cfg) != 1:
            raise ValueError(f"only a single MTP layer is supported (llama.cpp too); config has {mtp_layers(cfg)}")
        full = [i for i, t in enumerate(getattr(cfg, "layer_types", [])) if t == "full_attention"]
        if not full:
            raise ValueError("MTP layer is a full-attention layer; the config declares none")
        layer_cls, norm_cls = type(body.layers[full[0]]), type(body.norm)
        h, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.fc = nn.Linear(2 * h, h, bias=False)
        self.pre_fc_norm_embedding = norm_cls(h, eps=eps)
        self.pre_fc_norm_hidden = norm_cls(h, eps=eps)
        self.layers = nn.ModuleList([layer_cls(cfg, full[0])])
        self.norm = norm_cls(h, eps=eps)
        self._cfg = cfg

    def forward(self, emb_next: torch.Tensor, hidden: torch.Tensor, rotary: nn.Module) -> torch.Tensor:
        """``emb_next`` = embed(x_{t+1}) and ``hidden`` = h_t, both [B, T, H]; returns normed z [B, T, H]."""
        from transformers.masking_utils import create_causal_mask

        z = self.fc(torch.cat([self.pre_fc_norm_embedding(emb_next), self.pre_fc_norm_hidden(hidden)], dim=-1))
        b, t = z.shape[:2]
        pos = (torch.arange(t, device=z.device) + 1).view(1, -1).expand(b, -1)  # position of x_{t+1}
        rope_pos = pos[None].expand(3, b, t)  # as Qwen3_5*TextModel: [3, B, T] ids to the rotary, text ids to attn
        mask = create_causal_mask(config=self._cfg, inputs_embeds=z, attention_mask=None, past_key_values=None,
                                  position_ids=pos)
        z = self.layers[0](z, position_embeddings=rotary(z, rope_pos), attention_mask=mask, position_ids=pos)
        return self.norm(z)


class Qwen4MTPHead(nn.Module):
    """``mtp.*`` of a Qwen4 checkpoint, built from the trunk's own module classes.

    Forward = llama.cpp ``llama_model_qwen4exp::graph_mtp`` (src/models/qwen4exp.cpp). Qwen4 has no final norm: the
    trunk ends in a hyper-connection mixer over ``hc_count`` residual streams, and the head reads the streams BEFORE
    that mixer (``h_nextn``, ``hc_count * hidden`` wide), not ``last_hidden_state``:

        e_t   = pre_fc_norm_embedding(embed(x_{t+1}))
        h_t,s = pre_fc_norm_hidden(streams_t)[s]                      (RMS per stream)
        z_t,s = fc_embedding(e_t) + fc_hidden(h_t,s)                   (GGUF nextn.eh_proj = [fc_embedding | fc_hidden])
        z     = one indexed-attention decoder layer over the streams (its own hyper-connections and experts)
        out_t = hyper_connection_mixer(z_t)                            -> the trunk's output head; predicts x_{t+2}

    The streams are captured by a forward pre-hook on the trunk's mixer (detached: the head never pushes the trunk),
    so the trunk must have run on the same tokens right before the head; :meth:`forward` checks the shape.
    """

    def __init__(self, model: nn.Module):
        """Build (uninitialised) from ``model`` (the text causal LM the head belongs to)."""
        import copy
        import sys

        super().__init__()
        cfg = model.config
        body = model.get_decoder()
        if mtp_layers(cfg) != 1:
            raise ValueError(f"only a single MTP layer is supported (llama.cpp too); config has {mtp_layers(cfg)}")
        kinds = list(getattr(cfg, "mtp_layer_types", None) or ["indexed_attention"])
        if kinds not in (["indexed_attention"], ["full_attention"]):
            raise ValueError(f"the MTP layer must be an indexed-attention layer; config has {kinds}")
        sub = getattr(cfg, "mtp", None) or {}
        theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta")
        if sub.get("rope_theta") not in (None, theta):
            raise ValueError(f"MTP rope_theta {sub.get('rope_theta')} differs from the trunk's {theta}: not supported")
        attn = [i for i, t in enumerate(cfg.layer_types) if t != "linear_attention"]
        if not attn:
            raise ValueError("the MTP layer is an attention layer; the config declares none")
        mixer = body.hyper_connection_mixer
        layer_cls, mix_cls, norm_cls = type(body.layers[attn[0]]), type(mixer), type(mixer.hc_norm)
        mcfg = copy.deepcopy(cfg)
        mcfg.layer_types, mcfg.num_hidden_layers, mcfg.ple_layer_ids = ["indexed_attention"], 1, []
        self.h, self.hc, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
        self.fc_embedding = nn.Linear(self.h, self.h, bias=False)
        self.fc_hidden = nn.Linear(self.h, self.h, bias=False)
        self.pre_fc_norm_embedding = norm_cls(self.h, eps=eps)
        self.pre_fc_norm_hidden = norm_cls(self.hc * self.h, group_size=self.h, eps=eps)
        self.layers = nn.ModuleList([layer_cls(mcfg, 0)])
        self.hyper_connection_mixer = mix_cls(mcfg, use_combine=False)
        self._cfg = mcfg
        self._mask = sys.modules[type(body).__module__].create_compression_mask
        self._streams: torch.Tensor | None = None
        mixer.register_forward_pre_hook(self._capture)

    def _capture(self, _module, args) -> None:
        self._streams = args[0].detach()

    def forward(self, emb_next: torch.Tensor, hidden: torch.Tensor, rotary: nn.Module,
                first_row: bool = False) -> torch.Tensor:
        """``emb_next`` = embed(x_{t+1}) [B, T, H]; ``hidden`` (the mixed h_t) is unused; returns mixed z [B, T, H].

        ``first_row``: the rows a runtime's drafter holds, one per token: ``emb_next`` = embed(x_k) for EVERY token
        k = 0..T-1, row k paired with the streams of position k-1 and row 0 with zero streams, at positions 0..T-1.
        Row k >= 1 is the training row k-1 plus row 0 in its attention context.
        """
        del hidden
        streams = self._streams
        b, t = emb_next.shape[:2]
        want = (b, t if first_row else t + 1, self.hc * self.h)
        if streams is None or tuple(streams.shape) != want:
            got = None if streams is None else tuple(streams.shape)
            raise RuntimeError(f"Qwen4 MTP head: the trunk's residual streams are {got}, expected {want} "
                               "(run the trunk on the same tokens first)")
        streams = streams[:, :-1].to(emb_next.device)
        if first_row:
            streams = torch.cat([streams.new_zeros(b, 1, streams.shape[-1]), streams], dim=1)
        e = self.pre_fc_norm_embedding(emb_next)
        hs = self.pre_fc_norm_hidden(streams).unflatten(-1, (self.hc, self.h))
        z = (self.fc_embedding(e).unsqueeze(-2) + self.fc_hidden(hs.to(e.dtype))).flatten(-2)
        pos = (torch.arange(t, device=z.device) + (0 if first_row else 1)).view(1, -1).expand(b, -1)  # of x_{t+1}
        mask = self._mask(config=self._cfg, inputs_embeds=emb_next, attention_mask=None, cache=None)
        z = self.layers[0](z, position_embeddings=rotary(z, pos[None].expand(3, b, t)), attention_mask=mask)
        return self.hyper_connection_mixer(z)


def attach(model: nn.Module) -> MTPHead | Qwen4MTPHead:
    """Create ``model.mtp`` (same device/dtype as the trunk's final norm or mixer) and return it."""
    body = model.get_decoder()
    if has_streams(model.config):
        ref = body.hyper_connection_mixer.hc_norm.weight
        head: MTPHead | Qwen4MTPHead = Qwen4MTPHead(model).to(device=ref.device, dtype=ref.dtype)
    else:
        ref = body.norm.weight
        head = MTPHead(model).to(device=ref.device, dtype=ref.dtype)
    if ref.device.type == "cpu":  # same rule as the trunk (ptq.use_torch_kernels): no CUDA-only kernel on the CPU
        from .ptq import use_torch_kernels

        use_torch_kernels(head)
    model.mtp = head
    return head


def checkpoint_mtp_keys(model_dir: Path) -> dict[str, Path]:
    """``mtp.*`` tensor name -> safetensors file, over every ``*.safetensors`` file of ``model_dir``."""
    from safetensors import safe_open

    model_dir = Path(model_dir)
    idx = model_dir / "model.safetensors.index.json"
    out: dict[str, Path] = {}
    if idx.exists():
        for k, f in json.loads(idx.read_text())["weight_map"].items():
            if k.startswith("mtp."):
                out[k] = model_dir / f
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():  # noqa: SIM118 - safe_open is not a dict
                if k.startswith("mtp."):
                    out.setdefault(k, f)
    return out


def load_weights(model: nn.Module, model_dir: Path) -> int:
    """Copy the checkpoint's ``mtp.*`` tensors into ``model.mtp``; every MTP parameter must be found."""
    from safetensors import safe_open

    keys = checkpoint_mtp_keys(model_dir)
    params = {f"mtp.{n}": p for n, p in model.mtp.named_parameters()}
    fused = _per_expert_groups(keys, params)  # fused module param -> per-expert checkpoint keys (bm-909)
    covered = {k for ks in fused.values() for k in ks}
    missing = sorted(set(params) - set(keys) - set(fused))
    extra = sorted(set(keys) - set(params) - covered)
    if missing or extra:
        raise SystemExit(f"MTP tensors do not match the checkpoint: missing {missing[:5]}, unexpected {extra[:5]}")
    by_file: dict[Path, list[str]] = {}
    for k, f in keys.items():
        if k not in covered:
            by_file.setdefault(f, []).append(k)
    with torch.no_grad():
        for f, ks in by_file.items():
            with safe_open(str(f), "pt") as sf:
                for k in ks:
                    t = sf.get_tensor(k)
                    if tuple(t.shape) != tuple(params[k].shape):
                        raise SystemExit(f"{k}: checkpoint {tuple(t.shape)} != module {tuple(params[k].shape)}")
                    params[k].copy_(t.to(params[k].dtype))
        for name, ks in fused.items():
            parts = []
            for k in ks:
                with safe_open(str(keys[k]), "pt") as sf:
                    parts.append(sf.get_tensor(k))
            p = params[name]
            if name.endswith(".gate_up_proj"):  # [E, 2I, H]: gate rows then up rows (HF chunk(2) order)
                n = len(parts) // 2
                t = torch.stack([torch.cat([parts[e], parts[n + e]], 0) for e in range(n)])
            else:  # down_proj [E, H, I]
                t = torch.stack(parts)
            if tuple(t.shape) != tuple(p.shape):
                raise SystemExit(f"{name}: fused per-expert checkpoint {tuple(t.shape)} != module {tuple(p.shape)}")
            p.copy_(t.to(p.dtype))
    return len(params)


def _per_expert_groups(keys: dict, params: dict) -> dict[str, list[str]]:
    """Fused expert params of the module that the checkpoint holds per expert instead.

    Qwen3.5-MoE MTP heads saved as ``...experts.E.{gate,up,down}_proj.weight`` (Cyber-Tiel-Coder-27B-A3B: trunk fused,
    MTP not) while the module has ``...experts.gate_up_proj`` [E, 2I, H] and ``...experts.down_proj`` [E, H, I]. Returns
    ``{param: [gate_0..gate_{E-1}, up_0..up_{E-1}]}`` / ``{param: [down_0..]}``; every expert must be present (a gap is
    refused, never zero-filled).
    """
    out: dict[str, list[str]] = {}
    for name, p in params.items():
        if name in keys or not name.endswith((".experts.gate_up_proj", ".experts.down_proj")) or p.dim() != 3:
            continue
        base, n = name.rsplit(".", 1)[0], p.shape[0]
        projs = ("gate_proj", "up_proj") if name.endswith("gate_up_proj") else ("down_proj",)
        ks = [f"{base}.{e}.{pr}.weight" for pr in projs for e in range(n)]
        have = [k for k in ks if k in keys]
        if not have:
            continue
        if len(have) != len(ks):
            gap = sorted(set(ks) - set(have))
            raise SystemExit(f"MTP {name}: per-expert checkpoint is incomplete ({len(gap)} missing, e.g. {gap[:3]})")
        out[name] = ks
    return out


def save_random_weights(model: nn.Module, out_dir: Path, std: float = 0.05, seed: int = 1) -> Path:
    """Tiny-model helper: random ``mtp.*`` weights (same init rule as omk_qad.tiny) in ``model-mtp.safetensors``."""
    from safetensors.torch import save_file

    head = attach(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in head.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * std)
    sd = {f"mtp.{n}": p.detach().contiguous() for n, p in head.named_parameters()}
    path = Path(out_dir) / "model-mtp.safetensors"
    save_file(sd, str(path))
    del model.mtp
    return path


def check(model_dir: Path, seqs: Path, n_seq: int = 4, tokens: int = 4096, device: str = "cpu",
          ple_table: str = "tern", first_row: bool = False, hnorm: str = "streams") -> dict:
    """Score the head, run as this module runs it, as a draft head on real token sequences (no runtime needed).

    Loads the model and its ``mtp.*`` tensors and forwards the first ``n_seq`` rows of a ``seqs.<part>.jsonl`` file
    that fit ``tokens`` whole. The head's top-1 at position t is scored against the trunk's own top-1 at t+1 (its
    distillation target: the draft-acceptance proxy) and against the real token x_{t+2}; the trunk's top-1 against
    the same tokens is the scale. Generated (``gen``) and context (``ctx``) positions are reported apart: on context
    the trunk itself is not reproducible across float formats (Qwen4-27B: KL 0.34 between a CPU fp32 and a GPU bf16
    run, 2026-12-16), so only ``gen`` says whether the port is right. A wrong port gives chance level.
    ``first_row``: with the drafter's row 0 (first token, zero hidden) in the head's attention context.
    ``hnorm="whole"`` (diagnostic, Qwen4): the hidden's RMS norm taken over all streams at once instead of per
    stream, same weights: which of the two the vendor's head was trained with shows in the agreement.
    """
    from .ids_windows import seq_roles
    from .ptq import load_text_causal_lm

    dtype = torch.float32 if torch.device(device).type == "cpu" else torch.bfloat16
    model, _ = load_text_causal_lm(str(model_dir), device, dtype, ple_table)
    attach(model)
    n_loaded = load_weights(model, Path(model_dir))
    if hnorm == "whole":
        model.mtp.pre_fc_norm_hidden.group_size = None  # one RMS over hc * hidden
    elif hnorm != "streams":
        raise ValueError(f"hnorm {hnorm!r}: streams | whole")
    body, head = model.get_decoder(), model.get_output_embeddings()
    tot = {k: [0, 0, 0, 0] for k in ("gen", "ctx")}  # head = trunk, head = token, trunk = token, positions
    done = 0
    with open(seqs) as f, torch.no_grad():
        for line in f:
            ids, roles = seq_roles(json.loads(line))
            if not 8 <= len(ids) <= tokens:
                continue
            x = torch.tensor([ids], device=device)
            h = body(input_ids=x).last_hidden_state
            trunk = head(h).argmax(-1)[0]  # [T]: prediction of x_{t+1}
            if first_row:
                z = model.mtp(model.get_input_embeddings()(x), h, body.rotary_emb, first_row=True)[:, 1:]
            else:
                z = model.mtp(model.get_input_embeddings()(x[:, 1:]), h[:, :-1], body.rotary_emb)
            draft = head(z).argmax(-1)[0]  # [T-1]: prediction of x_{t+2}
            gen = torch.from_numpy(roles[2:] > 0).to(device)  # the role of the predicted token x_{t+2}
            cols = (draft[:-1] == trunk[1:-1], draft[:-1] == x[0, 2:], trunk[1:-1] == x[0, 2:])
            for key, m in (("gen", gen), ("ctx", ~gen)):
                for c, col in enumerate(cols):
                    tot[key][c] += int((col & m).sum())
                tot[key][3] += int(m.sum())
            done += 1
            if done == n_seq:
                break
    out: dict = {"mtp_tensors": n_loaded, "sequences": done, "first_row": first_row, "hnorm": hnorm}
    for key, (agree, hit, trunk_hit, n) in tot.items():
        out[key] = {"positions": n, "mtp_top1_vs_trunk": round(agree / max(n, 1), 4),
                    "mtp_top1_vs_token": round(hit / max(n, 1), 4),
                    "trunk_top1_vs_token": round(trunk_hit / max(n, 1), 4)}
    return out


def main() -> None:
    """CLI: ``python -m omk_qad.mtp check --model DIR --seqs seqs.<part>.jsonl``."""
    import argparse

    ap = argparse.ArgumentParser(description=check.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--seqs", type=Path, required=True)
    ap.add_argument("--n-seq", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=4096, help="longest sequence taken (whole sequences only)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ple-table", default="tern", help="tern | host | a table file (omk_qad.ple_table build)")
    ap.add_argument("--first-row", action="store_true", help="the drafter's row 0 (zero hidden) is in the context")
    ap.add_argument("--hnorm", default="streams", choices=["streams", "whole"],
                    help="diagnostic: the hidden's RMS norm per stream (the model) or over all streams at once")
    a = ap.parse_args()
    print("MTP_CHECK", json.dumps(check(a.model, a.seqs, a.n_seq, a.tokens, a.device, a.ple_table, a.first_row,
                                        a.hnorm)))


if __name__ == "__main__":
    main()
