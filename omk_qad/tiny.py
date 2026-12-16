# SPDX-License-Identifier: Apache-2.0
"""Tiny random models with the exact architecture of the real QAD targets, for CPU tests.

The config is the reference model's own text config (architecture, rope, attention/linear-attention head
layout, tokenizer, vocab) with only the sizes shrunk, so module names, fused-expert layout and the
llama.cpp converter path are the ones the real model takes. Every IQ2 target input dim stays a multiple
of 256 (the GGML super-block).

  python -m omk_qad.tiny --kind moe   --out DIR   # Qwen3.6-27B-A3B-Coder shape (qwen3_5_moe_text)
  python -m omk_qad.tiny --kind dense --out DIR   # Qwen3.6-27B shape (qwen3_5_text)
  python -m omk_qad.tiny --kind dense_tied --out DIR   # Qwen3.5-4B shape (qwen3_5_text, tied embeddings)
  python -m omk_qad.tiny --kind gemma4_moe --out DIR   # Gemma-4 26B-A4B shape (gemma4_text: sliding + full
                                                       # attention, k=v on full layers, router.proj, softcap)
  python -m omk_qad.tiny --kind qwen4_moe --out DIR    # Qwen4-35B-A3B shape (qwen4_moe: hyper-connections, indexed
                                                       # attention, PLE block with a sharded n-gram table), saved
                                                       # as the multimodal class with a 1-block vision tower and the
                                                       # tokenizer under tokenizer-compat/, like the real checkpoint
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

REFERENCE = {
    "moe": "ManniX-ITA/Qwen3.6-27B-A3B-Coder",
    "dense": "Qwen/Qwen3.6-27B",
    "dense_tied": "Qwen/Qwen3.5-4B",  # the smoke target: one tensor is both the lookup table and the head
    "gemma4_moe": "google/gemma-4-26B-A4B-it",  # bf16 recovery target (tied embeddings, final-logit softcap)
    "qwen4_moe": "Qwen/Qwen4-35B-A3B",  # ternary QAD target (bm-926): its prunes share the architecture
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")

SHRINK = {
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "max_position_embeddings": 4096,
}
SHRINK_MOE = {
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 256,
    "shared_expert_intermediate_size": 256,
}
SHRINK_DENSE = {"intermediate_size": 512}
SHRINK_GEMMA4 = {  # 5 sliding + 1 full layer, as the 26B-A4B's period; head dims keep the 1:2 sliding/full ratio
    "hidden_size": 256,
    "num_hidden_layers": 6,
    "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_global_key_value_heads": 1,
    "head_dim": 64,
    "global_head_dim": 128,
    "intermediate_size": 512,
    "moe_intermediate_size": 256,
    "num_experts": 8,
    "top_k_experts": 2,
    "sliding_window": 64,
    "max_position_embeddings": 4096,
}


SHRINK_QWEN4 = {  # 3 linear + 1 indexed layer (the model's period), PLE on layer 2 (one-indexed) as in the 35B
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "max_position_embeddings": 4096,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 256,
    "shared_expert_intermediate_size": 256,
    "hc_lowrank": 256,  # 4 residual streams of 256 stay (hc_count)
    "ngram_vocab_size_base": 1000,  # 16 hash heads of ~1,000 rows; the row width stays 128 (ple_embed_dim 2048 / 16)
    "make_ngram_vocab_size_divisible_by": 64,
    "split_ngram_parts": 4,  # the checkpoint stores the table as shard_0..3, the model as one tensor
    "indexer_n_heads": 2,
    "indexer_head_dim": 64,
    "indexer_budget": 64,
}
SHRINK_QWEN4_VISION = {
    "depth": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 2,
    "out_hidden_size": 256,
    "num_position_embeddings": 64,
}


def _fuse_experts_on_disk(path: Path) -> None:
    """Rewrite a saved checkpoint with the vendor's fused expert layout.

    One ``experts.gate_up_proj`` [E, 2I, H] and one ``experts.down_proj`` [E, H, I] per block. ``save_pretrained``
    (transformers 5.27) writes ``experts.<e>.gate_proj / up_proj / down_proj .weight`` instead; Qwen4-35B-A3B and its
    prunes ship the fused tensors.
    """
    import re

    from safetensors.torch import load_file, save_file

    sd = load_file(str(path))
    pat = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    groups: dict[str, dict[tuple[int, str], torch.Tensor]] = {}
    for key in list(sd):
        m = pat.match(key)
        if m:
            groups.setdefault(m.group(1), {})[(int(m.group(2)), m.group(3))] = sd.pop(key)
    for prefix, parts in groups.items():
        n = 1 + max(e for e, _ in parts)
        sd[f"{prefix}.gate_up_proj"] = torch.stack(
            [torch.cat([parts[(e, "gate_proj")], parts[(e, "up_proj")]], dim=0) for e in range(n)]
        )
        sd[f"{prefix}.down_proj"] = torch.stack([parts[(e, "down_proj")] for e in range(n)])
    if groups:
        save_file(sd, str(path), metadata={"format": "pt"})


def make_tiny_qwen4(out: Path, seed: int = 0, std: float = 0.05, mtp: bool = False) -> Path:
    """Save a tiny ``Qwen4MoeForConditionalGeneration`` checkpoint laid out like Qwen4-35B-A3B.

    transformers' classes do not carry the MTP head (a checkpoint's ``mtp.*`` tensors are ignored on load). ``mtp``
    adds one random head built by :class:`omk_qad.mtp.Qwen4MTPHead` as ``model-mtp.safetensors`` and puts the
    vendor's config keys back (``mtp_num_hidden_layers``, ``mtp``), which ``save_pretrained`` renames.
    """
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    cfg = json.loads(Path(hf_hub_download(REFERENCE["qwen4_moe"], "config.json")).read_text())
    text, vision = dict(cfg["text_config"]), dict(cfg["vision_config"])
    text.update(SHRINK_QWEN4)
    vision.update(SHRINK_QWEN4_VISION)
    vendor_mtp = {k: text[k] for k in ("mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings") if k in text}
    for key in (
        "mtp",
        "mtp_num_hidden_layers",
        "mtp_use_dedicated_embeddings",
        "full_attention_interval",
        "dtype",
    ):
        text.pop(key, None)
    vision.pop("dtype", None)
    top = {k: v for k, v in cfg.items() if k.endswith("_token_id") or k == "tie_word_embeddings"}
    config = Qwen4MoeConfig(text_config=text, vision_config=vision, **top)
    config.architectures = ["Qwen4MoeForConditionalGeneration"]
    torch.manual_seed(seed)
    model = Qwen4MoeForConditionalGeneration(config)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim >= 2:
                param.normal_(0.0, std)
    model = model.to(torch.bfloat16)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    _fuse_experts_on_disk(out / "model.safetensors")
    compat = out / "tokenizer-compat"
    compat.mkdir(exist_ok=True)
    for fname in TOKENIZER_FILES:
        shutil.copy(
            hf_hub_download(REFERENCE["qwen4_moe"], fname, subfolder="tokenizer-compat"),
            compat / fname,
        )
    # The vendor's config spelling, which save_pretrained rewrites: attention layers are "full_attention" (llama.cpp's
    # converter writes the indexer compress ratio only for layers of that name: a config saying "indexed_attention"
    # exports ratio 0 on every layer and the runtime then attends unpooled, opencoti mail 2903, 2026-12-16).
    saved = json.loads((out / "config.json").read_text())
    saved["text_config"]["layer_types"] = [
        "full_attention" if kind == "indexed_attention" else kind for kind in saved["text_config"]["layer_types"]
    ]
    if mtp:
        for key in ("num_mtp_layers", "mtp_layer_types"):  # the names save_pretrained gives them
            saved["text_config"].pop(key, None)
        saved["text_config"].update(vendor_mtp)
    (out / "config.json").write_text(json.dumps(saved, indent=2))
    if mtp:
        from .mtp import save_random_weights
        from .ptq import load_text_causal_lm

        text_model, _ = load_text_causal_lm(str(out), "cpu", torch.bfloat16)
        save_random_weights(text_model, out, std=std, seed=seed + 1)
    return out


def tiny_text_config(kind: str, mtp: bool = False) -> dict:
    """The reference text config with sizes shrunk (no weights downloaded); ``mtp`` keeps one MTP layer."""
    cfg = json.loads(Path(hf_hub_download(REFERENCE[kind], "config.json")).read_text())
    text = dict(cfg.get("text_config", cfg))
    if kind == "gemma4_moe":
        text.update(SHRINK_GEMMA4)
        return text
    text.update(SHRINK)
    text.update(SHRINK_MOE if kind == "moe" else SHRINK_DENSE)
    if mtp:
        text["mtp_num_hidden_layers"] = 1
        text["mtp_use_dedicated_embeddings"] = False
    else:
        text.pop("mtp_num_hidden_layers", None)
        text.pop("mtp_use_dedicated_embeddings", None)
    return text


def make_tiny(kind: str, out: Path, seed: int = 0, std: float = 0.05, mtp: bool = False) -> Path:
    """Build, randomise and save a tiny model of ``kind`` ("moe" | "dense") with the reference tokenizer.

    ``mtp`` adds one random MTP (nextn) layer saved as ``model-mtp.safetensors`` (checkpoint names ``mtp.*``).
    """
    from transformers import (
        Gemma4ForCausalLM,
        Gemma4TextConfig,
        Qwen3_5ForCausalLM,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeTextConfig,
        Qwen3_5TextConfig,
    )

    if mtp and kind == "gemma4_moe":
        raise ValueError("gemma4_moe has no MTP layer (its drafter is a separate assistant model)")
    if kind == "qwen4_moe":
        return make_tiny_qwen4(out, seed, std, mtp)
    text = tiny_text_config(kind, mtp)
    config_cls, model_cls = {
        "moe": (Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM),
        "gemma4_moe": (Gemma4TextConfig, Gemma4ForCausalLM),
    }.get(kind, (Qwen3_5TextConfig, Qwen3_5ForCausalLM))
    for key in ("model_type", "architectures", "transformers_version", "dtype", "torch_dtype"):
        text.pop(key, None)
    config = config_cls(**text)
    config.architectures = [model_cls.__name__]
    torch.manual_seed(seed)
    model = model_cls(config)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim >= 2:  # 1-D tensors (norms, A_log, dt_bias) keep the model's own init
                param.normal_(0.0, std)
    model = model.to(torch.bfloat16)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    if mtp:
        from .mtp import save_random_weights

        save_random_weights(model, out, std=std, seed=seed + 1)
    for fname in TOKENIZER_FILES:
        if kind == "gemma4_moe" and fname in ("vocab.json", "merges.txt"):  # one tokenizer.json, no BPE files
            continue
        shutil.copy(hf_hub_download(REFERENCE[kind], fname), out / fname)
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=sorted(REFERENCE), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mtp", action="store_true", help="add one random MTP (nextn) layer")
    a = ap.parse_args()
    print(make_tiny(a.kind, a.out, a.seed, mtp=a.mtp))


if __name__ == "__main__":
    main()
