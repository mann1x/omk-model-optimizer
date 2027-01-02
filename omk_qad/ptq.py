# SPDX-License-Identifier: Apache-2.0
"""PTQ of any HF causal LM to the census policy, exported as a ModelOpt GGML-packed HF checkpoint.

This is (a) the PTQ floor every QAD run must beat and (b) the producer of the packed checkpoint that
omk_qad.gguf_export turns into a GGUF. Text-only: multimodal checkpoints are loaded as their text causal LM.

  python -m omk_qad.ptq --model DIR --out DIR [--policy routed_experts=iq2_xxs,...] [--algorithm max|imatrix]
                        [--calib-text FILE] [--calib-seqs 16] [--seq 512] [--device cpu|cuda:N]
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn

from .census import build_quant_cfg, run_census

_TORCH_KERNELS = {  # linear-attention kernel attribute -> the modeling module's torch implementation
    "causal_conv1d_update": "torch_causal_conv1d_update",
    "chunk_gated_delta_rule": "torch_chunk_gated_delta_rule",
    "recurrent_gated_delta_rule": "torch_recurrent_gated_delta_rule",
}


def use_torch_kernels(model: nn.Module) -> int:
    """Bind the torch linear-attention kernels on a model that runs on the CPU; returns the layers rebound.

    transformers binds causal-conv1d / fla (CUDA / Triton only) whenever CUDA is VISIBLE, not when the model is on
    a GPU, so a CPU model in a process that sees a GPU dies in ``causal_conv1d_fwd`` (``x.is_cuda()``). Each
    Qwen3.5-style mixer gets the torch functions of its own modeling module, and the fla FusedRMSNormGated its
    torch RMSNormGated twin (same weight, eps, SiLU gate) -- exactly what transformers binds with CUDA hidden.

    transformers >= 5.2x (bm-935, 5.27 on bs2) has no per-layer kernel attributes any more: ``causal_conv1d_fn`` /
    ``chunk_gated_delta_rule`` are functions of the modeling module behind ``use_kernel_func_from_hub_with_fallback``,
    which falls back to their torch reference for CPU tensors by itself. Rebinding a module function would also
    change every GPU model of the process, so such a mixer (a layer with ``conv1d`` whose module has
    ``causal_conv1d_forward``) only gets the norm twin; it is counted all the same. Before this, the loop matched no
    layer at all under 5.27 and returned 0.
    """
    import sys

    n = 0
    for m in model.modules():
        mod = sys.modules[type(m).__module__]
        legacy = hasattr(m, "causal_conv1d_fn")
        if not legacy and not (hasattr(m, "conv1d") and hasattr(mod, "causal_conv1d_forward")):
            continue
        if legacy:
            m.causal_conv1d_fn = None  # None = the module's own F.conv1d path
            for attr, fn in _TORCH_KERNELS.items():
                if hasattr(m, attr):
                    if not hasattr(mod, fn):
                        raise RuntimeError(f"{type(m).__name__}.{attr}: {mod.__name__} has no {fn} to run on the CPU")
                    setattr(m, attr, getattr(mod, fn))
        fused = getattr(mod, "FusedRMSNormGated", None)
        norm = getattr(m, "norm", None)
        if fused is not None and isinstance(norm, fused):
            twin = [c for c in vars(mod).values()
                    if isinstance(c, type) and c is not fused and c.__name__.endswith("RMSNormGated")]
            if len(twin) != 1:
                raise RuntimeError(f"{type(m).__name__}.norm: no unique torch RMSNormGated in {mod.__name__}")
            cpu_norm = twin[0](norm.hidden_size, eps=norm.eps)
            cpu_norm.weight = norm.weight  # the same Parameter: optimizers / state dicts are untouched
            m.norm = cpu_norm
        n += 1
    return n


def sdpa_without_gqa() -> None:
    """Make transformers expand K/V to the query heads before SDPA instead of passing ``enable_gqa``.

    With no attention mask (causal layers) transformers hands SDPA the unexpanded KV heads (``enable_gqa``). On torch
    2.10 only the MATH kernel takes that: mem-efficient wants equal head counts and flash stops at head_dim 256, so
    Gemma-4's head_dim-512 global layers (16 q / 2 kv heads) built the full score matrix -- 43 GiB extra at 1 x 16384,
    forward only, and the anchor pass OOMed asking for 64 GiB (bm-889, 2026-10-25). Expanded K/V (~256 MB per such
    layer at 16k) run the mem-efficient kernel. Process-wide and idempotent.
    """
    import transformers.integrations.sdpa_attention as sdpa

    sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False  # (mask, key) up to 5.9, (mask, key, value) in 5.27


QWEN4_INDEXER_SCORES = "scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))"
QWEN4_INDEXER_SCORES_LEAN = (
    "scores = torch.bmm(q.float().flatten(1, 2), k.transpose(-1, -2).float()).unflatten(1, q.shape[1:3])")


def qwen4_lean_indexer() -> bool:
    """Make Qwen4's sparse-attention indexer score its key groups without a quadratic temporary; False = no Qwen4.

    transformers 5.27 scores queries [B, T, H, d] against pooled keys [B, d, T/4] with a broadcast ``torch.matmul``,
    which materializes the keys once per query: [B*T, d, T/4] float32, 128 GiB at 16,384 tokens (the teacher forward
    of the pruned 27B died asking for it, 2026-12-16). The same product as one ``bmm`` over the batch needs the
    result only, [B, T*H, T/4] = 1 GiB. The vendor's forward is re-compiled with that one statement replaced, so
    everything else stays the installed version's; a transformers without that exact statement is refused.
    Process-wide and idempotent.
    """
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as mod
    except ImportError:
        return False
    import inspect
    import textwrap

    cls = mod.Qwen4MoeTextQSAIndexer
    if getattr(cls, "_omk_lean_scores", False):
        return True
    src = textwrap.dedent(inspect.getsource(cls.forward))
    if src.count(QWEN4_INDEXER_SCORES) != 1:
        raise SystemExit("qwen4_lean_indexer: this transformers scores the indexer differently; check "
                         "Qwen4MoeTextQSAIndexer.forward and update omk_qad.ptq")
    scope: dict = {}
    # the vendor's own code with one statement changed
    exec(compile(src.replace(QWEN4_INDEXER_SCORES, QWEN4_INDEXER_SCORES_LEAN),
                 f"<omk_qad lean {cls.__name__}.forward>", "exec"), mod.__dict__, scope)
    cls._omk_vendor_forward = cls.forward
    cls.forward = scope["forward"]
    cls._omk_lean_scores = True
    return True


def load_text_causal_lm(model_dir: str, device: str, dtype: torch.dtype = torch.bfloat16, ple_table: str = "dense"):
    """The text causal LM of ``model_dir`` (vision tower / MTP head not loaded) and its tokenizer.

    ``ple_table`` (Qwen4's n-gram table, see :mod:`omk_qad.ple_table`; no effect on a model without one): ``dense``
    loads it like any weight; ``host`` keeps the checkpoint's values on the host as a frozen buffer; ``tern`` or the
    path of a built table file make it a packed per-row ternary table on ``device``. For anything but ``dense`` the
    model is loaded on the host first and moved once the table is replaced.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_dir).get_text_config()
    if getattr(config, "indexer_budget", None):
        qwen4_lean_indexer()
    # A multimodal checkpoint (e.g. Gemma4ForConditionalGeneration) nests the text model under
    # model.language_model.*; the text-only class wants model.*. transformers remaps this for some families
    # (Qwen3.5) but not all (Gemma-4, 5.5.0): there every weight came up MISSING and silently random.
    index, single = Path(model_dir) / "model.safetensors.index.json", Path(model_dir) / "model.safetensors"
    if index.exists():
        keys = list(json.loads(index.read_text())["weight_map"])
    elif single.exists():  # one-file checkpoint (e.g. Gemma-4 E2B): the keys are in its header
        from safetensors import safe_open

        with safe_open(str(single), "pt") as f:
            keys = list(f.keys())
    else:
        keys = []
    nested = any(k.startswith("model.language_model.") for k in keys)
    remap = {r"^model\.language_model\.": "model."} if nested else None
    staged = ple_table != "dense" and any(".ple_embedding.ngram_embedding." in k for k in keys)
    model, info = AutoModelForCausalLM.from_pretrained(model_dir, config=config, dtype=dtype, key_mapping=remap,
                                                       device_map={"": "cpu" if staged else device},
                                                       output_loading_info=True)
    out_emb = model.get_output_embeddings()
    tied = out_emb is not None and out_emb.weight is model.get_input_embeddings().weight
    missing = [k for k in info["missing_keys"] if not (tied and k == "lm_head.weight")]
    if missing:
        raise SystemExit(f"{model_dir}: {len(missing)} weights not in the checkpoint (would be random), e.g. "
                         f"{sorted(missing)[:3]}")
    if staged:
        from .ple_table import install, to_device

        install(model, ple_table, dtype)
        to_device(model, device)
    if torch.device(device).type == "cpu":
        use_torch_kernels(model)
    else:
        sdpa_without_gqa()
    model.eval()
    # Qwen4: the root holds the vendor's own tokenizer (remote code + tiktoken.model); the standard files the trainer
    # and the GGUF converter read are in tokenizer-compat/.
    compat = Path(model_dir) / "tokenizer-compat"
    use_compat = (compat / "tokenizer.json").exists() and not (Path(model_dir) / "tokenizer.json").exists()
    return model, AutoTokenizer.from_pretrained(str(compat if use_compat else model_dir))


def calib_batches(tokenizer, path: str, n_seqs: int, seq: int, seed: int = 0) -> list[torch.Tensor]:
    """``n_seqs`` token windows of length ``seq`` from a text file, or random tokens when no file is given."""
    if path:
        ids = tokenizer(Path(path).read_text(), return_tensors="pt").input_ids[0]
        if ids.numel() < seq:
            raise ValueError(f"calibration text has {ids.numel()} tokens, fewer than one window of {seq}")
        step = max(1, (ids.numel() - seq) // max(1, n_seqs - 1))
        return [ids[i * step : i * step + seq].unsqueeze(0) for i in range(n_seqs)]
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, tokenizer.vocab_size, (1, seq), generator=g) for _ in range(n_seqs)]


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--policy", default="", help="comma list class=format overriding the default policy")
    ap.add_argument("--algorithm", default="max", help="ModelOpt calibration algorithm (max | imatrix | ...)")
    ap.add_argument("--calib-text", default="")
    ap.add_argument("--calib-seqs", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    t0 = time.time()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"RUN_REFUSED ptq: {a.out} is not empty (an export is never overwritten)")
    model, tok = load_text_causal_lm(a.model, a.device)
    policy = dict(kv.split("=", 1) for kv in a.policy.split(",") if kv)
    census = run_census(model, policy)
    print(census.table(), flush=True)
    if "MISMATCH" in census.table():
        raise SystemExit("census does not cover every parameter; refusing to quantize")
    cfg = build_quant_cfg(census, algorithm=a.algorithm)
    batches = calib_batches(tok, a.calib_text, a.calib_seqs, a.seq)

    def forward_loop(m):
        with torch.no_grad():
            for b in batches:
                m(input_ids=b.to(a.device))

    if a.algorithm != "max":  # statistics need the per-expert eager loop (grouped_mm bypasses F.linear hooks)
        model.config._experts_implementation = "eager"
    mtq.quantize(model, cfg, forward_loop)
    part = a.out.with_name(a.out.name + ".partial")  # built aside, renamed when complete: a kill leaves no a.out
    if part.exists():
        shutil.rmtree(part)  # a killed ptq: incomplete by construction
    part.mkdir(parents=True)
    export_hf_checkpoint(model, export_dir=part)
    tok.save_pretrained(part)
    for extra in ("chat_template.jinja",):
        src = Path(a.model) / extra
        if src.exists():
            (part / extra).write_bytes(src.read_bytes())
    (part / "omk_census.json").write_text(json.dumps(census.to_json(), indent=1))
    (part / "omk_ptq.json").write_text(
        json.dumps({"model": a.model, "policy": policy, "algorithm": a.algorithm, "calib_text": a.calib_text,
                    "calib_seqs": a.calib_seqs, "seq": a.seq, "seconds": round(time.time() - t0, 1)}, indent=1)
    )
    if a.out.exists():
        a.out.rmdir()  # empty (checked before quantizing)
    os.replace(part, a.out)
    print(f"exported {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
