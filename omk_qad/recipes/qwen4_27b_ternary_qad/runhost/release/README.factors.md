---
license: apache-2.0
base_model: ManniX-ITA/Qwen4-27B-A3B-Coder
tags:
- k-fac
- ternary
- quantization
- omk-model-optimizer
---

# Qwen4-27B-A3B-Coder — K-FAC factors of the routed experts

The per-expert K-FAC factors used to round the routed experts of
[ManniX-ITA/Qwen4-27B-A3B-Coder](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder) to ternary (the step-0 seed of
[Qwen4-27B-A3B-Coder-Ternary-GGUF](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF)), built with
[omk-model-optimizer](https://github.com/mann1x/omk-model-optimizer) (`omk_qad.kfac`). The QAD cache, seeds and the
trained checkpoint are in [Qwen4-27B-A3B-Coder-Ternary-QAD-assets](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-QAD-assets).

- `layer_NN.pt` (40 layers): for each routed expert, `A = E[x xᵀ]` (input second moment) and `G = E[g gᵀ]` (output
  gradient), so `H ≈ G ⊗ A` per expert, however rarely it is routed.
- `meta.json`: collection arguments (512 windows × 2,048 tokens, seed 1, `--down-g diag`), the QAD cache identity
  (`578b5e9344104de2`) and the window rows.

Use: `omk_qad.kfac_round --stems qwen_routed --qtype PTQ1_0 --ternary-layout LAYOUT --factors <this repo>
--save-latents ...` (recipe: `omk_qad/recipes/qwen4_27b_ternary_qad`, method:
[K-FAC rounding §6.7](https://github.com/mann1x/omk-model-optimizer/blob/omk-main/omk/docs/kfac-rounding.md)).
A factor set applies only to the exact model it was collected on.

## License

Apache-2.0, as the base model.
