---
license: apache-2.0
base_model: ManniX-ITA/Qwen4-27B-A3B-Coder
tags:
- ternary
- quantization
- qad
- gguf
- omk-model-optimizer
---

# Qwen4-27B-A3B-Coder ternary — QAD run-8 assets

Everything behind [ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF)
(PTQ1_0 / PQ2_0 and their IQ4NL variants), built with
[omk-model-optimizer](https://github.com/mann1x/omk-model-optimizer) (`omk_qad`). With these files the published GGUFs
can be re-exported bit for bit, audited, or used as the start of a new QAD run, without repeating the GPU work
(≈ 1 day of K-FAC rounding and cache building plus 5,318 QAD steps on 2× RTX PRO 6000).
The K-FAC factors of the routed experts live in a separate repo, `Qwen4-27B-A3B-Coder-Ternary-v2-kfac-factors` (84.6 GB).

## Contents

| path | what | size |
|---|---|---:|
| `checkpoint/` | `final.pt`: the trained run-8 latents (routed experts + MTP head, ternary export format) and the run state / log | 64.5 GB |
| `cache/` | QAD cache: 84 shards of 16,384-token windows with the BF16 teacher's top-64 logits; `eval.pt` = the held-out eval set (305 windows, 1,202,514 scored positions) every KL / top-1 number on the card is measured on; `imatrix.gguf` / `.pt` / `.folded.pt` = the cache imatrix | 34 GB |
| `seeds/` | the step-0 ternary seed: K-FAC/GPTQ-rounded latents of the routed experts per layer (`PTQ1_0`, `qwen_routed` stems), with the identity of the factors and imatrix used | 46 GB |
| `layout/` | the ternary tensor layout (which tensors are trained, their export type, sign tags) | 0.8 GB |
| `windows/` | the rendered training and eval windows (`*.roles.jsonl`: token ids + per-token role mask, by source) | 0.8 GB |
| `ple_table/` | the per-layer-embedding tables of the IQ4NL variants (`ple_iq4_nl.from_IQ2_M`) and of PQ2_0 (`ple_q2_0`) | 17 GB |
| `wandb_export/` | the complete W&B record of run 8: config, every logged row, system metrics, console log | 58 MB |

## Run 8 in short

Trained: the routed experts and the MTP head (24.8 B parameters), in the exact format they are exported in. Everything else
(attention, shared experts, `hc_*`, `ssm_alpha/beta`) is frozen at its export quantization (attention Q6_K, 8-bit = Q8_0).
5,318 steps, lr 1e-5 (warm-up 100), 16,384-token windows, KD on the teacher's top-64 logits, generated positions only.
Final eval: KL 0.2283, top-1 0.8592 (step 0: 0.5362 / 0.7696).

Corpus: mostly agentic sessions, opencode, tool use and instruction chat; competitive programming and math are thin
(31 and 37 rows). The benchmarks on the GGUF card show the consequence: level with a classic IQ2_XXS on direct-answer
tasks, weaker on long reasoning (LiveCodeBench, AIME).

## License

Apache-2.0, as the base model.
