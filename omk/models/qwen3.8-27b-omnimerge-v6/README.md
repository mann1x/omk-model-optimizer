# Qwen3.8-27B OmniMerge v6 — the first dense / hybrid model through the K-FAC ladder

**Published:** [ManniX-ITA/Qwen3.8-27B-Omnimerge-v6](https://huggingface.co/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6)
(BF16 safetensors) · [ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF](https://huggingface.co/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF)
(K-FAC ladder, MTP head kept, vision `mmproj`) · Ollama `mannix/omnimerge-v6` (text and `vision-` tags).

**What it is.** An [OmniMergeKit](https://github.com/mann1x/omnimergekit) merge on `Qwen/Qwen3.8-27B` (task base
`Qwen/Qwen3.6-27B`) of three Qwen3.6-27B reasoning fine-tunes, MLP and MTP head passed through from Qwen3.8 (the merge
recipe is on the model card). Architecture `qwen3_5` / llama.cpp `qwen35`: 64 decoder layers, three gated-deltanet
(linear attention) layers for every full-attention layer, hidden 5120, dense MLP 17408, vocabulary 248,320, one MTP layer
(`blk.64` nextn), untied embeddings, no logit softcap.

This page is about its **requantization**: the published `llama-quantize` ladder (AtomicChat imatrix, 2026-09-09) was
rebuilt with [K-FAC rounding](../../docs/kfac-rounding.md) — the first model of the program without experts.

| | |
|---|---|
| quantization | [K-FAC rounding](../../docs/kfac-rounding.md) of the dense MLP (`gate`/`up`/`down`) **and every attention projection** (16 full-attention layers: q/k/v/o; 48 linear-attention layers: qkv/gate/beta/alpha/ssm_out) of every tier, 64 layers; IQ2_XXS by a seeded QAD that trains all of them on v6's own traffic (§5); combined AtomicChat + QAD-cache imatrix |
| hosts | bs2, one RTX PRO 6000 Blackwell 96 GB per job (GPU0; GPU1 for a third ladder lane) |
| scripts | [`quant/`](quant/) (copies of the run scripts) |

## 1. What changed in the code for a dense model

- `omk_qad.kfac` collected factors only on Gemma-4 MoE layers. It now has a dense-only path: a layer without a MoE block
  gets the dense MLP accumulators alone (`--dense`), the head no longer assumes a logit softcap, and the self-check knows
  the dense case. Tested on a tiny hybrid Qwen3.5 (`omk_qad/tests/test_kfac_dense_cpu.py`): the hooked gate/up/down
  gradients reproduce autograd's weight gradients on a linear-attention layer and on the full-attention layer.
- `--probe-grow N`: the attention-sink cut of `G` (`--drop-grow`) is an absolute gradient norm calibrated on Gemma (10).
  On a new model a probe pass measures the dense gate‖up gradient row norms and the cut is set to their pooled 99th
  percentile — the same "about 1 % of rows" regime the Gemma cut produced.
- `omk_qad.kfac_round --stems dense`.
- Every long stage can be paused and resumed: the QAD cache between shards, the factors between passes, the rounder
  between layers (`--control`; the output is written to `OUT.partial` with a per-layer progress file and appears only
  when complete; a drained run exits 75 and the same command resumes).

## 2. Calibration data

The 11 conversation families of the Gemma-4 agentic program, template-free
([ManniX-ITA/gemma-4-26B-A4B-agentic-sft](https://huggingface.co/datasets/ManniX-ITA/gemma-4-26B-A4B-agentic-sft)),
**re-rendered with the v6 tokenizer and chat template** (`omk_qad.rollouts --history-reasoning strip --seq 16384 --pack`:
assistant-only role masks, earlier turns' reasoning stripped as the template does, 16k packed windows), weighted as the
26B/20B cache: agentic 14.87, opencode 22.90, ifchat_v1 5.73, hermes 3.29, ifchat_v2 2.84, kimi31b 2.64, swe 1.03,
multilingual 0.62, math 0.29, science 0.26, cp 0.19. The older Qwen render of this repository (`mix_v1/v2`, Qwen3.5-4B
tests) has no role masks, 4k windows and lacks hermes, ifchat, kimi31b, math, science and multilingual, so it was not
reused. The assistant turns were written by Gemma-4: they are context only — every label (the cache's top-64, the
factors' sampled tokens) comes from OmniMerge v6 itself.

AtomicChat imatrix: `AtomicChat/calib-corpora` `builds/qwen3.8-27b/calib_train.txt`, all 9,703 chunks (4.97 M tokens,
`--parse-special`), the `imatrix.dat` already on the GGUF repo (sha256 `50f44d8f…`).

## 3. Recipe

1. QAD cache: 768 × 16,384-token windows of the mix (teacher top-64), 4 eval rows per family (44 rows), cache imatrix on
   256 windows.
2. Imatrix: `llama-imatrix --in-file imatrix.dat --in-file cache/imatrix.gguf` (= `omk_qad.train --imatrix-combine`,
   [§4.0.1](../../docs/kfac-rounding.md)).
3. Gate: the BF16 GGUF scored against the HF teacher on the eval rows (KL must be ~0).
4. Factors: 512 windows × 2048 tokens, seed 1, `--dense --down-g diag --drop-grow <probe p99>`; then the attention set
   on the same positions: `--groups attn --match-factors <MLP set>`.
5. Each tier: `llama-quantize --imatrix <combined>` twin with the published v6 overrides (MTP head `blk.64` at Q4_K for
   IQ2_*, IQ3_XXS, IQ3_XS), then `kfac_round --stems dense --qtype auto --ref twin`, both scored (KL / top-1 vs the bf16
   teacher, top-256); then `kfac_round --stems attn --qtype auto --ref <that file>` re-rounds every attention tensor
   at its published type (², [`quant/v6_attn_kfac.sh`](quant/v6_attn_kfac.sh)). Embeddings, the output head and the MTP
   head keep the twin's bytes.

### Preparation time (once per model)

Clean run on bs2 (one RTX PRO 6000 96 GB, 16 CPU threads); failed attempts and idle gaps excluded. Each tier then takes
56–58 min end to end (PTQ + K-FAC rounding + twin score + HF/ollama publish); see
[kfac-rounding §6.3](../../docs/kfac-rounding.md#63-a-dense-model-the-omnimerge-v6-ladder-qwen38-27b-tier-by-tier-and-per-family).

| stage | device | wall time |
|---|---|---:|
| render 11 corpus families (train + eval) | CPU | 7.1 min |
| layout + HF → BF16 GGUF convert (54.7 GB) | CPU | 5.7 min |
| AC imatrix (`llama-imatrix`, AtomicChat corpus, 9,703 chunks x 512 = 5.0 M tokens, `--parse-special`) | GPU | 4 h 23 min — **reused** here from the 2026-09 stock ladder; a model without one pays it once |
| AC imatrix re-save + fused-name remap + check | CPU | 2.5 min |
| **QAD cache**: 768 x 16k windows, teacher top-64 + 4 eval rows per family + cache imatrix | GPU | **82 min** (12.7 s/row for the first 256 rows while the imatrix is collected, 3.25 s/row after) |
| combined imatrix (AC + cache) + check | CPU | < 1 min |
| base-GGUF gate (BF16 GGUF vs the HF teacher, 44 eval rows) | GPU | 7.2 min |
| grow probe (64 windows x 2048) | GPU | 1.6 min |
| **K-FAC dense factors**: 64 layers x 512 windows x 2048, 3 layers/pass | GPU | **3.0 h** (0.96 s/window, peak 92.0 GiB) |
| **K-FAC attention factors** (`--groups attn --match-factors`): same windows, 7 layers/pass | GPU | **80 min** (0.93 s/window, peak 90.2 GiB) |
| **total before the first tier** | | **≈ 5.8 h GPU + 16 min CPU** with the AC imatrix in hand; **≈ 10.2 h GPU** from scratch |

## 4. Results

> **Superseded on 2026-12-07 by the on-policy ladder.** Every tier below was built on the Gemma-trace cache, factors and
> imatrix (agentic traces generated by Gemma-4 26B-A4B, not by v6) and is scored on that corpus's eval set. All 22
> rounded tiers have since been redone on v6's own traffic (new cache, combined AtomicChat + on-policy imatrix, MLP +
> attention factors, grow cut 1.263) and re-published; IQ2_XXS is the on-policy QAD (§5). Scripts:
> [`onpolicy/ladder/`](onpolicy/ladder/) (`v6l_tier.sh` per tier). The on-policy table (211,855 positions, a harder eval
> than the one below — compare within a table only):

| tier | size (GB) | llama-quantize + imatrix | **K-FAC** (MLP + attention) | ΔKL |
|---|---:|---|---|---:|
| Q8_0 | 29.05 | 0.00069 / 0.9890 | **0.00063 / 0.9891** | −9.3 % |
| Q6_K_L | 23.05 | 0.00120 / 0.9864 | **0.00089 / 0.9877** | −26.3 % |
| Q6_K | 22.43 | 0.00129 / 0.9857 | **0.00098 / 0.9873** | −24.6 % |
| Q5_K_L | 20.42 | 0.00210 / 0.9830 | **0.00154 / 0.9851** | −26.4 % |
| Q5_K_M | 19.64 | 0.00218 / 0.9824 | **0.00162 / 0.9844** | −25.5 % |
| Q5_K_S | 18.97 | 0.00234 / 0.9820 | **0.00177 / 0.9840** | −24.5 % |
| Q4_K_L | 17.95 | 0.00605 / 0.9723 | **0.00409 / 0.9772** | −32.4 % |
| Q4_K_M | 17.01 | 0.00611 / 0.9721 | **0.00420 / 0.9768** | −31.3 % |
| Q4_K_S | 15.84 | 0.00705 / 0.9698 | **0.00491 / 0.9754** | −30.4 % |
| IQ4_XS | 15.54 | 0.00755 / 0.9692 | **0.00505 / 0.9749** | −33.1 % |
| IQ4_NL | 16.23 | 0.00734 / 0.9700 | **0.00497 / 0.9751** | −32.3 % |
| Q3_K_XL | 14.82 | 0.02649 / 0.9436 | **0.01388 / 0.9586** | −47.6 % |
| Q3_K_L | 14.95 | 0.02393 / 0.9461 | **0.01239 / 0.9609** | −48.2 % |
| Q3_K_M | 13.71 | 0.02658 / 0.9432 | **0.01397 / 0.9587** | −47.4 % |
| Q3_K_S | 12.26 | 0.05202 / 0.9214 | **0.02293 / 0.9482** | −55.9 % |
| IQ3_M | 12.97 | 0.02519 / 0.9451 | **0.01700 / 0.9565** | −32.5 % |
| IQ3_XS | 12.41 | 0.02859 / 0.9416 | **0.02006 / 0.9530** | −29.8 % |
| IQ3_XXS | 11.70 | 0.04096 / 0.9295 | **0.02644 / 0.9459** | −35.5 % |
| Q2_K | 11.30 | 0.06470 / 0.9135 | **0.04638 / 0.9270** | −28.3 % |
| IQ2_M | 10.61 | 0.07590 / 0.9042 | **0.04791 / 0.9270** | −36.9 % |
| IQ2_S | 10.01 | 0.10578 / 0.8874 | **0.06853 / 0.9131** | −35.2 % |
| IQ2_XS | 9.75 | 0.09447 / 0.8933 | **0.06112 / 0.9183** | −35.3 % |
| IQ2_XXS (QAD, §5) | 9.22 | — | **0.06465 / 0.9190** | — |

Source: [kfac-rounding §6.4](../../docs/kfac-rounding.md#64-the-on-policy-ladder-2026-12-every-v6-tier-re-rounded-on-v6s-own-traffic). The rest of this section is the Gemma-trace record.

Every tier is scored twice on the same 252,634 assistant-token positions of the 44 eval rows (11 families), against the
bf16 teacher's top-256 logits: the `llama-quantize` twin (same combined imatrix, same overrides) and the K-FAC file.
Both files of a tier are byte-identical in size (except the two template tiers, ¹ below). "Rounding error vs RTN" is the
K-FAC objective after rounding relative to round-to-nearest. The ladder is complete: 23 tiers, all published on HF and
ollama; a row is replaced when its tier is re-published.

<!-- tier table: updated by scripts/omnimerge_v6_kfac/v6_tier_row.py -->
| tier | size (GB) | llama-quantize + imatrix | **K-FAC** | ΔKL | rounding error vs RTN | tier wall time |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0 ² | 29.05 | 0.00044 / 0.9915 | **0.00041 / 0.9919** | −6.7 % | 0.475x | 56 min |
| Q6_K_L ² | 23.05 | 0.00074 / 0.9901 | **0.00060 / 0.9907** | −18.9 % | 0.563x | 59 min |
| Q6_K ² | 22.43 | 0.00081 / 0.9899 | **0.00067 / 0.9903** | −17.0 % | 0.563x | 58 min |
| Q5_K_L ² | 20.42 | 0.00137 / 0.9873 | **0.00107 / 0.9890** | −21.4 % | 0.601x | 56 min |
| Q5_K_M ² | 19.64 | 0.00143 / 0.9870 | **0.00115 / 0.9883** | −20.0 % | 0.601x | 57 min |
| Q5_K_S ² | 18.97 | 0.00157 / 0.9863 | **0.00125 / 0.9879** | −20.1 % | 0.599x | 55 min |
| Q4_K_L ² | 17.95 | 0.00405 / 0.9796 | **0.00304 / 0.9827** | −25.0 % | 0.610x | 53 min |
| Q4_K_M ² | 17.00 | 0.00412 / 0.9790 | **0.00311 / 0.9824** | −24.4 % | 0.610x | 58 min |
| IQ4_NL ² | 16.23 | 0.00496 / 0.9769 | **0.00367 / 0.9806** | −26.0 % | 0.584x | 53 min |
| Q4_K_S ² | 15.84 | 0.00481 / 0.9776 | **0.00367 / 0.9809** | −23.6 % | 0.608x | 54 min |
| IQ4_XS ¹ ² | 15.64 | 0.00504 / 0.9767 | **0.00366 / 0.9807** | −27.4 % | 0.581x | 53 min |
| Q3_K_L ¹ ² | 15.31 | 0.01459 / 0.9622 | **0.00714 / 0.9731** | −51.1 % | 0.525x | 58 min |
| Q3_K_XL ¹ ² | 15.18 | 0.01599 / 0.9606 | **0.00821 / 0.9715** | −48.6 % | 0.534x | 54 min |
| Q3_K_M ¹ ² | 14.07 | 0.01614 / 0.9603 | **0.00834 / 0.9714** | −48.3 % | 0.534x | 60 min |
| IQ3_M ¹ ² | 13.33 | 0.01692 / 0.9599 | **0.01154 / 0.9677** | −31.8 % | 0.542x | 56 min |
| IQ3_XS ¹ ² | 12.82 | 0.01946 / 0.9570 | **0.01358 / 0.9659** | −30.2 % | 0.572x | 58 min |
| Q3_K_S ¹ ² | 12.44 | 0.03003 / 0.9462 | **0.01409 / 0.9632** | −53.1 % | 0.546x | 57 min |
| IQ3_XXS ¹ ² | 11.52 | 0.02690 / 0.9488 | **0.01827 / 0.9584** | −32.1 % | 0.601x | 58 min |
| Q2_K ¹ ² | 11.21 | 0.04667 / 0.9340 | **0.03107 / 0.9468** | −33.4 % | 0.589x | 54 min |
| IQ2_M ¹ ² | 10.53 | 0.05280 / 0.9275 | **0.03301 / 0.9459** | −37.5 % | 0.586x | 57 min |
| IQ2_S ¹ ² | 10.02 | 0.07416 / 0.9162 | **0.04727 / 0.9354** | −36.3 % | 0.600x | 63 min |
| IQ2_XS ¹ ² | 9.75 | 0.08137 / 0.9127 | **0.05049 / 0.9331** | −37.9 % | 0.601x | 84 min |
| IQ2_XXS ¹ ² | 9.22 | 0.11417 / 0.8971 | **0.06870 / 0.9232** | −39.8 % | 0.607x | 74 min |

² The attention projections are K-FAC rounded too: attention factors collected on the same cache, windows, seed and
cut as the MLP set (`omk_qad.kfac --groups attn --match-factors`), then `kfac_round --stems attn` on top of the
published MLP K-FAC file, every attention tensor at the type it has there (byte-identical size; every RTN code checked
against the published bytes). Re-published 2026-11-29/30 wherever it lowered KL by more than 0.2 % (all 23 tiers).
On top of the MLP rounding alone:

| tier | size (GB) | MLP K-FAC (attention: llama-quantize bytes) | **+ attention K-FAC** | ΔKL | attention rounding error vs RTN | attention rounding time |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | 29.05 | 0.00043 / 0.9917 | **0.00041 / 0.9919** | −4.6 % | 0.239x | 9.4 min |
| Q6_K_L | 23.05 | 0.00070 / 0.9902 | **0.00060 / 0.9907** | −13.4 % | 0.400x | 8.2 min |
| Q6_K | 22.43 | 0.00077 / 0.9899 | **0.00067 / 0.9903** | −12.3 % | 0.400x | 8.3 min |
| Q5_K_L | 20.42 | 0.00123 / 0.9877 | **0.00107 / 0.9890** | −12.9 % | 0.550x | 8.1 min |
| Q5_K_M | 19.64 | 0.00130 / 0.9876 | **0.00115 / 0.9883** | −12.0 % | 0.550x | 8.0 min |
| Q5_K_S | 18.97 | 0.00142 / 0.9873 | **0.00125 / 0.9879** | −11.8 % | 0.567x | 8.0 min |
| Q4_K_L | 17.95 | 0.00354 / 0.9811 | **0.00304 / 0.9827** | −14.3 % | 0.573x | 8.0 min |
| Q4_K_M | 17.01 | 0.00362 / 0.9808 | **0.00311 / 0.9824** | −14.1 % | 0.573x | 7.8 min |
| IQ4_NL | 16.23 | 0.00423 / 0.9791 | **0.00367 / 0.9806** | −13.1 % | 0.526x | 7.8 min |
| Q4_K_S | 15.84 | 0.00425 / 0.9791 | **0.00367 / 0.9809** | −13.4 % | 0.581x | 7.7 min |
| IQ4_XS | 15.64 | 0.00408 / 0.9795 | **0.00366 / 0.9807** | −10.5 % | 0.559x | 8.1 min |
| Q3_K_L | 15.31 | 0.00739 / 0.9726 | **0.00714 / 0.9731** | −3.4 % | 0.606x | 8.2 min |
| Q3_K_XL | 15.18 | 0.00874 / 0.9703 | **0.00821 / 0.9715** | −6.1 % | 0.580x | 7.7 min |
| Q3_K_M | 14.07 | 0.00886 / 0.9701 | **0.00834 / 0.9714** | −5.8 % | 0.580x | 9.4 min |
| IQ3_M | 13.33 | 0.01240 / 0.9664 | **0.01154 / 0.9677** | −7.0 % | 0.579x | 7.8 min |
| IQ3_XS | 12.82 | 0.01437 / 0.9642 | **0.01358 / 0.9659** | −5.5 % | 0.515x | 8.2 min |
| Q3_K_S | 12.44 | 0.01605 / 0.9604 | **0.01409 / 0.9632** | −12.2 % | 0.516x | 7.7 min |
| IQ3_XXS | 11.52 | 0.02033 / 0.9563 | **0.01827 / 0.9584** | −10.2 % | 0.518x | 8.9 min |
| Q2_K | 11.21 | 0.03290 / 0.9445 | **0.03107 / 0.9468** | −5.6 % | 0.516x | 7.9 min |
| IQ2_M | 10.53 | 0.03505 / 0.9442 | **0.03301 / 0.9459** | −5.8 % | 0.518x | 7.9 min |
| IQ2_S | 10.02 | 0.04974 / 0.9333 | **0.04727 / 0.9354** | −5.0 % | 0.518x | 7.9 min |
| IQ2_XS | 9.75 | 0.05654 / 0.9291 | **0.05049 / 0.9331** | −10.7 % | 0.485x | 8.8 min |
| IQ2_XXS | 9.22 | 0.07673 / 0.9186 | **0.06870 / 0.9232** | −10.5 % | 0.479x | 7.6 min |

The attention rounding takes 7.6–9.4 min per tier, removes 39–76 % of the attention tensors' own predicted error, and
lowers the measured KL by 3.4–14.3 %; the 4–6-bit tiers gain the most (−12 to −14 %), Q8_0 the least (−4.6 %).


Against plain llama-quantize the whole recipe (MLP + attention K-FAC, plus the attention template below 4 bits) removes
6.7 % of the KL at Q8_0, 17–21 % at the 5–6-bit tiers, 23–27 % at the 4-bit tiers, 48–53 % at the 3-bit K-quants
(where the template does half the work, see the second table) and 30–38 % at IQ3 and the 2-bit tiers. The tier wall
time is almost flat (MLP rounding ~38 min at every K-quant width, attention rounding 7.6–9.4 min; the PTQ step shrinks from
6 min at Q4_K_M to under 1 min at Q8_0, publishing grows with the file); the "tier wall time" column is the MLP pass.

**How attention entered the recipe.** With the MLP rounded alone, the gain stopped growing below 3.5 bits: on the 26B
MoE ladder K-FAC took 24-29 % off the 2-bit tiers, here IQ3_M through IQ2_S gained only 13-17 %. The difference was what
got rounded: K-FAC rounded only the three FFN projections, and attention (linear-attention qkv/gate, ssm_out, the
full-attention q/k/v/o) kept llama-quantize's bytes at the tier's own width. That led to two steps: the attention
template (¹, a type choice) and then the attention rounding (², the same K-FAC on attention factors). Swapping only the attention tensors of the published IQ2_M K-FAC file (10.61 GB, KL 0.04386) shows how
much of its error sits there:

| attention in the IQ2_M K-FAC file | size (GB) | KL |
|---|---:|---:|
| as published (tier default) | 10.61 | 0.04386 |
| all IQ3_XXS | 10.01 | 0.04245 |
| all IQ3_S | 10.35 | 0.03740 |
| all Q4_K | 11.31 | 0.03099 |
| all Q8_0 | 14.93 | 0.02917 |
| **template**: linear qkv/gate IQ3_XXS, ssm_out + full q/k/v Q4_K, ssm_alpha/beta Q8_0, attn_output default | **10.53** | **0.03505** |

A third of IQ2_M's KL is attention, and most of it comes back from a few small tensors: per group, ssm_out at Q4_K is
−12 % KL for +0.37 GB, full-attention q/k at Q4_K −11 % for +0.26 GB, ssm_alpha/beta at Q8_0 −5 % for +0.006 GB, while
attn_output and wider linear qkv/gate barely move it. The template keeps the big linear-attention qkv/gate narrow
(IQ3_XXS) and lifts the rest: −20 % KL at a smaller file than the published one, ahead of the published Q2_K
(11.30 GB, 0.04061). At IQ3_M and Q2_K the same story holds (Q8_0 attention: IQ3_M 0.01457 → 0.01049, Q2_K
0.04059 → 0.02697, +~4 GB).

**¹ Attention template.** The rows marked ¹ carry the attention template: linear-attention qkv/gate IQ3_XXS,
ssm_out and full-attention q/k/v Q4_K, ssm_alpha/beta Q8_0, attn_output at the tier default. **full** sets every one of
those tensors to the template type; **lift** only raises the ones below it (nothing goes narrower) and is used from
IQ3_XS up, where llama-quantize already gives linear qkv/gate Q4_K or wider and the full template's IQ3_XXS would narrow
them. IQ2_XS and IQ2_XXS were built with the template; the others were re-published with it spliced into their K-FAC
files (at that step K-FAC rounded only the MLP and kept the twin's attention bytes, so that is the file a rebuild
gave; the attention rounding ² came after, on top of these files). In the main
table their llama-quantize column is **plain** llama-quantize (stock attention, the default `llama-quantize --imatrix`
build) and the K-FAC column is the published file, so ΔKL is the whole recipe; the size is the published file's. The
second table compares the same files against llama-quantize **with the same attention**, so ΔKL there is the K-FAC gain
alone. Tiers from IQ4_NL up are unchanged: there the template gains 0.5-1.4 % at most.

Against llama-quantize **with the same attention template** (both files of the row carry it, byte-identical in size),
ΔKL is the K-FAC gain alone; the main table above has the same tiers against plain llama-quantize (¹):

| tier (template) | size (GB) | llama-quantize + imatrix + attention template | **K-FAC** + attention template | ΔKL |
|---|---:|---:|---:|---:|
| IQ4_XS (lift) | 15.64 | 0.00484 / 0.9772 | **0.00366 / 0.9807** | −24.5 % |
| Q3_K_L (lift) | 15.31 | 0.01137 / 0.9656 | **0.00714 / 0.9731** | −37.2 % |
| Q3_K_XL (lift) | 15.18 | 0.01274 / 0.9641 | **0.00821 / 0.9715** | −35.5 % |
| Q3_K_M (lift) | 14.07 | 0.01290 / 0.9636 | **0.00834 / 0.9714** | −35.3 % |
| IQ3_M (lift) | 13.33 | 0.01519 / 0.9617 | **0.01154 / 0.9677** | −24.1 % |
| IQ3_XS (lift) | 12.82 | 0.01743 / 0.9592 | **0.01358 / 0.9659** | −22.1 % |
| Q3_K_S (full) | 12.44 | 0.02055 / 0.9545 | **0.01409 / 0.9632** | −31.5 % |
| IQ3_XXS (full) | 11.52 | 0.02394 / 0.9516 | **0.01827 / 0.9584** | −23.7 % |
| Q2_K (full) | 11.21 | 0.03979 / 0.9390 | **0.03107 / 0.9468** | −21.9 % |
| IQ2_M (full) | 10.53 | 0.04412 / 0.9343 | **0.03301 / 0.9459** | −25.2 % |
| IQ2_S (full) | 10.02 | 0.05967 / 0.9246 | **0.04727 / 0.9354** | −20.8 % |
| IQ2_XS (full) | 9.75 | 0.06628 / 0.9206 | **0.05049 / 0.9331** | −23.8 % |
| IQ2_XXS (full) | 9.22 | 0.09264 / 0.9070 | **0.06870 / 0.9232** | −25.8 % |

Every template tier is published (2026-11-29): IQ2_S, IQ2_M, Q2_K, Q3_K_S, IQ3_XXS full; IQ3_XS, IQ3_M, Q3_K_M, IQ4_XS,
Q3_K_L, Q3_K_XL lift (IQ2_XS and IQ2_XXS were built with it). IQ4_NL and Q4_K_S keep their K-FAC files: the lift moved
their KL by under 2 % (IQ4_NL 0.00423 → 0.00417, Q4_K_S 0.00425 → 0.00423), so they were not re-published.

**Per family, Q4_K_M** (the published file: MLP + attention K-FAC ²; the middle column is the MLP rounding alone).
The agentic and code families gain 29-45 % KL, while the two largest families (science, multilingual) gain 15-18 %
and hold the pooled figure at -24 %. No family gets worse on either metric.

| family | positions | KL llama-quantize | KL MLP K-FAC | **KL MLP + attention K-FAC** | ΔKL | top-1 llama-quantize | **top-1 K-FAC** | Δtop-1 (pt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| swe | 2,627 | 0.005310 | 0.003933 | **0.002900** | −45.4 % | 97.72 | **97.72** | +0.00 |
| hermes | 12,658 | 0.003031 | 0.002252 | **0.001697** | −44.0 % | 98.32 | **98.72** | +0.40 |
| agentic | 12,164 | 0.004312 | 0.003392 | **0.002714** | −37.1 % | 97.71 | **98.27** | +0.57 |
| kimi31b | 6,369 | 0.005016 | 0.004043 | **0.003208** | −36.0 % | 96.80 | **97.85** | +1.05 |
| cp | 42,023 | 0.003072 | 0.002500 | **0.002091** | −31.9 % | 98.20 | **98.57** | +0.36 |
| ifchat_v1 | 11,374 | 0.007101 | 0.006086 | **0.005009** | −29.5 % | 96.60 | **96.91** | +0.31 |
| opencode | 2,850 | 0.005124 | 0.004292 | **0.003633** | −29.1 % | 97.51 | **97.75** | +0.25 |
| math | 16,691 | 0.002843 | 0.002473 | **0.002123** | −25.3 % | 98.51 | **98.83** | +0.32 |
| ifchat_v2 | 47,174 | 0.004916 | 0.004332 | **0.003793** | −22.8 % | 97.66 | **98.06** | +0.40 |
| science | 49,719 | 0.003814 | 0.003591 | **0.003132** | −17.9 % | 98.04 | **98.29** | +0.24 |
| multilingual | 48,985 | 0.004280 | 0.004048 | **0.003632** | −15.1 % | 97.94 | **98.17** | +0.24 |
| **all** | **252,634** | **0.004116** | **0.003621** | **0.003110** | **−24.4 %** | **97.90** | **98.24** | **+0.34** |

Source: `runs/v6_kfac/ladder/<tier>/{ptq,kfac,attnk/kfac}.eval.json` (the twin scorer's pooled and `families` blocks).

## 5. IQ2_XXS: the on-policy QAD (published 2026-12-06)

The published IQ2_XXS is now a QAD student trained on v6's **own** generations
([kfac-rounding §5.2](../../docs/kfac-rounding.md)): corpus 6,537 × 16k windows (107.1 M tokens), on-policy teacher
cache, on-policy K-FAC factors (MLP + attention, grow cut 1.263), seed = attention+MLP K-FAC rounding, one pass of QAD
(6,537 steps, 58 h 46 min), exported with the run's own encoders. Scripts: [`onpolicy/`](onpolicy/),
[`quant/v6_qad_onpolicy_final_export.sh`](quant/v6_qad_onpolicy_final_export.sh),
[`quant/v6_qad_onpolicy_pub.sh`](quant/v6_qad_onpolicy_pub.sh).

| IQ2_XXS (9.22 GB) | on-policy eval | Gemma-trace eval |
|---|---:|---:|
| previous file (K-FAC, Gemma-trace recipe) | 0.11779 / 0.8853 | 0.06870 / 0.9232 |
| **on-policy QAD (published)** | **0.06465 / 0.9190** | 0.06880 / 0.9234 |
| IQ2_XS (9.75 GB, Gemma-trace recipe) | 0.07528 / 0.9075 | 0.05049 / 0.9331 |

It ships with the same sampling as every other tier (no anti-repetition parameters). The previous seeded QAD on the
Gemma-trace cache (§5.1 of the doc, 0.05569 on that eval) was never published.

## Known gaps

- Embeddings, the output head and the MTP head keep the `llama-quantize` rounding (no factors).

## Cards

- `cards/v6_gguf_card.md` — the GGUF repo card (K-FAC tier table, attention template, artifact links); the live HF README is byte-identical to this file (last pushed 2026-12-09).
- `cards/v6_gguf_card.hf_live.md` — snapshot of the live HF card (2026-11-28) it was edited from.
