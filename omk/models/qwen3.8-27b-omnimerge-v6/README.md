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
| quantization | [K-FAC rounding](../../docs/kfac-rounding.md) of the dense MLP (`gate`/`up`/`down`, 64 layers) of every tier; combined AtomicChat + QAD-cache imatrix |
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
4. Factors: 512 windows × 2048 tokens, seed 1, `--dense --down-g diag --drop-grow <probe p99>`.
5. Each tier: `llama-quantize --imatrix <combined>` twin with the published v6 overrides (MTP head `blk.64` at Q4_K for
   IQ2_*, IQ3_XXS, IQ3_XS), then `kfac_round --stems dense --qtype auto --ref twin`, both scored (KL / top-1 vs the bf16
   teacher, top-256). Attention, linear attention, embeddings and the MTP head keep the twin's bytes.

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
| **total before the first tier** | | **≈ 4.5 h GPU + 16 min CPU** with the AC imatrix in hand; **≈ 8.9 h GPU** from scratch |

## 4. Results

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
| IQ2_XXS ¹ | 9.22 | 0.11417 / 0.8971 | **0.07673 / 0.9186** | −32.8 % | 0.607x | 74 min |

² The attention projections are K-FAC rounded too (attention factors collected on the same cache, windows, seed and cut as the MLP set; every attention tensor keeps the published file's type, so the size is unchanged). Re-published 2026-11-29/30 wherever it lowered KL by more than 0.2 %.

The gain grows as the bit width falls: at Q8_0 the quantization error is already near the scorer's floor, at Q4_K_M
K-FAC removes an eighth of it, at the 3-bit K-quants a quarter (Q3_K_M/L/XL −25 to −27 %).

**Below 3.5 bits the gain stops growing, and attention is why.** IQ3_M through IQ2_S gain only 13–17 % (the 26B MoE
ladder: 24–29 % at 2 bits). K-FAC rounds only the three MLP projections of this dense/hybrid model; attention
(linear-attention qkv/gate, ssm_out, full-attention q/k/v/o) keeps llama-quantize's bytes, at the tier's own width.
Swapping only the attention tensors of the published IQ2_M K-FAC file shows how much error sits there:

| attention in the IQ2_M K-FAC file | size (GB) | KL |
|---|---:|---:|
| as published (tier default) | 10.61 | 0.04386 |
| all IQ3_XXS | 10.01 | 0.04245 |
| all IQ3_S | 10.35 | 0.03740 |
| all Q4_K | 11.31 | 0.03099 |
| all Q8_0 | 14.93 | 0.02917 |
| **template**: linear qkv/gate IQ3_XXS, ssm_out + full q/k/v Q4_K, ssm_alpha/beta Q8_0, attn_output default | **10.53** | **0.03505** |

A third of IQ2_M's KL is attention, and a few small tensors carry most of it: ssm_out at Q4_K −12 % KL for +0.37 GB,
full-attention q/k at Q4_K −11 % for +0.26 GB, ssm_alpha/beta at Q8_0 −5 % for +0.006 GB; attn_output and a wider
linear qkv/gate barely move it. The template keeps the large linear qkv/gate narrow and lifts the rest: −20 % KL at a
smaller file than the published IQ2_M, ahead of the published Q2_K (11.30 GB, 0.04061).

**¹ Attention template.** The rows marked ¹ carry the attention template: linear-attention qkv/gate IQ3_XXS,
ssm_out and full-attention q/k/v Q4_K, ssm_alpha/beta Q8_0, attn_output at the tier default. **full** sets every one of
those tensors to the template type; **lift** only raises the ones below it (nothing goes narrower) and is used from
IQ3_XS up, where llama-quantize already gives linear qkv/gate Q4_K or wider and the full template's IQ3_XXS would narrow
them. IQ2_XS and IQ2_XXS were built with the template; the others were re-published with it spliced into their K-FAC
files (K-FAC rounds only the MLP and keeps the twin's attention bytes, so that is the file a rebuild gives). In the main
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
| IQ2_XXS (full) | 9.22 | 0.09264 / 0.9070 | **0.07673 / 0.9186** | −17.2 % |

**Per family, Q4_K_M.** The agentic and code families gain 16–26 % KL; the two largest families (science,
multilingual) gain 5–6 % and hold the pooled figure at −12 %. No family gets worse on either metric.

| family | positions | KL llama-quantize | **KL K-FAC** | ΔKL | top-1 llama-quantize | **top-1 K-FAC** | Δtop-1 (pt) |
|---|---:|---:|---:|---:|---:|---:|---:|
| swe | 2,627 | 0.005310 | **0.003933** | −25.9 % | 97.72 | **97.79** | +0.08 |
| hermes | 12,658 | 0.003031 | **0.002252** | −25.7 % | 98.32 | **98.50** | +0.18 |
| agentic | 12,164 | 0.004312 | **0.003392** | −21.3 % | 97.71 | **98.12** | +0.41 |
| kimi31b | 6,369 | 0.005016 | **0.004043** | −19.4 % | 96.80 | **97.33** | +0.53 |
| cp | 42,023 | 0.003072 | **0.002500** | −18.6 % | 98.20 | **98.45** | +0.25 |
| opencode | 2,850 | 0.005124 | **0.004292** | −16.2 % | 97.51 | **97.82** | +0.32 |
| ifchat_v1 | 11,374 | 0.007101 | **0.006086** | −14.3 % | 96.60 | **96.78** | +0.18 |
| math | 16,691 | 0.002843 | **0.002473** | −13.0 % | 98.51 | **98.66** | +0.16 |
| ifchat_v2 | 47,174 | 0.004916 | **0.004332** | −11.9 % | 97.66 | **97.88** | +0.22 |
| science | 49,719 | 0.003814 | **0.003591** | −5.9 % | 98.04 | **98.08** | +0.04 |
| multilingual | 48,985 | 0.004280 | **0.004048** | −5.4 % | 97.94 | **98.05** | +0.11 |
| **all** | **252,634** | **0.004116** | **0.003621** | **−12.0 %** | **97.90** | **98.08** | **+0.18** |

Source: `runs/v6_kfac/ladder/<tier>/{ptq,kfac}.eval.json` (the twin scorer's pooled and `families` blocks).

## Known gaps

- Only the MLP is re-rounded; the gated-deltanet and attention projections keep the `llama-quantize` rounding
  (at IQ2_XS / IQ2_XXS with the attention template's types, see ¹).
- All 23 published tiers are K-FAC rounded, the `_L` (embed/output Q8_0), Q3_K_XL/L/S and Q2_K tiers included;
  the non-MLP tensors of every tier keep the stock rounding with the combined imatrix.

## Cards

- `cards/v6_gguf_card.md` — the GGUF repo card (K-FAC tier table, attention template, artifact links); published to HF on 2026-11-29, the live README is byte-identical to this file.
- `cards/v6_gguf_card.hf_live.md` — snapshot of the live HF card (2026-11-28) it was edited from.
