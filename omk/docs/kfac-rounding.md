# K-FAC rounding — curvature-aware GGUF quantization, how to build a ladder, and seeding a QAD from it

**In one paragraph.** `llama-quantize` rounds each weight row so that `Σ imatrix[col] · Δ²` is small: a diagonal,
input-side-only picture of how much a rounding error hurts. K-FAC rounding keeps the *whole* per-layer curvature of
the model's loss around its full-precision weights, `H ≈ G ⊗ A`, and re-rounds the MLP tensors of a finished
`llama-quantize` GGUF against it — on a dense/hybrid model (Omnimerge-v6) **the attention projections too**, full and
linear attention, with factors of their own — with the real llama.cpp encoders, so the output is a GGUF of **exactly
the same layout, types, size and metadata** as the stock tier — only the payload bytes of the re-rounded tensors
differ — and it runs on stock llama.cpp and ollama. Measured on the two published Gemma-4 agentic models with a held-out top-256 KL twin
test (same bytes, same rows, same kernels), it removes 6 % (Q8_0) to 41 % (Q3_K_M) of the quantization KL at identical
file size, 17 % at Q4_K_M and 24 % at IQ4_XS. The same machinery produces the **seed of a QAD run**: the 2-bit
IQ2_XXS tiers start from the K-FAC rounding instead of round-to-nearest and train from there; on v6 the seed covers
every rounded tensor (MLP + attention) and the QAD trains every quantized tensor, attention included ([§5.1](#51-a-dense--hybrid-model-the-v6-iq2_xxs-qad)).

New to the pipeline? [§9](#9-the-quantization-workflow-end-to-end) explains every stage (imatrix, QAD cache, factors,
rounding, QAD): what it needs, what it produces, why, its limits, and what a new model needs.

Used for every tier of [ManniX-ITA/gemma-4-26B-A4B-agentic-GGUF](https://huggingface.co/ManniX-ITA/gemma-4-26B-A4B-agentic-GGUF)
and [ManniX-ITA/gemma-4-20B-v9-agentic-GGUF](https://huggingface.co/ManniX-ITA/gemma-4-20B-v9-agentic-GGUF)
(IQ2_XXS = the seeded QAD), [ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF](https://huggingface.co/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF)
(dense / hybrid, MLP + attention, on-policy recipe; IQ2_XXS = the on-policy QAD) and
[ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF)
(hybrid MoE: routed + shared expert + attention). Model folders with every script as run:
[`models/gemma-4-26b-a4b`](../models/gemma-4-26b-a4b/README.md) (`kfac/`),
[`models/gemma-4-20b-v9-agentic`](../models/gemma-4-20b-v9-agentic/README.md) (`quant/`),
[`models/qwen3.8-27b-omnimerge-v6`](../models/qwen3.8-27b-omnimerge-v6/README.md) (`quant/`, `onpolicy/`),
[`models/cyber-tiel-coder-27b-a3b`](../models/cyber-tiel-coder-27b-a3b/README.md) (`corpus/`, `kfac/`, `publish/`).

Contents: [1. What K-FAC is](#1-what-k-fac-is) · [2. Where it comes from: OBS, OBQ, GPTQ](#2-where-it-comes-from-obs-obq-gptq-and-what-this-adds) ·
[3. How the pieces fit](#3-how-the-pieces-fit) · [4. How to build a K-FAC ladder](#4-how-to-build-a-k-fac-ladder-step-by-step) ·
[5. Seeding a QAD](#5-seeding-a-qad-the-iq2_xxs-tiers) · [6. Results](#6-results) · [7. Limits and what the probes taught](#7-limits-and-what-the-probes-taught) ·
[8. References](#8-references) · [9. The quantization workflow end to end](#9-the-quantization-workflow-end-to-end).

## 1. What K-FAC is

**K-FAC = Kronecker-Factored Approximate Curvature** ([Martens & Grosse, 2015](../../docs/papers/1503.05671v7.pdf)). It is an approximation of a neural
network's curvature matrix — the Fisher information matrix, which at a well-trained model equals the Gauss-Newton
Hessian of the loss — that is small enough to store and invert per layer.

For one linear layer `y = W x` (W is `out × in`) the exact Fisher of the `out·in` weights is a dense
`(out·in) × (out·in)` matrix: for a 2816 × 1408 expert that is 4 million × 4 million entries, impossible to hold.
K-FAC observes that the gradient of the loss with respect to W is an outer product, `∇_W L = g xᵀ` with `x` the layer
input and `g = ∂L/∂y` the gradient at the layer output, so the Fisher `E[vec(g xᵀ) vec(g xᵀ)ᵀ]` is approximated by the
**Kronecker product of two small second-moment matrices**:

```
H  ≈  G ⊗ A        A = E[x xᵀ]   (in × in,  the layer's input covariance)
                   G = E[g gᵀ]   (out × out, the covariance of the loss gradient at the layer output)
```

The approximation assumes the input and the output gradient are statistically independent; it is the standard
assumption behind K-FAC as an optimizer (natural-gradient preconditioning) and it holds well enough here, where it is
used not to train but to **measure the loss of a weight perturbation**. With Δ the perturbation of W (for us, the
rounding error `Q(W) − W`), the second-order loss increase is a quadratic form that K-FAC turns into two small
matrix products per layer:

```
L(Δ)  ≈  ½ vec(Δ)ᵀ H vec(Δ)  ≈  ½ tr(Δ A Δᵀ G)          gradient:  ∂L/∂Δ ≈ G Δ A
```

Why the loss is a pure quadratic: around its own full-precision weights W0 a distillation student equals its
teacher, so the first-order term (the gradient of KL(teacher ‖ student)) is zero and only the curvature remains. Any
quantization's damage is then `½ tr(Δ A Δᵀ G)`, evaluated without a forward pass, for any format, from factors that
are collected **once**.

Which "G" matters. The empirical gradient of the distillation loss itself is ~0 at W0, so it carries no curvature.
`omk_qad.kfac` collects the **true Fisher**: at every scored position one token `y` is sampled from the model's own
next-token distribution and `−log p(y)` is back-propagated. The expectation of `g gᵀ` under the model's own sampling
is exactly the Fisher, which equals the Hessian of KL(model ‖ perturbed model) at Δ = 0 — the quantity a quantization
should minimise. `A` is the plain second moment of the layer input, which for a routed expert is accumulated only
over the tokens the router sent to that expert (so each expert has its own `A_e`, `G_e` and token count `n_e`).

## 2. Where it comes from: OBS, OBQ, GPTQ, and what this adds

The lineage is the "optimal brain" family of second-order weight-removal methods:

| method | year | what it does | curvature it uses |
|---|---|---|---|
| [OBD](../../docs/papers/lecun1989_optimal_brain_damage.pdf) (LeCun, Denker, Solla) | 1990 | prune the weight whose removal raises the loss least, `½ H_ii w_i²` | diagonal Hessian |
| [OBS](../../docs/papers/hassibi1992_optimal_brain_surgeon.pdf) (Hassibi, Stork) | 1993 | the same with the full Hessian, **and compensates the remaining weights** by `−w_i H⁻¹ e_i / [H⁻¹]_ii` | full Hessian + inverse |
| [OBQ](../../docs/papers/2208.11580v2.pdf) (Frantar, Alistarh) | 2022 | OBS applied to quantization, one weight at a time, with the *layer-wise reconstruction* loss `‖W X − Ŵ X‖²` whose Hessian is `H = 2 X Xᵀ` — the input second moment, our `A` | `A` only, exact, per row |
| **[GPTQ](../../docs/papers/2210.17323v2.pdf)** (Frantar, Ashkboos, Hoefler, Alistarh) | 2022 | makes OBQ tractable for LLMs: quantize the columns in a fixed order (not greedily), update all rows at once, propagate each column's rounding error into the not-yet-quantized columns through the **Cholesky factor of the damped inverse Hessian** `(A + λI)⁻¹` | `A` only, shared by all rows |
| `llama-quantize --imatrix` | 2024 | round-to-nearest per block, scale search weighted by `imatrix[col] = E[x_col²]` | the **diagonal** of `A` |
| **K-FAC rounding (this)** | 2025 | GPTQ's error feedback **at the GGUF encoder's own block granularity with the real llama.cpp encoders**, driven by the collected `A_e` per expert; the output-side factor `G_e` makes the quadratic the KL curvature, used to predict and validate every rounding and, optionally, to refine it | `G ⊗ A` per layer and expert |

What GPTQ taught us and what had to change for GGUF. GPTQ rounds one column at a time because its codebook is a
per-channel or per-group scale: a column's codes are independent of its neighbours'. GGUF types are not like that:
an IQ4_XS, Q4_K or IQ2_XXS block encodes 32 or 256 consecutive weights **jointly** — one super-block scale, per-block
sub-scales (or a shared codebook for the IQ types) and the codes are chosen by a search over the whole block. The
rounder therefore applies GPTQ's idea at the block's granularity: every 256-column super-block of **every row** of the
tensor is quantized together with the exact encoder llama-quantize would run — for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
IQ3_S, IQ4_XS, IQ4_NL, Q8_0, the K-quants Q2_K … Q6_K and the legacy Q4_0 / Q4_1 / Q5_0 / Q5_1 the project's own CUDA
ports of `ggml-quants.c` (`omk_qad/kernels/{iq2,iq3,iq4,q8,kquant}.cu`, operation by operation in float32 with explicit
rounding intrinsics, verified byte-identical to libggml; the K-quant / legacy ports landed 2026-11-19, bm-901), for IQ1_S /
IQ1_M libggml itself, loaded through ctypes and run on the CPU; the `rtn` bytes of every tensor are
compared with the `llama-quantize` file — its rounding error is folded into the later columns through the Cholesky factor of the damped
inverse of `A_e` (`--damp 0.01`, eigenvalue floor `1e-6 · λmax`), and the next block is encoded on the compensated
weights. When a whole column block is fixed at once the OBS compensation is the same for any `G`, so at the shipped
tiers the rounding decision is GPTQ on the full `A_e`; `G_e` enters through `kfac_validate` / `kfac_probe` (predicting
and ranking the KL of a rounding) and through the optional `--ste K` straight-through refinement of the latent on the
full gradient `G Δ A` (default 0 on the published ladders).

Three things make this different from "GPTQ for GGUF":

- **the encoders are llama.cpp's**, bit for bit: our CUDA ports of `ggml-quants.c` for the IQ2/IQ3/IQ4 types
  (verified byte-identical against libggml) and libggml itself for the rest, never NVIDIA ModelOpt's fake-quant
  kernels (whose IQ2_XXS search scored 31 % worse KL than llama-quantize's and was retired from this path).
  `rtn` mode reproduces the `llama-quantize` payload byte for byte (the `ENCODER_MATCH` gate), so a K-FAC file is a
  legal GGUF of the stock type and the comparison with the stock tier is a rounding-only difference;
- **the curvature is per expert**: a routed expert's `A_e` is the second moment of the tokens *it* saw, with `n_e` as
  its weight in the whole-model loss (an expert that never fired has zero factors and is left at the stock rounding);
- **the input imatrix is still used**, as `E[x²]` per column inside the encoders' scale search (the same weighting
  `llama-quantize` applies) and as the GGUF's `quantize.imatrix.*` provenance keys; K-FAC adds the factors on top, it
  does not replace the imatrix.

## 3. How the pieces fit

```
                         corpus windows (rendered, role masks)
                                       │
HF model (teacher) ───────────────────►├─► omk_qad.cache ──► QAD CACHE: teacher top-64 per scored position
                                       │                     · eval rows (the twin-score reference) · cache imatrix
                                       │                                   │
                  same cache windows ──┴─► omk_qad.kfac --groups mlp ──► factors/        (A, G, n per MLP tensor)
                                         └ omk_qad.kfac --groups attn ─► factors_attn/   (A, G per attention tensor;
                                                                          --match-factors: identical positions)
AC imatrix + cache imatrix ──► combined imatrix ──────────────────────────────────┐
                                                                                  ▼
BF16 base GGUF ──► llama-quantize --imatrix (+ attention template) ──► ptq.gguf  (the stock twin: floor + byte template)
                                                                                  │
   factors (+ factors_attn) ──► omk_qad.kfac_round --stems dense|all [then --stems attn] --ref ptq.gguf ──► kfac.gguf
                                         │                                    (same byte count)       │
                                         └─ --save-latents (every stem) ──► SEED latents               ▼
                                                                                    twin score (klk, top1) ──► publish
QAD (IQ2_XXS): layout (= the published file's types, split names) + QAD CACHE (targets, eval rows)
               + combined imatrix + SEED latents ──► omk_qad.train ──► export ──► twin score ──► publish
```

**What each artifact feeds.** The two expensive per-model collections are consumed differently:

| artifact | made from | read by | not read by |
|---|---|---|---|
| **QAD cache** (teacher top-64, eval rows, cache imatrix) | the HF teacher over the rendered windows, once | the factor collection (its windows), the combined imatrix, the twin scorer (eval rows) and **the QAD at every step** (distillation targets + in-training eval) | — |
| **factors** (`A`, `G`, `n`; MLP and, with `--groups attn`, attention) | forward + backward over 512 cache windows, labels sampled from the model | `kfac_round` only: every K-FAC tier and the QAD **seed** | the QAD trainer: it never loads a factor; the curvature reaches it only through the seed it starts from |
| combined imatrix | AC + cache imatrix | `llama-quantize` (twin), `kfac_round` (encoders), the QAD (encoders) and its export — one file for all four | — |

So a full QAD uses the cache directly and the factors indirectly: it trains on the cache, and starts from the K-FAC
rounding the factors produced.

| module / script | role |
|---|---|
| [`omk_qad/kfac.py`](../../omk_qad/kfac.py) | collects `A_e`, `G_e`, `n_e` per layer and expert (+ dense MLP) on cached windows; `--groups mlp\|attn\|mlp,attn` (attention: full-attention q/k/v/o and linear-attention qkv/z/b/a/out, collectable separately, `--match-factors` proves the same positions as an existing set); `--check` first proves the instrumented model reproduces the logits |
| [`omk_qad/kfac_validate.py`](../../omk_qad/kfac_validate.py) | predicts the KL of any GGUF arm from its Δ alone (`Σ_e n_e/N · ½ tr(Δ_e A_e Δ_eᵀ G_e)` + dense), with the diagonal-Fisher and plain `Σ Δ²` baselines; the ranking gate |
| [`omk_qad/kfac_probe.py`](../../omk_qad/kfac_probe.py) | measures one layer's true KL against the quadratics on live windows (Δ-scale scan, per-position diagnostics); how the collection recipe was fixed |
| [`omk_qad/kfac_round.py`](../../omk_qad/kfac_round.py) | the rounder: `rtn` (= llama-quantize, the floor), `gptq` (block-wise error feedback on `A_e`), `--ste K` (refinement on `G Δ A`); writes `--out` as a byte copy of `--ref` with the rounded payloads replaced. `--stems gate_up\|routed\|down_dense\|dense\|attn\|all`; `attn` covers the fused and the split names (`attn_qkv`/`attn_gate`, `ssm_beta`/`ssm_alpha`) the published v6 files use. `--save-latents` writes the seed of every rounded stem (`layer_NN.pt` routed gate_up, `layer_NN.<stem>.pt` the rest) |
| [`omk_qad/kfac_polish.py`](../../omk_qad/kfac_polish.py), [`omk_qad/kfac_polish_cuda.py`](../../omk_qad/kfac_polish_cuda.py) + [`kernels/polish.cu`](../../omk_qad/kernels/polish.cu) | `kfac_round --polish`: exact local search of a **ternary** rounding under ½ tr(Δ A Δᵀ G) until no single move improves it (the certificate, §6.8). `kfac_polish` = per-expert torch search; `kfac_polish_cuda` = all experts of a stem at once on CUDA (the default on a CUDA device) |
| [`omk_qad/train.py`](../../omk_qad/train.py) `--init-latents` | installs a seed: routed gate_up by layer, every other stem through the layout's rows / column permutation; refuses a partial seed (a layer or a row left at `W0`). `build_student` refuses any quantized target it cannot train (`QAD_REFUSED`) and logs the trained parameters per class (`QAD_TRAINED`) |
| `step0_gguf_student_eval.py` (`runs/g4_agentic_iq2_r16k/`, bs2) | the twin score: top-256 KL and top-1 of a GGUF against the reference set, llama.cpp kernels on both sides (`llama_topk`) |
| [`quant/build_eval_from_gguf.py`](../models/gemma-4-20b-v9-agentic/quant/build_eval_from_gguf.py) | an eval reference set for a model without a QAD cache: its own F16 GGUF's top-K on the shared rows |
| [`quant/kfac_ladder_twins.sh`](../models/gemma-4-20b-v9-agentic/quant/kfac_ladder_twins.sh) | **one tier end to end**: PTQ → rounding → twin score, sentinels `LT_PTQ / LT_KFAC / LT_TWIN / LT_DONE` |
| [`quant/kfac_ladder_lane.sh`](../models/gemma-4-20b-v9-agentic/quant/kfac_ladder_lane.sh), [`kfac_lanes_after_cache.sh`](../models/gemma-4-20b-v9-agentic/quant/kfac_lanes_after_cache.sh) | a lane = a list of tiers for one model run back to back, disk-gated |
| [`quant/kfac_ladder_archive.sh`](../models/gemma-4-20b-v9-agentic/quant/kfac_ladder_archive.sh), [`kfac_publish_bs2.py`](../models/gemma-4-20b-v9-agentic/quant/kfac_publish_bs2.py), [`kfac_ollama_bs2.sh`](../models/gemma-4-20b-v9-agentic/quant/kfac_ollama_bs2.sh) | sha-verified archive to the backup host, HF upload with card rendering, ollama tags |
| [`kfac/qad_seeded_E_chain.sh`](../models/gemma-4-26b-a4b/kfac/qad_seeded_E_chain.sh), [`qad/qad20_seeded_E_chain.sh`](../models/gemma-4-20b-v9-agentic/qad/qad20_seeded_E_chain.sh) | the IQ2_XXS chain: layout → PTQ reference → K-FAC seed → seed gate → QAD → export |
| v6 [`quant/v6_attn_kfac.sh`](../models/qwen3.8-27b-omnimerge-v6/quant/v6_attn_kfac.sh), [`v6_qad_seed.sh`](../models/qwen3.8-27b-omnimerge-v6/quant/v6_qad_seed.sh), [`v6_qad_iq2xxs.sh`](../models/qwen3.8-27b-omnimerge-v6/quant/v6_qad_iq2xxs.sh) | v6: attention factors + attention rounding per tier; the attention + MLP seed of the IQ2_XXS QAD; the QAD driver (split layout, seeded, every tensor trained) |
| v6 on-policy [`onpolicy/ladder/v6l_tier.sh`](../models/qwen3.8-27b-omnimerge-v6/onpolicy/ladder/v6l_tier.sh), [`v6l_lane.sh`](../models/qwen3.8-27b-omnimerge-v6/onpolicy/ladder/v6l_lane.sh), [`v6l_publish_tier.sh`](../models/qwen3.8-27b-omnimerge-v6/onpolicy/ladder/v6l_publish_tier.sh) | the §6.4 ladder: one tier = twin → MLP rounding → attention rounding on top → both scored; lanes across two GPUs; per-tier publish |
| Cyber-Tiel [`kfac/ct_tier.sh`](../models/cyber-tiel-coder-27b-a3b/kfac/ct_tier.sh), [`ct_ladder.sh`](../models/cyber-tiel-coder-27b-a3b/kfac/ct_ladder.sh), [`ct_lift_flags.py`](../models/cyber-tiel-coder-27b-a3b/kfac/ct_lift_flags.py), [`publish/ct_publish.sh`](../models/cyber-tiel-coder-27b-a3b/publish/ct_publish.sh) | the §6.5 hybrid-MoE ladder: `--stems qwen_moe_attn` (routed + shared expert + attention in one pass), MTP-head floor, `full`/`lift` attention template from a `--dry-run`, per-tier HF + ollama publish |

## 4. How to build a K-FAC ladder, step by step

The commands below are the ones the two published ladders ran (bs2, one RTX PRO 6000 Blackwell per model, llama.cpp
**b12386**). Paths are the scripts' defaults; every script refuses to overwrite an existing output.

### 4.0 Prerequisites

- the `omk-modelopt` conda env (`bash omk_qad/conda_env/setup_conda_env.sh`, ends with `OMK_ENV_OK`), CUDA 12.8
  toolkit for the IQ3/IQ4 CUDA encoders (`CUDA_HOME=/usr/local/cuda-12.8`; a 13.x nvcc cannot build the torch
  extensions);
- a built llama.cpp checkout (`llama-quantize`, `libggml`) — **the same build for every step of a ladder**;
- `llama_topk` built against that llama.cpp (`omk_qad/llama_topk/`), the top-K scorer the twin test uses;
- the model as an HF checkpoint (for the factors) **and** as its unquantised GGUF (BF16 for a bf16 checkpoint): the
  GGUF is `W0` of every tensor the rounder re-rounds, so it must be the export of the checkpoint the factors were
  collected on (`kfac_validate --hf` compares layer 0 bit for bit);
- an imatrix for that GGUF: see [4.0.1 Which imatrix](#401-which-imatrix) (the 20B ladder used the AtomicChat corpus
  imatrix, the 26B ladder its QAD cache's imatrix; equivalent from Q4_K_M up, AC + cache combined best at low bits);
- a set of tokenised windows with role masks (an `omk_qad` teacher cache, [qad.md](qad.md)): the factors are
  collected on its training windows, the twin score on its held-out rows. A sibling model with the same tokenizer can
  lend its cache (the 20B v9-agentic used the 26B agentic cache: the labels are sampled from the model under
  `--model`, so only the token streams are borrowed);
- disk: factors ~63–83 GB per model, each tier ~2 × its GGUF size while the twin exists, plus the archive.

#### 4.0.1 Which imatrix

The rounder needs an imatrix twice: the stock `llama-quantize` tier it starts from is built with it (every tensor
K-FAC does not re-round, attention and embeddings included, stays as that file has it), and the encoders weight their
scale search with it. Two sources exist, and **the factor collection does not produce one** (`omk_qad.kfac` writes
only `A`, `G`, `n`):

| | AtomicChat (AC) imatrix | QAD-cache imatrix |
|---|---|---|
| made by | `llama-imatrix` on the unquantised GGUF (omnimergekit `quantize_gguf.py --imatrix-only`, `--parse-special`) | the QAD teacher cache (`omk_qad.train --phase cache`), first `--imatrix-seqs` training windows (default 256) |
| data | the [AtomicChat calib-corpora](https://huggingface.co/datasets/AtomicChat/calib-corpora) recipe for the model, chat-templated | the model's own training corpus (for Gemma-4 agentic: the sft11 windows) |
| volume | 9,590 chunks × 512 tokens = 4.91 M tokens, every position | 258 windows × 16,384 tokens = 4.23 M tokens, every position |
| time (bs2, RTX PRO 6000) | **1 h 30 min** (20B, 2026-11-19) + the F16 export | ~**28 min** of the cache run (26B: 250 windows at 1,647 s); the whole cache takes 3 h 25 min (26B) / 3 h 47 min (20B) and is needed anyway by a QAD and as the factors' windows |
| required when | the model has **no QAD cache of its own** (K-FAC only, or factors collected on a sibling's cache, as the 20B ladder) | the tier is **QAD-trained** (IQ2_XXS): the QAD export refuses any imatrix other than the one training used, so the PTQ reference, the K-FAC seed and the QAD share the cache imatrix |

**Measured (2026-11-26).** 26B agentic, the published F16 GGUF and both published imatrices from the HF repo
(`imatrix.dat` = AC `609a0a04…`, `imatrix.gguf` = cache `80e56b9b…`), plus the two combined by llama.cpp
(`llama-imatrix -m F16.gguf --in-file imatrix.dat --in-file imatrix.gguf -o both.gguf`: no prompt, so it only sums
`Σx²` and the counts, a token-weighted mean, 54 % AC / 46 % cache). `llama-quantize` b12386 with the Gemma-4 attention
rule, the arms differing only in the imatrix, scored on the twin reference (top-256 KL / top-1, 44 held-out rows of
the cache corpus):

| tier | cache imatrix | AC imatrix | both combined |
|---|---|---|---|
| Q4_K_M | 0.00808 / 0.9793 | 0.00809 / 0.9793 | 0.00807 / 0.9794 |
| IQ3_XXS | 0.04122 / 0.9545 | 0.04009 / 0.9543 (−2.7 %) | **0.03949 / 0.9546** (−4.2 %) |

- From Q4_K_M up the choice does not matter (all three within 0.3 %; per family the arms trade places).
- At low bits the AC imatrix beats the cache one by 2.7 % KL even on the cache's own corpus, and the combination is
  best (−4.2 % vs cache, −1.5 % vs AC): two different corpora and context lengths (512-token general chunks, 16k-token
  agentic windows) cover more of the activation distribution than either.
- The effect is an order of magnitude below K-FAC's: at IQ3_XXS K-FAC rounding takes the stock 0.0410 to 0.0283
  (−31 %, §6.1); the imatrix choice moves the stock file by 3–4 %.

Rule: compute the AC imatrix for every model (1 h 30 min); when the model also has a QAD cache, quantize with the
two combined. A QAD-trained tier (IQ2_XXS) must share one imatrix between the PTQ reference, the seed, the trainer and
the export (the export refuses any other). `omk_qad.train --imatrix-combine AC.gguf` does the combining itself: it
sums the given imatrices (an `imatrix.pt` or any llama.cpp GGUF imatrix, mapped back to HF names through the layout)
into the run's `--imatrix` (default: the cache's), writes `<out>/imatrix.combined/{imatrix.pt,imatrix.gguf}` once,
and training, every later stage and the export use it; the `imatrix.gguf` there feeds `llama-quantize` and
`kfac_round` for the stock and K-FAC tiers of the same ladder. Checked on the 26B: bit-identical (every count and
Σx²) to `llama-imatrix --in-file imatrix.dat --in-file imatrix.gguf`.
The published 26B ladder used the cache imatrix alone; its tiers from IQ4_XS down would gain ~3–4 % KL with the
combined one. Script: [`models/gemma-4-26b-a4b/kfac/ab_imatrix_26b.sh`](../models/gemma-4-26b-a4b/kfac/ab_imatrix_26b.sh)
(`TIERS=…`; `ARMS=both` builds the combined imatrix).

### 4.1 Collect the factors (once per model, 75 min – 2¼ h, ~63–83 GB)

```bash
PY=$(conda info --base)/envs/omk-modelopt/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -m omk_qad.kfac --model MODEL_DIR --cache runs/<qad>/cache \
    --out runs/<model>_kfac/factors_w512_s2048_g10 --device cuda:0 \
    --windows 512 --seq 2048 --seed 1 --layers-per-pass 3 --down-g diag --dense --drop-grow 10
```

- `--windows 512 --seq 2048`: the first 512 windows of the cache's seeded order, cropped to their densest 2,048
  tokens (4,096 does not fit next to the model); 614,086 scored positions on the 26B.
- `--layers-per-pass 3`: fp32 accumulators are ~5.4 GB per layer (128 experts, hidden 2816, moe_inter 704), so the
  30 layers are collected in 10 passes over the windows.
- `--down-g diag`: the routed down projection keeps a diagonal `G` (its full `G` would be 2816² per expert);
  `--dense`: the dense MLP too (gate and up share one input factor, three output factors).
- `--drop-grow 10`: drop the rows whose gate_up-output gradient norm exceeds 10 from `G` — the attention-sink /
  "void" positions (§7). It removes 0.6–0.9 % of the rows in layers 0–3 and almost nothing after layer 13.
- `--check` runs first by itself: the instrumented expert loop must reproduce the original logits on one window and
  every gradient hook must fire; `KFAC_CHECK OK` then `KFAC_DONE` in the log.
- Output: `layer_NN.pt` per decoder layer with `gu_A[e]`, `gu_G[e]`, `dn_A[e]`, `dn_G[e]`, `n[e]` and the dense
  factors. The files are never overwritten; collect a second recipe into a new directory.

As run: [`kfac/kfac_collect_r.sh 0 g10`](../models/gemma-4-26b-a4b/kfac/kfac_collect_r.sh) (26B),
[`quant/kfac_collect_20b.sh`](../models/gemma-4-20b-v9-agentic/quant/kfac_collect_20b.sh) (20B).

### 4.2 The eval reference set (once per model)

The twin score needs the model's **own** full-precision top-K at every scored position of the held-out rows, so that
the KL measures the quantization alone:

- a model with a QAD cache has it already: `cache/eval.pt` (26B: 44 rows, 4 per family, assistant positions only,
  256,853 scored positions, the bf16 teacher's top-64 computed in torch);
- a model without one gets it from its own GGUF with llama.cpp's kernels:

```bash
$PY quant/build_eval_from_gguf.py --gguf MODEL-F16.gguf --rows <sibling>/cache/eval.pt --out runs/<model>_kfac/eval.pt \
    --bin llama_topk --omk /path/to/omk-model-optimizer --topk 64      # EVAL_FROM_GGUF OK <scored>
```

The two reference styles put the two models' `klk` on different scales (torch bf16 teacher vs the model's own F16
GGUF): compare tiers **within** a model, never a 26B `klk` with a 20B one.

### 4.3 One tier: PTQ reference → rounding → twin score

```bash
bash quant/kfac_ladder_twins.sh 26b Q4_K_M all        # or 20b; stages: ptq | kfac | score | all
```

What the script does, and what you would type by hand:

**a. PTQ reference — the stock tier, with the Gemma-4 A4B attention rule.** Every tier below Q4_K_M carries the
attention projections at Q6_K, Q4_K_M and above at Q8_0 (the rule `quantize_gguf.py` emits for this family; the MoE
is sensitive to attention and the projections are small):

```bash
AT=q8_0   # Q4_K_M, Q4_K_L, Q5_*, Q6_K, Q8_0;   q6_k for IQ*, Q2_K, Q3_K_*, Q4_K_S;   none for F16/BF16
llama-quantize --imatrix IMATRIX --tensor-type "blk\.\d+\.attn_(q|k|v|output)\.weight=$AT" BASE.gguf ptq.gguf TIER 8
```

This file is both the **floor** (what llama.cpp alone produces, scored in every table as *llama-quantize + imatrix*)
and the **template**: the K-FAC file is a byte copy of it with the MLP payloads replaced. Run `--dry-run` first; the
script logs the `falling back` count (tensors whose shape forced another type).

**b. Rounding.**

```bash
CUDA_VISIBLE_DEVICES=0 OMK_GGML_THREADS=8 CUDA_HOME=/usr/local/cuda-12.8 $PY -m omk_qad.kfac_round \
    --factors runs/<model>_kfac/factors_w512_s2048_g10 --base BASE.gguf --imatrix IMATRIX \
    --qtype auto --stems all --ref ptq.gguf --out kfac.gguf --report kfac.json \
    --device cuda:0 --llama-cpp /path/to/llama.cpp                 # [--save-latents DIR] for a QAD seed
```

| flag | meaning |
|---|---|
| `--base` | the unquantised GGUF the factors were collected on: `W0` of every tensor |
| `--imatrix` | the imatrix the PTQ used: `E[x²]` per column (1 where an expert saw no token), the encoders' scale-search weighting |
| `--qtype auto` | each tensor takes the type its `--ref` tensor carries, so a mixed tier (Q6_K attention, IQ4_NL down experts, …) rounds as laid out |
| `--stems all` | every MLP tensor: routed `ffn_gate_up_exps` + `ffn_down_exps`, dense `ffn_gate` / `ffn_up` / `ffn_down` (`gate_up`, `routed`, `down_dense` are the subsets) |
| `--method gptq` (default) | block-wise GPTQ on `A_e` (§2); `--damp 0.01` |
| `--ste K` | K straight-through steps on the full quadratic `G Δ A` after GPTQ, best iterate kept (default 0 = the published ladders) |
| `--polish N` | ternary only (`PTQ1_0` / `PQ2_0`): exact local search after the method / STE, or on `--score-latents` seeds, at most N sweeps (0 = off); §6.8 |
| `--polish-tol` | the certificate's tolerance: stop when no single move lowers an expert's loss by more than this fraction of it (default 1e-6) |
| `--polish-batch B` | **the switch**: on a CUDA device, B experts searched together by the batched kernels (default 192 = a whole stem); `0` = the per-expert torch search (`kfac_polish.polish`, also what a CPU device uses) |
| `--polish-cand K` | batched search: candidates per expert per sweep; the exact interaction matrix is [B, K, K] (default 512) |
| `--llama-cpp` | the tree whose `libggml` encodes IQ1_S/M on the CPU (`OMK_GGML_THREADS`) and whose gguf-py names the types; every other MLP type (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q8_0, Q2_K … Q6_K, Q4_0 / Q4_1 / Q5_0 / Q5_1) uses the project's CUDA kernels — all byte-identical to llama-quantize |
| `--save-latents DIR` | the error-fed fp16 latents of the routed gate_up per layer (`layer_NN.pt`): the QAD seed (§5) |
| `--report` | per layer and stem: the kfac / diagonal / plain-`Σ Δ²` predictions for `rtn` and for the final rounding |

Behaviour that matters operationally:

- `--out` is written **first as a byte copy of `--ref`**, then each MLP tensor is replaced in place, layer by layer.
  A killed rounder leaves a file that *looks* complete but is partly the stock tier: a `kfac.gguf` is valid **only when
  its log ends with `KFACR_DONE`**. Every script here checks that sentinel before scoring, archiving or publishing.
- For every tensor the `rtn` codes are compared byte for byte with `--ref`: `ENCODER_MATCH`, expected mismatches 0. A
  `KFACR_ENCODER_MISMATCH` means the encoder is not llama-quantize's and the file must not ship.
- Experts with `n_e = 0` in the factors (a few in layers 0–5 of the 26B) are left at the stock rounding.
- Time on a 30-layer model: K-quant tiers (CPU encoders, 8 threads) 60–80 min (20B Q6_K 4,907 s); IQ tiers on the
  CUDA kernels ~45 min; GPU memory ~11 GB. A finished tier has `kfac.gguf`, `kfac.gguf.sha256`, `kfac.json`, `kfac.log`.

**c. Twin score.** Both files on the same reference set, llama.cpp kernels on both sides:

```bash
$PY step0_gguf_student_eval.py --gguf kfac.gguf --eval runs/<model>_kfac/eval.pt --bin llama_topk --omk OMK --topk 256 \
    --device cuda:0 --out kfac.eval.json      # and the same for ptq.gguf;  GGUF_STUDENT_EVAL OK
```

`klk` = mean top-256 KL(reference ‖ quant) per scored position, `top1` = argmax agreement, plus the per-family
breakdown (agentic, opencode, swe, cp, kimi31b, hermes, math, science, ifchat ×2, multilingual). The script prints one
`LT_TWIN <TIER> size … llama.cpp <klk/top1> K-FAC <klk/top1>` line into `ladder/twins.log`. **Publish the K-FAC file
only if it beats its twin**; the twin is kept until both scores exist, then removed on the owner's grant (`--rm-ptq`
or the `.rm_ptq_granted` marker).

### 4.4 The whole ladder

The published ladder is the 15 `llama-quantize` tiers Q8_0, Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S, IQ4_XS, IQ4_NL,
Q3_K_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ2_M, IQ2_S, IQ2_XS, plus IQ2_XXS from the seeded QAD (§5). Tiers are independent,
so they run as **lanes** — lists of tiers for one model, each lane one `kfac_ladder_twins.sh … all` after the other,
pausing when `/mnt/sdc` falls below a free-space floor (`MIN_FREE_G`) and skipping a tier whose `kfac.eval.json` and
`kfac.gguf.sha256` already exist:

```bash
bash quant/kfac_ladder_lane.sh 20b "Q5_K_S Q4_K_S IQ4_NL Q3_K_M IQ3_M IQ3_XS IQ2_M IQ2_S IQ2_XS Q8_0"    # lane B20
bash quant/kfac_ladder_lane.sh 26b "…"                                                                   # lane C26
```

Two lanes plus a driver for the four dual tiers (IQ4_XS, IQ3_XXS, Q5_K_M, Q6_K × both models) built the 32 tiers in
about 36 hours on one machine while a QAD trained on the second GPU. Three rules from running it:

- a lane's "done" test must be the **score + sha**, not the presence of `kfac.gguf` — the publisher reclaims the GGUF
  after archive + hub + ollama, and a lane that tested the file re-quantized 22 published tiers (bug-964);
- the stock twin is removed by the **last line of the score stage**; a rounder killed between `LT_PTQ` and `LT_TWIN`
  strands it, so the lane removes orphan twins of scored tiers on its next pass;
- a dormant "start after X" launcher is a loaded gun: arm it with a stale-marker (`.lac_disarm`, a 6 h `LAC_STALE`).

### 4.5 Archive, publish, tags

- **Archive first** (`kfac_ladder_archive.sh`, on the backup host): every scored tier is pulled with its `.sha256`,
  `.eval.json`, `kfac.json` and logs and verified; the tier gets an `.archived_solidpc` marker.
- **HF** (`kfac_publish_bs2.py`, a 48 h loop on the build host): for every tier with `KFACR_DONE` + twin score it
  uploads `<repo-name-minus-GGUF>-<TIER>.gguf` (republish = overwrite of the same name), checks the hub LFS sha against
  the local file, writes the `.gguf.sha256` sidecar, uploads the imatrix once per repo, and **renders the model card**
  from a hub manifest (`<!-- OMK:TIERS -->`: size, bpw, sha, stock vs K-FAC klk/top1, ΔKL; `<!-- OMK:STALE -->`:
  previous-build files; a bench table from `cards/<model>_bench.json`). A local copy is reclaimed only when the hub sha,
  the archive marker **and** the ollama push all exist (`KP_RM_HOLD` otherwise).
- **Ollama** (`kfac_ollama_bs2.sh`): each published tier as `text`, `vision-`, `mtp-` and `mtp-vision-` tags (`:latest`
  = Q4_K_M), the public recipe read back from the registry (renderer, parser, sampler), positive push markers.
- The HF token travels in a 0600 curl config, never on an argv; filenames follow the repo name
  (`gemma-4-26B-A4B-agentic-Q4_K_M.gguf`), IQ tier names are the llama.cpp names (IQ2_XXS, IQ3_XXS, IQ4_XS).
- **Intermediate artifacts** (public, so a tier can be reproduced, audited or re-rounded without redoing the GPU
  work): factors, QAD cache and eval reference set of each model, with their `meta.json` / identity files.
  - [omk-qad-artifacts-gemma4-agentic](https://huggingface.co/ManniX-ITA/omk-qad-artifacts-gemma4-agentic): the 26B agentic factors (§6.1), the 20B base-mlk8-noa factors and
    ladder evals, and the 20B IQ2_XXS seeding artifacts (QAD cache, K-FAC rounding + latents, seed gate; §5).
  - [omk-qad-artifacts-qwen38-omnimerge-v6](https://huggingface.co/ManniX-ITA/omk-qad-artifacts-qwen38-omnimerge-v6): the Omnimerge-v6 QAD cache, dense-MLP factors and
    attention factors (§6.3).

## 5. Seeding a QAD: the IQ2_XXS tiers

At 2 bits a rounding is not enough ([§7](#7-limits-and-what-the-probes-taught)); the IQ2_XXS tiers are trained students
([qad.md](qad.md)) that **start from the K-FAC rounding** of their exact layout instead of round-to-nearest.

1. **Layout.** The 26B arm ladder A–E ([`kfac/step1_layouts.sh`](../models/gemma-4-26b-a4b/kfac/step1_layouts.sh))
   fixed layout **E**: routed gate_up IQ2_XXS, routed down IQ4_NL, dense gate/up Q4_K, dense down IQ4_NL, embedding
   Q5_K; attention Q8_0 for the arm study, **Q6_K** (the family rule below Q4_K_M) for the shipped file = layout **E6**,
   9.99 GB.
2. **PTQ reference** of that layout: `llama-quantize --imatrix … --token-embedding-type q5_K --tensor-type <per class>`
   (`E6.gguf`), scored.
3. **K-FAC seed**: `kfac_round --qtype IQ2_XXS --method gptq --ref E6.gguf --save-latents round/E_latents`
   (26B: 2,650 s, latents 29 GB; the down experts + dense MLP rounded in a second pass with `--stems down_dense`,
   [`kfac/kfac_down_dense_chain.sh`](../models/gemma-4-26b-a4b/kfac/kfac_down_dense_chain.sh)).
4. **Seed gate** (the chains refuse to train on a failure): export the untrained seeded student
   (`omk_qad.train --phase export --init-latents round/E_latents`, no checkpoint) and check (a) `SEED_LATENTS … 30
   gate_up` in the log, (b) attention bytes identical to the K-FAC reference and routed IQ2_XXS bytes within 0.5 %
   (`gguf_tensor_diff.py`; the 20B relaxed attention to ≤ 5e-4 of bytes for f16-subnormal weights, bug-957),
   (c) |Δ klk| ≤ 0.0005 against the reference's twin score. The seed is exact only if **one imatrix** is shared by PTQ
   reference, rounder, trainer and export, and the trainer's layout types match the reference's.
5. **QAD**: `omk_qad.train --phase train … --init-latents round/E_latents` — on the Gemma MoE runs only the routed
   gate_up was seeded (the other rounded stems were re-encoded from bf16); since 2026-11-30 every rounded stem can be
   seeded (§5.1). The published recipe: `--seq 4096 --bs 1 --steps 600 --lr 2e-6
   --min-lr 1e-7 --warmup 50 --beta1 0 --beta2 0.999 --clip 1.0 --loss kl --anchor-as-teacher --mtp train
   --mtp-weight 0.3 --refresh 4 --ggml-refresh 4 --latent-dtype fp16 --export-only embedding --topk 64`, the
   quantizer in the loop at every step, ~39 s/step on one Blackwell (26B), 35 s/step (20B).
6. **Export** with the same encoders (`qadE6_kfacseed_s600.gguf`), twin-scored against the layout's PTQ reference,
   published as `…-IQ2_XXS.gguf`.

Chains as run: [`kfac/qad_seeded_E_chain.sh`](../models/gemma-4-26b-a4b/kfac/qad_seeded_E_chain.sh) (26B, resumed
to 600 by [`qad_seeded_E_chain_resume600.sh`](../models/gemma-4-26b-a4b/kfac/qad_seeded_E_chain_resume600.sh)),
[`qad/qad20_seeded_E_chain.sh`](../models/gemma-4-20b-v9-agentic/qad/qad20_seeded_E_chain.sh) (20B: cache → layout →
PTQ reference → seed → gate → train → export, disk-gated). The 20B run's cache, K-FAC rounding, latents and seed
gate are published in [omk-qad-artifacts-gemma4-agentic](https://huggingface.co/ManniX-ITA/omk-qad-artifacts-gemma4-agentic/tree/main/20b_v9agentic_iq2).

### 5.1 A dense / hybrid model: the v6 IQ2_XXS QAD

*Superseded (2026-12-06) by §5.2: this run used the Gemma-trace cache; it is kept because the method (layout, seed, gates) is unchanged.*

Omnimerge-v6 has no experts: the K-FAC tensors are the dense MLP **and every attention projection** of all 64 layers
— the 16 full-attention layers (q/k/v/output) and the 48 linear-attention (gated-deltanet) layers (qkv, gate,
beta, alpha, ssm_out). The QAD follows the same rule: the student trains **every quantized tensor** of the published
IQ2_XXS layout, attention included, starting from the K-FAC rounding of all of them.

1. **Layout = the published file.** `omk_qad.layout --ref <published IQ2_XXS>` takes every type from the shipped
   GGUF; a plan that differs is refused. The converter passes keep llama.cpp b12386's qwen35 merges
   (`attn_qkv_gate`, `ssm_beta_alpha`) **split**: a merged tensor has two HF sources, which the trainer cannot map to
   one latent, so the merged layout had left 96 targets (in_proj_qkv/z/b/a, 4.05 B parameters) export-only, i.e.
   untrained. Split and merged are the same bytes (rows quantize independently) and the split names are what the
   published files carry. Trained, per class: dense MLP 17.11 B, linear attention 5.54 B, full attention 1.68 B,
   beta/alpha 0.02 B, MTP head and lm_head; only the embedding is export-only, on purpose.
2. **Seed** ([`v6_qad_seed.sh`](../models/qwen3.8-27b-omnimerge-v6/quant/v6_qad_seed.sh)):
   `kfac_round --stems dense --save-latents` with the ladder's exact factors, base and imatrix, then
   `--stems attn --save-latents` on top with the attention factors. `--save-latents` runs GPTQ with fp16 latents, so
   the saved seed re-encodes to exactly what the fp16 student holds; that flips 10–18 % of the IQ2 codebook bytes
   relative to the published file at an identical predicted K-FAC loss (rtn 0.06783 → final 0.04120, 0.607x, the
   ladder's figure to five digits). Gates: the predicted loss equals the ladder's; the MLP-only seed scores within 1 %
   of the MLP-only K-FAC file (0.07699 vs 0.07673); adding the attention rounding does not make it worse. Result:
   **0.06892 / 0.9233**, within 0.3 % of the published IQ2_XXS with attention K-FAC (0.06870 / 0.9232, §6.3 ²).
3. **One imatrix.** PTQ twin, K-FAC tiers, seed and QAD all read `imatrix_combined.gguf` (AC + cache). It stores the
   linear-attention pairs under their fused names; a split target reads its fused entry (both halves project the same
   input, so the statistics are identical).
4. **QAD** ([`v6_qad_iq2xxs.sh`](../models/qwen3.8-27b-omnimerge-v6/quant/v6_qad_iq2xxs.sh)): the bm-892 recipe
   (`--lr 2e-6 --min-lr 1e-7 --warmup 50 --beta1 0 --clip 1 --loss kl --anchor-as-teacher --mtp train
   --mtp-weight 0.3 --latent-dtype fp16 --export-only embedding --refresh 4 --ggml-refresh 4 --topk 64`) on the v6
   QAD cache (768 × 16k windows), `--seq 16384 --bs 1`, `--init-latents` = the seed. Step 0 must reproduce the seed's
   twin score (0.06892); the unseeded smoke had started at 0.0878 (a round-to-nearest start), above even the MLP-only
   K-FAC file's 0.07673.
5. **Export** with the same encoders, twin-scored against the published IQ2_XXS (0.06870 / 0.9232).

### 5.2 The on-policy redo: the published v6 IQ2_XXS (2026-12)

The QAD above, and every v6 K-FAC tier in §6.3, used a cache and factors built on the **wrong corpus**: agentic traces
generated by Gemma-4 26B-A4B, not by v6. A K-FAC rounding and a QAD fit the network to the activations and the teacher
distribution of the text they see, so they were fitted to someone else's traffic. The published IQ2_XXS was redone
end to end on v6's **own** traffic. The other tiers will be redone the same way (see the note in §6.3).

**Corpus (on-policy, v6's own generations).** Every scored assistant turn was generated by v6 BF16 itself (vLLM,
temperature 1, top-k 20, top-p 0.95, min-p 0.05, thinking on, history reasoning kept):

| part | source | train windows | tokens | scored positions |
|---|---|---:|---:|---:|
| part1 | the sft11 prompt set, re-answered by v6 (7,999 rows) | 2,752 | 45.1 M | 9.74 M |
| part2 | 155 PASS agentic runs (automaticum), stride-4k prefix-chain trajectories, rejected compaction retries dropped | 1,526 | 25.0 M | 3.27 M |
| part3 | coding prompts, re-answered by v6 (2,400 rows) | 2,259 | 37.0 M | 9.79 M |
| **total** | 16,384-token windows | **6,537** | **107.1 M** | **22.8 M** |

Held-out eval: 154 windows of the same three parts, split by whole session (211,855 scored positions, teacher top-256).
The corpus card (`corpus_card.json`: model and template shas, sampler, per-part shas, role shares, think-block
lengths) is gated before any GPU work ([`corpus_gate.sh`](../models/qwen3.8-27b-omnimerge-v6/onpolicy/corpus_gate.sh)).

**Recipe changes against §5** (scripts: [`onpolicy/`](../models/qwen3.8-27b-omnimerge-v6/onpolicy/), chain
[`v6_kfac_onpolicy.sh`](../models/qwen3.8-27b-omnimerge-v6/onpolicy/v6_kfac_onpolicy.sh)):

- **Teacher cache** rebuilt on the on-policy corpus: 6,537 × 16k windows, top-64, one epoch (`--cache-epochs 1`).
- **Imatrix**: AtomicChat `imatrix.dat` + the new cache's imatrix (`llama-imatrix --in-file` ×2), used by the seed,
  the QAD and the export.
- **Grow probe** re-run on the new factors: cut **1.263** (the Gemma-trace recipe had 1.475).
- **Factors** recollected: MLP 115 GB, attention 40 GB (`w512_s2048`).
- **Seed** = MLP + attention K-FAC rounding with `--save-latents`, gated on the new eval: MLP seed ≤ published
  IQ2_XXS, attention+MLP seed ≤ MLP seed, every Q8_0 attention tensor byte-identical to its round-to-nearest (96/96),
  size == published.
- **QAD**: the §5 hyperparameters unchanged (`--lr 2e-6 --min-lr 1e-7 --warmup 50 --beta1 0 --clip 1 --loss kl
  --anchor-as-teacher --mtp train --mtp-weight 0.3 --latent-dtype fp16 --export-only embedding --refresh 4
  --ggml-refresh 4 --topk 64 --seq 16384 --bs 1`), **6,537 steps = one pass over the corpus**, eval every 200 steps,
  numbered checkpoints every 100. No early stop.
- **Export** with the run's own code and encoders, scored GGUF-side on the same held-out eval.

**Results** (top-256 KL / top-1 against the v6 BF16 teacher; same file size, 9.22 GB):

| IQ2_XXS file | on-policy eval (211,855 pos.) | Gemma-trace eval (252,634 pos.) |
|---|---:|---:|
| previous published: MLP+attention K-FAC, Gemma-trace recipe | 0.11779 / 0.8853 | 0.06870 / 0.9232 |
| previous QAD (Gemma-trace cache, 2 epochs, never published) | — | 0.05569 |
| on-policy attention+MLP K-FAC seed | 0.08343 | — |
| **on-policy QAD (published)** | **0.06465 / 0.9190** | **0.06880 / 0.9234** |
| published IQ2_XS (Gemma-trace recipe), for reference | 0.07528 / 0.9075 | 0.05049 / 0.9331 |

The two eval sets are **not comparable with each other**: the same previous IQ2_XXS file scores 0.06870 on the
Gemma-trace set and 0.11779 on v6's own traffic. Compare within a column only.

How to read it: on v6's **own** traffic the QAD file cuts KL by 45 % against the file it replaces and is **below the
published IQ2_XS** (0.06465 against 0.07528), at 0.53 GB less. On the Gemma-trace set it only ties the old file (0.06880
against 0.06870): that set is not v6's distribution, and the old file was fitted to it. The on-policy column is the one
that describes v6 in use, and it is the reason every other tier is being redone on the on-policy recipe.

**Time to prepare the IQ2_XXS** (bs2, one RTX PRO 6000 Blackwell 96 GB unless noted; measured from the chain logs):

| stage | wall time | notes |
|---|---:|---|
| on-policy generation, parts 1 + 3 | ~30 h | v6 BF16 on vLLM, both parts concurrently on one server (12-01 09:00 → 12-02 15:13 UTC); part2 reuses 155 existing agentic PASS runs |
| corpus build + gate | ~10 min | CPU (windowing, role tagging, card) |
| teacher top-64 cache | 6 h 41 min | 6,537 windows, ~3.7 s/window |
| BF16 base convert + sha, combined imatrix, grow probe | ~10 min | |
| K-FAC factors, MLP | 3 h 02 min | 115 GB |
| K-FAC factors, attention | 1 h 21 min | 40 GB |
| baselines (published file + old seed scored on the new eval) | 14 min | |
| seed: MLP K-FAC rounding | 51 min | |
| seed: attention K-FAC rounding | ~18 min | |
| **QAD**, 6,537 steps | **58 h 46 min** | 32.7 s/step at 16k tokens, 86.9 GiB |
| export + GGUF-side score | 22 min | |
| **total GPU time** | **~102 h** | of which generation ~30 h, QAD ~60 h |

**Tip: building both a QAD file and K-FAC tiers? Start from the full QAD corpus.** One omk_qad cache serves both,
because it is the same format. K-FAC reads only small slices of it: the factors use the first 512 windows cut to
2,048 tokens (~1 M tokens), and the cache imatrix uses 256 windows × 16,384 tokens (~4.2 M). The QAD needs all of it
(107 M tokens). So generate the full on-policy corpus and build the cache once: the K-FAC factors and imatrix come out
of it for free. That saves a second corpus, a second generation run and a second cache, several hours of GPU time.
If only K-FAC tiers are wanted, a ~5 M-token on-policy corpus (a few hours of generation instead of ~30 h) gives the
same factors and imatrix. With the current recipe, the full corpus does not change the K-FAC result itself; whether
more windows or longer windows would help is being measured.

Every stage is drainable and resumable (`ops_drain.sh` / `ops_resume.sh`; finished stages are skipped on rerun), and the
cache, factors, seed and imatrices are archived as permanent assets.

## 6. Results

### 6.1 The 26B agentic ladder, tier by tier (the worked example)

Model: [ManniX-ITA/gemma-4-26B-A4B-agentic](https://huggingface.co/ManniX-ITA/gemma-4-26B-A4B-agentic) (Gemma-4
26B-A4B-it, 128 experts, 30 layers, BF16 recovery SFT against agentic loops). Base GGUF = the sft11 final BF16 export;
imatrix = the QAD cache's corpus imatrix (258 chunks × 16,384 tokens, per expert); factors `w512_s2048_g10` (~83 GB,
2 h 14 min; [published](https://huggingface.co/ManniX-ITA/omk-qad-artifacts-gemma4-agentic/tree/main/26b_agentic_kfac)); reference set = the cache's 44 held-out rows, 256,853 assistant positions, bf16 teacher top-64 (torch).
`klk` = mean top-256 KL(teacher ‖ quant), `top1` = argmax agreement; stock and K-FAC files have identical byte counts.

| tier | size (GB) | llama-quantize + imatrix klk / top1 | **K-FAC** klk / top1 | ΔKL |
|---|---:|---:|---:|---:|
| Q8_0 | 26.86 | 0.00236 / 0.9893 | **0.00223 / 0.9895** | −5.5 % |
| Q6_K | 22.91 | 0.00280 / 0.9881 | **0.00259 / 0.9887** | −7.5 % |
| Q5_K_M | 19.54 | 0.00419 / 0.9855 | **0.00376 / 0.9863** | −10.3 % |
| Q5_K_S | 18.40 | 0.00456 / 0.9847 | **0.00408 / 0.9858** | −10.5 % |
| Q4_K_M | 17.33 | 0.00798 / 0.9796 | **0.00660 / 0.9815** | −17.3 % |
| Q4_K_S | 15.75 | 0.01019 / 0.9766 | **0.00882 / 0.9788** | −13.5 % |
| IQ4_XS | 14.24 | 0.01530 / 0.9715 | **0.01157 / 0.9751** | −24.4 % |
| IQ4_NL | 14.73 | 0.01495 / 0.9717 | **0.01159 / 0.9753** | −22.5 % |
| Q3_K_M | 13.65 | 0.03656 / 0.9564 | **0.02167 / 0.9664** | −40.7 % |
| IQ3_M | 12.75 | 0.02476 / 0.9634 | **0.02001 / 0.9676** | −19.2 % |
| IQ3_XS | 12.10 | 0.03531 / 0.9556 | **0.02641 / 0.9630** | −25.2 % |
| IQ3_XXS | 11.83 | 0.04100 / 0.9542 | **0.02825 / 0.9615** | −31.1 % |
| IQ2_M | 10.85 | 0.07626 / 0.9358 | **0.05413 / 0.9479** | −29.0 % |
| IQ2_S | 10.37 | 0.09346 / 0.9282 | **0.07069 / 0.9405** | −24.4 % |
| IQ2_XS | 10.37 | 0.09309 / 0.9285 | **0.07082 / 0.9406** | −23.9 % |
| IQ2_XXS (layout E6) | 9.99 | 0.0675 / 0.9392 (RTN) | **0.0485 / 0.9496** (seeded QAD, step 600) | −28.2 % |

How to read it:

- **The gain grows as the tier gets coarser**, from 5 % at 8 bits to 24–41 % at 3–4 bits and ~25–30 % at 2 bits:
  the coarser the grid, the more there is to gain from *where* the error lands. Q3_K_M is the outlier (−41 %): its
  3-bit K-quant blocks have the most room for error feedback.
- **K-FAC moves a tier one rung up the ladder at no size cost.** K-FAC IQ4_XS (14.24 GB, 0.01157) is within a few
  per cent of stock Q4_K_S (15.75 GB, 0.01019); K-FAC Q3_K_M (13.65 GB, 0.0217) beats stock IQ3_M
  (12.75 GB, 0.0248) and stock IQ3_XS/IQ3_XXS by a wide margin; K-FAC IQ2_M (0.0541) is close to stock IQ3_XXS
  (0.0410) from 0.98 GB less.
- **top-1 moves with the KL**: +0.2 points at Q4_K_M, +0.7 at IQ3_XXS, +1.2 at IQ2_M, i.e. the rounding is not only
  reshaping the tail of the distribution.

Per family (klk, stock / K-FAC) — the agentic and code families gain the most, which is what the factors were
collected on:

| tier | agentic | opencode | hermes (tool use) | kimi31b (agent tasks) |
|---|---:|---:|---:|---:|
| Q6_K | 0.0040 / 0.0034 | 0.0026 / 0.0022 | 0.0015 / 0.0012 | 0.0026 / 0.0025 |
| Q4_K_M | 0.0088 / 0.0064 | 0.0083 / 0.0056 | 0.0042 / 0.0028 | 0.0072 / 0.0050 |
| IQ4_XS | 0.0149 / 0.0100 | 0.0138 / 0.0090 | 0.0077 / 0.0051 | 0.0126 / 0.0087 |
| Q3_K_M | 0.0355 / 0.0168 | 0.0267 / 0.0148 | 0.0196 / 0.0102 | 0.0284 / 0.0156 |
| IQ3_XXS | 0.0367 / 0.0215 | 0.0364 / 0.0225 | 0.0230 / 0.0116 | 0.0321 / 0.0184 |
| IQ2_M | 0.0678 / 0.0398 | 0.0735 / 0.0379 | 0.0434 / 0.0206 | 0.0631 / 0.0374 |

The full per-family numbers for every tier are in each tier's `kfac.eval.json` / `ptq.eval.json` (archived with the
ladder) and on the GGUF card.

**The IQ2_XXS path on the 26B** (layout E6, same bytes in every row):

| arm | klk | top1 |
|---|---:|---:|
| stock `llama-quantize` + imatrix (RTN), layout E (attention Q8_0) | 0.0675 | 0.9392 |
| K-FAC rounding, gate_up only (GPTQ, 2,650 s) | 0.0576 | 0.9469 |
| K-FAC rounding, all MLP tensors (+ down experts, dense MLP; the seed) | 0.0559 | 0.9480 |
| the same seed re-laid at E6 (attention Q6_K, the shipped layout) | 0.0592 | 0.9460 |
| seeded QAD step 300 / 400 / 500 | 0.0493 / 0.0487 / 0.0483 | — / 0.9492 / 0.9494 |
| **seeded QAD step 600 (published IQ2_XXS)** | **0.0485** | **0.9496** |
| unseeded QAD of the same cache (qadC_kl7, 1,500 steps), for reference | 0.0678 → 0.062 (plateau) | — |

The rounding removes 17 % of the RTN error; 600 QAD steps from that seed remove another 18 %; a QAD that starts from
RTN needs its 1,500 steps to get to where the seed already is.

**Other evaluations of the 26B agentic.** The behavioural evidence for this model is the head-to-head on the
`manic_miner` agentic repair task (automaticum, Cerebriline SDK 4.100.277, 20 runs each, 30-minute budget): base
gemma-4-26B-A4B-it 3 / 20 runs finished, the agentic model **12 / 20** (Fisher p = 0.0079), reasoning-loop cuts per
run 8.0 → 1.0 (median). That test ran on the **BF16 GGUF**; the quantized tiers are gated by the KL twins above,
not by a separate agentic run per tier — the twin test is designed exactly so that a tier can be judged in two minutes
on the model's own assistant positions. Full analysis, per-run data and scripts:
[`models/gemma-4-26b-a4b/sft11/eval/`](../models/gemma-4-26b-a4b/sft11/eval/README.md). The K-FAC Q4_K_M and the
seeded IQ2_XXS are also the files behind the owner's hands-on ollama tags on the 16 GB workstation.

### 6.2 The 20B v9-agentic ladder (same recipe, own F16 reference)

[ManniX-ITA/gemma-4-20B-v9-agentic](https://huggingface.co/ManniX-ITA/gemma-4-20B-v9-agentic): the 98-expert prune of
the 26B agentic retrained with sft12. Factors ~63 GB collected on the 26B cache's windows (same tokenizer; labels
sampled from the 20B); imatrix = AtomicChat corpus imatrix (9,590 chunks, `--parse-special`); reference set = the
same 44 rows scored by the model's own F16 GGUF top-64 (`build_eval_from_gguf.py`), so the `klk` scale differs from
the 26B's.

| tier | size (GB) | llama-quantize + imatrix | **K-FAC** | ΔKL |
|---|---:|---:|---:|---:|
| Q8_0 | 21.16 | 0.00266 / 0.9881 | **0.00247 / 0.9881** | −7.1 % |
| Q6_K | 18.07 | 0.00311 / 0.9862 | **0.00292 / 0.9868** | −6.0 % |
| Q5_K_M | 15.48 | 0.00485 / 0.9831 | **0.00455 / 0.9835** | −6.0 % |
| Q5_K_S | 14.60 | 0.00543 / 0.9820 | **0.00496 / 0.9831** | −8.7 % |
| Q4_K_M | 13.78 | 0.00981 / 0.9753 | **0.00822 / 0.9781** | −16.1 % |
| Q4_K_S | 12.49 | 0.01236 / 0.9720 | **0.01058 / 0.9745** | −14.4 % |
| IQ4_XS | 11.33 | 0.01766 / 0.9670 | **0.01419 / 0.9707** | −19.7 % |
| IQ4_NL | 11.70 | 0.01767 / 0.9670 | **0.01412 / 0.9706** | −20.1 % |
| Q3_K_M | 10.87 | 0.04007 / 0.9503 | **0.02542 / 0.9616** | −36.6 % |
| IQ3_M | 10.18 | 0.02969 / 0.9579 | **0.02508 / 0.9620** | −15.5 % |
| IQ3_XS | 9.68 | 0.03995 / 0.9493 | **0.03091 / 0.9575** | −22.6 % |
| IQ3_XXS | 9.45 | 0.04650 / 0.9478 | **0.03283 / 0.9562** | −29.4 % |
| IQ2_M | 8.70 | 0.08867 / 0.9265 | **0.06083 / 0.9408** | −31.4 % |
| IQ2_S | 8.32 | 0.10640 / 0.9192 | **0.07841 / 0.9320** | −26.3 % |
| IQ2_XS | 8.32 | 0.10595 / 0.9190 | **0.07845 / 0.9324** | −26.0 % |
| IQ2_XXS (E6) | ~8.05 | 0.0790 / 0.9306 (RTN) | **0.0564 / 0.9420** (seeded QAD, step 600; seed 0.0669 / 0.9381) | −28.7 % |

The only full benchmark suite run on a K-FAC file so far is this model's **K-FAC Q6_K** (canonical 9-bench suite,
llama.cpp b12386, greedy + presence 0.025, thinking on): GPQA-diamond 47.98, AIME 76.67, MATH500 83.00, GSM8K 94.00,
ARC-Challenge 87.03, IFEval 94.00, HumanEval 98.17, HumanEval+ 90.85, LCB-medium-55 94.55, LCB-medium-100 95.00,
LCB-hard-77 87.01, MultiPL-E 89.33; tool-eval-bench hardmode 142.6 / 176 on the **K-FAC Q4_K_M** (5 seeds, 95 % CI
141.2–144.0). Columns for the parent and the v7-coder sibling and the basis caveats are in
[`cards/20b_bench.json`](../models/gemma-4-20b-v9-agentic/cards/20b_bench.json). These numbers measure the model
through the quant; the quant's own quality is the twin KL above.

### 6.3 A dense model: the Omnimerge-v6 ladder (Qwen3.8-27B), tier by tier and per family

> **To be redone (2026-12).** Every tier in this section was built on the Gemma-trace cache, factors and imatrix
> (agentic traces generated by Gemma-4 26B-A4B, not by v6), and is scored on that corpus's eval set. The IQ2_XXS has
> been redone on v6's own traffic (§5.1). **All the other K-FAC tiers will be redone with the on-policy recipe and
> corpus** (new cache, combined imatrix, factors and grow cut) and re-scored on the on-policy eval; until then the
> numbers below describe the current published files on the Gemma-trace eval.

[ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF](https://huggingface.co/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF):
a dense/hybrid 64-layer model (no experts): the three dense FFN projections per layer **and every attention
projection** (16 full-attention layers: q/k/v/output; 48 linear-attention layers: qkv, gate, beta, alpha, ssm_out)
are rounded (², since 2026-11-29). MLP factors 512 windows x 2048, 3 layers/pass (3.0 h on one RTX PRO 6000, 115 GB);
attention factors on the same windows, seed and cut, 7 layers/pass (80 min, 40 GB); imatrix = combined AC + QAD-cache. Factors, QAD cache and
eval set: [omk-qad-artifacts-qwen38-omnimerge-v6](https://huggingface.co/ManniX-ITA/omk-qad-artifacts-qwen38-omnimerge-v6). At Q4_K_M both files are
17.00 GB (4.98 BPW), built from the same imatrix, scored on the same 252,634 assistant positions against the bf16
teacher's top-256 logits. The rounding error fell from 0.00237 to 0.00145 (0.610x of RTN); the tier took 58 min end to
end (PTQ 6.0 min, rounding 37.6 min, twin score 8.4 min, HF + ollama 6.0 min).

Preparation, once per model (clean run on bs2: one RTX PRO 6000 96 GB, 16 CPU threads; failed attempts and idle gaps
excluded). The QAD cache is needed even when no QAD follows: it holds the teacher top-64 logits the twin scorer grades
every tier against and the cache imatrix that is combined with the AC imatrix (§4.0.1).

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

Per tier (the ladder is complete: 23 tiers, every one published on HF and ollama; a row is replaced when its tier is re-published;
all 23 carry the attention rounding ², IQ2_XXS since 2026-11-30; that file is also the reference of the IQ2_XXS QAD, [§5.1](#51-a-dense--hybrid-model-the-v6-iq2_xxs-qad)). KL / top-1 on the same 252,634
positions; "rounding error" is the K-FAC objective after rounding relative to RTN (`KFACR_DONE`).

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

Source: `runs/v6_kfac/ladder/Q4_K_M/{ptq,kfac,attnk/kfac}.eval.json` (the twin scorer's `families` block; every tier of the
ladder writes the same split).

### 6.4 The on-policy ladder (2026-12): every v6 tier re-rounded on v6's own traffic

The §6.3 tiers were rounded with factors and an imatrix collected on Gemma-4 traces. Each tier is now redone with the
on-policy assets of §5.2 — the same factors the IQ2_XXS seed used (MLP + attention, `w512_s2048`, grow cut 1.263) and
the combined AtomicChat + on-policy-cache imatrix — and **both** the MLP and every attention projection are K-FAC
rounded in one pass (MLP first, attention on top of it). Tensor types are unchanged from the published files (the same
`llama-quantize` flags: MTP floor, attention type lift on IQ2_XS, `_L` output/embed), so sizes are identical.

Per tier ([`v6l_tier.sh`](../models/qwen3.8-27b-omnimerge-v6/onpolicy/ladder/v6l_tier.sh), one GPU): the plain
`llama-quantize` twin with the on-policy imatrix, the MLP rounding, the attention rounding, both files scored on the
on-policy eval (211,855 positions, teacher top-256); published when the K-FAC file beats its twin. KL in this table is
on the on-policy eval and is **not comparable with §6.3** (same file, different eval: the previous IQ2_XXS scored
0.06870 there and 0.11779 here).

<!-- onpolicy-tiers:start -->
| tier | size (GB) | llama-quantize + imatrix klk / top1 | **K-FAC** (MLP + attention) klk / top1 | ΔKL | MLP rounding error vs RTN | attention rounding error vs RTN | wall time (twin / MLP / attention / scores) |
|---|---:|---|---|---:|---:|---:|---|
| Q8_0 | 29.05 | 0.00069 / 0.9890 | **0.00063 / 0.9891** | −9.3 % | 0.494x | 0.254x | 59 min (0 / 42 / 11 / 4 min) |
| Q6_K_L | 23.05 | 0.00120 / 0.9864 | **0.00089 / 0.9877** | −26.3 % | 0.585x | 0.416x | 58 min (1 / 40 / 10 / 5 min) |
| Q6_K | 22.43 | 0.00129 / 0.9857 | **0.00098 / 0.9873** | −24.6 % | 0.585x | 0.416x | 56 min (1 / 41 / 8 / 4 min) |
| Q5_K_L | 20.42 | 0.00210 / 0.9830 | **0.00154 / 0.9851** | −26.4 % | 0.626x | 0.564x | 58 min (2 / 41 / 9 / 4 min) |
| Q5_K_M | 19.64 | 0.00218 / 0.9824 | **0.00162 / 0.9844** | −25.5 % | 0.626x | 0.564x | 56 min (2 / 40 / 7 / 4 min) |
| Q5_K_S | 18.97 | 0.00234 / 0.9820 | **0.00177 / 0.9840** | −24.5 % | 0.622x | 0.582x | 58 min (3 / 39 / 11 / 4 min) |
| Q4_K_L | 17.95 | 0.00605 / 0.9723 | **0.00409 / 0.9772** | −32.4 % | 0.634x | 0.587x | 65 min (6 / 42 / 11 / 4 min) |
| Q4_K_M | 17.01 | 0.00611 / 0.9721 | **0.00420 / 0.9768** | −31.3 % | 0.634x | 0.587x | 66 min (6 / 41 / 9 / 9 min) |
| Q4_K_S | 15.84 | 0.00705 / 0.9698 | **0.00491 / 0.9754** | −30.4 % | 0.631x | 0.595x | 58 min (4 / 40 / 9 / 4 min) |
| IQ4_XS | 15.54 | 0.00755 / 0.9692 | **0.00505 / 0.9749** | −33.1 % | 0.605x | 0.532x | 55 min (1 / 41 / 8 / 3 min) |
| IQ4_NL | 16.23 | 0.00734 / 0.9700 | **0.00497 / 0.9751** | −32.3 % | 0.607x | 0.540x | 51 min (1 / 37 / 7 / 3 min) |
| Q3_K_XL | 14.82 | 0.02649 / 0.9436 | **0.01388 / 0.9586** | −47.6 % | 0.555x | 0.421x | 56 min (1 / 41 / 8 / 4 min) |
| Q3_K_L | 14.95 | 0.02393 / 0.9461 | **0.01239 / 0.9609** | −48.2 % | 0.546x | 0.404x | 55 min (2 / 39 / 8 / 4 min) |
| Q3_K_M | 13.71 | 0.02658 / 0.9432 | **0.01397 / 0.9587** | −47.4 % | 0.555x | 0.421x | 54 min (1 / 39 / 7 / 4 min) |
| Q3_K_S | 12.26 | 0.05202 / 0.9214 | **0.02293 / 0.9482** | −55.9 % | 0.564x | 0.347x | 51 min (1 / 37 / 7 / 4 min) |
| IQ3_M | 12.97 | 0.02519 / 0.9451 | **0.01700 / 0.9565** | −32.5 % | 0.564x | 0.481x | 59 min (6 / 39 / 8 / 4 min) |
| IQ3_XS | 12.41 | 0.02859 / 0.9416 | **0.02006 / 0.9530** | −29.8 % | 0.595x | 0.508x | 58 min (8 / 38 / 7 / 4 min) |
| IQ3_XXS | 11.70 | 0.04096 / 0.9295 | **0.02644 / 0.9459** | −35.5 % | 0.622x | 0.497x | 60 min (9 / 37 / 9 / 4 min) |
| Q2_K | 11.30 | 0.06470 / 0.9135 | **0.04638 / 0.9270** | −28.3 % | 0.613x | 0.627x | 63 min (5 / 43 / 9 / 5 min) |
| IQ2_M | 10.61 | 0.07590 / 0.9042 | **0.04791 / 0.9270** | −36.9 % | 0.608x | 0.511x | 56 min (5 / 38 / 6 / 4 min) |
| IQ2_S | 10.01 | 0.10578 / 0.8874 | **0.06853 / 0.9131** | −35.2 % | 0.624x | 0.513x | 62 min (11 / 38 / 6 / 4 min) |
| IQ2_XS | 9.75 | 0.09447 / 0.8933 | **0.06112 / 0.9183** | −35.3 % | 0.624x | 0.489x | 62 min (11 / 38 / 6 / 4 min) |
<!-- onpolicy-tiers:end -->

### 6.5 A hybrid MoE: Cyber-Tiel-Coder-27B-A3B (Qwen3.6-A3B)

The first MoE with a hybrid attention stack: `qwen35moe`, 40 layers (30 GatedDeltaNet + 10 full attention), 184 routed
experts top-8 plus a shared expert, ~3B active. One pass rounds everything with factors: `kfac_round --stems
qwen_moe_attn` = per-expert gate/up/down (as on the Gemma MoEs), the shared expert as a dense MLP, and every attention
projection (as on v6). Assets are on-policy from the start (the §5.2 recipe): corpus of the model's own generations
(6,446 × 16k windows, 17.0 M scored positions), BF16 top-64 cache, combined AtomicChat `ornith-1.5-moe` + cache imatrix,
factors 512 × 2048 (88 GB, 5.6 h), grow cut 1.103. The MTP head gets a floor (Q4_K on the 3-bit tiers and IQ4_XS, the
tier's own type from Q4_K_M up) and the low tiers the v6 attention template (`full`, or `lift` = only where it adds
bits). Scored on 147,831 held-out positions; the BF16 GGUF itself scores **0.00742 / 0.9785** (route flips on backend
rounding), the floor every tier sits on. Recipe and scripts:
[`models/cyber-tiel-coder-27b-a3b`](../models/cyber-tiel-coder-27b-a3b/README.md).

| tier | size (GB) | llama-quantize + imatrix | **K-FAC** (MLP + attention) | ΔKL | status |
|---|---:|---|---|---:|---|
| Q8_0 | 27.91 | 0.00900 / 0.9764 | **0.00859 / 0.9762** | −4.6 % | published |
| Q6_K | 21.57 | 0.01195 / 0.9717 | **0.01051 / 0.9738** | −12.1 % | published |
| Q5_K_M | 18.73 | 0.01690 / 0.9660 | **0.01429 / 0.9692** | −15.4 % | published |
| Q4_K_M | 16.06 | 0.03453 / 0.9512 | **0.02658 / 0.9573** | −23.0 % | published |
| IQ4_XS (lift) | 14.26 | 0.03696 / 0.9481 | **0.02755 / 0.9565** | −25.5 % | published |
| Q3_K_M (lift) | 12.84 | 0.06034 / 0.9351 | **0.04465 / 0.9443** | −26.0 % | published |
| IQ3_XXS (full) | 10.48 | 0.10552 / 0.9114 | **0.07756 / 0.9253** | −26.5 % | published, lowest tier |
| IQ2_M (full) | 9.01 | 0.14252 / 0.8962 | 0.10684 / 0.9128 | −25.0 % | withdrawn |
| IQ2_XS (full) | 8.18 | 0.21351 / 0.8714 | 0.14426 / 0.8955 | −32.4 % | withdrawn |

The gain is smallest at the top (−4.6 % at Q8_0, where the 0.00742 BF16 floor is most of the number) and about a quarter
from Q4_K_M down. **The two 2-bit tiers were
built, scored and published, then withdrawn after use (2026-12-09)**: K-FAC took a quarter to a third off their KL, but
they were not usable — this model does not hold up below 3 bits without a full QAD. The KL did not show that cliff
(IQ2_M is 1.4× IQ3_XXS); on an A3B MoE treat a tier above ~0.1 on this basis as a QAD candidate, not a release.

### 6.6 In progress: ternary (Bonsai 2 PTQ1_0) attention — the scale refit (bm-917)

The v6 ternary student (Bonsai 2 MLP frozen, attention trained by QAD) stores each 128-weight group as trits × one fp16
scale. The trainer and exporter pick that scale with a diagonal importance rule (`ternarize`). The PTQ proxy
([`omk_qad/ptq_proxy.py`](../../omk_qad/ptq_proxy.py), relative K-FAC error `tr(ΔAΔᵀG)/tr(WAWᵀG)` on v6 layers) shows that
in the Hadamard basis this rule is far off: on layer 31 `q_proj` the top-86 scale gives 0.088, a joint per-row scale
refit under the full input factor `A` 0.020, GPTQ 0.011 (IQ2_XXS 0.013 plain, 0.0067 with K-FAC GPTQ). The refit
changes no trit and no byte layout — only the scale field — so it needs no runtime change.
[`omk_qad/tern_refit.py`](../../omk_qad/tern_refit.py) applies it to an exported PTQ1_0 GGUF (factor rotated into the
latent basis: `fold_colperm` + the layout's Hadamard signs), toward either the trained latents or the BF16 weights; the
end-to-end KL of both is being scored. [`omk_qad/layer_dp.py`](../../omk_qad/layer_dp.py) is the exact budgeted per-layer
choice (adjacent-pair costs) for a mixed-precision plan from per-layer costs. Not published; results go here when scored.

### 6.7 Ternary routed experts as a QAD seed (Qwen4-27B-A3B-Coder, bm-926, published 2026-12-24)

A full-ternary QAD of the 27B (v1) stalled on the routed experts: top-8 of 192 gives each expert ~3.7M of the run's
89.7M tokens. v2 rounds every expert with its own K-FAC objective first, then trains the experts only.
`omk_qad.kfac_round --stems qwen_routed --qtype PTQ1_0 --ternary-layout LAYOUT` (or `PQ2_0`) rounds in the layout's
Hadamard-folded basis (`TernaryNative`: the trainer's own `ternarize`, importance from the cache's
`imatrix.folded.pt`, A rotated as Tᵀ A T), GPTQ at 128-column groups then STE; `--base-hf` reads W0 from the HF
checkpoint; `--save-latents` writes folded seeds that `train --init-latents` installs bit-exactly (a model-basis seed
for a ternary latent is refused). Synthetic check: GPTQ-128 cuts the curvature-weighted error 13 % vs plain
ternarization (256 columns: 8.5 %). Tests: `test_kfac_round_ternary.py`, `test_qwen4_kfac_ternary_cpu.py` (tiny
Qwen4: cache -> kfac -> kfac_round ternary -> seeded experts-only QAD). Recipe and status:
[`recipes/qwen4_27b_ternary_qad`](../../omk_qad/recipes/qwen4_27b_ternary_qad/README.md).

Result (run 8, experts + MTP head trained, 5,318 steps): the K-FAC seed starts at KL 0.5362 / top-1 0.7696 on the
305-window eval set, training brings it to **0.2283 / 0.8592** — level with a classic IQ2_XXS of the same model
(0.2303 / 0.8553) at 13.8 vs 20.6 GB. Published as `ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF` (PTQ1_0, PQ2_0 and
IQ4NL n-gram variants). On task benchmarks it matches IQ2_XXS where the model answers directly and falls behind on long
reasoning (LiveCodeBench 41 vs 57, AIME 53 vs 80): an on-policy KL check shows a per-token deficit on competitive
programming and math, which the agentic-heavy QAD corpus hardly contains. Table and analysis in the recipe README.

### 6.8 Exact polish of a ternary seed, and its certificate (bm-935, 2027-01)

GPTQ + STE give a good ternary rounding, not the best one. `--polish N` searches the rounding exactly: in the folded
basis, with `Q = t ⊙ d` (trits `t ∈ {-1, 0, +1}`, one fp16 scale `d` per 128-column group), it tests every

- **FLIP** (one non-zero changes sign),
- **SWAP** (one non-zero becomes 0 and one zero becomes ±1 in the same row-group: the count `top:86` needs is kept),
- **SCALE** (the group's `d` moves to its exact 1-D optimum, rounded to fp16),

scores each by its **exact** change of `L = ½ tr(Δ A Δᵀ G)` (gradient `R = G Δ A`: a single change δ at (r, c) costs
`δ R_rc + ½ δ² G_rr A_cc`, a swap adds `δ_i δ_j G_rr A_ij`), applies the improving ones and repeats. It stops when
**no single move lowers the expert's loss by more than `--polish-tol` × L**: that end state is the certificate (the
rounding is a local optimum of the exact objective under every flip, swap and scale step). The result is written as
a latent that the trainer's `ternarize(top:86)` encodes to exactly these trits and scales (checked per expert), so
`train --init-latents` serves it bit for bit.

**The switch.** On a CUDA device `kfac_round --polish` runs the batched search (`omk_qad.kfac_polish_cuda`) over
`--polish-batch` experts at a time (default 192, a whole stem); `--polish-batch 0` (or a CPU device) runs the
per-expert torch search (`omk_qad.kfac_polish`). Same moves and the same certificate; the batched one is what to use
(layer 0 of the Qwen4-27B-A3B, 192 experts × gate/up/down: **372 s**, the per-expert search ~60 s per expert, ~66 h
for the model).

How the batched search works:

- `best_move` kernel (`kernels/polish.cu`): the best move of every (expert, row, group); one warp per row, the group's
  128×128 block of A in shared memory; float (search) or double (certificate). 192 gate experts: 7.7 ms a scan.
- the top `--polish-cand` candidates per expert, their exact pairwise interactions `G[r, r'] uᵀ A u'` by two batched
  matmuls, and the `greedy_accept` kernel: candidates best first, each accepted while its gain plus its interaction
  with the accepted ones stays negative — so the applied set's change of L is known exactly.
- float32 search (TF32 off); every 25 sweeps the exact float64 L of the active experts is recomputed and an expert
  whose L rose is rolled back; a float64 tail and the float64 certificate at the end.
- **the factors are projected to PSD first** (eigenvalues floored at 1e-6 λ_max, as GPTQ's inverse Cholesky does): the
  stored fp16 `gu_A` / `gu_G` of some experts have small negative eigenvalues (to −2e-5 λ_max, up to ~600 of them on
  the 27B), along which the search would "lower" a quadratic that is no longer a loss.

Usage — polish existing seeds (no rounding; `--score-latents` re-encodes them, `--save-latents` writes the polished
ones to a new dir whose identity records the polish and the seeds it started from):

```bash
PYTHONPATH=$OMK CUDA_VISIBLE_DEVICES=0 $PY -m omk_qad.kfac_round \
    --factors FACTORS --base-hf BF16_HF_DIR --imatrix IMATRIX.gguf --imatrix-folded imatrix.folded.pt \
    --qtype PTQ1_0 --stems qwen_routed --ternary-layout LAYOUT.pt --method gptq \
    --score-latents SEEDS_DIR --polish 8000 --polish-cand 512 --save-latents SEEDS_DIR_polish \
    --layers 0-39 --report polish.json --control polish.control --device cuda:0
```

or add `--polish N` to a normal rounding (`--method gptq --ste 40 --polish 8000 --save-latents DIR`). The recipe
runner is [`runhost/bs2_seed_polish.sh`](../../omk_qad/recipes/qwen4_27b_ternary_qad/runhost/bs2_seed_polish.sh).
Drain with `echo drain > polish.control`; a rerun resumes at the first layer without its done marker.

Log lines: `KFACP_SWEEP32 <sweep> active <n>/<E> loss <L> (<x of start>) cand/sw … accepted/sw …` every 50 sweeps,
then per layer and stem

```
KFACR_POLISH <layer> <stem> kfac <L0> -> <L> (<ratio>x) moves flip … swap … scale … certified <c>/<E>
    sweeps<= … worst remaining <best single gain / L> psd-fixed A <n> G <n> <seconds>s per sweep: …
```

`certified c/E` counts the experts with no improving single move beyond the tolerance (the rest ran out of
`--polish` sweeps; `worst remaining` says by how much). `report["per_layer"][j]["stems"][stem]["polish"]` holds the
same numbers.

First result (seeds_run9 = plain K-FAC seeds of the 27B, BF16 factors, layer 0): the search lowers the seeds' K-FAC
loss to **0.322× (gate), 0.330× (up), 0.593× (down)** — the GPTQ + STE seeds were far from the best ternary rounding
of their own objective. Tests: `test_kfac_polish.py` (torch search vs brute force), `test_kfac_polish_cuda.py`
(kernel == exhaustive enumeration of every move, full and diagonal G, float and double; the batched search certifies,
keeps the counts and re-encodes exactly; CUDA only).

## 7. Limits and what the probes taught

- **A quadratic in Δ holds while Δ is small.** It is excellent at 4–8 bits, good at 3, and at 2 bits the rounding
  alone leaves a 0.05–0.07 KL that only training recovers — hence the seeded QAD for IQ2_XXS. K-FAC also treats layers
  as independent (no cross-layer error build-up), which is why the predicted scale is a ranking tool rather than an
  absolute KL.
- **The per-layer KL has a Δ-independent floor** from downstream route flips (a scale-0 control is exactly 0, a
  scale-0.1 Δ already pays the floor). Validation uses the quadratic part, KL(Δ) − floor, and every rounding is
  **scored on the GGUF**, never trusted from the surrogate alone.
- **Attention sinks and "void" positions.** One backward of the *summed* loss gives a window-start, delimiter or
  turn/channel token the coherent sum of all later losses' gradients, 50–4,000× the median, and the K-FAC-expand
  `E[g gᵀ]` squares that sum: the early layers' curvature came out ~1,000× too large (layer 0 predicted 15.0 nats vs
  0.014 measured). A residual-norm cut did not find them (their residual norms are ordinary), random-sign
  (Rademacher) per-loss signing did not change them (the gradients are the positions' own); what did was an
  **absolute cut on the gate_up-output gradient norm**, `--drop-grow 10` (every legitimate position in every window of
  every layer stays below ~25; the void positions are 28–1,040). After it the whole-model prediction is within 2.5–8×
  of the measurement (ranking 4/4 arms correct), deep layers within 1.5×, early layers ~5× over on a few hot windows.
- **Only same-attention arms are comparable** in the surrogate unless attention factors exist: embeddings never carry
  factors, attention only with `--groups attn`. The Gemma ladders keep attention at the family rule and re-round only
  the MLP; the v6 ladder collects attention factors and re-rounds attention too (§6.3 ²).
- **Experts that saw no token** in the collection windows (2/2/1/1 in layers 0/1/2/5 of the 26B) have zero factors
  and keep the stock rounding.
- **What is not yet done**: `--ste` refinement on `G Δ A` is implemented but unused on the published ladders; a
  cross-layer bit budget from the per-layer quadratics needs the per-layer calibration scalar the early layers lack;
  embeddings, the output head and the MTP head are not re-rounded (no factors).
- **KL does not show a usability cliff.** The Cyber-Tiel 2-bit tiers (§6.5) scored 0.107 / 0.144 — 1.4–1.9× the IQ3_XXS
  that works — and were unusable in practice. Low tiers of a small-active MoE need a use test (or a QAD) before release.

## 8. References

- J. Martens, R. Grosse, *Optimizing Neural Networks with Kronecker-factored Approximate Curvature*, ICML 2015
  (K-FAC: `F ≈ E[g gᵀ] ⊗ E[a aᵀ]` per layer). [PDF](../../docs/papers/1503.05671v7.pdf) · [arXiv:1503.05671](https://arxiv.org/abs/1503.05671)
- Y. LeCun, J. Denker, S. Solla, *Optimal Brain Damage*, NeurIPS 1990 ([PDF](../../docs/papers/lecun1989_optimal_brain_damage.pdf)). B. Hassibi, D. Stork, *Second order derivatives
  for network pruning: Optimal Brain Surgeon*, NeurIPS 1993 ([PDF](../../docs/papers/hassibi1992_optimal_brain_surgeon.pdf)).
- E. Frantar, D. Alistarh, *Optimal Brain Compression: a framework for accurate post-training quantization and
  pruning*, NeurIPS 2022 (OBQ). [PDF](../../docs/papers/2208.11580v2.pdf) · [arXiv:2208.11580](https://arxiv.org/abs/2208.11580)
- E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers*, ICLR 2023 (column-ordered OBQ with lazy updates and the Cholesky inverse-Hessian). [PDF](../../docs/papers/2210.17323v2.pdf) · [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- llama.cpp `llama-quantize` / `llama-imatrix` (the importance matrix: per-column `E[x²]` weights for the block scale
  search), and the GGUF block formats this work encodes into.
- Related 2025 work that also brings the output-side curvature into PTQ: YAQA ([PDF](../../docs/papers/2505.22988v3.pdf) · [arXiv:2505.22988](https://arxiv.org/abs/2505.22988)), GuidedQuant
  ([PDF](../../docs/papers/2505.07004v4.pdf) · [arXiv:2505.07004](https://arxiv.org/abs/2505.07004)) (end-to-end Fisher /
  Hessian guidance for layer-wise quantization). This implementation differs in rounding at the GGUF block granularity
  with llama.cpp's own encoders and in collecting per-expert factors of a MoE.

All cited papers are kept in [`docs/papers/`](../../docs/papers/README.md).

## 9. The quantization workflow end to end

This section explains the whole pipeline in one place: what each artifact is, what it is made from, what it feeds,
why it exists, where it stops working, and what has to be redone for a new model. The commands are in §4 and §5,
and the measured numbers are in §4.0.1 and §6.

```
corpus (11 families) ── render with the model's template ──► windows + role masks
                                                                   │
HF checkpoint ──────────────┬──► QAD cache ──► teacher top-64 · eval rows · cache imatrix
                            │         │                  │            │
                            │         │                  │            └──────────────────────────┐
                            │         ├──► K-FAC factors: MLP (--groups mlp) + attention (--groups attn)
                            │         │          │                                               │
BF16 GGUF (convert) ────────┼──► AC imatrix (llama-imatrix, AtomicChat corpus) ──► combined imatrix (AC + cache)
                            ▼                    │                                               │
                 llama-quantize ──► ptq.gguf (the stock twin: floor + byte template) ◄───────────┤
                            │                    │                                               │
       factors + ptq.gguf ──► kfac_round (MLP, then attention) ──► kfac.gguf ──► twin score ──► publish
                            │                    │
                            │                    └──► seed latents (every rounded stem)
                            ▼                                  │
            QAD (IQ2_XXS) ◄── QAD cache (targets + eval) + combined imatrix + seed ──► export ──► twin score ──► publish
                (the QAD never reads the factors: their curvature reaches it through the seed)
```

### 9.1 The imatrix: what it is, how it is used, where it stops

**What it is.** For every quantized weight tensor, `llama-imatrix` runs the unquantized model over a calibration
text and records the sum of squared input activations per input column, plus a token count. Fused MoE experts get
one vector per expert. The ratio is `E[x²]` per column: how strongly each input column is driven on typical text.

**How it is used.** `llama-quantize` encodes each block of 32 or 256 weights. It picks the block scale, and for IQ
types the codebook entry, that minimises `Σ_col imatrix[col] · Δ²`. A column that carries large activations gets a
small error, and a column that is nearly silent absorbs a larger one. `kfac_round` uses the same weighting inside
its encoders (§4.3). Every tensor K-FAC does not re-round keeps the imatrix-weighted rounding of the stock twin:
the embeddings, the output head and the MTP head everywhere, and attention on the Gemma ladders (on v6 attention and
the linear-attention / SSM projections are re-rounded too, ²).

**Where it stops.**
- **Diagonal.** It sees each column's energy but not the correlations between columns, the off-diagonal of
  `A = E[a aᵀ]`. Two correlated columns whose errors could cancel are treated as independent.
- **Input side only.** It says nothing about which output rows matter to the loss; that is `G = E[g gᵀ]`. A row
  whose output the next layers ignore is protected as much as one the logits depend on.
- **No error feedback.** Each block is rounded on its own, so an error already made in one column is never
  compensated in the next. GPTQ does exactly this compensation (§2).
- **Only as good as its corpus.**
  - It averages over the calibration text: its length (512-token chunks vs 16k windows), its templates, and
    whether specials were parsed (`--parse-special`; without it the chat-template tokens are tokenized as text).
  - A rarely routed expert gets few samples.
  - The §4.0.1 test shows what this costs. Two different corpora combined beat either alone by 1.5–4 % KL at 3
    bits, and the difference vanishes from Q4_K_M up.
- **Tied to the llama.cpp build.** Entries are keyed by GGUF tensor name, and names change when llama.cpp fuses
  tensors.
  - v6 example: an imatrix written by an older build had `attn_qkv` + `attn_gate` and `ssm_beta` + `ssm_alpha` as
    separate tensors. b12386 fuses each pair. Each pair projects the same input, so its statistics are bit-equal and
    are re-saved under the fused name (`v6_imatrix_remap.py`).
  - A coverage check then proves every quantizable decoder weight has an entry (`v6_imatrix_check.py`).
  - Without the remap, `llama-quantize` quantizes the fused tensors **without** an imatrix. The only sign is a
    `did not find weights` line per tensor, buried in a long log.

### 9.2 The stages: inputs, outputs, how they work, limits

| stage | needs | produces | wall time (bs2, one RTX PRO 6000) |
|---|---|---|---|
| render | the corpus families (template-free conversations), the model's tokenizer + chat template | packed windows with role masks (assistant tokens = scored), train/eval split per family | 7 min (v6) |
| BF16 GGUF | the HF checkpoint, the llama.cpp build of the ladder | `W0` for every quantized tensor | 4 min (v6) |
| AC imatrix | the BF16 GGUF, the AtomicChat calib corpus for the model | `imatrix.dat` | 1 h 30 min (20B) – 4 h 23 min (v6 27B) |
| QAD cache | HF checkpoint (teacher), layout, rendered windows, eval families | teacher top-64 per scored position, eval rows (4 per family), cache imatrix (first 256 windows) | 82 min (v6, 768 × 16k) – 3 h 47 min (20B) |
| factors | HF checkpoint, cache windows | `layer_NN.pt`: `A`, `G`, `n` per MLP tensor (per expert for MoE); with `--groups attn` a second set for the attention projections | MLP 75 min – 3 h, ~63–123 GB; attention 80 min, 40 GB (v6) |
| quantization (per tier) | BF16 GGUF, combined imatrix, factors, the stock twin | `kfac.gguf` (same layout and size as the twin), report, optional latents | 45–80 min per tier (+ 7.6–9.4 min attention, v6) |
| QAD (per format) | layout, **cache** (teacher targets + eval rows), combined imatrix, seed latents — **not the factors** | a trained GGUF of that one layout | 600 steps × 35–39 s = 6–6.5 h (seeded) |

**QAD cache.**
- **What it does.** The teacher (the full-precision model) runs once over every training window and every eval row.
- **What it keeps.**
  - The teacher's top-64 logits at every scored position: the distillation targets.
  - The eval rows with their targets: the twin score's reference.
  - The cache imatrix, collected on the first 256 windows.
- **Why it exists.** Without it a QAD would run the teacher at every step, and every tier would need its own
  reference forward. With it, the teacher's cost is paid once and shared by the QAD (its targets at every step and
  its in-training eval), the factors (which reuse its windows, MLP and attention sets alike), the twin score and the
  imatrix.
- **Limits.**
  - Top-64 only: the tail mass is folded into one bucket.
  - Fixed windows: the context distribution is the corpus, not the model's own sampling.
  - The torch teacher must fit on the GPU. `--teacher-gguf` lifts that, but that path has no imatrix.
  - Disk grows with windows × positions × K.

**Factors.**
- **What they hold.** Per MLP tensor (and, with `--groups attn`, per attention projection): `A = E[a aᵀ]`, the
  covariance of its input activations; `G = E[g gᵀ]`, the covariance of the loss gradient at its output; and `n`, the
  token count per expert. Attention tensors that share an input share one `A` (v6: `attn_in_A` for q/k/v and the
  linear-attention qkv/z/b/a, `attn_out_A` for o_proj and ssm_out).
- **How they are collected.** `omk_qad.kfac` runs forward + backward over 512 cache windows cropped to their densest
  2,048 tokens, with hooks on every MLP linear (`--groups mlp`), every attention linear (`--groups attn`) or both.
  The two sets can be collected separately: `--match-factors <MLP set>` refuses an attention pass whose model,
  cache, rows, windows, seed or cut differ, so both see the same positions.
- **Who reads them.** `kfac_round` only — every K-FAC tier and the QAD seed. The QAD trainer never loads a factor.
  - The backward uses labels **sampled from the model**: the Fisher, not the corpus's empirical gradient. So the
    curvature is the model's own, whoever wrote the assistant turns.
  - Accumulators are fp32. A dense gate/up/down trio of the 27B is 3 × 17,408² × 4 B ≈ 3.6 GiB per layer, and a
    128-expert Gemma layer ≈ 5.4 GB. That sets how many layers fit in one pass (`--layers-per-pass`).
- **Why it works.** `ΔL ≈ ½ tr(Δ A Δᵀ G)` per layer: a rounding error is judged by where it lands in both input and
  output space. The imatrix is the diagonal of `A` alone (§1–§2).
- **Limits.**
  - Kronecker independence of `a` and `g`.
  - Layers treated as independent: no cross-layer error build-up.
  - Curvature taken at `W0`, so valid while `Δ` is small: good at 4–8 bits, weak at 2.
  - MLP and attention only: embeddings, the output head and the MTP head carry no factors.
  - Experts with `n = 0` keep the stock rounding.
  - Attention-sink positions must be cut from `G` (§7).

**Quantization (`kfac_round`).**
- **How it works.**
  - It starts from the stock twin as a byte template.
  - It re-rounds each MLP tensor (`--stems dense|routed|all`) and, in a second pass on top, each attention tensor
    (`--stems attn`) with GPTQ error feedback on `A`, at the encoder's own block granularity, with the real llama.cpp
    encoders.
  - It checks for every tensor that its RTN codes are byte-identical to `llama-quantize`'s.
- **Why the output runs anywhere.** Only payload bytes change: same types, sizes and metadata. It runs on stock
  llama.cpp and ollama.
- **Limits.**
  - The quadratic model: at 2 bits the rounding alone leaves 0.05–0.07 KL.
  - MLP + attention; embeddings and heads keep the stock rounding.
  - Valid only when the log ends with `KFACR_DONE`.

**QAD.**
- **How it works.**
  - Every weight the GGUF stores quantized is an fp16 latent — MLP **and attention** (full and linear). The
    trainer refuses a quantized target it cannot map to one parameter (`QAD_REFUSED`; qwen35's merged pairs are kept
    split for this) and logs the trained parameters per class (`QAD_TRAINED`). Only classes named in `--export-only`
    (the embedding) are quantized at export without training.
  - It starts from the seed (`--init-latents`): the K-FAC rounding of every rounded stem, so step 0 already equals the
    K-FAC file's quality; the seeded step-0 eval must reproduce the seed's twin score.
  - Each forward pass sees it fake-quantized in the exact GGUF type, and the encoders are re-run at every refresh.
  - The loss is KL to the cached teacher top-64. Gradients flow through the quantizer straight-through.
- **What it buys.** It recovers what a rounding cannot, because the remaining weights move to compensate the
  quantization of the others: training, not rounding.
- **Limits.**
  - GPU hours per **format**: one run trains one layout.
  - It needs the cache (its training targets) and the seed (made from the factors); it does not need the factors.
  - It can overfit the cache corpus.
  - The export refuses any imatrix other than the one training used, so PTQ reference, seed, trainer and export
    share one.
  - Worth its cost only where rounding is not enough (IQ2_XXS).

### 9.3 Why the factors pay off twice

**Every tier from one collection.**
- The factors are collected once per model, in 75 min – 3 h.
- After that, a tier costs one stock `llama-quantize` plus one rounding plus one twin score: 56–58 min on v6, 45–80
  min on the Gemma ladders.
- The alternative for the same quality would be a per-format QAD, which costs a cache, then 1,500 steps × 39 s ≈ 16 h at the 26B's step time
  of training, then an export, for each format. That is roughly 15–20 h per tier.
- For a 22-tier ladder: ~1 day of GPU instead of ~2 weeks.
- No tier needs training data of its own, and every tier keeps the stock file's layout, so nothing downstream
  (llama.cpp, ollama, the HF card) changes.

**A QAD that starts where an unseeded one ends.** On the 26B (§6.1):
- the K-FAC rounding of the IQ2_XXS layout already removes 17 % of the RTN error, before any training;
- 600 seeded steps (6.5 h) reach 0.0485;
- an unseeded QAD of the same cache plateaus at ~0.062 after its 1,500 steps (16 h).

The seed saves 60 % of the training **and** ends 22 % lower. It does so because training starts inside the basin
the curvature points to, instead of spending its first thousand steps getting there.

### 9.4 The AtomicChat imatrix: why it is needed, and the combined imatrix

The factor collection writes no imatrix (§4.0.1). Every K-FAC tier still needs one, for three reasons:
1. the stock twin is built with it, and it is both the floor and the byte template;
2. every tensor K-FAC does not touch keeps that rounding;
3. the encoders weight their scale search with it.

A model has a cache imatrix only if it has a QAD cache of its own. The 20B ladder borrowed the 26B's cache windows,
so its only imatrix was the AtomicChat one (AC). The AC corpus (`AtomicChat/calib-corpora`, per model) is general,
chat-templated text in 512-token chunks, rendered with `--parse-special` so the template tokens are real tokens.

The test in §4.0.1 put cache, AC and the two combined side by side on the 26B, with everything else fixed:
- from Q4_K_M up the three are within 0.3 %;
- at IQ3_XXS, AC beats the cache imatrix by 2.7 % even on the cache's own corpus, and the combination is best
  (−4.2 % vs cache, −1.5 % vs AC);
- the reason is that two corpora with different context lengths cover more of the activation distribution than
  either alone.

The combination is a token-weighted sum, computed by `llama-imatrix --in-file AC --in-file cache` or by
`omk_qad.train --imatrix-combine` (bit-identical). The rule since then is:
- compute the AC imatrix for every model;
- quantize with the combined imatrix whenever a cache exists, as v6 does;
- a QAD-trained tier uses that same combined file in all four of its stages.

The imatrix effect (3–4 % at 3 bits) is an order of magnitude below K-FAC's (31 % at IQ3_XXS). Get it right, but it
is not where the gain comes from.

### 9.5 What else matters

- **One llama.cpp build for the whole ladder.** The encoders are byte-checked against that build's `llama-quantize`,
  the imatrix names follow its tensor names, and the twin scorer (`llama_topk`) links it.
- **`W0` must be the checkpoint the factors saw.** The BF16 GGUF must be the export of the HF checkpoint the factors
  and the cache were made from. `kfac_validate --hf` compares layer 0 bit for bit. A base-GGUF gate (BF16 GGUF vs
  the HF teacher on the eval rows, KL ≈ 0) proves the conversion before any tier is built.
- **The twin score is the only verdict.** Same bytes, same rows, same kernels, assistant positions only (see the
  per-family tables in §6.1 and §6.3). The surrogate ranks arms; it never decides a release. `klk` values compare
  only within one model and one reference style (torch teacher vs own-GGUF top-K).
- **Every long stage pauses and resumes.** The cache pauses between shards, the factors between passes, the rounder
  between layers, the QAD at step boundaries. Outputs appear only when complete, so a crash costs one unit, not the
  stage.
- **Sentinels, not exit codes.**
  - `KFAC_CHECK OK` / `KFAC_DONE` / `KFAC_MATCH`, `KFACR_DONE`, `ENCODER_MATCH`, `LT_TWIN`, `AK_RESULT`,
    `SEED_LATENTS`, `QAD_TRAINED` (and `QAD_REFUSED` as a hard stop).
  - A `kfac.gguf` without `KFACR_DONE` is partly the stock file.

### 9.6 What to customize, consider, replay, filter and validate for a new model

| aspect | what to do | v6 / Gemma example |
|---|---|---|
| architecture | MoE: per-expert factors, `--down-g diag`; dense or hybrid: `--dense`. Attention and linear attention: `--groups attn` factors + `--stems attn`. A QAD layout must give every quantized GGUF target one source parameter (keep fused pairs split) | Gemma 26B: 128 experts + dense MLP; v6: 64 dense layers + 16 full / 48 gated-deltanet attention layers, all rounded and all QAD-trained |
| GPU memory | size the fp32 accumulators per layer and set `--layers-per-pass`; peak = model + LPP × layer accumulators + one in flight | v6: 3 layers = 92.0 GiB of 95; 4 does not fit |
| tokenizer + template | re-render the corpus with the model's own template. Role masks score assistant tokens only. Strip or keep earlier turns' reasoning as the template does. Check the eos/turn-end tokens | v6: `rollouts --history-reasoning strip --seq 16384 --pack`; Gemma eos 106 |
| corpus | pick families and weights for what the model is for. Assistant turns written by another model are context only: every label (cache top-64, factor samples) comes from the model itself | the 11 agentic-program families, Gemma-written, relabelled by v6 |
| filter | at render, drop refusal-prefixed rows and rows that do not round-trip (render → tokenize → decode). Pack to the window length. Decontaminate any generated data against the acceptance benches (13-gram gate) | v6 render logs both counts per family: 0 refusals, 1 round-trip mismatch (swe.train) |
| replay | when the data must be on-policy (bf16 recovery, a QAD whose cache context should be the model's own outputs), regenerate the answers with the model at its deployment sampler (`omk_qad.replay`). The K-FAC factors do not need it: their labels are sampled from the model anyway | used for the Gemma 128e recovery, not for v6 K-FAC |
| sink cut | `--drop-grow` is an absolute gradient norm, so it is model-specific. Run `--probe-grow` and use the pooled p99 | Gemma: 10 (fixed); v6: probe p99 = 1.475 |
| imatrix | compute AC with `--parse-special`, remap names to the ladder's build, prove coverage, combine with the cache imatrix; the same combined file for twin, K-FAC, seed and QAD | v6: fused `attn_qkv_gate` / `ssm_beta_alpha` remap, coverage check; the split QAD targets read the fused entries |
| family rules | the per-tier tensor overrides the family needs, applied to the stock twin, so K-FAC inherits them | Gemma: attention Q8_0 (≥ Q4_K_M) / Q6_K below; v6: MTP head `blk.64` Q4_K floor at IQ2/IQ3_XXS/IQ3_XS, `_L` tiers embed/output Q8_0 |
| tier set | K-FAC covers every MLP type the encoders implement (K-quants, IQ1–IQ4, Q8_0, legacy), so a tier is K-FAC'd whatever its non-MLP overrides are | v6: all 22 published tiers, including `_L` (embed/output Q8_0), Q3_K_XL/L/S and Q2_K |
| validate | `kfac --check` (logits reproduced) → base-GGUF gate → `ENCODER_MATCH` → `KFACR_DONE` → twin score (K-FAC must beat the twin pooled; read the per-family split for a systematic regression) → before a QAD: layout = published file (`--ref`), `QAD_TRAINED` census with no export-only quantized class except the embedding, seed gate (step 0 = the seed's score) → post-publish sha and manifest checks | every gate is a hard stop in the chain scripts |

### 9.7 Reading the KL / top-1 results: targeted families, the rest, and a code-leaning corpus

**What the two numbers mean.** `klk` is the mean top-256 KL from the full-precision model to the quant at each scored
assistant position: how far the whole next-token distribution moved. `top1` is how often the quant's most likely token
is the full-precision model's: the greedy decode agreement. Both are measured on the eval rows, which are held out from
the cache: 4 rows per family, never trained on and never used for the factors.

**The corpus leans to code and agentic work.** The cache corpus, which supplies both the factor windows and the QAD
training data, is the Gemma-4 agentic program's mix:

| family | share of the mix | share of the scored eval positions |
|---|---:|---:|
| opencode | 41.9 % | 1.1 % |
| agentic | 27.2 % | 4.8 % |
| ifchat_v1 | 10.5 % | 4.5 % |
| hermes (tool use) | 6.0 % | 5.0 % |
| ifchat_v2 | 5.2 % | 18.7 % |
| kimi31b (agent tasks) | 4.8 % | 2.5 % |
| swe | 1.9 % | 1.0 % |
| multilingual | 1.1 % | 19.4 % |
| math | 0.5 % | 6.6 % |
| science | 0.5 % | 19.7 % |
| cp (competitive programming) | 0.3 % | 16.6 % |

The code and agentic families (opencode, agentic, hermes, kimi31b, swe, cp) are **82 %** of the mix but only **31 %**
of the scored positions. Eval rows of science, multilingual and instruction chat are long, so those families dominate
the position count.

**The QAD targets gain most.** `A` and `G` are measured on these windows, so the rounding protects first the
directions the code and agentic families use. The same holds for a seeded QAD, which trains on the same windows.
Their held-out rows are in-distribution for the curvature, and they gain about twice the pooled figure.

On v6 Q4_K_M (§6.3):

| | KL, `llama-quantize` | KL, K-FAC | change |
|---|---:|---:|---:|
| code/agentic families (78,691 positions) | 0.00356 | 0.00284 | **−20.4 %** |
| all other families (173,943 positions) | 0.00437 | 0.00398 | −8.9 % |
| pooled | 0.00412 | 0.00362 | −12.0 % |

On the 26B Q4_K_M (§6.1) the code and agentic families gain 27–33 % (agentic, opencode, hermes, kimi31b) against a
pooled −17.3 %.

**The pooled number understates the targeted gain.** The pooled `klk` is weighted by scored positions, and 69 % of
the positions are in four families that are 7 % of the mix: science, multilingual, ifchat_v2 and cp. A pooled −12 %
therefore means about −20 % on what the corpus was built for, and about −9 % on everything else. Report the
per-family table next to the pooled figure.

**The families the corpus barely contains still improve.**
- Science and multilingual (0.5 % and 1.1 % of the mix) gain 5–6 %.
- Math (0.5 %) gains 13 %, and instruction chat 12–14 %.
- At Q4_K_M **no family gets worse** on either metric.
- At 5–8 bits the pooled gain is only 2–9 %, and single families move by noise-sized amounts in both directions.
  - On v6 Q8_0, opencode (+5.3 % KL) and swe (+1.9 %) come out slightly worse. They are the two smallest eval
    families, at 2,850 and 2,627 positions.
  - At Q6_K and Q5_K_M a few families lose 0.01–0.19 top-1 points while their KL still improves.

The curvature is not a list of memorised tokens. Most of what `A` and `G` capture (which input directions carry
energy, which output rows the next layers read) is shared across tasks, and the rounding only redistributes an error
that has to go somewhere. A family outside the corpus gets less help, not systematic harm. cp is the clearest case: 0.3 % of the
mix, yet it gains 18.6 % on v6, because competitive programming uses the same code representations as opencode and swe.

**Top-1 moves with the KL**, by a smaller margin. On v6 Q4_K_M it rises by +0.04 to +0.53 points per family, most for
kimi31b (+0.53) and agentic (+0.41). Agreement on the argmax is already 97–98.5 % at Q4_K_M, so the room is small.
The gain grows at lower bits: on the 26B it is +0.2 points at Q4_K_M, +0.7 at IQ3_XXS and +1.2 at IQ2_M.

**Choosing a corpus for another model.** The family mix is a choice of where the quantization error should *not*
land. A model meant for general chat should get a broader mix, or a weight closer to the eval distribution. A coding
model can lean further. Keep at least a few rows of every family you care about in the eval split, so that a
regression outside the corpus is visible.
