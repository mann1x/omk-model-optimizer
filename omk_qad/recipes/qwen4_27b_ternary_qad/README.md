# Qwen4-27B-A3B-Coder: QAD to ternary (bm-926)

Student: [ManniX-ITA/Qwen4-27B-A3B-Coder](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder) (Qwen4-35B-A3B
pruned to 192 of 256 experts per layer, BF16) distilled into PrismML ternary GGUF types (PTQ1_0, 1.75 bpw; PQ2_0,
2.125 bpw). Teacher = the same BF16 model on its own on-policy corpus. Everything host-specific is in the template at
the top of [`run.sh`](run.sh); `CORPUS`, `RUN`, `WINDOWS`, `LAYOUT`, `CACHE`, `CACHE_LOG`, `N_TRAIN`, `N_EVAL` can be
set from the environment for a later run (v2 does).

| Step | Command | Notes |
|---|---|---|
| windows | `run.sh windows` | 16,384-token role windows from the corpus, loop cuts `qad_cuts.json` applied |
| layout | `run.sh layout` | with the MTP head (`--mtp-type trunk`) |
| table | `run.sh table` | the n-gram (PLE) table ternarized once, 5.4 GB, served from system RAM |
| cache | `CACHE_GPUS="0 1" run.sh cache` | teacher top-64 + eval rows + imatrix; **one worker per GPU** (below) |
| train | `run.sh train` | `--dp 2`, 2 rows per step |
| export | `[SMALL_FLOAT=BF16] run.sh export CKPT OUT.gguf PTQ1_0` | `PQ2_0` likewise; `PROTECT=` for a mixed file |
| evalckpt | `run.sh evalckpt CKPT NAME [PROTECT]` | one eval of a checkpoint on the cache's eval set, no training |
| ref | `run.sh ref CKPT IDS OUT.npy` | the student's logits as the export serves them (a runtime's reference) |

## The Qwen4 ternary GGUF format

What the export writes, and why each part is there:

- **Ternary classes** (types 143 / 142, `prism.hadamard.*` keys): routed and shared experts, dense MLP, attention,
  linear attention, embedding, head, the MTP head. The trits are rounded in the Hadamard-folded basis; the file
  carries the training payloads byte for byte.
- **Small trained tensors** (312 per file): the hyper-connection mixers (`hc_{attn,ffn}_{down,up,inject}`,
  `output_hc_down`), `ssm_alpha` / `ssm_beta`, and the n-gram key / value projections. They are trained at Q8_0
  values. **Ship them as BF16: `--small-float BF16`** (`SMALL_FLOAT=BF16`; owner decision 2026-12-18). A Q8_0 file
  holds the same values, but the engine's Q8_0 matmul path also rounds each input activation to 8 bits. Measured on
  v1 in the opencoti engine against a float32 reference (58 tokens): logits KL 0.0130 with Q8_0, 0.0079 with BF16,
  0.0089 with F32; the hyper-connection mix error at block 0 drops from 1.03e-2 to 8.0e-4. Cost +0.36 GB.
  `ple_conv1d` (F16) is written as BF16 too. Training is unchanged: the values are still trained at Q8_0.
- **Protected files** (`PROTECT=` / `PROTECT_TYPES=`): always-on classes at block types instead of ternary,
  e.g. attention / linear attention / embedding / head `Q6_K`, shared experts + hyper-connections `Q8_0`. The
  routed experts stay ternary; that is v2's starting point.

## v1 (2026-12-16/17): full ternary, finished, not published

First-selection map (Uw4_ml20_ws), 5,475 train / 316 eval windows (17.58M scored tokens), 1 epoch, 2,737 steps,
lr 1e-5, KL loss. Final eval KL 0.5909, top-1 0.760. The same checkpoint served with the always-on classes
protected: 0.440. The published protected IQ2_XXS: 0.207. v1 stalled on the routed experts: with top-8 of 192 each
expert sees 4.2 % of the tokens, ~3.7M over the run, 24x less than attention or the shared expert.

## v2 (2026-12-18 to 12-24): experts only, from the protected model — published as run 8

Plan: `backup_models/docs/plans/plan_qwen4_27b_ternary_v2_experts.md`.

1. **New map and corpus.** The model is now the Razor-map 27B (published 2026-12-17), so the corpus was regenerated
   from it (records: omnimergekit `recipes/qwen4_35b_a3b_prune/qad_corpus_27b_razor/`): 5,318 train / 305 eval
   windows, 24 loop cuts. Runner: [`runhost/bs2_cache_razor.sh`](runhost/bs2_cache_razor.sh) (windows + cache,
   both GPUs).
2. **Stage A: K-FAC rounding of the routed experts** (the MTP head's experts included). `omk_qad.kfac` collects
   per-expert input (A) and output-gradient (G) factors on the BF16 model; `omk_qad.kfac_round --stems qwen_routed
   --qtype PTQ1_0 --ternary-layout LAYOUT` rounds every expert to ternary in the folded basis (GPTQ at 128-column
   groups + STE on ½ tr(Δ A Δᵀ G), importance from the cache's `imatrix.folded.pt`) and `--save-latents` writes the
   seed. Every expert gets its own exact objective however rarely it is routed. Synthetic check: GPTQ-128 cuts the
   curvature-weighted error 13 % vs plain ternarization.
3. **Stage B: global KD, experts only.** The trainer seeds from stage A (`--init-latents`; a folded seed is taken
   bit-exactly, a model-basis seed for a ternary latent is refused), the always-on classes are retyped to their
   protected types (served fake-quant, frozen) and `--train-classes routed_experts` trains only the experts (MTP
   experts included), on the generated positions of the cache. It fixes the inter-layer drift stage A cannot see.
4. **Gate:** the step-0 eval of the seeded layout vs the unseeded one, same eval windows, before any training.
5. **Export:** `--small-float BF16`. Target: clearly below v1's protected 0.440; the bar is the protected IQ2_XXS.

## Seed proof: exact polish of the K-FAC seeds (bm-935, 2027-01)

Runs 9 and 10 trained from the seqa seeds (K-FAC factors collected on the student's own inputs). Measured on BF16's
own inputs (each MoE block fed the teacher's input, the per-layer local error), the plain K-FAC seeds (`seeds_run9`,
BF16 factors) are closer to BF16 than the seqa seeds at every one of the 40 layers, and both runs ended further from
BF16 than their seed. Before any new training the seeds are searched exactly:
`kfac_round --score-latents seeds_run9 --polish 8000` (the batched CUDA search, `--polish-batch` default 192; the
switch and the certificate: [kfac-rounding §6.8](../../../omk/docs/kfac-rounding.md)). Runner:
[`runhost/bs2_seed_polish.sh`](runhost/bs2_seed_polish.sh) → `seeds_run9_polish`.

Layer 0 (192 experts): the search lowers the seeds' K-FAC loss to 0.322× (gate), 0.330× (up), 0.593× (down) in 372 s
(~4 h for the model on one GPU). Next: the per-layer local test of the polished seeds on BF16 inputs
(`backup_models/scripts/qwen4_tern/diag935/run_local.sh`) against plain rounding, the plain and seqa seeds and runs
9/10.

## Run 8: the published model (2026-12-24)

[`runhost/bs2_shtrain_run8_noattn.sh`](runhost/bs2_shtrain_run8_noattn.sh) (+ `_cont`): stage-A seed, then
`--train-classes routed_experts,mtp` (24.8B parameters); attention, shared experts, `hc_*`, `ssm_alpha/beta` frozen
at their export types (attention Q6_K, 8-bit = Q8_0). 5,318 steps, lr 1e-5, warm-up 100. Eval (305 windows,
1,202,514 positions): **0.2283 / 0.8592** (step 0: 0.5362 / 0.7696; classic IQ2_XXS 0.2303 / 0.8553, IQ2_M 0.1473 /
0.8870). Export + gate + Ollama tags: [`runhost/release/run8_final_chain.sh`](runhost/release/run8_final_chain.sh).
Published: HF `ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF` (PTQ1_0 13.78 GB, PTQ1_0-IQ4NL, PQ2_0, PQ2_0-IQ4NL,
imatrix, mmproj), Ollama `mannix/qwen4-27b-a3b-coder-ternary`. Assets (cache, seeds, layout, windows, PLE tables,
`final.pt`, W&B export): public HF `ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-QAD-assets`
([`runhost/release/archive_run8_assets.sh`](runhost/release/archive_run8_assets.sh), card
[`release/assets_card.md`](runhost/release/assets_card.md)); K-FAC factors: `...-Ternary-v2-kfac-factors`.

**Small tensors:** the Q8_0 small tensors were A/B'd against F32 of the same values and against a classic IQ2_XXS with
F16 small tensors ([`runhost/release/ctl_ab_chain.sh`](runhost/release/ctl_ab_chain.sh)): 0.2269 vs 0.2268 — no gain,
the published Q8_0 stays (and is faster: 76 vs 66 tok/s on a 3090).

**Per-class / per-family KL:** [`runhost/kl_by_class/`](runhost/kl_by_class/) — `score_positions.py` scores every
eval position of a GGUF (opencoti c14-r32 `llama_topk`), `family_table.py` / `split_by_class.py` tabulate by corpus
family and token class.

**Benchmarks** ([`runhost/eval/q4tern_eval.sh`](runhost/eval/q4tern_eval.sh) + `q4tern_queue.sh`: omk_eval against
an opencoti c14 r35 engine, greedy, MTP off, 4 slots; thinking on for HE/HE+/LCB/GSM8K/MATH/AIME/IFEval, off for
MBPP+/MultiPL-E/cyber; LCB at 64k for the quantized files):

| benchmark | BF16 | IQ2_XXS | PTQ1_0 | PTQ1_0-IQ4NL |
|---|---:|---:|---:|---:|
| HumanEval / HE+ | 98.2 / 92.1 | 95.1 / 89.0 | 90.2 / 79.9 | 87.2 / 84.1 |
| MBPP+ / MultiPL-E 100 | 62.4 / 87.0 | 59.8 / 76.7 | 63.8 / 74.7 | 64.6 / 77.7 |
| LiveCodeBench v6 mix 100 | 71 | 57 | 41 | 33 |
| GSM8K 100 / MATH-500 100 / AIME 30 | 99 / 96 / 86.7 | 92 / 93 / 80.0 | 89 / 85 / 53.3 | 86 / 85 / 43.3 |
| IFEval 100 | 81 | 71 | 72 | 70 |
| CyberMetric 500 / WMDP-cyber 500 | 90.8 / 58.0 | 90.4 / 53.6 | 91.8 / 54.6 | 91.4 / 54.2 |

Level with IQ2_XXS on direct answers, clearly behind on long reasoning. LCB-100 varies ±5 points run to run (greedy
is not bit-reproducible with 4 slots: 64 of 100 PTQ1_0 completions identical between two runs).

**On-policy check** ([`runhost/onpolicy/`](runhost/onpolicy/)): each model's own LCB generations (first 8,192
tokens, 1.74M positions) scored against the Q8_0 teacher. On BF16-written text PTQ1_0 is already 6 % worse than
IQ2_XXS (0.199 vs 0.188), KL *falls* along the answer for every model (no compounding drift), and on its own tokens
PTQ1_0 sits 0.040 above what IQ2_XXS measures on the same text (IQ2_XXS: 0.019). The deficit is per token, on the
domain the corpus barely has (competitive programming 31 rows, math 37) — the agentic-heavy eval set could not show
it. **Next run: add competitive-programming and math reasoning to the corpus, and track a held-out cp/math family.**

## Teacher cache on several GPUs

`CACHE_GPUS="0 1" run.sh cache` starts one `omk_qad.train --phase cache` per GPU with `--cache-workers 2
--cache-worker K` (8 cores each, from `CACHE_CPU0`). Worker K computes the shards whose index % N == K; every
worker draws every shard's rows, so the shards are the same for any N. Worker 0 also builds the eval set and the
imatrix and writes `cache.json` once every shard is in; it fails with `CACHE_INCOMPLETE` if a worker died (relaunch
= the same command, finished shards are kept). A drained one-process cache resumes as workers and vice versa.
Smoke: [`runhost/bs2_cache_workers_smoke.sh`](runhost/bs2_cache_workers_smoke.sh) (8 sequences, one process vs
2 workers run one after the other: every shard and the eval set bit-identical, PASS 2026-12-18). v1's cache took
~9.8 h on one GPU.

## What Qwen4 needed in the trainer (all in `omk_qad`, tests `tests/test_qwen4_*`)

- `ptq.qwen4_lean_indexer`: transformers 5.27 scores the attention indexer with a 128 GiB temporary at 16k tokens.
- The n-gram table stays on the host (`ple_table.to_device`), for teacher and student.
- The 4 residual streams are handed from layer to layer in bf16 (they left each layer as float32; gradient
  checkpointing keeps every layer's input).
- The indexer's `index_qk_proj` weights are fixed at the teacher's values: a top-k selection passes no gradient, and
  a latent that never delivers one blocks the ordered all-reduce of `--dp`.
- `--gate 0.1`: the "unquantized" student is not the teacher here. On 62,998 scored positions (16 windows) its KL to
  the teacher cache is 0.040 with the ternary table and 0.017 with the dense one; 0.017 is this model's run-to-run
  floor (context positions are not reproducible at all, 0.20). Training scores generated positions only.
- `--export-only ""`: the embedding trains through its ternary encoding.
