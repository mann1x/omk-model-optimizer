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

## v2 (2026-12-18, in progress): experts only, from the protected model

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
