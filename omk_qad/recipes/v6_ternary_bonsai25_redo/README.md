# Qwen3.8-27B-Omnimerge-v6 — ternary QAD from Ternary-Bonsai-2.5 (bm-905 redo)

Ternary (PrismML PQ2_0 / PTQ1_0, prism.hadamard basis) student of
[ManniX-ITA/Qwen3.8-27B-Omnimerge-v6](https://huggingface.co/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6), trained by
`omk_qad.train` against the v6 BF16 teacher (top-64 log-probs, on-policy cache), starting from the trits and fp
parameters of Ternary-Bonsai-2.5-27B and its MTP head.

## Use

Edit the template block of [`run.sh`](run.sh) (paths of the host), nothing else. Then:

```bash
export WANDB_API_KEY=...                            # optional: W&B telemetry
setsid nohup ./run.sh train < /dev/null &           # launch -- and RESUME: the same command again
./run.sh status
./run.sh drain                                      # stop = checkpoint at the next step, exit (waits for the exit)
./run.sh pause ; ./run.sh continue                  # park with the model loaded / go on
./run.sh snapshot probe                             # pin this step (+ export request), training goes on
./run.sh export <run>/stage1/ckpt_step0001500.pt out-PTQ1_0.gguf PTQ1_0   # GGUF of a checkpoint (CPU by default)
```

Every check lives in omk_qad, not in the script: a resume with other inputs or settings is refused (train identity:
args + content ids of model, layout, cache, imatrix; the init GGUFs seed step 0 only, a resume takes every trained
tensor from the checkpoint); `omk_qad.runctl` refuses a control action when no
process holds the run; the export verifies every tensor (`verify_failures`) and `--ternary-type` exports the PQ2_0
layout as PTQ1_0 (same trits, same basis).

## Inputs (sha256, first 16 hex)

| input | size | sha256 | origin |
|---|---|---|---|
| `MODEL` config.json | 4312 B | `191e0af232104ed8` | HF ManniX-ITA/Qwen3.8-27B-Omnimerge-v6 (11 safetensors, 52 GB) |
| `LAYOUT` layout_pq2_bonsai25_embd_gatef32.pt | 42,609,824 B | `a899b690cb4d4242` | omk_qad.layout + `omk_qad.ternary attach-signs` from the Bonsai 2.5 GGUF: 2.5's ternary token_embd, ssm_alpha/beta as F32 fp params |
| `INIT_GGUF` Ternary-Bonsai-2.5-27B-PQ2_0.gguf | 7,253,354,848 B | — | PrismML Ternary-Bonsai-2.5-27B |
| `INIT_MTP_GGUF` Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf | 7,492,338,944 B | `ededc9fc0a8a6a8d` | PrismML (Q4_0 MTP head, dequantized, norms +1 inverted) |
| `CACHE` cache.json | 2809 B | `96b685b450f08a75` | omk_qad cache of the v6 BF16 teacher on corpus_v1 (n_seq 6537, seq 16384, top-k 64) |
| `IMATRIX` imatrix_combined.gguf | 76 B (symlink) | `6d6bf5f2d59983de` | combined AC + QAD-cache imatrix of v6 |
| `LLAMA_CPP` | — | c6c0ec6d5 | llama.cpp b12386 build (libggml-base for the non-ternary codec) |

## Recipe

KL to the teacher (`--loss kl --anchor-as-teacher`), **attention only**: `--train-classes attention,linear_attn` trains
the attention (64 tensors, 1.68B) + linear-attention (144, 5.54B) latents and the MTP head (15, 0.42B); the MLP, token
embedding, lm_head, norms and every other vector stay Bonsai 2.5's (the run's `TRAINABLE` line; the step-1350 GGUF
holds them byte-identical to Ternary-Bonsai-2.5 PTQ1_0). The export log's `QAD_TRAINED` line lists the latent classes
the checkpoint carries, not what was trained.
Rest of the recipe: `--ternary-method top:86`, fp16 latents, MTP trained at
weight 0.3, LR 1e-5 (fp 1e-5, min 1e-7, warmup 50), beta1 0, clip 1, 3268 updates of 2 rows (`--dp 2 --bs 1`
= one process `--accum 2`, bit-identical on CPU, `omk_qad/tests/test_dp_cpu.py`) = 6536 of the cache's 6537 rows in
cache order, refresh 4. Eval every 100 updates on the cache's held-out `eval.pt`.

## Segments (one run dir, resumed; each segment's command is in `history/` as it ran)

| from | command | code | change |
|---|---|---|---|
| 2026-12-11 15:41 CET | `history/v6tern_bonsai25_redo.sh` | omk-v6bfrz4 | one GPU, `--accum 2` |
| 2026-12-11 18:28 CET | `history/v6tern_bonsai25_redo_dp2.sh` | b97954cde (qad-dp-2gpu) | two GPUs, `--dp 2` (`--allow-change accum dp`), snapshot every 50 |
| 2026-12-12 | `run.sh` | omk-main (merge 03c165e91 + background saves) | `--background-save`, snapshot every 100, `--save-minutes 600` |

The third change: synchronous 62 GB checkpoint writes idled both GPUs 19.5 % of the wall clock (W&B timestamps,
updates 52-1451: median update 26.2 s, ~630 s idle per 100 updates). `--background-save` copies the state to host
RAM and writes it from a thread; the scheduled snapshot of a step that was just saved is a hardlink of it.

`history/v6tern_bonsai25_step0.sh` is the step-0 check of the init (export at step 0 = Bonsai 2.5's own score:
klk 0.08448 / top1 0.91309 vs 0.08451 / 0.91308).

## Results (trainer eval, held-out, klk / top1)

init 0.08485 / 0.9130 · 500 0.06950 · 800 0.06859 / 0.9172 · 1000 0.06819 · 1200 0.06802 · 1300 0.06784 ·
1400 0.06774 / 0.9177. References: released v6 ternary (Bonsai 2 line) 0.0791 / 0.9109, Ternary-Bonsai-2.5
0.0845 / 0.9131, v6 IQ2_XXS QAD 0.0647 / 0.9190.
