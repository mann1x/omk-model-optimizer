# Cyber-Tiel-Coder-27B-A3B: K-FAC ladder, 9 tiers, no QAD (bm-909 / bm-910, published 2026-12-09)

The 9 GGUF tiers of [ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF)
and ollama `mannix/cyber-tiel-coder-27b-a3b` (`:<TIER>`, `:vision-<TIER>`; Q4_K_M also `:latest`, `:vision`), published
2026-12-09 00:26Z (Q4_K_M) to 14:50Z (`CTP_DONE`). Every tier = the llama-quantize twin with the combined imatrix,
re-rounded by K-FAC (routed experts gate/up/down, shared expert, every attention projection; each tensor at the twin's
type). No QAD: owner 2026-12-07 11:39 CET (9 tiers, IQ3_XS removed, no QAD). Model = the escape-repaired r5s50 build
(bm-910 restart on the repaired weights, 2026-12-08; the pre-repair ladder of 12-05 is `ladder.v1_prerepair`, not released).

## Inputs

| input | path (template) | sha256 / size | origin, archive |
|---|---|---|---|
| `MODEL` | `models/Cyber-Tiel-Coder-27B-A3B` | HF LFS sha per shard (`.weights_ok`) | HF `ManniX-ITA/Cyber-Tiel-Coder-27B-A3B` |
| `CORPUS` corpus_v1 | `cybertiel/onpolicy_corpus/corpus_v1` | 6,446 train windows, 3 eval parts | approved card; assets repo `corpus_v1/` |
| `BF16` | release `...-BF16.gguf` | `.sha256` next to it | omnimergekit `recipes/cyber_tiel_coder_35b_a3b_prune/runhost/release_repair.sh`; HF GGUF repo |
| `BASE` sampler copy | release `...-BF16.sampler-20261208.gguf` | `d99215dcaecfa383` (52,470,456,480 B) | `history/base_sampler.sh`: temp 0.8 / top_k 45 / top_p 0.95 / min_p 0 / penalty_last_n 96 / penalty_repeat 1.045, tensors identical to `BF16` |
| `AC_IMATRIX` | release `imatrix.ac_ornith-1.5-moe.gguf` (= `imatrix.dat`) | 278,140,256 B | AtomicChat ornith-1.5-moe calib (sha 7bdcf12b), llama-imatrix --parse-special all chunks (release_repair.sh) |
| `IMAT` combined | `kfac/imatrix_combined.gguf` | `79a17f817bec3aa4` (142,990,144 B) | `run.sh imatrix`; IMATRIX_CHECK 523 entries, 0 orphan, 0 missing of 430 trunk weights, 12 MTP |
| `FACT` | `kfac/factors_mlp_attn_w512_s2048` | 88 GB, 40 layers | assets dataset [ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-KFAC-QAD-assets](https://huggingface.co/datasets/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-KFAC-QAD-assets) `kfac/` (CTA_DONE 2026-12-09, 0 mismatches) |
| `CACHE` | `ct_coder_qad/cache` | n_seq 6446, seq 16384, top-k 64 | same assets dataset `cache/` (removed from bs2) |

## Stages (each: the run.sh command; resume = the same command again)

```bash
./run.sh card                         # gate: corpus_v1 card approved (omk_qad.corpus_card check)
./run.sh layout                       # layout_default.pt (built 2026-12-04 by history/ct_coder_cache_smoke.sh)
./run.sh cache                        # ~4.9 h, ~41 GB; GPU1
./run.sh imatrix                      # gate: the IMATRIX_CHECK of history/ct_coder_kfac_chain.sh (no orphan, no missing)
./run.sh grow                         # DROP_GROW = grow_probe.json ['pooled']['q0.99'] = 1.103 -> template
./run.sh factors                      # drained once at 18/40 layers and resumed; OOM -> --layers-per-pass 1 (never needed)
# base gate: the BF16 against the teacher cache, must be klk < 0.02 (as ran 0.00742 / 0.9785, the backend floor)
./run.sh score $BASE $LAD/base_gate/bf16.eval.json
# per tier, ladder order: Q4_K_M IQ2_XS IQ4_XS Q3_K_M Q5_K_M Q6_K IQ2_M IQ3_XXS Q8_0
./run.sh ptq IQ2_XS
./run.sh round IQ2_XS                 # drain = ./run.sh drain $LAD/IQ2_XS_full/kfac.gguf
./run.sh score $LAD/IQ2_XS_full/ptq.gguf  $LAD/IQ2_XS_full/ptq.eval.json
./run.sh score $LAD/IQ2_XS_full/kfac.gguf $LAD/IQ2_XS_full/kfac.eval.json
```

**Gates** (for a human/agent, as `ct_tier.sh` / `ct_publish.sh` applied them):
- round: 0 `KFACR_ENCODER_MISMATCH` lines in `kfac.log` (every RTN code == the twin's bytes; 0 in all 9 tiers) and
  `kfac.gguf` size == `ptq.gguf` size.
- publish: `kfac.eval.json` klk < `ptq.eval.json` klk, else the tier is not published (all 9 passed).
- the tier GGUF carries the sampler keys of `BASE` (`general.sampling.top_k` 45 ...), checked before upload.
- ollama only after the first tag's embedded-template + tool-call check (`ladder/.ollama_ok`, 2026-12-09 02:46Z).
- after scoring the twin `ptq.gguf` is removed (sha256 + score kept; rebuilt bit-exact by `run.sh ptq`).

## Results (klk / top-1 on 147,831 eval positions; llama.cpp twin -> K-FAC; size MiB)

Q4_K_M 0.03453/0.9512 -> 0.02658/0.9573 (15313) · IQ2_XS 0.21351/0.8714 -> 0.14426/0.8955 (7797) · IQ4_XS 0.03696 -> 0.02755 (13596) ·
Q3_K_M 0.06034 -> 0.04465 (12242) · Q5_K_M 0.01690 -> 0.01429 (17860) · Q6_K 0.01195 -> 0.01051 (20567) · IQ2_M 0.14252 -> 0.10684 (8590) ·
IQ3_XXS 0.10552 -> 0.07756 (9996) · Q8_0 0.00900 -> 0.00859 (26618). Logs: `ladder/tiers.log`, per tier `*.eval.json`
(also in the assets dataset `ladder/`).

## As ran (history/)

| stage | script(s) | code (bs2 dir = commit) |
|---|---|---|
| layout | `ct_coder_cache_smoke.sh` (made `layout_default.pt`, 2026-12-04) | omk-ctcoder = `5357985df` (asran/omk-ctcoder) |
| weights + cache | `ct_coder_repaired_cache.sh` -> `ct_coder_cache.sh` (2026-12-08) | omk-ctcoder = `5357985df` |
| imatrix / grow / factors | `ct_coder_repaired_arm.sh` -> `ct_coder_kfac_chain.sh` (2026-12-08 10:40Z, resumed 16:25Z) | omk-snapw = `26e56daee` (asran/omk-snapw); llama.cpp b12386 |
| base sampler | `base_sampler.sh` + `gguf_set_sampling.py` | omnimergekit env, no omk_qad |
| ladder | `ct_ladder_after_factors.sh` -> `ct_ladder.sh` -> `ct_tier.sh` + `ct_lift_flags.py`, `ct_env.sh` (TIERS) | omk-cache = `696d9cdb8` (asran/omk-cache) |
| score | `step0_gguf_student_eval.py` (sha256 dadb2c843d15b7ae, `--omk omk-cache`) | = `omk_qad.gguf_score` arithmetic |
| publish | `ct_publish.sh`, `ct_blob_check.py`; Q8_0 vision redo `q8_vision_redo.sh` -> `ct_publish_q8once.sh`; assets `ct_assets_publish.sh` | omnimergekit env |
| lift flags | `lift.flags` (generated, IQ4_XS_lift; Q3_K_M_lift identical) | — |

`ct_tier.sh` / `ct_env.sh` / `ct_publish.sh` were edited during the ladder (bs2 keeps `*.pre_*` backups): the edits are
guards only (disk waits, mismatch count per attempt, TIERS order with Q8_0 last); the llama-quantize / kfac_round /
scorer command lines are those of the copies here. As ran `kfac_round` also had `--control $D/kfac.control`; on
omk-main the default control is the sidecar `kfac.gguf.control` driven by `omk_qad.runctl`.

## Not in omk_qad yet

- Publishing: HF upload + hub sha check, ollama create/push with the Modelfile, mmproj vision tags, registry digest
  check, blob = GGUF tensor-data check (`ct_publish.sh`, `ct_blob_check.py`), assets dataset (`ct_assets_publish.sh`).
- `gguf_set_sampling.py` (sampler keys on a GGUF copy) and omnimergekit `gguf_tensor_identity.py` (identity check).
- The combined-imatrix entry check (inline python in `ct_coder_kfac_chain.sh`) and the eval scored-count probe
  (inline torch in `ct_ladder.sh`).
- The lift planner `ct_lift_flags.py` (its output is the literal `LIFT` table in run.sh).
- `omk_qad.runctl` cannot drive the cache phase: the cache holds `cache.lock`, runctl checks `run.lock` and refuses
  (as ran: `echo drain > $CACHE/control`).
- Upstream (omnimergekit, not this recipe): the release BF16 + AC imatrix (`release_repair.sh`).
