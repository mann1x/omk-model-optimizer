# Cyber-Tiel-Neuromancer-27B-A3B: K-FAC ladder, 7 tiers, no QAD (bm-911, published 2026-12-10)

The 7 GGUF tiers of [ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-GGUF](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-GGUF)
and ollama `mannix/cyber-tiel-neuromancer-27b-a3b` (`:<TIER>`, `:vision-<TIER>`; Q4_K_M also `:latest`, `:vision`),
published 2026-12-10 08:40Z (Q4_K_M) to 15:45Z (`CTP_DONE`). The Coder recipe ([`../cybertiel_coder_kfac/`](../cybertiel_coder_kfac/))
ported unchanged (same arch: 40 layers + MTP head, 184 experts), with three differences: the imatrix half is the
Cyber-Tiel imatrix sliced to this model's kept experts (owner 2026-12-09), the cache runs on the Coder's corpus_v1
as is (owner 2026-12-09 18:55 CET), and the tier list drops IQ2_M / IQ2_XS (owner 2026-12-09 15:57 CET: "sub-3-bit
A3B without full QAD not acceptable"). Model = the repaired r5s25 build.

## Inputs

| input | path (template) | sha256 / size | origin, archive |
|---|---|---|---|
| `MODEL` | `models/Cyber-Tiel-Neuromancer-27B-A3B` | HF LFS sha per shard (`.weights_ok`) | HF `ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B` |
| `CORPUS` | the Coder's `onpolicy_corpus/corpus_v1` | 6,446 train windows | the Coder assets dataset `corpus_v1/` (not duplicated) |
| `LAYOUT` | `layout_default.pt` | — | a copy of the Coder run's (nm_cache.sh header) |
| `BASE` | release `...-BF16.sampler-20261208.gguf` | `073ed1532021354e` | `history/nm_base.sh` + `nm_base2.sh`: the published BF16 (`2446aa1413bb`, HF GGUF repo) + the owner sampler keys, tensors identical; the plain BF16 was deleted after the check (owner 2026-12-09 ~21:10 CET); the sampler copy is no longer on bs2 |
| `AC_IMATRIX` | release `imatrix.cybertiel_sliced_nm_rwA.gguf` (= `imatrix.dat`) | 139,105,216 B | omnimergekit `recipes/cyber_tiel_coder_35b_a3b_prune/runhost/release_quant.sh` step 2 (`imatrix_expert_slice.py`, log `entries 1020 sliced 240 n_exp 256->184 shape_errors 0`) |
| `IMAT` combined | `kfac/imatrix_combined.gguf` | `4bca76a529ee5e02` | `run.sh imatrix`; IMATRIX_CHECK 523 entries, 0 orphan, 0 missing of 430, 12 MTP |
| `FACT` | `kfac/factors_mlp_attn_w512_s2048` | 40 layers (~2.35 GB each) | [ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-KFAC-QAD-assets](https://huggingface.co/datasets/ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-KFAC-QAD-assets) in archived form (`omk_qad.asset_pack`, lossless triangle pack; restore with `run.sh unpack`); cache zstd -3 |

## Stages (resume = the same command again)

```bash
./run.sh card
./run.sh cache                        # drained once and resumed
./run.sh imatrix                      # gate: IMATRIX_CHECK of history/nm_kfac_chain.sh (no orphan, no missing)
./run.sh grow                         # DROP_GROW = 1.072
./run.sh factors                      # drained at 6/40 layers (2026-12-09 22:29Z), resumed; nm_factor_mover.sh moved
                                      # finished layer files to bs2 root and left symlinks (disk), byte-compared
./run.sh score $BASE $LAD/base_gate/bf16.eval.json          # base gate klk < 0.02 (as ran 0.00628 / 0.9792)
# per tier, ladder order: Q4_K_M IQ4_XS Q3_K_M Q5_K_M Q6_K IQ3_XXS Q8_0
./run.sh ptq IQ4_XS && ./run.sh round IQ4_XS
./run.sh score $LAD/IQ4_XS_lift/ptq.gguf  $LAD/IQ4_XS_lift/ptq.eval.json
./run.sh score $LAD/IQ4_XS_lift/kfac.gguf $LAD/IQ4_XS_lift/kfac.eval.json
```

**Gates**: as the Coder (0 `KFACR_ENCODER_MISMATCH`, same size as the twin, kfac klk < ptq klk -- all 7 passed, sampler
keys in the GGUF, ollama after `nm_ollama_check.sh` on the first tier: embedded template + a parsed tool call).

## Results (klk / top-1 on 147,831 eval positions; llama.cpp twin -> K-FAC; size MiB)

Q4_K_M 0.03053/0.9524 -> 0.02320/0.9592 (15313) · IQ4_XS 0.03273 -> 0.02440 (13596) · Q3_K_M 0.05537 -> 0.03880 (12242) ·
Q5_K_M 0.01480 -> 0.01229 (17860) · Q6_K 0.01054 -> 0.00909 (20567) · IQ3_XXS 0.09834 -> 0.07079 (9996) · Q8_0 0.00781 -> 0.00745 (26618).
`ladder/tiers.log`; per tier eval JSONs in the assets dataset.

## As ran (history/)

| stage | script(s) | code (bs2 dir = commit) |
|---|---|---|
| weights + cache | `nm_cache.sh` (2026-12-09) | omk-ctcoder = `5357985df` |
| base | `nm_base.sh` (BF16 download, sha == release) then `nm_base2.sh` (sampler copy, identity check, plain BF16 deleted) | omnimergekit env |
| imatrix / grow / factors, then ladder + publish start | `nm_kfac_chain.sh` (+ `nm_factor_mover.sh` beside it) | omk-snapw = `26e56daee`; llama.cpp b12386 |
| ladder | `ct_ladder.sh` -> `ct_tier.sh` + `ct_lift_flags.py`, `ct_env.sh` (7 TIERS) | omk-cache = `696d9cdb8` |
| score | the Coder's `history/step0_gguf_student_eval.py` (`SCORER` in `ct_env.sh`) | = `omk_qad.gguf_score` arithmetic |
| publish | `ct_publish.sh` (differs from the Coder's only in REPO / OL / STEM), `ct_blob_check.py`, `nm_ollama_check.sh`; assets `nm_assets_publish_v2.sh` | omnimergekit env |
| lift flags | `lift.flags` (generated; identical to the Coder's) | — |

`ct_ladder.sh`, `ct_tier.sh`, `ct_lift_flags.py`, `ct_blob_check.py` are byte-identical to the Coder run's.

## Not in omk_qad yet

- Publishing (HF + ollama + vision tags + registry / blob checks: `ct_publish.sh`, `ct_blob_check.py`,
  `nm_ollama_check.sh`) and the archived assets upload (`nm_assets_publish_v2.sh`, which calls `omk_qad.asset_pack`).
- The sampler copy (`gguf_set_sampling.py`, in `../cybertiel_coder_kfac/history/`) and omnimergekit
  `gguf_tensor_identity.py`; the BF16 download / sha checks (inline python in `nm_base.sh`, `nm_cache.sh`).
- The combined-imatrix entry check (inline in `nm_kfac_chain.sh`); the factor relocation to another disk
  (`nm_factor_mover.sh`).
- `omk_qad.runctl` cannot drive the cache phase (`cache.lock` vs `run.lock`), as for the Coder.
- Upstream (omnimergekit): the sliced imatrix (`release_quant.sh` step 2, `imatrix_expert_slice.py`). The slicing
  command is from that script and its log line; the exact omnimergekit commit it ran at is UNVERIFIED.
