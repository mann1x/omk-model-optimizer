# Qwen3.8-27B-Omnimerge-v6 IQ2_XXS — QAD on v6's own traffic (bm-903, published 2026-12-06)

The IQ2_XXS tier of `ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF` (+ ollama `mannix/omnimerge-v6:IQ2_XXS`): the shipped
IQ2_XXS layout tensor for tensor (attention template, attn_output IQ2_XXS, dense MLP IQ2_XXS, MTP Q4_K, qwen35 merges kept
split so every linear-attention tensor trains), seeded from the attention + MLP K-FAC rounding and trained by QAD for one
epoch of corpus_v1 (6537 windows x 16k, teacher = v6 BF16 top-64). Result on the on-policy eval (211,855 positions):
klk 0.0647, top-1 0.9190.

## Inputs

On `datasets/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets`: `corpus_v1/`, `cache/` (train shards + eval.pt),
`kfac/` (factors, grow probe, `imatrix_combined.gguf`, seed latents), `qad/qad_v6_onpolicy_e1` (final.pt, 2 parts, + logs).
Not there: `LAYOUT` (built from the published IQ2_XXS before the QAD; build command **UNVERIFIED**, see history/), `AC_IMAT`
(AtomicChat calibration re-read at b12386), `PUB` (the pre-QAD published IQ2_XXS).

## Stages

```bash
./run.sh cache                                  # ~42 GB; drain/resume between 64-window shards
./run.sh convert                                # check sha256 of $BASE = a13c03ca2cb0cbfe...
./run.sh imatrix
./run.sh grow-probe                             # set CUT in the template to grow_probe.json pooled q0.99
./run.sh factors-mlp && ./run.sh factors-attn   # factors-attn must log KFAC_MATCH
./run.sh score $PUB $W/pub_iq2xxs.eval.json
./run.sh seed-mlp  && ./run.sh score $W/seed/mlp.gguf   $W/seed/mlp.eval.json
./run.sh seed-attn && ./run.sh score $W/seed/attnk.gguf $W/seed/attnk.eval.json
./run.sh train                                  # 6537 updates; ./run.sh drain $RUN/stage1 ; resume = ./run.sh train
./run.sh export && ./run.sh score $EXPORT $Q/export_final/qad.eval.json
```

**Gates (as ran):** seed-mlp klk <= the published IQ2_XXS's; seed-attn klk <= seed-mlp's; corpus card approved
(`python -m omk_qad.corpus_card check $CORPUS/corpus_card.json`) before `cache` and `train`.

## As ran (history/)

| stage | script | code |
|---|---|---|
| cache | `v6_onpolicy_cache.sh` | bs2 `code/omk-v6corpus` = branch **asran/omk-v6corpus** (59b2f9bf6) |
| convert, imatrix, grow, factors, seed, scores | `v6_kfac_onpolicy.sh` | **asran/omk-v6attn** (3bf358490); scores via `step0_gguf_student_eval.py` on **asran/omk-v6kfac** (791001cb6) |
| train (one launch 2026-12-03 19:15Z) | `v6_qad_onpolicy.sh qad_v6_onpolicy_e1 6537 0` | **asran/omk-v6attn** |
| export + score | `v6_qad_onpolicy_final_export.sh` | **asran/omk-v6attn** |
| publish | `v6_qad_onpolicy_pub.sh`, driven by `v6_final_publish_orch.sh` (solidpc) | `hf upload` + bs2 `/srv/ml/scripts/ollama_publish_tiers.sh` |

The `asran/*` branches are the exact `omk_qad/` trees of those bs2 dirs (no single commit matched); for a bit-exact rerun
check one out as `OMK`. The scorer the published numbers came from is
`recipes/v6_kfac_ladder_onpolicy/history/step0_gguf_student_eval.py` (sha256 dadb2c843d15b7ae), ported as `omk_qad.gguf_score`.

## Not in omk_qad yet

- The layout build of `layout_iq2xxs_split.pt` (`runs/v6_kfac/scripts/v6_layout_match.py` + `layout.py`): **UNVERIFIED**.
- The imatrix checks of the chain (`v6_imatrix_check.py`, `v6_imatrix_remap.py` in bs2 `runs/v6_kfac/scripts/`).
- Publishing (HF upload + hub sha check, `ollama_publish_tiers.sh`).
