# v6 K-FAC ladder on v6's own traffic (bm-914, published 2026-12-06/07)

The 22 K-FAC tiers of `ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF` (and their OmnimergeLoop-v6 mirror), re-rounded
with the on-policy factors after the v6 QAD (the first ladder used Gemma-A4B traces). IQ2_XXS is not here: it is the
QAD release (`omk_qad.train`, bm-903).

## Inputs

All on `datasets/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets`: `kfac/factors_{mlp,attn}_w512_s2048` (MLP + attention
K-FAC factors on corpus_v1, drop-grow cut 1.263 = grow-probe pooled p99), `kfac/imatrix_combined.gguf`, `cache/eval.pt`
(211,855 scored positions). `BASE` = `convert_hf_to_gguf.py` of the v6 HF safetensors at BF16 (sha256 a13c03ca...).

## One tier

```bash
./run.sh ptq Q4_K_M
./run.sh score   $LAD/Q4_K_M/ptq.gguf  $LAD/Q4_K_M/ptq.eval.json      # the twin is scored before it is deleted
./run.sh round-mlp Q4_K_M                                             # resume = the same command; drain = run.sh drain Q4_K_M mlp
./run.sh round-attn Q4_K_M
./run.sh score   $LAD/Q4_K_M/kfac.gguf $LAD/Q4_K_M/kfac.eval.json
./run.sh unmerge $LAD/Q4_K_M/kfac.gguf $LAD/Q4_K_M/kfac.split.gguf    # only when the file has attn_qkv_gate / ssm_beta_alpha
```

**Gate:** `kfac.eval.json` klk < `ptq.eval.json` klk, else the tier is not published (owner 2026-12-06 11:48: the
published files are not scored, the gate is against the tier's own llama-quantize twin). Tier order as ran: Q4_K_M Q6_K
Q5_K_M Q4_K_L Q5_K_L IQ4_XS IQ4_NL Q5_K_S Q4_K_S Q3_K_XL Q3_K_L Q3_K_M Q3_K_S IQ3_M IQ3_XS IQ3_XXS Q2_K IQ2_M IQ2_S IQ2_XS
Q6_K_L Q8_0. Results per tier (klk / top-1, rounding errors, wall times): omk `docs/kfac-rounding.md` §6.4.

## As ran (history/)

- `v6l_env.sh` + `v6_env.sh` (tier flags, tool paths), `v6l_tier.sh` (one tier; the final version: the first tier, Q4_K_M,
  ran an earlier edit of it, not kept), `v6l_lane.sh` (the tier loop),
  `v6l_prep.sh` (BF16 re-convert + factor download), `v6l_publish_tier.sh` (HF replace + ollama via the canonical
  `ollama_publish_tiers.sh`).
- Code: bs2 `code/omk-v6attn` = branch **asran/omk-v6attn** (3bf358490, its exact `omk_qad/` tree); `kfac_round.py` there
  is byte-identical to a06774c7b, `kfac.py` differs from it only by formatting.
  omk-main has since added run control (`runctl.open_run`, b00fa2746) and Qwen3.5-MoE support (2138a0cd2); the rounding
  arithmetic of a dense model is unchanged.
- Scorer: `history/step0_gguf_student_eval.py` (sha256 dadb2c843d15b7ae) = the arithmetic `omk_qad.gguf_score` was ported from.
- `history/v6_unmerge.py`: the qwen35 shared-input split as ran; now `omk_qad.gguf_unmerge` (byte-identical output).

## Not in omk_qad yet

- Publishing (HF upload + hub sha check, ollama tiers): `ollama_publish_tiers.sh` lives in `/srv/ml/scripts` on bs2.
