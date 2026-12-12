# gemma-4-20B-v9-agentic: K-FAC ladder (base-mlk8-noa-sft11) + the superseded sft12 IQ2_XXS QAD (bm-893 / bm-897 / bm-898)

**What is on the Hub (checked 2026-12-12).** [ManniX-ITA/gemma-4-20B-v9-agentic-GGUF](https://huggingface.co/ManniX-ITA/gemma-4-20B-v9-agentic-GGUF)
is **private** and holds the **base-mlk8-noa-sft11** build (bm-898): 15 K-FAC tiers + `imatrix.dat` + F16, **no
IQ2_XXS**. Its tiers were uploaded 2026-11-19 19:42Z .. 2026-11-20 01:13Z by `kfac_publish_base20_bs2.py` (as
`...-base-mlk8-noa-sft11-GGUF`), then folded into the model's own repo names on 2026-11-20 06:02Z (files renamed,
sha-identical; the sft12 repos deleted). Owner 2026-11-20: card "internal / not released", **no ollama repush**,
the build is unstable under anti-repetition sampling; 2026-12-01: hold on all 20B publishing (bm-897).

The **sft12** build (bm-893) was the one published 2026-11-16/17: 15 K-FAC tiers + an IQ2_XXS from a K-FAC-seeded QAD
(sha `f6f858248010`, 2026-11-17 08:10Z) + ollama `mannix/gemma-4-20B-v9-agentic` (private, `kfac_ollama_bs2.sh`).
Its GGUF repo is gone; its QAD is recorded here (part B) because it is the 20B's only QAD recipe. Its K-FAC ladder ran
the same `kfac_ladder_lane.sh` / `kfac_ladder_twins.sh` (model case `20b`) as part A and is not repeated here.

## A. base-mlk8-noa-sft11 K-FAC ladder

| input | path (template) | origin, archive |
|---|---|---|
| `MODEL` | `v9a_base/mlk8-noa-sft11/gemma-4-20B-v9-agentic-base-mlk8-noa-sft11` | bf16 export of the bm-898 sft11 run (`history/bm898_f16_export_serve.sh`, `omk_qad.train --phase export --mode bf16`); HF `ManniX-ITA/gemma-4-20B-v9-agentic` (private) |
| `BASE` F16 + quick imatrix | `gguf/...-F16.gguf` (sha `8f9844051e4a1051`) | omnimergekit `scripts/quantize_gguf.py --imatrix-only --base-precision f16` (same script); the GGUF repo's `-F16.gguf` |
| `IMAT` | `gguf/imatrix_ac.dat` (= repo `imatrix.dat`, `52b65c66`) | `history/bm898_ac_imatrix.sh`: quantize_gguf `--imatrix-only --cal-data ac_gemma4_v9official/calib_train.txt --imatrix-chunks -1` |
| `TOKEN_CACHE` | the 26B r16k cache (token windows; labels sampled from this model = true Fisher) | see `../g4_26b_agentic/` |
| `FACT` g10 | `g4_20b_base_kfac/factors_w512_s2048_g10` (59 GB, 30 layers) | [ManniX-ITA/omk-qad-artifacts-gemma4-agentic](https://huggingface.co/ManniX-ITA/omk-qad-artifacts-gemma4-agentic) `20b_base_mlk8noa_kfac/factors_w512_s2048_g10/` (packed, `run.sh unpack`); removed from bs2 |
| `EVAL` | `eval_20b_base.pt` (44 rows of the 26B cache eval, this model's F16 top-64, 256,853 positions) | same HF dir; built by `history/build_eval_from_gguf.py` |

```bash
./run.sh factors                                   # GPU0 (KFI_START 2026-11-19 15:49Z)
# eval reference (not omk_qad, as ran in bm898_kfac_inputs.sh):
#   python build_eval_from_gguf.py --gguf $BASE --rows $TOKEN_CACHE/eval.pt --out $EVAL --bin $LLAMA_TOPK --omk <tree> --topk 64 --device cuda:0
# per tier; lanes as ran: base20 = Q8_0 IQ4_XS IQ4_NL IQ3_XXS IQ3_XS IQ3_M IQ2_M IQ2_S IQ2_XS,
#                         base20kq = Q6_K Q4_K_M Q5_K_M Q5_K_S Q4_K_S Q3_K_M
./run.sh ptq IQ4_XS && ./run.sh round IQ4_XS
./run.sh score $LAD/IQ4_XS/ptq.gguf $LAD/IQ4_XS/ptq.eval.json && ./run.sh score $LAD/IQ4_XS/kfac.gguf $LAD/IQ4_XS/kfac.eval.json
```

Q4_K_M and Q6_K twins were NOT built by `run.sh ptq`: `bm898_ladder_chain_kq.sh` moved the plain quantize_gguf tiers
(`bm898_quants.sh`, same imatrix, quantize_gguf's Q8_0-attention rule) into `ladder/<T>/ptq.gguf`. Byte identity of
`run.sh ptq Q4_K_M` with those files is UNVERIFIED.

**Gates**: `KFACR_DONE` in `kfac.log`, 0 `KFACR_ENCODER_MISMATCH`, kfac klk < ptq klk (all 15 passed), `ptq.gguf`
removed after both scores (owner's `.rm_ptq_granted`, 2026-11-19 17:39 CET); publish: hub LFS sha == local.

Results (klk / top-1, llama.cpp -> K-FAC): Q8_0 0.0018 -> 0.0018 · Q6_K 0.0023 -> 0.0021 · Q5_K_M 0.0035 -> 0.0030 ·
Q5_K_S 0.0038 -> 0.0033 · Q4_K_M 0.0068 -> 0.0053 · Q4_K_S 0.0085 -> 0.0072 · IQ4_NL 0.0126 -> 0.0095 · IQ4_XS 0.0127 -> 0.0096 ·
IQ3_M 0.0218 -> 0.0166 · IQ3_XS 0.0288 -> 0.0212 · IQ3_XXS 0.0304 -> 0.0230 · Q3_K_M 0.0301 -> 0.0174 · IQ2_M 0.0675 -> 0.0431 ·
IQ2_S 0.0786 -> 0.0563 · IQ2_XS 0.0783 -> 0.0565 (lane logs `runs/kfac_ladder_lane_base20*.log`; ladder dir archived in the HF dir above).

## B. sft12 IQ2_XXS: K-FAC-seeded QAD (the 26B recipe, `qad20_seeded_E_chain.sh`, 2026-11-16 20:12Z .. 11-17 08:01Z)

```bash
./run.sh sft12-factors        # kfac_collect_20b.sh (2026-11-16, KFAC20_DONE 14:14Z, 59 GB); NOT archived
./run.sh sft12-cache          # GPU0, the 26B corpus mix (4217 x 16384, top-64); writes imatrix.pt only (no layout yet)
./run.sh sft12-layout         # E + Q6_K attention; gate: IQ2_XXS 30, IQ4_NL 60, Q4_K 60, attention only Q6_K (LAYOUT_OK)
# imatrix.gguf from imatrix.pt + the layout: history/imatrix_pt_to_gguf.py --imatrix $S/cache/imatrix.pt --layout $S12_LAYOUT --llama-cpp $LLAMA_CPP
./run.sh sft12-ptq            # step1/E6.gguf (llama.cpp PTQ 0.0790 / 0.9306)
./run.sh sft12-seed           # round/E6_gptq.gguf + E6_latents (K-FAC 0.0669 / 0.9381)
./run.sh sft12-seed-gate      # gate: attention bytes within 5e-4 (F16 base, bug-957), routed IQ2_XXS <= 0.5 %,
                              # |dklk| <= 0.0005 vs E6_gptq (0.0669 vs 0.0669 PASS)
./run.sh sft12-train          # GPU1, 600 steps, no plateau rule
./run.sh sft12-export $S12_OUT/stage1/final.pt $S/qadE6_kfacseed_s600.gguf
./run.sh sft12-score $S/qadE6_kfacseed_s600.gguf $S/qadE6_kfacseed_s600.eval.json      # 0.0564 / 0.9420 (7.6 GB)
```

The chain failed and was relaunched four times before the run (cache incomplete, layout, seed score, seed bytes;
`g4_20b_iq2/chain.driver.log`); the copy in history/ is the final version. Archive: HF `omk-qad-artifacts-gemma4-agentic`
`20b_v9agentic_iq2/` (cache, step1, round, seedgate_E6); the QAD run dir and GGUF are no longer on bs2 or on the Hub (UNVERIFIED
whether another copy exists).

## As ran (history/)

| stage | script(s) | code (bs2 dir = commit) |
|---|---|---|
| A bf16 export, F16 + quick imatrix | `bm898_f16_export_serve.sh` | export: `g4_recovery/omk_sft2_code_mlk8` (no commit, UNVERIFIED); quantize_gguf: omnimergekit `/srv/ml/repos/omnimergekit` (commit UNVERIFIED) |
| A AC imatrix | `bm898_ac_imatrix.sh` (+ `bm898_ac_imatrix_wait.sh`) | omnimergekit quantize_gguf |
| A plain Q4_K_M / Q6_K | `bm898_quants.sh` | omnimergekit quantize_gguf (commit 1081fc2 per its header) |
| A factors + eval ref | `bm898_kfac_inputs.sh` -> `build_eval_from_gguf.py` | omk-wip-iq2w = `dc158fddb` |
| A Q6_K twin (planned first) | `bm898_kfac_q6k_twin.sh` (superseded by the kq lane: UNVERIFIED whether it produced the published Q6_K) | omk-wip-iq2w |
| A ladder | `bm898_ladder_chain.sh`, `bm898_ladder_chain_kq.sh` -> `kfac_ladder_lane.sh` -> `kfac_ladder_twins.sh` (`20b-base`) with `OMK_CODE=code/omk-wip-kern`; scorer `step0_gguf_student_eval.py --omk omk-wip-kern` | omk-wip-kern = `ceb23e4a4` |
| A publish | `kfac_publish_base20_bs2.py` | omnimergekit env |
| B factors | `kfac_collect_20b.sh 0` | omk-wip-iq2w = `dc158fddb` |
| B cache / layout / export / train | `qad20_seeded_E_chain.sh` (`OMK`) | omk-wip-iq2cuda = `2c6098160` |
| B seed rounding | `qad20_seeded_E_chain.sh` (`OMKR`) | omk-wip-iq2w = `dc158fddb` |
| B imatrix.gguf, seed bytes | `imatrix_pt_to_gguf.py`, `gguf_tensor_diff.py` | run-dir scripts |

## Not in omk_qad yet

- `build_eval_from_gguf.py` (an eval reference from a GGUF teacher's top-k on cached rows) and `imatrix_pt_to_gguf.py`
  (imatrix.gguf from imatrix.pt + a layout, when the cache ran before the layout existed, bug-953).
- `gguf_tensor_diff.py` and the inline seed-gate checks; free-GPU picking for scoring; twin removal under a marker.
- The F16 base, the imatrix and the plain tiers come from omnimergekit `scripts/quantize_gguf.py`, not omk_qad.
- Publishing (HF upload / sha / squash / card render: `kfac_publish_base20_bs2.py`; ollama: `kfac_ollama_bs2.sh`
  in `../g4_26b_agentic/history/`, sft12 only).
