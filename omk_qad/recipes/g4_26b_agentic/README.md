# gemma-4-26B-A4B-agentic: 15 K-FAC tiers + IQ2_XXS from a K-FAC-seeded QAD (bm-892 / bm-895 / bm-897, published 2026-11-16..18)

The 16 tiers of [ManniX-ITA/gemma-4-26B-A4B-agentic-GGUF](https://huggingface.co/ManniX-ITA/gemma-4-26B-A4B-agentic-GGUF)
(+ `imatrix.gguf`, `imatrix.dat`, F16) and ollama `mannix/gemma4-26b-agentic` (`:<TIER>`, `vision-`, `mtp-`,
`mtp-vision-`; `:latest` = Q4_K_M). IQ2_XXS (published 2026-11-16 21:35Z, sha256 `7c9dd585582d309d`) = the QAD
`qadE6_kfacseed` step 600; every other tier (2026-11-16 20:3xZ .. 2026-11-18 03:03Z) = the llama-quantize twin with the
cache imatrix and the Gemma-4 A4B attention rule, re-rounded by K-FAC (`--stems all`: routed gate_up + down, dense
gate/up/down; attention and embeddings kept). Owner 2026-11-16 20:25 CET: "build all ... with k-fac ... leave out only
the iq2_xxs, we will use the qad". Tier list and per-tier numbers: `g4_agentic_kfac/ladder/published.json` (bs2).

## Inputs

| input | path (template) | origin, archive |
|---|---|---|
| `MODEL` | `bm889-exports/gemma-4-26B-A4B-agentic` | HF [ManniX-ITA/gemma-4-26B-A4B-agentic](https://huggingface.co/ManniX-ITA/gemma-4-26B-A4B-agentic) (sft11 final) |
| `BASE` | `...-sft11-sfinal-BF16-eos106.gguf` | convert of `MODEL`, eos 106 (the GGUF repo ships its F16) |
| `REND` sft11 renders | `g4_recovery/sft11_build/render/*.{train,eval}.roles.jsonl` | the sft11 corpus: public HF dataset [ManniX-ITA/gemma-4-26B-A4B-agentic-sft](https://huggingface.co/datasets/ManniX-ITA/gemma-4-26B-A4B-agentic-sft) `render/` |
| `CACHE` (+ `imatrix.gguf`, `imatrix.pt`, `eval.pt` 256,853 positions) | `g4_agentic_iq2_r16k/cache` | HF `gemma-4-26B-A4B-agentic` `omk-artifacts/26b_agentic_iq2_r16k/cache/` |
| `FACT` g10 factors | `g4_agentic_kfac/factors_w512_s2048_g10` (77 GB, 30 layers) | moved to [ManniX-ITA/omk-qad-artifacts-gemma4-agentic](https://huggingface.co/ManniX-ITA/omk-qad-artifacts-gemma4-agentic) `26b_agentic_kfac/factors_w512_s2048_g10/` on 2026-11-20 (`hf_move_dir.py`, bs2 keeps `.moved_to_hf.manifest`), now lossless-packed (`kfpack.zst`, 35.5 GiB; `kfpack.manifest.json` orig_sha256 of layer_00 = the moved file's `1bbed6f5...`, `meta.json` identical); restore with `run.sh unpack`. The "never archived" note of bm-897 is out of date |
| `PTQ_E`, `SEED_REF`, `SEED` | `step1/E.gguf`, `round/E_gptq.gguf`, `round/E_latents/` | HF `omk-artifacts/26b_agentic_iq2_r16k/step1/`, `omk-artifacts/26b_agentic_kfac/round/` |
| QAD run (`final.pt`, eval / export JSONs, GGUFs) | `qadE6_kfacseed/` | HF `gemma-4-26B-A4B-agentic` `qad/iq2_xxs_qadE6_kfacseed/` |

## Stages

```bash
./run.sh layout-cache && ./run.sh cache        # GPU0; assistant-only cache (owner 2026-11-13: "Assistant-only, seq 16384")
./run.sh factors                               # GPU1, 2.2 h
# IQ2_XXS
./run.sh layout-e && ./run.sh layout-e6        # E = B + attention Q8_0 (step1 arm E); E6 = the same, attention Q6_K
./run.sh ptq-e                                 # step1/E.gguf; scored: ./run.sh score $PTQ_E $R/step1/E.json
./run.sh seed-ref && ./run.sh score $SEED_REF $K/round/E_gptq.eval.json   # klk 0.0576 / 0.9469 (PTQ E 0.0675)
./run.sh seed                                  # E_latents/layer_NN.pt, 30 layers
./run.sh seed-gate && ./run.sh score $W/seed_export.gguf $W/seed_export.json
./run.sh seed-base && ./run.sh score $W/seed_export_attnQ6K.gguf $W/seed_export_attnQ6K.json      # 0.0592 / 0.9460
./run.sh train                                 # resume = the same; stop = ./run.sh drain $OUT
./run.sh export $OUT/stage1/final.pt $OUT/qadE6_kfacseed_s600.gguf
./run.sh score $OUT/qadE6_kfacseed_s600.gguf $OUT/qadE6_kfacseed_s600.eval.json
# K-FAC ladder, per tier (order as ran: Q4_K_M IQ4_XS Q5_K_S Q6_K Q4_K_S IQ4_NL Q3_K_M IQ3_XXS IQ3_M IQ3_XS Q8_0 IQ2_M Q5_K_M IQ2_S IQ2_XS)
./run.sh ptq Q4_K_M && ./run.sh round Q4_K_M
./run.sh score $LAD/Q4_K_M/ptq.gguf $LAD/Q4_K_M/ptq.eval.json && ./run.sh score $LAD/Q4_K_M/kfac.gguf $LAD/Q4_K_M/kfac.eval.json
```

**Gates** (applied by the as-ran chains; here for a human/agent):
- seed gate: `seed_export.gguf` vs `SEED_REF`: attention bytes identical, routed IQ2_XXS bytes differ by <= 0.5 %
  (fp16 latents; `history/gguf_tensor_diff.py`), `|klk - klk(SEED_REF)| <= 0.0005` (as ran 0.0579 vs 0.0576, PASS);
  the export log has `SEED_LATENTS ... 30 gate_up`. The two layouts differ only in attention Q8_0 -> Q6_K.
- train: the first 10 min log `SEED_LATENTS`; a resume logs `loaded ... last.pt (step N)`. Segment 2 had a plateau
  rule (drain when 100 steps gain < 0.001 klk; it drained at step 301); segment 3 ran to 600 with no plateau rule (owner
  2026-11-16 18:13 CET).
- ladder: `kfac.log` has `KFACR_DONE` (a killed rounder leaves a copy of the PTQ, bug-949) and 0 `KFACR_ENCODER_MISMATCH`;
  publish only when kfac klk < ptq klk (all 15 passed); `ptq.gguf` removed after both scores (owner's marker).

## Results (klk / top-1, 256,853 positions)

IQ2_XXS: PTQ (layout E6) 0.0691 / 0.9386 -> K-FAC seed 0.0592 -> QAD step 301 0.0494 / 0.9494 -> **step 600 0.0485 / 0.9496**
(trainer eval init 0.0590 ... step600 0.0482). Ladder (llama.cpp -> K-FAC): Q4_K_M 0.0080 -> 0.0066 · IQ4_XS 0.0153 -> 0.0116 ·
Q5_K_S 0.0046 -> 0.0041 · Q6_K 0.0028 -> 0.0026 · Q4_K_S 0.0102 -> 0.0088 · IQ4_NL 0.0149 -> 0.0116 · Q3_K_M 0.0366 -> 0.0217 ·
IQ3_XXS 0.0410 -> 0.0282 · IQ3_M 0.0248 -> 0.0200 · IQ3_XS 0.0353 -> 0.0264 · Q8_0 0.0024 -> 0.0022 · IQ2_M 0.0763 -> 0.0541 ·
Q5_K_M 0.0042 -> 0.0038 · IQ2_S 0.0935 -> 0.0707 · IQ2_XS 0.0931 -> 0.0708 (`ladder/twins.log`).

## As ran (history/)

| stage | script(s) | code (bs2 dir = commit) |
|---|---|---|
| cache | `g4_agentic_iq2_r16k_run.sh plan cache` -> `omk_qad.multi --spec g4_agentic_iq2_r16k.yaml` (2026-11-13) | omk-qad-g4r16k = `c20e0ed6d`; llama.cpp b9700 |
| factors g10 | `kfac_collect_r.sh 1 g10` (2026-11-16 00:59Z) | omk-wip-iq2w = `dc158fddb` (asran/omk-wip-iq2w) |
| PTQ arm E | `step1_layouts.sh` (arm E; scorer `step0_gguf_student_eval.py --omk omk-qad-g4r16k`) | llama.cpp b12386 |
| seed ref | `kfac_round_run.sh 1 <egpu> IQ2_XXS E --llama-cpp ...` with `REFDIR=$R/step1` (E_chain.log) | omk-wip-iq2w = `dc158fddb` |
| seed latents | **UNVERIFIED**: no launcher found; `round/E_latents.log` + `E_gptq_latents.json` show `kfac_round` IQ2_XXS gptq, g10, ref `step1/E.gguf`, no `--out`; the `seed` action is that reconstruction | UNVERIFIED (omk-wip-iq2w likely) |
| layouts E / E6 | **UNVERIFIED**: no launcher found; `layout_E*/layout.json` (rest IQ2_M, fixed routed IQ2_XXS, 7 regex) = the `layout-e*` actions (the 20B chain built its E6 with the same command form) | UNVERIFIED |
| seed gate + train seg 1 (steps 0-42) | `qad_seeded_E_chain.sh 1`, `--ggml-encode IQ2_XXS,IQ2_S,Q8_0` (libggml IQ2 on the CPU) | omk-wip-ggmlenc = `c62750a09` (asran/omk-wip-ggmlenc) |
| train seg 2 (42-301, plateau drain) | `qad_seeded_E_chain_resume.sh 1`, `--ggml-encode Q8_0 --allow-change ggml_encode` (CUDA IQ2 encoders, byte-identical) | omk-wip-iq2cuda = `2c6098160` |
| train seg 3 (301-600) + export + score | `qad_seeded_E_chain_resume600.sh 1` (= `run.sh train` / `export` / `score`) | omk-wip-iq2cuda = `2c6098160` |
| ladder | `kfac_twins_driver.sh` (Q4_K_M, IQ4_XS ...), lanes `kfac_lanes_after_cache.sh` -> `kfac_ladder_lane.sh` (C26 / C26b) -> `kfac_ladder_twins.sh`; the versions that ran: `*.pre_bug964` (until 2026-11-17 22:21Z) and `*.pre_20bbase` (after the bug-964 guard) | omk-wip-iq2w = `dc158fddb` (hard-coded `OMK=` in both versions) |
| ladder on a vast pod (Q5_K_S only, `LT_TWIN Q5_K_S pod`) | `pod_kfac26_stage_from_bs2.sh` (code = a copy of omk-wip-iq2w), `pod_kfac26_ladder.sh` (copy from omk `omk/models/gemma-4-20b-v9-agentic/quant/`, not on bs2 any more), `pod_kfac26_collect.sh` | copy of omk-wip-iq2w (per-tier tree on the pod UNVERIFIED) |
| publish | HF `kfac_publish_bs2.py` (KP_START 2026-11-16 21:36Z, 48 h); ollama `kfac_ollama_bs2.sh` -> `ollama_push_gemma4.sh` (bs2 `/srv/ml/scripts`) | omnimergekit env |

`qad_final_export_E.sh` (in the inventory) is **not** this release: it re-exported the earlier `qadC_kl7` run at layout
E; the published IQ2_XXS is `qadE6_kfacseed_s600.gguf` (sha `7c9dd585...` = the hub file), exported by
`qad_seeded_E_chain_resume600.sh`. Not copied.

## Not in omk_qad yet

- `omk_qad.multi` plan/cache from a spec with host paths (here expanded into `layout-cache` / `cache`; the multi
  child command is the `cache` action, the plan = `omk_qad.layout` with the student's classes).
- The seed byte gate (`gguf_tensor_diff.py` + inline regex checks), the layout-pair check and the plateau watcher
  (inline in the chain scripts); `omk_qad.runctl` replaces the `echo drain > stage1/control` of the watcher.
- Free-GPU picking for scoring (`free_gpu` in `kfac_ladder_twins.sh`), the twin removal under the owner's marker.
- Publishing: HF upload + hub sha + model cards (`kfac_publish_bs2.py`), ollama tags with draft / mmproj / renderer
  (`kfac_ollama_bs2.sh`, `ollama_push_gemma4.sh`), the pod staging / collection over ssh.
- The launchers of `E_latents` and of `layout_E*` (not found, see above).
