# v6 ternary "sfinalbembd" (bm-905, published 2026-12-11)

`Qwen3.8-27B-Omnimerge-v6-PTQ1_0.gguf` / `-PQ2_0.gguf` on `ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF` and the 12 xollama
tags `mannix/omnimerge-v6:[mtp-][vision-|lvision-]{ptq1_0,pq2_0}`. Bonsai 2's ternary MLP / lm_head / norms frozen, v6's
attention + linear attention (initialised as Bonsai 2 + 1.0 x (v6 - Qwen3.8)) trained by QAD for one epoch of the v6
on-policy cache, then Bonsai 2's own ternary token embedding swapped in. On-policy eval (211,855 positions): PTQ1_0
klk 0.0791, top-1 0.9109. Superseded by `v6_ternary_bonsai25_redo` once that is published.

## Stages

```bash
./run.sh train                                                       # one launch 2026-12-08 21:03Z, no resume
./run.sh export PQ2_0  $LAY      $T/export_freeze_stepfinal/<stem>-PQ2_0.gguf
./run.sh export PTQ1_0 $LAY_PTQ1 $T/export_freeze_stepfinal/<stem>-PTQ1_0.gguf
./run.sh embd-swap <stem>-PTQ1_0.gguf <stem>bembd-PTQ1_0.gguf         # and the same for PQ2_0
./run.sh score <file> <file>.eval.json
```

**Gates (as ran):** after each export `prism.hadamard.gdn_v_grouped` is true in the GGUF (`omk_qad.ternary.gguf_kv`); the
publish script gates each tag (renderer / parser / params against the Bonsai tags, registry manifest == local).

## As ran (history/)

| stage | script | code |
|---|---|---|
| train | `v6tern_bonsai_freeze_long.sh` with `ALPHA=1.0 FP=1` | bs2 `code/omk-v6bfrz2` = **2b9bcc4d5** (exact) |
| export + score | `v6tern_freeze_export.sh final` | `code/omk-v6bfrz3` = 9f278e331 + `qad_export.py` of 2708ba2a3 (its GIT_REV, exact) |
| embedding swap | `embd_swap.py OURS BONSAI OUT` | not omk_qad; imports opencoti's gguf-py c14r28 |
| NextN-stripped (plain) files, mmproj Q8_0 | by hand (`mmproj_q8_like.py` for the mmproj) | **UNVERIFIED** |
| publish | `v6tern_interim_publish.sh` (bs2 `/mnt/sdc/omnimerge_v6/pub905/`) | `hf upload` + `xollama create/push` |

The exact `embd_swap.py` arguments (which Bonsai 2 file, PQ2_0 or PTQ1_0, supplied the embedding for each format) and the
command that stripped the NextN head for the plain tags were not logged: **UNVERIFIED**.

## Not in omk_qad yet

- `embd_swap.py` (Bonsai embedding + prism inverse names), the NextN strip, `mmproj_q8_like.py`.
- Publishing (`v6tern_interim_publish.sh`).
