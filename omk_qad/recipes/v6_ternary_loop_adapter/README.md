# OmnimergeLoop adapter on the v6 ternary (bm-920)

The released OmnimergeLoop-v6 adapter (bm-918 `b210`) was trained on v6 BF16 and does not carry over to the ternary
(owner hand test 2026-12-12). This recipe retrains it with the bm-918 recipe on the ternary itself.

| | bm-918 (released b210) | this recipe |
|---|---|---|
| base | v6 BF16 | dense BF16 copy of the ternary redo final (`v6_ternary_bonsai25_redo`) |
| rows | corpus_v1 train (`--data train.roles.jsonl`) | the same 6537 rows, from the QAD cache (`--teacher-cache`) |
| KL teacher | the base at T=1 (= v6) | **v6 BF16** top-64 from the QAD cache (owner 2026-12-12) |
| code | `omk_qad.loop.train` at `21926be93^` (bs2 `code/omk-loop`, byte-identical) | omk-main (adds `--teacher-cache` only) |

## Use

```bash
# 0. base: the redo final as a plain HF checkpoint (recipes/v6_ternary_bonsai25_redo), then the parity gate
../v6_ternary_bonsai25_redo/run.sh export-dense $REDO/stage1/final.pt $BASE source
#    parity: ./run.sh score-base dense_t1 -> t1 klk must equal the redo's final EVAL klk (same eval.pt, same
#    arithmetic) up to float error; and vs the exported PTQ1_0 GGUF (omk_qad.gguf_score)
# 1. baseline: the base alone, and the base + the released bm-918 b210 adapter
./run.sh probe-base base_t1
./run.sh probe /mnt/sdc/ml/bm918_loop/runs/v6loop_b/ckpt_210.safetensors b210_on_ternary   # bm-918 b210
# 2. train
./run.sh train-a            # resume = the same command; ./run.sh drain A
./run.sh gate-a             # exit 0 = PASS -> phase B
./run.sh train-b
# 3. final gate
./run.sh probe $RUNS/v6tern_loop_b/final.safetensors final_b
./run.sh gate-final final_b
./run.sh score $RUNS/v6tern_loop_b/final.safetensors final_b
./run.sh gate-kl final_b    # klk to v6 BF16 at T=3 below the ternary's T=1
```

**Gate A** (`run.sh gate-a`, `omk_qad.loop.gate a`): on phase A's last validation `nll_t2.all < nll_base_t1.all` and
`max_abs_tanh_gs >= 0.08`. **Final gate** (`run.sh gate-final`, `omk_qad.loop.gate final`): NLL(T3) < NLL(T2) < NLL(T1)
in every bucket of `GATE_BUCKETS` on the 154 corpus_v1 eval windows (16k); add the tool-span role bucket
(`role<r>`, the corpus card names the role codes) before using it. **KL gate** (`run.sh gate-kl`,
`omk_qad.loop.gate kl`): klk to v6 BF16 at T=3 below the base's T=1 on the cache's eval.pt (211,855 positions),
overall and per position bucket. Then conversion to the GGUF loop adapter (opencoti `convert-looped-adapter.py`), a pandorum test tag, the owner's hand
test, publish (omnimergekit's canonical publishers, owner 2026-12-12).

## omk_qad features (built 2026-12-12)

- **dense base**: `omk_qad.train --phase export --mode qad --out-hf DIR` writes the student as a plain HF checkpoint:
  every latent as `Latent.served()` (ternary: trits x scale unfolded to the model basis), every other parameter
  (the frozen Bonsai norms / gates included) as the student holds it, 1-D params fp32, the rest `--out-hf-dtype`.
  Report `omk_dense_export.json` (`export_only_unquantized` lists any GGUF tensor the copy does not quantize).
- **probe**: `omk_qad.loop.probe`, the torch port of `bm918_nll_probe.py` on omk_qad.loop's model: buckets `all`,
  `scored`, `p0_4k` / `p4_8k` / `p8k`, `role<r>`, `role<r>_<pos>`; its `scored` bucket equals the trainer's own
  validation of the same adapter and rows (CPU test).
- **gates**: `omk_qad.loop.gate a | final | kl`, exit 0 = PASS.
- **scorer**: `omk_qad.loop.score`, the base (+ adapter at T=2..) against the cache's teacher on eval.pt with the
  trainer's own arithmetic (`token_terms` on teacher-scored positions, soft cap): T=1 of the dense base reproduces the
  QAD run's EVAL klk; per family and per position bucket; resumable per row.

`history/bm918_train_ab.sh` = the bm-918 run as it ran (released adapter).
