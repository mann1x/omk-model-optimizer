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
./run.sh train-a        # phase A, 150 steps; resume = the same command
./run.sh status A
./run.sh train-b        # phase B, 210 steps from A's final -- only after gate A passes
```

**Gate A** (read the last line of `RUNS/v6tern_loop_a/val.jsonl`): `nll_t2.all < nll_base_t1.all` and
`max_abs_tanh_gs >= 0.08`. **Final gates:** NLL(T3) < NLL(T2) < NLL(T1) in every position bucket (0-4k / 4-8k / 8k+)
and on tool spans; KL to v6 BF16 at T=3 below the ternary's T=1. Then conversion to the GGUF loop adapter
(opencoti `convert-looped-adapter.py`), a pandorum test tag, the owner's hand test, publish.

## Not yet runnable (omk_qad features to add before launch)

- **dense base**: `BASE` is produced from the redo's `final.pt` (served weights: trits x scale with the PrismML rotation
  undone, frozen fp params, F32 gates) into an HF BF16 dir of the Qwen3.8-27B layout -- omk_qad's `--out-hf` export
  exists only for `--mode bf16` today. Parity gate vs the PTQ1_0 GGUF (`omk_qad.gguf_score`): KL < 1e-3, top-1 >= 0.99.
- **NLL baseline / gates**: the position-bucketed NLL of bm-918 ran through `omnimergekit/recipes/omnimergeloop_v6/
  bm918_nll_probe.py` on upstream's model code; it moves into `omk_qad.loop` (same buckets, same windows).
- **gate A readout** as an omk_qad command instead of reading `val.jsonl` by hand.

`history/bm918_train_ab.sh` = the bm-918 run as it ran (released adapter).
