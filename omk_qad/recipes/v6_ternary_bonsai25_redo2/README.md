# Qwen3.8-27B-Omnimerge-v6 — ternary QAD from Ternary-Bonsai-2.5 (bm-905 redo2)

The [redo](../v6_ternary_bonsai25_redo/README.md) recipe, byte for byte, restarted from step 0 on the exact-seed
trainer (omk-model-optimizer `f63b1fbf8`). Only the run dir, log and W&B name differ (see the `run.sh` diff).

Why (owner 2026-12-12, "we restart everything from scratch, we can't be sure if it did affect or not"): the redo
seeded the frozen `A_log` as `log(-ssm_a)`, and the training forward's `-A_log.float().exp()` on the GPU missed
Bonsai 2.5's `ssm_a` in 657 of 2,304 values (13 on CPU). All 3,268 updates trained against that decay; the
export served the file's. The trainer now carries the file's exact decay through a frozen `A_log` and nudges the
`+1` norms by ulps, then checks the result: `SEED_EXACT` at step 0, `SEED_EXACT_VERIFIED` on every resume, and
any mismatch stops the run with `SEED_EXACT_FAIL`.

Use, inputs and checks: as in the redo README.
