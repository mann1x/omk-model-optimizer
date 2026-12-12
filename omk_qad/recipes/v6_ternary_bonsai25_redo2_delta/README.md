# Qwen3.8-27B-Omnimerge-v6 — ternary QAD, Bonsai 2.5 + v6 delta (bm-905 redo2-delta)

Owner 2026-12-12 23:47: the redo / redo2 init (A0) was pure Ternary-Bonsai-2.5: no Omnimerge v6 weight anywhere, only
the attention distilled toward v6's logits, and the result behaves like Bonsai. This recipe restores what the v6-like
long run (`bonsai_freeze_long_a1.0_fp`, Bonsai 2) did: every ternary latent starts at Bonsai's trits x d PLUS
1.0 x fold(W_v6 - W_Qwen3.8-27B) (`--init-delta-base` = stock Qwen3.8-27B, `--init-delta-alpha 1.0`; = step-0 arm A1,
klk 0.08485), attention + linear attention train, everything else stays at that seed. fp params from Bonsai 2.5
(exact-seed trainer f63b1fbf8 / 14a4355dc). Only these lines differ from `v6_ternary_bonsai25_redo2/run.sh`.

The frozen tensors are the delta seed, not Bonsai's bytes: the frozen-exact gate compares against a step-0 export of
this same seed, not against Bonsai 2.5.
