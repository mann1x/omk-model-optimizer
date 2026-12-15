# bm-925 step 1 — measured KL of calibrated KV quantization (Qwen3.8-27B Omnimerge v6 BF16)

Run 2026-12-15 00:41–01:22Z, bs2 GPU1 (claim 76a21a4868ab), `step1_kl.py` at omk-main 260f7dd46.
Eval: v6 QAD on-policy `cache/eval.pt`, 24 of 48 rows (8 per family), 123,591 scored positions,
KL top-64+rest vs the cached teacher (`kl_topk_rest`). Base (no KV quantization): KL 0.00002, top-1 1.0000.

Quantizer (same for every scheme): 32-coordinate groups, per-token RMS scale, Max's MSE-optimal
Gaussian step per bit width; 0-bit coordinates dropped. Bit budget exact per head.
V = all 16 full-attention layers; K = layers 3, 7, 11, 15, 19 only (K factors are pre-k_norm,
mapped to cache coordinates through gain/rms — an approximation, see below).

dKL vs base (ratio to uniform-WHT at the same bits), top-1 agreement:

| | bits | uniform | PCA | K-FAC ideal | 2 bands | 3 bands |
|---|---|---|---|---|---|---|
| V | 2 | +0.01512 (1.00) .956 | +0.00905 (0.60) .967 | **+0.00795 (0.53)** .969 | +0.01259 (0.83) .961 | +0.00900 (0.60) .967 |
| V | 3 | +0.00332 (1.00) .979 | +0.00230 (0.69) .983 | **+0.00188 (0.57)** .985 | +0.00267 (0.80) .982 | +0.00211 (0.64) .984 |
| V | 4 | +0.00127 (1.00) .988 | +0.00101 (0.80) .989 | **+0.00083 (0.65)** .990 | +0.00103 (0.81) .989 | +0.00089 (0.70) .990 |
| K | 2 | +0.00301 (1.00) .981 | **+0.00244 (0.81)** .983 | +0.00398 (1.32) .978 | +0.00514 (1.71) .975 | +0.00403 (1.34) .978 |
| K | 3 | +0.00110 (1.00) .989 | **+0.00094 (0.85)** .990 | +0.00108 (0.98) .989 | +0.00135 (1.22) .988 | +0.00115 (1.04) .989 |
| K | 4 | +0.00066 (1.00) .992 | **+0.00060 (0.91)** .992 | +0.00060 (0.91) .992 | +0.00074 (1.12) .991 | +0.00065 (0.98) .992 |

## Findings
1. **V: the K-FAC factors work.** Ideal per-direction allocation cuts dKL to 0.53–0.65x uniform and beats
   PCA at every width (PCA 0.60–0.80x): the sensitivity factor adds over a variance-only basis.
   Interpolating between uniform 3 and 4 bits, V ideal at 3 bits is worth ~0.6 bit/value, 3 bands ~0.47 bit
   (step 0 predicted ~0.67 / ~0.55 — close).
2. **3 bands (the KVarN-carriable layout)** keep most of it on V (0.60–0.70x); **2 bands are not worth it**
   (0.80–0.83x, no better than PCA).
3. **K: every scheme using the factor loses to PCA**, and at 2 bits to uniform (ideal 1.32x, 3 bands 1.34x).
   PCA alone gives 0.81–0.91x. The K sensitivity factor is the pre-k_norm `attn_k_G` pushed through
   gain/rms; on V (no norm) the same machinery is the best scheme, so the mapping, not the method, fails.
   Gains also shrink with bits (K uniform 4-bit already +0.0007).
4. A first run with an absmax group scale made every calibrated scheme worse than uniform: a 1-bit absmax
   coordinate (±group max) is ~2.3x worse than dropping it. Kept as
   `step1_results.absmax_quantizer_partial.json`; the fix is the per-bit MSE-optimal step.

## Next
- K: collect factors after k_norm (pre-RoPE), one attention-only K-FAC pass, then rerun the K rows
  (and extend to layers 23–63). Until then, PCA is the safe K basis.
- V: carry 3 bands (or per-direction bits if the kernel allows) into the KVarN prototype (plan step 2).
- Longer-context check: this eval is <= 16k positions; the saving matters most at long context.
