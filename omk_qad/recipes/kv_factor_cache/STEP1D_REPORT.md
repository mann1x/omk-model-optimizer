# bm-925 steps 1b-1d — cache-coordinate factors, the 2-bit K diagnostic, long context, long mixed calibration

Model: Qwen3.8-27B Omnimerge v6 BF16 (16 full-attention layers 3,7,...,63 x 4 KV heads x 256; the 48 linear-attention
layers keep a fixed state). Quantizer: groups of 32, per-token RMS scale, MSE-optimal Gaussian step per bit width
(STEP1_REPORT.md). Score: dKL of the model's own top-64 at the scored positions, as a ratio of `uniform` (Hadamard-like,
same bits) measured in the same run. Raw results on solidpc `backup_models/kv_factor_step1b/` and `kv_factor_step1d/`.

Evals:
- **16k agentic**: the v6 QAD cache's held-out `eval.pt`, 24 rows, assistant positions (<= 16,384 tokens).
- **64k long**: `step1_long_ref.py`, 4 windows of 65,536 tokens (2 wikitext-2 TEST, 2 opencoti `src/ggml/src`),
  positions 32,768-65,535 (131,072 scored).

Factor sets:
- **2k agentic** (step 1b): S = E[kkᵀ], G = E[ggᵀ] measured at the SDPA input (after k_norm + RoPE / after v_proj),
  true Fisher, rademacher; 1,024 x 2,048-token crops of the v6 cache train rows. Sidecar
  `kvf_qwen38_27b_omnimerge_v6.safetensors` sha256 51a776fb... was exported from this set.
- **16k mixed** (step 1d): same collector with `--grad-ckpt` (non-reentrant; equal to plain within the plain-vs-plain
  bf16 noise floor) on 126 x 16,384 windows = 42 v6 cache train rows + 42 wikitext-2 TRAIN + 42 code from opencoti
  `src/src` + `src/common` (never the eval's `ggml/src`). 10 s/window, 67 GiB peak, 25 min on one RTX PRO 6000.
  `cache_factors_16k.pt` sha256 dda2900a...

Schemes: `pca` (basis from S, bits by variance), `ideal` (K-FAC basis Uᵀ G^½, per-direction bits), `bands3`
(3 bit-width bands, the KVarN-carriable layout), `_aNNN` = G blended toward I by NNN/100 (a100 = PCA).

## Results

### K — 2k agentic factors
| K | 16k 2-bit | 16k 3-bit | 16k 4-bit | 64k 2-bit | 64k 3-bit |
|---|---|---|---|---|---|
| pca | 0.64 | 0.97 | 1.39 | 0.77 | 0.89 |
| ideal | 0.81 | 0.63 | 0.60 | 1.15 | 0.87 |
| bands3 | 0.91 | 0.77 | 0.96 | 1.27 | 0.99 |

### 2-bit K diagnostic (16k agentic, 2k factors; weighted error eᵀGe and plain eᵀe per pass)
| 2-bit K | eᵀGe | eᵀe | dKL ratio |
|---|---|---|---|
| uniform | 0.0384 | 1010 | 1.00 |
| pca | 0.0232 | 643 | 0.64 |
| ideal | 0.0064 | 775 | 0.81 |
| ideal_a025 / a050 / a075 | 0.0086 / 0.0104 / 0.0130 | 677 / 648 / 636 | 0.61 / 0.62 / 0.59 |
| bands3 / bands3_a050 | 0.0089 / 0.0135 | 856 / 721 | 0.91 / 0.68 |

K-FAC reaches its objective (eᵀGe 3.6x below PCA) and still loses 26 % KL: at 2-bit noise the attention softmax leaves
the region where the gradient-at-clean-point model holds. Clipping of heavy-tailed keys is refuted (it would raise
eᵀGe). A 25-75 % blend toward PCA fixes it; at 3 bits the blend costs nothing (a075 0.66 vs ideal 0.67).

### K — 16k mixed factors
| K | 16k 2-bit | 16k 3-bit | 64k 2-bit | 64k 3-bit |
|---|---|---|---|---|
| pca | 0.75 | 1.21 | 0.71 | 0.92 |
| ideal | 0.82 | 0.67 | 0.86 | 0.70 |
| bands3 | 0.86 | 0.78 | 0.89 | 0.79 |
| **ideal_a075** | **0.66** | **0.66** | **0.69** | **0.67** |
| bands3_a050 | 0.78 | 0.78 | 0.76 | 0.74 |
| bands3_a075 (step 1e) | 0.74 | 0.85 | 0.71 | 0.78 |

### V
| V | factors | 16k 2-bit | 16k 3-bit | 64k 2-bit | 64k 3-bit |
|---|---|---|---|---|---|
| pca | 2k agentic | 0.59 | 0.69 | 0.72 | 0.79 |
| ideal | 2k agentic | 0.55 | 0.58 | 0.71 | 0.72 |
| bands3 | 2k agentic | 0.62 | 0.64 | 0.77 | 0.74 |
| pca | 16k mixed | 0.67 | 0.75 | 0.68 | 0.94 |
| **ideal** | **16k mixed** | **0.64** | **0.65** | **0.54** | **0.62** |
| bands3 | 16k mixed | 0.71 | 0.71 | 0.65 | 0.75 |

The mixed factors give up ~0.09 on agentic traffic and gain up to 0.17 at long context; K-FAC (ideal) is the best V scheme
in every cell of both sets. (4-bit V, 2k agentic factors on the 16k eval: pca 0.79, ideal 0.65, bands3 0.69.)

### Factor shift 2k agentic -> 16k mixed (Frobenius cosine per layer, 3..63)
kG 0.46 0.34 0.27 0.23 0.24 0.34 0.54 0.79 0.67 0.85 0.86 0.82 0.81 0.79 0.76 0.77 · vG 0.42-0.33 on layers 3-27,
0.80-0.97 after · kS 0.61-0.82 · vS 0.69-0.99. The sensitivity of the first half of the network depends strongly on
length and text type; the second half is stable.

## Findings
1. **Measure the factors where the cache holds the tensors.** Cache-coordinate K factors (after k_norm + RoPE) make
   K-FAC work on K at 3-4 bits (0.63 / 0.60 on the 16k eval); the pre-norm mapping of step 1 did not.
2. **2-bit K needs a blend toward PCA** (second-order model breaks); 75 % is good at every width tried.
3. **Calibrate on long, mixed windows.** The 2k agentic factors lose K's gain at 64k (3-bit bands3 0.99, 2-bit ideal
   1.15); the 16k mixed set restores it (0.79 / 0.86) at a small agentic cost (2-bit a075 0.66 vs 0.59).
   Recommended K: `ideal_a075` (0.66-0.69 on all four cells). For the 3-band layout a050 and a075 tie on average
   (0.77): a075 wins at 2 bits (0.74 / 0.71), a050 at 3 bits (0.78 / 0.74); the sidecar carries a075 because one
   basis per family must serve both K schemes.
4. **V: plain K-FAC (ideal) everywhere**, no blend needed (V enters attention linearly). With the 16k mixed factors:
   0.54-0.65 on all four cells; 3 bands 0.65-0.75.
5. Two bands are never worth it.

## Practicality (owner review 2026-12-15)
The calibration is offline and per model, like an imatrix: ~25 min of one GPU at 16k, shipped as a sidecar or GGUF
tensors; the engine applies a fixed per-head rotation and per-coordinate bit widths. The V rotation can be folded into
`v_proj` / `o_proj` per head (QuaRot-style); K cannot (k_norm and RoPE sit between), so K needs runtime support.
The benefit is quality at a fixed bit width, not memory: ~28 % less KL is worth ~0.3-0.4 bit per value. v6 has the
largest growing cache of our models (64 KiB/token bf16: 16 GiB at 256k, ~3 GiB at 3 bits), yet that third of a bit
is ~3-6 % of the cache. Owner decision: keep KVarN step 2 (V prototype) at LOW priority; opencoti op-447.

Owner 2026-12-15 09:50: the cost of a small GGUF payload is acceptable ("we can build it in opencoti"), and K may use
a different scheme from V (asymmetric). Compute vs Hadamard: a dense 256x256 rotation is ~32x the arithmetic of an
FWHT per vector, but it runs once per token per head (K write; the query is rotated by T⁻ᵀ for reads; V write; the V
inverse and band order fold into `o_proj`): ~26 M MAC/token against ~27 G for the model (~0.1 %), decode bandwidth
unchanged. Payload ~25 MB fp16 per model (~13 MB with the V forward rotation folded into `v_proj`).

## Sidecar from the 16k mixed factors (step 1e)
`kvf_qwen38_27b_omnimerge_v6.mix16k.safetensors`, 448 tensors, 67.7 MB (fp32),
sha256 `cf1fee9158ff8604d6fff68810667738f6ac16349c75a076c1683a04c367b91f`; K schemes `ideal_a075,bands3_a075`,
V schemes `ideal,bands3`, budgets 2/3/4; numpy-reference vs HeadQuant code mismatch 3.05e-05 (gate 1e-3).
Same layout as the 2k sidecar (`kvf.blk.<L>.{k,v}.{fwd,inv,bits.<scheme><b>,order.<scheme><b>}`).
Locations: bs2 `/mnt/sdc/omk-model-optimizer/runs/kv_factor/`, solidpc `backup_models/kv_factor_step1d/`.
Produced by `bs2/step1e_after_chain_bs2.sh` (code omk-main 6159ec9ee).
