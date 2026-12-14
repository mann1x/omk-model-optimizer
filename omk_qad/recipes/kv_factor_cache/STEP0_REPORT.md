# bm-925 step 0 — KV cache under the K-FAC metric (Qwen3.8-27B v6), 2026-12-14

Inputs: v6 attention K-FAC factors `factors_attn_w512_s2048` (512 windows x 2048 tok of the v6 on-policy corpus,
HF ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets, kfpack sha verified) + v6 k_proj/v_proj/k_norm (HF safetensors).
Script: omk-model-optimizer `omk_qad/recipes/kv_factor_cache/step0_spectra.py`. Raw: `step0_report.json`, table: `summary.txt`.
These are model-based predictions (K-FAC quadratic, uniform-quantizer noise ∝ var·4^-b), not measured KL (= step 1).

## A. Quantization (cost relative to KVarN-style uniform bits after a fixed Hadamard; lower is better)
| | plain PCA | ideal per-direction | 2 bands | 3 bands |
|---|---|---|---|---|
| V, 16 layers (geomean) | 0.59 | 0.40 | 0.63 | 0.46 |
| K, layers 3-19 only | 0.61 | 0.38 | 0.62 | 0.47 |
| bits saved per dim at equal error | ~0.38 | ~0.67 | ~0.33 | ~0.55 |

- The factors add beyond PCA (gate passed): ideal 0.40 vs PCA 0.59.
- 3 bands keep most of the ideal gain; 2 bands are no better than plain PCA.
- Equal error at ~0.55 bit/dim less: 3-bit KVarN -> ~2.45 bit (~18 % smaller cache); or ~0.46x the error at equal size.
- Same ratios at 2/3/4 bits (the gain is a basis/allocation gain, independent of the bit level).
- Deep layers gain less on V (0.29 at layer 3 -> 0.64-0.66 at 35/39/51/55); layer 63 is an outlier (0.04: a few V directions carry almost all the weighted energy).
- **K on layers 23-63 is NOT valid**: k_norm (1+w) has near-zero gains there (min 0.035 ... 0.004, exactly 0 at layer 43 -> NaN); mapping the pre-norm k_G into cache coordinates divides by gain². K for those layers needs factors collected after k_norm (pre-RoPE): one attention-only K-FAC pass.

## B. Joint latent (K non-rotary 192 dims x 4 heads + V, one shared rank-r latent; RoPE dims kept as is)
Relative weighted error, K-FAC decomposition (activation-only SVD in brackets, plain SVD loses 20-70 % and is not a fair baseline):
- rank 256: 1.7 % (3.0) at layer 3, 4-9 % at most layers (worst 9.4 % (12.8) at layer 51).
- rank 512: 0.6-3.9 % (1.3-6.0); rank 768: 0.3-1.9 %.
- Rank needed for <=5 %: 128-512 by layer; for <=2 %: 256-768 by layer -> per-layer rank, not one global rank.
- Size at rank 512: 4x64 RoPE dims + 512 = 768 values/token/layer vs 2048 now (2.7x smaller before any quantization).
- K-FAC beats activation-only at every rank and layer (1.2-3x lower error).

## Next
- Step 1 (measured KL on the v6 held-out windows, GPU): V at all layers, K at 3-19, 3 bands vs ideal vs uniform.
- Re-collect attention factors after k_norm (GPU, few hours) before any K claim on layers 23-63.
- B is only worth it with per-layer ranks; the step-3 heal decides whether 2-5 % weighted error is recoverable.
