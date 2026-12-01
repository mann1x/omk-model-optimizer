# Protocol: K-FAC rounding (GGUF tiers and ladders)

Method: [`../kfac-rounding.md`](../kfac-rounding.md). ⛔ = owner approval required before continuing.

## K0. Plan and run card

- Model, tiers, layout per tier (stock llama-quantize recipe, attention template, MTP floor, _L/_XL variants).
- Stems rounded: MLP **and** attention (full + linear). Owner rule: K-FAC quants are built with attention and MLP.
- imatrix: the combined imatrix (an external calibration imatrix such as AtomicChat + the QAD-cache imatrix), shas
  recorded.
- Priced time line per tier from measured numbers: PTQ, rounding, twin score, publish.

## K1. Calibration corpus

1. The factors and the cache half of the imatrix come from a cache built for **this** model (see
   [qad.md](qad.md) Q1–Q2). For a thinking model, the corpus must contain its own reasoning.
2. **⛔ [Corpus gate](corpus-gate.md) G1–G5.** A factor set collected on another corpus can only be used if the gate
   approved that explicitly.

## K2. Factors

- `kfac` collector: windows × seq, seed, cut (drop_grow) as in the run card. Self-check `KFAC_CHECK OK`.
- Attention factors on the same windows, seed and cut.
- Check: every layer present; no NaN or zero factor; `meta.json` records the cache identity, which must match the
  approved card.

## K3. Twins and rounding per tier

1. PTQ twin with llama-quantize + imatrix (+ template / floors). Its sha recorded = the stock baseline.
2. `kfac_round` on the same layout: no `KFACR_ENCODER_MISMATCH`; output size = twin size; sha recorded.
3. Score both on the eval split with the same scorer and positions (`--expect-scored`).
4. Gate: K-FAC klk < twin klk. Otherwise the tier is not published.

## K4. Behaviour check (thinking models)

- For each tier class that will be published (Q4_K_M, IQ3_XXS, the 2-bit tiers), run the **loop eval** of the served
  file against bf16. A tier that loops where bf16 does not is reported, not published silently.

## K5. Publish

- **⛔ Owner approval** of the tier table: stock vs K-FAC klk/top1 per tier, sizes, loop eval.
- HF upload with a hub LFS sha check; ollama tags with the published identity and anti-repetition parameters; card
  table updated from the eval JSONs; the imatrix uploaded with the quants.

## K6. Archive

- Factors, the imatrix, the twin and K-FAC eval JSONs, rounding reports, the run card and the corpus card.
