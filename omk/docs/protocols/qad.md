# Protocol: QAD (quantization-aware distillation to a GGUF type)

Method: [`../qad.md`](../qad.md). This file lists what to do and what to verify, in order. ⛔ = owner approval
required before continuing.

## Q0. Plan and run card

- Target model (path, HF id, sha); target tier and **layout**. The layout is the shipped tier's layout tensor for
  tensor (`v6_layout_match.py`-style check `LAYOUT_MATCH`), or a named custom layout with its size.
- Seed: the K-FAC rounding of the **same** tier and layout (the QAD output format = the seed format). Record the
  seed's GGUF KL.
- Recipe: lr, schedule, warmup, loss, beta1/beta2, clip, refresh, MTP weight, latent dtype, steps, bs, seq.
- Write `<run>/run_card.json` and diff it against the previous QAD of this model and the QAD being reproduced (G2 of
  the corpus gate covers the data part).
- Priced time line, from measured numbers: cache s/window, train s/step at this seq, eval minutes × count, export,
  GGUF score.

## Q1. Corpus

1. **Build the corpus for this model.** For a model that thinks, the assistant turns must be **its own** (on-policy
   capture of bf16 generations, thinking on, served sampler and template) or a teacher's written for it. Never another
   family's turns re-rendered.
2. Render with the model's template. History reasoning as the model is served; reasoning **kept** on the generated
   turn.
3. Hold out the eval split (by conversation id), plus the **loop-eval prompt set** (Q6).
4. **⛔ [Corpus gate](corpus-gate.md) G1–G5**: card, diff, audit, second reader, owner approval.

## Q2. Teacher cache

- `--phase cache` on **all** gated windows, unless the card states and the owner approved a subset.
- Check: `CACHE_DONE`; rows per source match the card; `identity` recorded in the run card; eval rows = the eval
  split of the card.
- The imatrix collected here is checked for full expert / tensor coverage. If it is combined with an external
  imatrix (AtomicChat), record both shas.

## Q3. Seed

- K-FAC factors from **this** cache ([kfac-rounding.md](kfac-rounding.md) K1–K3). If factors from an older corpus
  are reused, the corpus gate must have approved that explicitly.
- Seed latents from the K-FAC rounding of the target layout.
- Check: the seed GGUF reproduces the K-FAC tier byte for byte (sha). The seed's GGUF KL on the **new** eval split is
  recorded as the QAD baseline.

## Q4. Preflight (before the full run)

- GPU memory smoke at the real seq and bs (50 steps).
- Start eval at step 0 equals the seed's GGUF KL (± 1e-4). If not, the seed did not load: STOP.
- Telemetry present every step: loss, grad norm, update/weight ratio, clip, tokens, lr.
- Data order: one epoch over all windows (no repetition) unless the card says otherwise.
- **⛔ Owner approval** of the run card diff and the time line.

## Q5. Train

- Evals every 100 steps on the KL split, and the loop eval at fixed points (e.g. 25 %, 50 %, 100 %) if the run
  exports intermediate GGUFs.
- Snapshots: numbered, as the owner set (keep N). Copy the target checkpoint before any stop.
- Watch: KL improving; grad norm in band; no plateau at ≥ 3 consecutive evals → report, don't extend silently.

## Q6. Export and verification

1. `--phase export` with the run's code, layout, imatrix and encoders. Set `--file-type` to the tier name.
2. Check `verify_failures == []`, `general.file_type` = the tier, and the `quantize.imatrix.*` KVs present and equal
   to the shipped tier's.
3. GGUF score on the KL split: GGUF klk equals the trainer's final eval (± 2e-4).
4. **Loop eval** of the GGUF served as shipped (llama.cpp/ollama, served sampler, think budget). N held-out agentic
   prompts, bf16 as the zero-loop control. Report:
   - reasoning cycles per run (the guard's block-cycle detector);
   - cut count;
   - finish reasons;
   - task pass rate.
5. Compare with: the seed, the shipped tier, the next tier up. Report all metrics, not only KL.

## Q7. Delivery

- **⛔ Owner test** on the target harness before any publish.
- Publish only on owner approval: HF file + sha check, ollama tags with the published identity, card update.
- Archive: `final.pt`, export, imatrix, eval JSONs, run card, corpus card, W&B export.
