# Protocol: bf16 recovery / SFT

Method: [`../bf16-recovery.md`](../bf16-recovery.md). For bf16 recovery of loops, rumination and agentic
reliability (the bm-889 / bm-898 line). ⛔ = owner approval required before continuing.

## B0. Plan and run card

- Model; the defect being fixed, with its measurement (loop rate, slip, p_rep, think length) on the base.
- Recipe: lr schedule, bs × seq, steps, loss weights, KL anchor (beta, top-K, anchor rows), spike damper, scope.
- **Priced time line from measured numbers**:
  - load + init eval;
  - step time at the real batch;
  - eval time × number of evals;
  - save time × saves;
  - anchor precompute per row × rows (**only the rows the run will read**);
  - identity tests.

## B1. Corpus

1. On-policy for this model: captured generations of the model itself, with the served template and sampler,
   rendered back with the fixes recorded (tool-argument key order as generated, terminators). Off-policy text must
   pass the on-policy gate or be context (role 0).
2. Augmentations must preserve the model's generated order and form; check them with the on-policy gate per
   augmentation variant.
3. Hold out the eval split and the pre-registered probe sets (pairs, LW, closer, manic, OOD).
4. **⛔ [Corpus gate](corpus-gate.md) G1–G5**, diffed against the previous SFT corpus of this model.

## B2. Smoke and LR choice

- LR smokes are the first N steps of the **real** schedule on the real corpus.
- The pick rule is written before the smokes run. A tie with no movement is not an answer: it means the smokes carried
  no information.
- Probe verdict rule written before launch (PASS / DRIFT / FLAT thresholds on the eval line fields, with init values).

## B3. Launch

- **⛔ Owner approval** of: the run card diff vs the previous run, the probe rule, the early-abort rule (s100 / s200 /
  s300), and the time line.
- Launchers wait only for what the run reads (anchors of the rows in the first N steps, not all rows).

## B4. Train and abort

- Evals at the agreed cadence; the abort rule applied mechanically; slip / entropy stop as configured.
- No stop, drain or deadline the owner did not order.

## B5. Verification

- Probe sets and the KL split at the end; the **served-file behaviour test**: loop eval and the target harness runs.
- **⛔ Owner test** before any publish. Archive `final.pt`, W&B export and the small-file inventory before removing a
  run tree.
