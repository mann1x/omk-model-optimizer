# Incident 2026-12-01: the Omnimerge-v6 IQ2_XXS QAD was trained on a corpus that was not the model's

## What happened

The v6 (Qwen3.8-27B Omnimerge-v6) IQ2_XXS QAD finished on 2026-12-01: 1,536 steps (2 epochs), with the
recipe of the Gemma-4 seeded QADs. GGUF KL against the bf16 teacher went from 0.06870 (the shipped K-FAC IQ2_XXS)
to **0.05569**. That is the same relative gain as the Gemma-4 runs (26B −18.2 %, 20B −15.7 %, v6 −19.1 % over the
K-FAC seed). But the file still loops in agentic use, where the bf16 model does not, and it stays behind the K-FAC
IQ2_XS (0.05049). On Gemma-4, a model that is far more sensitive to quantization, the QADs gave usable 2-bit files.

The training itself was correct:
- the seed loaded (start eval 0.06872 = the shipped file);
- the export reproduces the trainer (0.05569 vs 0.05557);
- the curve converged.

**The defect is the corpus.** It was carried over from the Gemma-4 pipeline without checking that it fits v6.

## Corpus: Gemma-4 QAD vs v6 QAD (measured)

| | Gemma-4 26B agentic QAD | v6 QAD |
|---|---|---|
| source conversations | sft11 agentic mix (16,296 conversations) | **the same sft11 conversations** |
| whose text the assistant turns are | the corpus the 26B was **fine-tuned on** (its own distribution) | **another model family's** text, re-rendered with the v6 template |
| chat template | Gemma-4 | v6 (qwen3.8), `--history-reasoning strip` |
| windows available after render | 4,217 × 16k | 4,648 × 16k |
| windows cached (teacher top-64) | **4,217 (all)** | **768 (16.5 %)** |
| scored tokens in the cache | ≈ 11.6 M | ≈ 1.9 M |
| training | 600 steps × 4k-token windows, every window new | 1,536 steps × 16k, **each window seen twice** |
| reasoning in the scored text | Gemma-4 short channel, as the 26B was trained | think blocks of the **other** model: p50 1 token (stripped history turns render as empty `<think></think>`), p90 166–902 tokens |
| eval set | 44 × 16k from the **same** render (`*.eval`) | 44 × 16k from the **same** render (`*.eval`) |
| K-FAC factors / imatrix (QAD part) | from this cache | from this cache (512 windows × 2,048) |

Reference: v6's own agentic turns on pandorum (2026-12-01) carry 1–10 k characters of thinking per turn. The loop the
guard cut was a 30,666-character reasoning block repeating a 12-sentence cycle. **No position of that kind exists in
the training corpus.**

## Impact analysis

1. **QAD never trained the regime that fails.** QAD minimises KL to the teacher only at the positions of the corpus.
   On Gemma-4 those positions are the model's own distribution, so lowering KL there lowers it where the model
   actually runs. On v6 they are teacher-forced short-reasoning text from another model. v6's long thinking, where
   2-bit damage turns into loops, was never in the loss.
2. **The metric was blind to it.** The eval set is a split of the same render. Every KL number in the v6 work (the K-FAC
   ladder, the QAD gate) measures the model on foreign, short-reasoning text. A −19 % KL there does not have to show
   up in v6's own reasoning. The loops are the evidence that it does not, enough.
3. **One sixth of the data, twice.** 768 cached windows out of 4,648 available, against all 4,217 on Gemma.
4. **K-FAC is exposed too.** The factors (curvature) and the QAD-cache half of the combined imatrix come from the same
   cache. The rounding is optimal for the curvature of *that* text. Its measured −38–40 % on the 2-bit tiers is
   measured on the same distribution. The gain is real, but whether it holds on v6's own reasoning is unmeasured.
   The AtomicChat half of the imatrix (`calib_train.txt`, built for Qwen3.8) is general text and not affected.
5. **Bonsai-2** (same Qwen3.8-27B base, 1-bit, no loops) shows that the model can be recovered far below 2 bits. The
   gap is in our data, not in the format.

## What needs to be done

| # | step | how | GPU / wall time |
|---|---|---|---|
| 1 | **corpus card + diff tool** | `omk_qad.corpus_card` (new): rows, windows, cached windows, tokens by role, scored tokens, reasoning share and length distribution per family, template, whose text, eval overlap, sha of every source. Diffs against the previous run's card. Mandatory in every protocol ([corpus gate](../protocols/corpus-gate.md)) | none, ~0.5 day of work |
| 2 | **on-policy prompts** | the sft11 conversation prefixes, cut at each assistant turn (same prompts, same tool schemas, family weights as before) | none |
| 3 | **on-policy generation** | v6 **bf16** generates the assistant turns itself: thinking on, budget high, the served v6 sampler. Captured from llama-server with the `rollouts --capture` path (generated tool-arg order, the sft17 fixes). Target ≈ 4,000 windows / ≈ 10–12 M scored tokens with its reasoning **kept** | GPU0: **12–24 h** (a 30-min throughput smoke picks llama.cpp or vLLM and fixes the number before committing) |
| 4 | **render + corpus gate** | render with reasoning kept on the generated turn. On-policy gate: bf16 NLL/entropy by token kind must look on-policy. Corpus card + diff vs the v6 QAD card + vs the Gemma QAD card. **Owner approval** | CPU ~2 h + review |
| 5 | **eval sets** | (a) KL split held out from the new corpus. (b) a **loop eval**: N held-out agentic prompts generated by the GGUF on llama.cpp with the served sampler, counting guard-style reasoning cycles; bf16 as the zero-loop control | 2–3 h per model |
| 6 | **re-measure K-FAC** | score stock vs K-FAC IQ2_XXS / IQ2_XS / IQ2_M / Q4_K_M on the new KL split + loop eval. Decides whether the factors must be rebuilt on the new corpus (if yes: MLP 3.0 h + attention 1.3 h + re-round per tier) | ~1 h (scores); +5 h if rebuilt |
| 7 | **teacher cache** | top-64 of v6 bf16 on all gated windows (measured 6.4 s per 16k window) | GPU0: ~7 h for 4,000 windows |
| 8 | **QAD** | same recipe; seed = K-FAC IQ2_XXS (rebuilt if step 6 says so). One epoch over all windows (no repetition). Gate on the new KL split **and** the loop eval | GPU0: ~16–18 h |
| 9 | **ternary** (bm-904) | only after step 8 passes the loop eval; same corpus | separate plan |

**Total:** about 2.5–3.5 days of GPU0 wall time, plus two owner approvals: the corpus card at step 4, and the
K-FAC rebuild decision at step 6.

## Rules that would have prevented it

All of them are now in [`../protocols/`](../protocols/README.md):

- A corpus is valid for **one model**. Reusing it for another model needs a corpus card, an on-policy check and owner
  approval.
- The card is diffed against the previous run of the same mode **and** against the run being reproduced. Any
  difference in source, whose text, template, reasoning share, size or cached fraction is shown before approval.
- The eval set must include positions of the model's own generation. A loop eval is mandatory for any model that
  thinks.
