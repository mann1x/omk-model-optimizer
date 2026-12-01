# Protocol: corpus gate (mandatory before any cache, factor collection, imatrix or training)

Every protocol in this directory stops here before it spends GPU time on data. The gate exists because of the
[v6 QAD incident](../incidents/2026-12-01-v6-qad-corpus.md): a corpus built for one model (Gemma-4, its own
fine-tuning data) was reused for another (Omnimerge-v6) and trained on for 16 h. The difference was never reviewed.

**No step after the gate may start without a recorded owner approval of the corpus card below.**

## G1. Build the corpus card

Write `<run>/corpus_card.json` and `<run>/corpus_card.md`. The fields must cover everything the trainer will read,
for the train data **and** the eval data separately:

| field | content |
|---|---|
| target model | path + HF id + config sha. The corpus is valid for **this** model only |
| whose text | per source: `own` (the target model generated it: on-policy capture), `teacher` (a teacher generated it for this model), or `foreign` (another model/family). `foreign` needs a written justification |
| sources | every input file with sha256, row count and family. Conversion scripts and their git revision |
| template | chat template id/sha, `--history-reasoning` mode, thinking on/off |
| size | rows, windows (seq), windows **used** by the run (cached / sampled), epochs implied by steps × bs / windows |
| scored tokens | total and per family. Tokens by role (0..4), share of scored |
| reasoning | per family: share of scored tokens inside the thinking channel; thinking-block length p10/p50/p90/max (generated turns only, not stripped history) |
| tool calls | count per family, argument-key order source (generated vs re-serialised), schema sha |
| length | real length p50/p90/max per window (padding share) |
| eval | the same fields for the eval split; overlap with train (must be 0 by id and by sha) |
| model's own regime | reference statistics of the target model's own generation on a held-out prompt sample: thinking length p50/p90, turns, tool calls. Measured, not assumed |
| previous run | path of the card it is diffed against (G2) |

## G2. Diff against the previous runs

Diff the card against:
1. the previous run of the **same mode on the same model**, if any;
2. the run being **reproduced or ported**. For example, a v6 QAD "with the Gemma recipe" is diffed against the Gemma
   QAD card.

The diff lists every field that changed, with old → new values. Flag it **red** if any of these hold:
- `whose text` is not `own`/`teacher` for the target model;
- the template changed;
- the reasoning share or thinking p50/p90 differs from the model's own regime by more than 2×;
- the windows used are under 50 % of the windows available;
- any window is repeated (epochs > 1) without a stated reason;
- the eval overlaps train;
- the eval has none of the model's own generation.

## G3. Audit (automated checks, all must pass)

- **On-policy check:** the target model's bf16 NLL and entropy on the scored tokens, by token kind (content,
  thinking, tool name, tool args, markers). Ratios against the model's own generations must stay within the
  thresholds of `sft17/onpolicy_gate.py` (tool_call ≤ 1.15, marker ≤ 1.5, all ≤ 1.10). A foreign corpus fails here.
- **Render fidelity:** a round trip of N rows through the served template gives the same ids (refused ≤ 2 %, 0 for
  generated turns).
- **Roles:** no scored position on prompt-side tokens; every generated turn scored; terminators scored only where the
  model generates them.
- **Reasoning present:** for a thinking model, thinking tokens ≥ 20 % of scored tokens, and thinking p90 within 2× of
  the model's own regime.
- **No truncation:** windows cut mid-turn ≤ 1 %; a turn cut inside thinking is dropped, not scored.
- **Dedup:** no duplicate windows (sha); train/eval disjoint.
- **Size sanity:** scored tokens ≥ the minimum of the mode (QAD: ≥ 8 M; K-FAC factors: ≥ 512 windows × 2,048
  tokens; ternary recovery: per its plan).

## G4. Double-check by a second reader

A second pass, by a different agent or a council, gets the card, the diff and 20 randomly sampled rendered windows
decoded to text. It must answer:
- whose text is this;
- does it look like what the target model writes;
- what is missing compared with the model's real use.

Its answer is attached to the card.

## G5. Owner approval

Present to the owner, in this order:
1. the card summary;
2. the diff with red flags;
3. the audit results;
4. the second reader's answer;
5. the GPU cost of the steps the corpus unlocks.

Record the approval in `<run>/corpus_card.md`: the date, the owner's words, the card sha. The launch scripts refuse
to start the cache or the training when `corpus_card.md` has no approval line, or its sha does not match the card on
disk.

**Any later change to the corpus invalidates the approval: go back to G1.**
