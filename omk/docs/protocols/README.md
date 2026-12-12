# Protocols

Step-by-step operating procedures for the four modes of omk-model-optimizer. Each one lists:
- every step in order;
- the checks that must pass before the next step;
- the owner approvals;
- the artifacts kept.

The method documentation lives one level up (`../qad.md`, `../kfac-rounding.md`, `../ternary.md`,
`../bf16-recovery.md`). The protocols say what to **do** and what to **verify**.

| protocol | when |
|---|---|
| [corpus-gate.md](corpus-gate.md) | **before every** cache, factor collection, imatrix or training run. Shared by all four |
| [kfac-rounding.md](kfac-rounding.md) | building a K-FAC GGUF tier (or a ladder) |
| [qad.md](qad.md) | quantization-aware distillation to a GGUF type (IQ2_XXS …) |
| [ternary-recovery.md](ternary-recovery.md) | recovery training to a ternary / 1-bit format |
| [bf16-recovery.md](bf16-recovery.md) | bf16 recovery / SFT of a model (loops, rumination, agentic reliability) |

## Rules common to every protocol

- **Every run is launched from a recipe** (bm-921, owner 2026-12-12): `omk_qad/recipes/<name>/run.sh` = a template of
  host paths + the omk_qad command per action, no logic; README with inputs, segments and results; `history/` with
  each segment's command as it ran. Start from [`omk_qad/recipes/_template/`](../../../omk_qad/recipes/_template/).
  Run it from a clean git checkout, never a copied tree; stop / pause / status through `python -m omk_qad.runctl`.

1. **One model, one corpus.** A corpus, cache, factor set or imatrix is valid for the model it was built for. Reusing
   it for another model goes through the [corpus gate](corpus-gate.md) as a new corpus.
2. **Diff before launch.** Every run writes a run card: corpus card, recipe, code revision, layout, seed, eval set.
   Before launch it is diffed against the previous run of the same mode and against the run it reproduces. Every
   difference is shown to the owner.
3. **Owner approval at the marked steps** (⛔). Silence is not approval. Launch scripts check for the recorded approval.
4. **Measure, don't assume.** Time estimates come from measured step times, including load, evals, saves and
   pre-passes. Quality claims come from the eval set, with the model's own generation in it.
5. **Never overwrite** runs, caches, exports, GGUFs, imatrices or eval results. Delete checkpoints by name only.
6. **Every long stage is pausable and resumable**, and claims its machine at the point of use.
7. **A run is judged on its target behaviour**, not only on KL. For a thinking model, a loop eval of the served file
   is part of the gate.
