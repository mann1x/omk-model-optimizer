# Protocol: recovery to ternary / 1-bit

Method: [`../ternary.md`](../ternary.md), [`../qad-ternary-together.md`](../qad-ternary-together.md). Reference
target: PrismML Bonsai-2 (same Qwen3.8-27B base, 1-bit, no looping). ⛔ = owner approval required before continuing.

## T0. Plan and run card

- Model, format (PTQ1_0 / PQ2_0 / Bonsai-compatible), Hadamard basis (block size, sign mode), which tensors go
  ternary and which keep higher precision (embedding, head, norms, router).
- Starting point: a better-than-RTN student of the same model (QAD IQ2_XXS final, K-FAC seed). Record its metrics.
- Teacher: the bf16 model; teacher top-K cached.
- Recipe, steps, time line from measured step times. Ternary runs are long: they must be pausable and resumable.

## T1. Corpus

1. On-policy for **this** model: its own generations, thinking kept, served template ([qad.md](qad.md) Q1). Ternary
   recovery needs **more** data than QAD: state the token budget and justify it, for example against Bonsai's
   published recipe or the 1.7B community QAT runs.
2. **⛔ [Corpus gate](corpus-gate.md) G1–G5**, diffed against the QAD corpus of the same model. Any difference must be
   intended.

## T2. Format checks (CPU, before any training)

- The packer round trip is byte-identical to the reference fork's packer.
- The Hadamard transform with metadata in the file is identical at inference: a llama.cpp loading test on a tiny
  model with the same layout.
- The PTQ floor of the format is measured and recorded. A straight ternary quantization is unusable; the floor only
  proves the pipeline end to end.

## T3. Preflight

- Memory smoke at the real seq and bs; start eval equals the starting student's metrics.
- Telemetry every step. Snapshots numbered.
- **⛔ Owner approval** of the run card diff and the time line.

## T4. Train and gate

- Evals every 100 steps: KL split, plus the loop eval at intermediate exports.
- Stop rule pre-registered in the run card: plateau or divergence thresholds.

## T5. Export and verification

- Export to the target format; reload in llama.cpp; the GGUF score equals the trainer eval.
- **Loop eval** of the served file against bf16 and against Bonsai-2 at the same prompts. Plus task pass rate and
  speed.
- **⛔ Owner test** before any publish. Archive as in [qad.md](qad.md) Q7.
