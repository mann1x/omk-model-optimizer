# Qwen4-27B-A3B-Coder: full QAD to ternary (bm-926)

Status 2026-12-16: recipe written and smoke-tested at real scale; **not launched** (the corpus waits for the owner's
approval). Numbers below are from throwaway smokes on 12 windows, not results.

| Step | Command | Measured |
|---|---|---|
| windows | `run.sh windows` | 5,475 train windows of 16,384 tokens (17.58M scored), 316 eval; 19 loop cuts |
| layout | `run.sh layout` | with the MTP head, `--mtp-type trunk`; `nextn.eh_proj` F16 |
| table | `run.sh table` | n-gram table, per-row ternary, 5.4 GB; served from system RAM |
| cache | `run.sh cache` | teacher = the pruned BF16 model, table on the host; one GPU |
| train | `run.sh train` | `--dp 2`: 44.5 s per step of 2 rows, 86.4 GiB per 95 GiB card; one card: 85.6 GiB |
| export | `run.sh export CKPT OUT.gguf PTQ1_0` (or `PQ2_0`) | tiny model: engine (opencoti) matches the reference |

What Qwen4 needed in the trainer (all in `omk_qad`, tests `tests/test_qwen4_*`):

- `ptq.qwen4_lean_indexer`: transformers 5.27 scores the attention indexer with a 128 GiB temporary at 16k tokens.
- The n-gram table stays on the host (`ple_table.to_device`), for teacher and student.
- The 4 residual streams are handed from layer to layer in bf16 (they left each layer as float32; gradient
  checkpointing keeps every layer's input).
- The indexer's `index_qk_proj` weights are fixed at the teacher's values: a top-k selection passes no gradient, and
  a latent that never delivers one blocks the ordered all-reduce of `--dp`.
- `--gate 0.1`: the "unquantized" student is not the teacher here. On 62,998 scored positions (16 windows) its KL to
  the teacher cache is 0.040 with the ternary table and 0.017 with the dense one; 0.017 is this model's run-to-run
  floor (context positions are not reproducible at all, 0.20). The table's 0.023 is a floor training works against.
- `--export-only ""`: the embedding trains through its ternary encoding.

Early curve of the smoke (lr 1e-5): PTQ init klk 3.56, top-1 0.32 -> 1.19, 0.70 after 6 two-row steps.
Reference, Qwen3.8-27B full-ternary run "A" with the same values: 6.46 -> 0.43 at step 800, 46 s per row, 85.2 GiB.
