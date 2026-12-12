#!/bin/bash
# omk_qad recipe template (bm-921). Copy this directory to recipes/<name>/, fill the template block, delete the
# action lines the recipe does not use, put each launched segment's exact command in history/ and the inputs +
# results in README.md. The script holds NO logic: a template of paths + the omk_qad command line per action.
# Every check (input identity, resume refusal, one process per run, verification) is omk_qad's.
#
#   run.sh layout | signs                 plan the GGUF layout | attach the prism.hadamard signs (ternary)
#   run.sh cache                          teacher cache + eval set + imatrix (--phase cache)
#   run.sh kfac | round                   K-FAC factors | K-FAC rounding of one tier (QTYPE, OUT_GGUF)
#   run.sh train                          launch; RESUME = the same command again
#   run.sh drain | pause | continue | snapshot [label] | status      run control (python -m omk_qad.runctl)
#   run.sh export CKPT OUT.gguf [TYPE]    GGUF of a checkpoint
#   run.sh score OUT.gguf                 klk / top1 of a GGUF on the cache's eval set
#
# Full option lists: python -m omk_qad.<module> --help; the protocols in omk/docs/protocols/ say which apply.
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/path/to/omk-model-optimizer                     # git checkout (clean, at the recipe's commit)
PY=/path/to/envs/omk-modelopt/bin/python
MODEL=/path/to/hf/model                              # the teacher / source HF dir
LLAMA_CPP=/path/to/llama.cpp                         # built tree (libggml codec)
LLAMA_TOPK=/path/to/llama_topk                       # omk_qad/llama_topk built against LLAMA_CPP (score)
DATA=/path/to/corpus/train.roles.jsonl               # cache: the training rows (roles jsonl)
EVAL_DATA=/path/to/corpus/eval.roles.jsonl           # cache: the held-out rows
CACHE="/path/to/runs/<name>/cache"                   # QAD teacher cache (cache.json, train_*.pt, eval.pt)
LAYOUT="/path/to/runs/<name>/layout.pt"
IMATRIX=/path/to/imatrix.gguf
FACTORS="/path/to/runs/<name>/kfac"                  # K-FAC factors dir
QTYPE=IQ2_XXS                                        # round: the tier
BASE_GGUF=/path/to/base-BF16.gguf                    # round: the BF16 GGUF the tiers are rounded from
REF_GGUF=/path/to/ref-QTYPE.gguf                     # round: the llama.cpp quant whose layout the tier keeps
OUT="/path/to/runs/<name>/train"                     # train run dir (stage1/ inside)
LOG="/path/to/runs/<name>/train.log"
N_VOCAB=0                                            # score: the model's vocabulary size
EXPECT_SCORED=0                                      # score: the trainer's scored count (0 = no check)
WANDB_PROJECT="omk-qad-<workstream>"                 # one project per workstream; key = WANDB_API_KEY in the env
WANDB_NAME="<run name>"
TRAIN_ENV=(CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=16)
EXPORT_ENV=(CUDA_VISIBLE_DEVICES=0)
EXPORT_DEVICE=cuda:0                                 # cpu = beside a training that holds the GPUs
# ------------------------------------------------------------------------------- end of template --

RECIPE=(--mode qad --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" --llama-cpp "$LLAMA_CPP" --imatrix "$IMATRIX")
TRAIN=(--phase train "${RECIPE[@]}" --device cuda:0 --steps 1000 --eval-every 100 --save-every 100
       --snapshot-every 100 --background-save --wandb-project "$WANDB_PROJECT" --wandb-name "$WANDB_NAME" --out "$OUT")
# Other training kinds: replace the TRAIN line's module / options, the control verbs stay the same --
#   BF16 recovery / SFT : omk_qad.train --phase train --mode bf16 [--loss ce --sft-data FILE,...] ...
#   ternary QAD         : + --init-from-gguf T.gguf --init-fp-from-gguf --ternary-method top:86 (layout PQ2_0)
#   multi-GPU           : + --dp N (N processes, one GPU each; = --accum N on one process)
#   loop adapter        : omk_qad.loop.train --model "$MODEL" --teacher-cache "$CACHE" --out "$OUT" ...
#   GRPO                : omk_qad.grpo_train --model "$MODEL" --prefixes P.jsonl --output "$OUT" --resume auto ...
CTL=("$PY" -m omk_qad.runctl)
export PYTHONPATH=$OMK
cd "$OMK"

case "${1:-}" in
  layout)   "$PY" -m omk_qad.layout --model "$MODEL" --llama-cpp "$LLAMA_CPP" --out "$LAYOUT" ;;
  signs)    "$PY" -m omk_qad.ternary attach-prism-signs --layout "$2" --gguf "$3" --out "$LAYOUT" ;;
  cache)    env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.train --phase cache "${RECIPE[@]}" --data "$DATA" \
              --eval-data "$EVAL_DATA" --device cuda:0 >> "$LOG" 2>&1 < /dev/null ;;
  kfac)     env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.kfac --model "$MODEL" --cache "$CACHE" --out "$FACTORS" \
              --device cuda:0 >> "$FACTORS.log" 2>&1 < /dev/null ;;
  round)    env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.kfac_round --factors "$FACTORS" --base "$BASE_GGUF" \
              --imatrix "$IMATRIX" --qtype "$QTYPE" --ref "$REF_GGUF" --out "$2" --device cuda:0 \
              --llama-cpp "$LLAMA_CPP" --report "$2.report.json" >> "$2.log" 2>&1 < /dev/null ;;
  train)    env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.train "${TRAIN[@]}" >> "$LOG" 2>&1 < /dev/null ;;
  drain)    "${CTL[@]}" drain "$OUT" --wait ;;
  pause)    "${CTL[@]}" pause "$OUT" ;;
  continue) "${CTL[@]}" run "$OUT" ;;
  snapshot) "${CTL[@]}" snapshot "$OUT" --label "${2:-}" ;;
  status)   "${CTL[@]}" status "$OUT" ;;
  export)   env "${EXPORT_ENV[@]}" "$PY" -m omk_qad.train --phase export "${RECIPE[@]}" --device cpu \
              --export-device "$EXPORT_DEVICE" --load "$2" --gguf "$3" --out "$3.export" ;;
  score)    env "${EXPORT_ENV[@]}" "$PY" -m omk_qad.gguf_score --gguf "$2" --eval "$CACHE/eval.pt" --bin "$LLAMA_TOPK" \
              --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 --out "$2.score.json" ;;
  *)        sed -n 7,15p "$0"; exit 2 ;;
esac
