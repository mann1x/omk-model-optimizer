#!/bin/bash
# omk_qad recipe: Qwen4-27B-A3B-Coder (pruned, 192 experts/layer) full QAD to ternary (bm-926). Everything ternary:
# experts, attention, embedding, head, MTP head, and the n-gram table (ternarized once, not trained). Teacher = the
# pruned BF16 model itself, on its own on-policy corpus (omnimergekit recipes/qwen4_35b_a3b_prune/qad_corpus_27b).
#
#   run.sh windows                     training + eval windows from the corpus (loop cuts applied)
#   run.sh layout                      plan the GGUF layout (with the MTP head)
#   run.sh table                       ternarize the n-gram table once (the student's table file)
#   run.sh cache                       teacher cache + eval set + imatrix; RESUME = the same command again
#   run.sh train                       launch; RESUME = the same command again (omk_qad continues from last.pt)
#   run.sh drain                       checkpoint at the next step and exit (= stop); returns when the process is gone
#   run.sh pause | run.sh continue     checkpoint and park with the model loaded / go on
#   run.sh snapshot [label]            pin this step's checkpoint (+ an export request) and keep training
#   run.sh status
#   run.sh export CKPT OUT.gguf TYPE   GGUF of a checkpoint, TYPE = PTQ1_0 | PQ2_0; PROTECT=CLS[=teacher],.. +
#                                      PROTECT_TYPES=Q6_K,shared_experts=Q8_0: a mixed GGUF (those classes at block types)
#   run.sh evalckpt CKPT NAME [PROTECT]   one eval of a checkpoint on the cache's eval set, no training (omk_qad.train
#                                      --eval-ckpt); PROTECT = layout classes served at full precision instead of ternary,
#                                      CLS[=teacher],... (latent = as trained, teacher = the BF16 model's weight): what a
#                                      mixed layout of this student would score (owner 2026-12-17: "test with the protected
#                                      recipe there too"). One GPU: EVAL_GPU (0). EVAL_TABLE=host: the dense n-gram table.
#                                      Result $RUN/evalckpt/NAME/stage1/eval_ckpt.json, log $RUN/evalckpt/NAME.log
#   run.sh export-seed OUT.gguf TYPE   GGUF of the untrained step-0 student (PTQ of the teacher)
#   run.sh ref CKPT IDS OUT.npy        the student's logits for token ids (text or file), float32 [tokens, vocab], as the
#                                      export serves it (TYPE, PROTECT/PROTECT_TYPES as for export): a runtime's reference
#
# Everything host-specific is in the template below; the rest is the omk_qad command line of the recipe.
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=${OMK:-/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad}        # git checkout of omk-model-optimizer
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python                       # transformers with qwen4_moe (5.27)
PYW=/srv/ml/envs/envs/omk-modelopt/bin/python                     # windows: no model, any omk env
# MODEL: the BF16 27B this run was trained on (the published map Uw4_ml20_ws of 2026-12-16). Since 2026-12-17 the
# release dir holds the Razor-map 27B, so a v1 export / ref pass sets MODEL to a rebuild of the old map (runhost/bs2_ref_logits_v1.sh).
MODEL=${MODEL:-/mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder}     # HF ManniX-ITA/Qwen4-27B-A3B-Coder (BF16)
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386                            # llama.cpp with qwen4exp + its MTP head, built
CORPUS=${CORPUS:-/mnt/sdc/ml/qwen4/corpus_27b_v1}                           # seqs.<part>_{train,eval}.jsonl + qad_cuts.json
RUN=${RUN:-/mnt/sdc/ml/qwen4/ternary_v1}   # env overrides: a later run on another corpus (bm-926 Razor)
WINDOWS=${WINDOWS:-$RUN/windows_27b_v1_16384}
TABLE=${TABLE:-$RUN/ple_table/Qwen4-27B-A3B-Coder.ple_tern.safetensors}     # sha256 03cd6673...
LAYOUT=${LAYOUT:-$RUN/layout/layout_ptq1_full_mtp.pt}
CACHE=${CACHE:-$RUN/cache_27b_v1}
OUT=${OUT:-$RUN/run1}                                                     # run dir (stage1/ inside)
LOG=${LOG:-$RUN/run1.train.log}
WANDB_PROJECT=omk-qad-qwen4-27b-ternary                           # W&B key: WANDB_API_KEY in the environment
WANDB_NAME=${WANDB_NAME:-q4tern_run1}
HOST_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1
          PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
CACHE_ENV=("${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8)
TRAIN_ENV=("${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=16)
EXPORT_ENV=("${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=20 OMK_GGML_THREADS=20)
EXPORT_DEVICE=cpu
EXPORT_PREFIX=(nice -n 10 taskset -c 16-31)
# ------------------------------------------------------------------------------- end of template --

SEQ=16384; N_TRAIN=${N_TRAIN:-5475}; N_EVAL=${N_EVAL:-316}                              # windows (windows: prints the counts and sha256)
# A checkpoint is 63 GB and a save holds SNAPSHOT_KEEP + 1 of them for a moment (the numbered ckpt_stepN.pt are hard
# links of last.pt): size SNAPSHOT_KEEP to the free space of $RUN, never below 1.
SNAPSHOT_KEEP=${SNAPSHOT_KEEP:-1}
RECIPE=(--mode qad --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" --llama-cpp "$LLAMA_CPP" --seq "$SEQ" --topk 64
        --mtp train)
# --export-only "": the embedding is trained through its ternary encoding. --gate 0.1: the "unquantized" student of
# this model is not the teacher: it carries the ternary table (klk 0.040 on 62,998 scored positions of 16 windows,
# 0.017 with the dense table = this model's run-to-run floor). 0.1 still stops a wrong model or cache (klk > 1).
STUDENT=(--imatrix "$CACHE/imatrix.gguf" --imatrix-convention msq --ternary-method top:86 --latent-dtype fp16
         --export-only "" --ple-table "$TABLE" --gate 0.1)
# --eval-every 200 (owner 2026-12-16; run1 started at 100 and was drained + resumed at step ~105): one eval of the 316
# held-out windows takes ~14 min on two GPUs, 27 of them were ~6 h on top of the steps. Snapshots stay every 100.
OPTIM=(--bs 1 --data-order cache --n-seq "$N_TRAIN" --cache-epochs "${CACHE_EPOCHS:-1}" --steps "${STEPS:-$((N_TRAIN * ${CACHE_EPOCHS:-1} / 2))}" --lr 1e-5 --fp-lr 1e-5
       --min-lr 1e-7 --warmup 100 --beta1 0 --beta2 0.999 --clip 1.0 --loss kl --mtp-weight 0.3 --refresh 4
       --ggml-refresh 4 --no-track-move)
TRAIN=(--phase train "${RECIPE[@]}" "${STUDENT[@]}" --device cuda:0 --dp 2 "${OPTIM[@]}"
       --eval-every 200 --save-every 100 --save-minutes 600 --snapshot-every 100 --snapshot-keep "$SNAPSHOT_KEEP" --background-save
       --log-every 1 --allow-change accum dp --wandb-project "$WANDB_PROJECT" --wandb-name "$WANDB_NAME" --out "$OUT")
# TRAIN_EXTRA: more trainer flags for a later run, word-split (v2: --train-classes routed_experts --init-latents DIR)
read -r -a _EXTRA <<< "${TRAIN_EXTRA:-}"; TRAIN+=("${_EXTRA[@]}")
CTL=("$PY" -m omk_qad.runctl)
export PYTHONPATH=$OMK
cd "$OMK"

seqs() { local x=(); for p in p1 p3 p3py pimg p2; do [ -s "$CORPUS/seqs.${p}_$1.jsonl" ] && x+=(--seqs "$CORPUS/seqs.${p}_$1.jsonl"); done; echo "${x[@]}"; }

case "${1:-}" in
  windows)  mkdir -p "$WINDOWS"
            for sp in train eval; do
              # shellcheck disable=SC2046
              env TMPDIR=/mnt/sdc/envs/tmp "$PYW" -m omk_qad.ids_windows $(seqs $sp) --out "$WINDOWS/$sp.roles.jsonl" \
                --seq "$SEQ" --cuts "$CORPUS/qad_cuts.json"
            done ;;
  layout)   env "${EXPORT_ENV[@]}" "$PY" -m omk_qad.layout --model "$MODEL" --llama-cpp "$LLAMA_CPP" --out "$LAYOUT" \
              --rest Q8_0 --mtp-type trunk \
              --fixed "${LAYOUT_FIXED:-routed_experts=PTQ1_0,shared_experts=PTQ1_0,dense_mlp=PTQ1_0}" \
              --override "${LAYOUT_OVERRIDE:-attention=PTQ1_0,linear_attn=PTQ1_0,embedding=PTQ1_0,lm_head=PTQ1_0}" ;;
  table)    env "${EXPORT_ENV[@]}" "$PY" -m omk_qad.ple_table build --model "$MODEL" --out "$TABLE" ;;
  cache)    # CACHE_GPUS="0 1": one worker per GPU (omk_qad --cache-workers), 8 cores each; worker 0 also builds the eval
            # set + imatrix and writes cache.json once every shard is in. Resume = the same command (shards are kept).
            # CACHE_NW / CACHE_WORKER_IDS run a subset of the workers (a smoke runs them one after another on one GPU).
            read -r -a G <<< "${CACHE_GPUS:-0}"; NW=${CACHE_NW:-${#G[@]}}
            read -r -a IDS <<< "${CACHE_WORKER_IDS:-$(seq -s ' ' 0 $((NW - 1)))}"
            CL=${CACHE_LOG:-$RUN/cache_27b_v1.log}; C0=${CACHE_CPU0:-0}; pids=()
            for j in "${!IDS[@]}"; do
              w=${IDS[$j]}; g=${G[$((j % ${#G[@]}))]}; lg=$CL; [ "$w" -gt 0 ] && lg=${CL%.log}.w$w.log
              env "${CACHE_ENV[@]}" CUDA_VISIBLE_DEVICES="$g" taskset -c $((C0 + 8 * j))-$((C0 + 8 * j + 7)) "$PY" -W ignore \
                -m omk_qad.train --phase cache "${RECIPE[@]}" --device cuda:0 --data "$WINDOWS/train.roles.jsonl" \
                --eval-data "$WINDOWS/eval.roles.jsonl" --eval-roles --n-seq "$N_TRAIN" --n-eval "$N_EVAL" \
                --shard "${CACHE_SHARD:-64}" --imatrix-seqs "${IMATRIX_SEQS:-256}" --ple-table host \
                --cache-workers "$NW" --cache-worker "$w" >> "$lg" 2>&1 < /dev/null &
              pids+=($!)
            done
            rc=0; for q in "${pids[@]}"; do wait "$q" || rc=1; done; exit $rc ;;
  train)    env "${TRAIN_ENV[@]}" "$PY" -W ignore -m omk_qad.train "${TRAIN[@]}" >> "$LOG" 2>&1 < /dev/null ;;
  evalset)  # run.sh evalset FILE.roles.jsonl NAME [N]: teacher top-K of a held-out roles file beside the finished $CACHE
            # (--phase evalset; family = the file stem), read by train with --eval-set NAME. One GPU (EVAL_GPU).
            env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" OMP_NUM_THREADS=8 "$PY" -W ignore -m omk_qad.train \
              --phase evalset "${RECIPE[@]}" --device cuda:0 --eval-data "$2" --eval-set "$3" --n-eval "${4:-1000}" \
              --ple-table host >> "$RUN/evalset_$3.log" 2>&1 < /dev/null ;;
  drain)    "${CTL[@]}" drain "$OUT" --wait ;;
  pause)    "${CTL[@]}" pause "$OUT" ;;
  continue) "${CTL[@]}" run "$OUT" ;;
  snapshot) "${CTL[@]}" snapshot "$OUT" --label "${2:-}" ;;
  status)   "${CTL[@]}" status "$OUT" ;;
  export)   env "${EXPORT_ENV[@]}" "${EXPORT_PREFIX[@]}" "$PY" -W ignore -m omk_qad.train --phase export "${RECIPE[@]}" \
              "${STUDENT[@]}" --device cpu --export-device "$EXPORT_DEVICE" --load "$2" --gguf "$3" \
              --ternary-type "$4" --file-type "$4" --out "$3.export" \
              ${PROTECT:+--protect "$PROTECT"} ${PROTECT_TYPES:+--protect-types "$PROTECT_TYPES"} \
              ${SMALL_FLOAT:+--small-float "$SMALL_FLOAT"} ${SMALL_FLOAT_KEEP:+--small-float-keep "$SMALL_FLOAT_KEEP"} ;;
  evalckpt) mkdir -p "$RUN/evalckpt"
            # the run's student and optimizer arguments (the eval reads --loss / --mtp-weight), one process, no W&B
            env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" OMP_NUM_THREADS=8 "$PY" -W ignore -m omk_qad.train \
              --phase train "${RECIPE[@]}" "${STUDENT[@]}" ${EVAL_TABLE:+--ple-table "$EVAL_TABLE"} --device cuda:0 \
              "${OPTIM[@]}" --no-wandb --out "$RUN/evalckpt/$3" --eval-ckpt "$2" ${4:+--protect "$4"} \
              >> "$RUN/evalckpt/$3.log" 2>&1 < /dev/null ;;
  ref)      env "${EXPORT_ENV[@]}" "${EXPORT_PREFIX[@]}" "$PY" -W ignore -m omk_qad.train --phase export "${RECIPE[@]}" \
              "${STUDENT[@]}" --device cpu --export-device "$EXPORT_DEVICE" --load "$2" --ternary-type "${TYPE:-PTQ1_0}" \
              --ref-ids "$3" --ref-logits "$4" ${REF_FLOAT32:+--ref-float32} ${REF_Q8_ACT:+--ref-q8-act} ${REF_GGUF_SMALL:+--ref-gguf-small "$REF_GGUF_SMALL"} ${REF_DUMP:+--ref-dump "$REF_DUMP"} ${PROTECT:+--protect "$PROTECT"} ${PROTECT_TYPES:+--protect-types "$PROTECT_TYPES"} ;;
  export-seed) env "${EXPORT_ENV[@]}" "${EXPORT_PREFIX[@]}" "$PY" -W ignore -m omk_qad.train --phase export \
              "${RECIPE[@]}" "${STUDENT[@]}" --device cpu --export-device "$EXPORT_DEVICE" --gguf "$2" \
              --ternary-type "$3" --file-type "$3" --out "$2.export" ;;
  *)        sed -n 6,17p "$0"; exit 2 ;;
esac
