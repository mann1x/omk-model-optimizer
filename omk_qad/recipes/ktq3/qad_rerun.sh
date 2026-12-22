#!/bin/bash
# bm-934 step 4 (owner 2026-12-21 20:37 CET "ok to 1 to 4"): 4B QAD rerun on the r15s16 grid for a recipe (c1 | c2),
# from that recipe's untrained K-FAC seed (recipe_seeds.sh). Protected tensors (C2: ffn_down / attn_v / attn_output
# Q4_K in class `protected`, embedding Q5_K in class lm_head; C1: embedding Q6_K) are present at their served llama
# type and FROZEN (not in --train-classes). lr 1e-5 (was 6e-5: it threw the near-lossless r15 seed off, code KL
# 0.086 -> 0.289 by step 300), warmup 50, an eval + a kept numbered snapshot every 200 steps, then the checkpoint is
# chosen by the mean code/tech/general KL (select_ckpt.py; the init seed competes too) and exported to F16 + llama KLD.
#   qad_rerun.sh RECIPE preflight   5 steps, out $W/preflight/r15s16_RECIPE (census, memory, s/step)
#   [STEPS=800 LR=1e-5] qad_rerun.sh RECIPE train   the run ($W/runs/r15s16_RECIPE, log $W/logs/train_r15s16_RECIPE.log)
#   qad_rerun.sh RECIPE drain       stop the run at its next step (resumable: rerun "train")
#   qad_rerun.sh RECIPE select      pick + export + KLD the chosen checkpoint
# TAG=name (default RECIPE) names the run: runs/r15s16_TAG, logs/train_r15s16_TAG.log, GGUF Qwen3.5-4B-r15s16-TAG-*
# (owner 2026-12-22 07:36 CET "longer run for ktq3 now, low priority": TAG=c2_2400 STEPS=2400).
set -u
RC=${1:?recipe c1|c2}; MODE=${2:?preflight|train|drain|select}
W=/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b
OMK=$(cd "$(dirname "$0")/../../.." && pwd); D=$OMK/omk_qad/recipes/ktq3
PY=/root/anaconda3/envs/omk-modelopt-q4/bin/python; EPY=/root/anaconda3/envs/omnimergekit/bin/python; LC=/opt/llama.cpp
GPU_ENV=(CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.6
         PATH=/usr/local/cuda-12.6/bin:$PATH PYTHONPATH=$OMK OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
         TOKENIZERS_PARALLELISM=false WANDB_MODE=offline OMK_QAD_GRID_KERNEL=1)  # r15s16 CUDA kernel (bit-exact)
case $RC in c1) LAY=$W/layout/layout_ptq1.pt;; c2) LAY=$W/layout/layout_c2.pt;; *) echo "recipe c1|c2"; exit 2;; esac
# owner 2026-12-21 23:05 CET: a SHORT run (~800 steps) at lr <= 1e-5, once the r15s16 CUDA kernel is in (it is:
# OMK_QAD_GRID_KERNEL=1 in GPU_ENV, bit-exact with the torch path). STEPS / LR override (the lr schedule follows STEPS).
STEPS=${STEPS:-800}; LR=${LR:-1e-5}
TAG=${TAG:-$RC}
SEED=$W/seeds/r15s16_$RC; RUN=$W/runs/r15s16_$TAG; LOG=$W/logs/train_r15s16_$TAG.log
[ -d "$SEED" ] && [ -s "$LAY" ] || { echo "no seed $SEED or layout $LAY (run recipe_seeds.sh first)"; exit 1; }
ARGS=(--phase train --mode qad --model "$W/models/Qwen3.5-4B" --layout "$LAY" --cache "$W/cache" --device cuda:0
      --llama-cpp "$LC" --lr "$LR" --loss kl --steps "$STEPS" --warmup 50 --eval-every 200 --save-every 100
      --snapshot-every 200 --snapshot-keep 0 --ternary-method top:86 --guard-ratio 3.0 --guard-patience 3
      --guard-every 25 --seed 0 --init-latents "$SEED" --grid-table r15s16
      --train-classes attention,dense_mlp,linear_attn,other,small_proj,vectors --train-norms yes
      --bs 8 --accum 1 --state-dtype fp32)
claim(){  # perf|no-perf why ttl; a wait that ends without the GPU (bumped / postponed by another session) re-queues
  local out n=0 bk
  until out=$(timeout 43200 claude-hooks-res wait solidpc/gpu0:exclusive -r "$2" --ttl "$3" "--$1" 2>&1); do
    n=$((n + 1)); [ $n -ge 20 ] && { echo "claim failed: $(echo "$out" | tail -1)"; exit 1; }
    bk=$(echo "$out" | grep -oE 'claim [0-9a-f]{12}' | tail -1 | cut -d' ' -f2)
    [ -n "$bk" ] && claude-hooks-res release --claim "$bk" > /dev/null 2>&1
    echo "claim wait ended without the GPU ($(echo "$out" | tail -1)); re-queue $n"; sleep 30
  done
  CID=$(echo "$out" | grep -oE '[0-9a-f]{12}' | head -1); trap 'claude-hooks-res release "$CID" > /dev/null 2>&1' EXIT
  echo "claim $CID"
}
case $MODE in
  preflight)
    claim no-perf "bm-934 r15s16 $RC QAD preflight (5 steps)" 1h
    mkdir -p "$W/preflight"; o=$W/preflight/r15s16_$TAG
    env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train "${ARGS[@]}" --stop-at 5 --out "$o" > "$o.log" 2>&1 < /dev/null
    echo "rc $? log $o.log"; grep -a -E "^TRAINABLE|^step [0-9]|^EVAL|Error|SEED_FAIL|FREEZE_FAIL" "$o.log" | cut -c1-400 ;;
  train)
    claim no-perf "bm-934 r15s16 $TAG 4B QAD rerun ($STEPS steps, lr $LR; LOW PRIORITY: drains on request)" 24h
    env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train "${ARGS[@]}" --out "$RUN" >> "$LOG" 2>&1 < /dev/null
    echo "rc $? log $LOG" ;;
  drain) "$PY" -m omk_qad.runctl drain "$RUN" 2>/dev/null || echo drain > "$RUN/stage1/control"; echo "drain requested" ;;
  select)
    sel=$("$EPY" -I "$D/select_ckpt.py" "$RUN/stage1" | tee "$RUN/select.txt" | grep '^SELECT') || { echo "select failed"; exit 1; }
    tag=$(echo "$sel" | awk '{print $2}'); step=$(echo "$sel" | awk '{print $4}')
    src=(--load "$RUN/stage1/$(printf 'ckpt_step%07d.pt' "$step")"); [ "$tag" = init ] && src=(--init-latents "$SEED")
    claim no-perf "bm-934 r15s16 $TAG export of $tag" 2h
    hf=$W/export/r15s16_${TAG}_${tag}_hf; g=$W/gguf/Qwen3.5-4B-r15s16-$TAG-$tag-F16.gguf
    env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train --phase export --mode qad --model "$W/models/Qwen3.5-4B" \
      --layout "$LAY" --cache "$W/cache" --device cuda:0 --llama-cpp "$LC" --ternary-method top:86 --grid-table r15s16 \
      "${src[@]}" --out-hf "$hf.partial" --out-hf-dtype fp32 --out "$RUN" >> "$LOG.export" 2>&1 || { echo "export failed"; exit 1; }
    rm -rf "$hf"; mv "$hf.partial" "$hf"
    nice -n 10 "$EPY" "$LC/convert_hf_to_gguf.py" "$hf" --outtype f16 --outfile "$g.partial" >> "$LOG.export" 2>&1 && mv "$g.partial" "$g"
    claude-hooks-res release "$CID" > /dev/null 2>&1; trap - EXIT
    claim perf "bm-934 r15s16 $TAG llama KLD of $tag" 1h
    bash "$D/kld_compare.sh" "r15s16-$TAG-$tag-F16" ;;
  *) echo "mode preflight|train|drain|select"; exit 2 ;;
esac
