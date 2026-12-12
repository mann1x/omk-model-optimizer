#!/bin/bash
# v6tern_bonsai_freeze_long.sh -- bm-905 LONG attention-only run (owner 2026-12-08 22:02 CET "launch the long attention-only run"): the freeze smoke
# recipe unchanged (Efp + delta, attention+linear_attn trainable), full 6537-step schedule (no --stop-at), eval every 200. Smoke result:
# init 0.0859, step50 0.0836, step100 0.0835 (all-trainable lost: 0.0890). Snapshots every 100, keep 2 (62 GB each; disk can not hold 4).
# v6tern_bonsai_freeze_smoke.sh -- bm-905 FREEZE smoke (owner 15:10 CET "recovery to ternary the delta only? the attention and linear
# attention? use bonsai2 for the rest"): --train-classes ${TRAIN_CLASSES:-attention,linear_attn} (+ --train-norms ${TRAIN_NORMS:-no}); every other
# latent / fp param stays at its seed (Bonsai trits x d [+ ALPHA delta], FP=1: Bonsai's fp params), payloads encoded once, frozen ternary
# storage on the CPU. MTP keeps --mtp train (trainable). ALPHA=0 (default here) = no delta, BASE not needed. Out bonsai_freeze_smoke_a<A>[_fp].
# Derived from the DELTA-SEED smoke (init = Bonsai trits x d + ALPHA * fold(W_v6 - W_qwen38); ALPHA default 1.0,
# BASE = the stock Qwen3.8-27B dir; FP=1 adds --init-fp-from-gguf; out bonsai_delta_smoke_a<ALPHA>[_fp]). Derived from v6tern_bonsai_smoke.sh: 200-step smoke of the ternary QAD whose step-0 student is Ternary-Bonsai-2-27B (--init-from-gguf),
# trained toward the v6 BF16 teacher on the on-policy cache with run A's hyperparameters unchanged (lr 1e-5 / fp-lr 1e-5, warmup 100,
# min-lr 1e-7 over the 6537-step schedule, KL, beta1 0, clip 1, anchor-as-teacher, MTP train 0.3, fp16 latents, refresh 4). Differences
# to run A: layout_pq2_bonsai.pt (Bonsai's sign table), init = Bonsai's trits x d, ternary scales UNWEIGHTED (the folded imatrix of run A
# is in the seeded basis and is refused), eval every 50, stop at 200. Compare with run A's evals (step 200: 0.4926 / 0.7734) and the
# step-0 export (v6tern_bonsai_step0.sh, run it first). GPU: ${GPU:-1}; CLAIM IT FIRST (claude-hooks-res acquire bs2/gpu<N>, --no-perf).
# LAYOUT (default E-v6 = layout_pq2_bonsai_v2.pt, v6 Q2_K embedding; the coordinator picks the arm after the step-0 numbers; v2 = gdn_v_grouped fix;
# E-bonsai = layout_pq2_bonsai_embd_v2.pt; the pre-fix layouts are refused by the prism KV census): --export-only follows the layout (embedding ternary -> '' so it trains as a ternary latent,
# else 'embedding'). OUTD / WNAME default per arm (bonsai_smoke[_embd], v6tern_bonsai_smoke[_embd]).
# Drain: echo drain > <OUTD>/stage1/control. Lines VFZ_* in runs/v6_ternary/<basename OUTD>.driver.log.
set -uo pipefail
T=/mnt/sdc/omk-model-optimizer/runs/v6_ternary; Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; GPU=${GPU:-0}; ALPHA=${ALPHA:-0}; TRAIN_CLASSES=${TRAIN_CLASSES:-attention,linear_attn}; TRAIN_NORMS=${TRAIN_NORMS:-no}; FP=${FP:-0}; FPF=""; FPS=""; [ "$FP" = 1 ] && { FPF=--init-fp-from-gguf; FPS=_fp; }; BASE=${BASE:-/mnt/sdc/ml/models/Qwen3.8-27B}
OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6bfrz2;  # resume needs omk 9f278e331 (re-seeds the frozen Bonsai fp params)
 PY=/srv/ml/envs/envs/omk-modelopt/bin/python
BONSAI=/mnt/sdc/opencoti-models/bonsai2/Ternary-Bonsai-2-27B-PQ2_0.gguf; LAY=${LAYOUT:-$T/layout_pq2_bonsai_v2.pt}; IMD=$T/bonsai_imatrix; CACHE=$Q/cache
EMBD=$(PYTHONPATH=$OMK $PY -c "import sys,torch;print(torch.load(sys.argv[1],weights_only=False)['targets']['token_embd.weight']['type'])" $LAY) || { echo "bad layout $LAY"; exit 1; }
case $EMBD in PQ2_0|PTQ1_0) XONLY=""; SFX=_embd;; *) XONLY=embedding; SFX="";; esac
OUTD=${OUTD:-$T/bonsai_freeze_long${SFX}_a$ALPHA$FPS}; WNAME=${WNAME:-v6tern_bonsai_freeze_long${SFX}_a$ALPHA$FPS}; TLOG=$T/$(basename $OUTD).train.log; LOG=$T/$(basename $OUTD).driver.log
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
say(){ echo "[vfz $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
fail(){ say "VFZ_FAIL $*"; exit 1; }
[ -n "${WANDB_API_KEY:-}" ] || export WANDB_API_KEY="$(grep -oE 'WANDB_API_KEY=[^ ;]+' /root/.bashrc | tail -1 | cut -d= -f2- | tr -d "\"'")"
DELTA=""; [ "$ALPHA" != 0 ] && DELTA="--init-delta-base $BASE --init-delta-alpha $ALPHA"
[ -z "$DELTA" ] || [ -s $BASE/config.json ] || fail "ALPHA=$ALPHA needs the base at $BASE"
for f in $BONSAI $LAY $Q/kfac/imatrix_combined.gguf $CACHE/eval.pt; do [ -s $f ] || fail "missing $f"; done
mkdir -p $IMD; [ -e $IMD/imatrix_combined.gguf ] || ln -s $Q/kfac/imatrix_combined.gguf $IMD/imatrix_combined.gguf
[ -e $IMD/imatrix.folded.pt ] && fail "$IMD/imatrix.folded.pt exists: must be absent or computed under the Bonsai signs"
NSEQ=$(python3 -c "import json;print(json.load(open('$CACHE/cache.json'))['n_seq'])"); [ "$NSEQ" = 6537 ] || fail "cache n_seq $NSEQ"
used=$(nvidia-smi --id=$GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU$GPU not free ($used MiB)"
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -ge 220 ] || fail "only ${free}G free on /mnt/sdc (2 snapshots + last ~186G)"
say "VFZ_START gpu $GPU free ${free}G layout $(basename $LAY) $(sha256sum $LAY | cut -c1-12) token_embd $EMBD export-only '$XONLY' out $OUTD code $(cat $OMK/GIT_REV)"
cd $OMK && taskset -c 16-31 $PY -m omk_qad.train --phase train --mode qad --model /mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6 --layout $LAY \
  --cache $CACHE --data-order cache --device cuda:0 --llama-cpp /mnt/sdc/ml/llama.cpp-b12386 --imatrix $IMD/imatrix_combined.gguf \
  --imatrix-convention msq --ternary-method top:86 --seq 16384 --n-seq $NSEQ --topk 64 --bs 1 --accum 1 --cache-epochs 1 --steps 6537 \
  --lr 1e-5 --fp-lr 1e-5 --min-lr 1e-7 --warmup 100 --beta1 0 --beta2 0.999 --clip 1.0 --loss kl --anchor-as-teacher --mtp train \
  --mtp-weight 0.3 --latent-dtype fp16 --export-only "$XONLY" --refresh 4 --ggml-refresh 4 --eval-every 200 --save-every 200 \
  --snapshot-every 100 --snapshot-keep 2 --log-every 1 --wandb-project omk-qad-v6-ternary-onpolicy --wandb-name $WNAME \
  --init-from-gguf $BONSAI $DELTA $FPF --train-classes $TRAIN_CLASSES --train-norms $TRAIN_NORMS --out $OUTD >> $TLOG 2>&1 < /dev/null || fail "trainer rc $?: $(tail -3 $TLOG | tr '\n' ' ' | cut -c1-300)"
say "VFZ_TRAINABLE $(grep -ao 'TRAINABLE .*' $TLOG | tail -1 | cut -c1-900)"
say "VFZ_SEED $(grep -ao 'SEED_TERNARY_GGUF.*' $TLOG | tail -1 | cut -c1-400)"
say "VFZ_EVALS $(grep -a '^EVAL ' $TLOG | python3 -c "
import json,sys
for l in sys.stdin:
    d=json.loads(l[5:]); print('%s %.4f/%.4f' % (d.get('tag', d.get('step')), d['klk'], d['top1']), end=' | ')")"
say "VFZ_PEAK $(grep -aoE "peak[^,;]*[0-9.]+ ?GiB" $TLOG | tail -1) (plain Bonsai smoke: 85.2 GiB)"
say "VFZ_DONE (run A: init 6.461/0.111, step200 0.4926/0.7734)"
