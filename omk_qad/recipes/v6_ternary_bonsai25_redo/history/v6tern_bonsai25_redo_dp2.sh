#!/bin/bash
# v6tern_bonsai25_redo_dp2.sh -- bm-905 ternary REDO on BOTH bs2 GPUs (DDP, --dp 2 = one-process --accum 2, CPU bit-identity
# tested; resumes the one-GPU run's checkpoints: rows cursor from the checkpoint's own bs x accum, --allow-change accum dp).
# Code omk-dp1 = branch qad-dp-2gpu b97954cde (9f278e331 lineage + --dp + --init-mtp-from-gguf + rank-independent fingerprint). Resume = rerun THIS script.
# Original header (v6tern_bonsai25_redo.sh) follows:
# bm-905 ternary REDO (owner 2026-12-11: 12:15 full redo, 12:40 same data ~3270 steps eff. batch 2 + keep the
# long run's LR, 13:25 init = Ternary Bonsai 2.5, 14:59 "go with A0", 15:41 "yes start it" = one GPU with --accum 2 now, resume onto
# 2 GPUs (DDP W=2, bit-equivalent to --accum 2) once the DDP branch is reviewed).
# = v6tern_bonsai_freeze_long.sh (the 6537-step long run) with ONLY these changes:
#   init  : Bonsai 2.5 PQ2_0 (--init-from-gguf + --init-fp-from-gguf), layout_pq2_bonsai25_embd_gatef32.pt (2.5 ternary token_embd,
#           ssm_alpha/beta F32 fp params = what 2.5 ships), NO v6 delta (A0: step-0 export 0.08448/0.91309 = 2.5's own 0.08451/0.91308)
#   batch : --accum 2, --steps 3268 (= 6536 of the cache's 6537 rows, same order); warmup 50 / eval 100 / save 100 / snapshot 50 updates
#           = the same rows as the long run's 100 / 200 / 200 / 100; LR 1e-5 / fp-lr 1e-5 / min-lr 1e-7 unchanged
#   code  : omk-v6bfrz4 = omk-v6bfrz3 (9f278e331 + stamp_file_type fallback, the code of the A0 step-0 check) + --init-mtp-from-gguf
#   MTP   : (owner 16:27 "Restart with 2.5 head") the MTP head starts from PrismML 2.5's own head (Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf,
#           Q4_0 dequantized, norms +1 inverted): step-0 klk_mtp 0.4215 / top1_mtp 0.8132 vs 0.7127 / 0.7409 for the v6 BF16 head
# Unchanged: attention + linear_attn trainable, MTP train 0.3, KL to the v6 BF16
# teacher on the v6_qad_onpolicy cache, top:86, fp16 latents, refresh 4, beta1 0, clip 1, anchor-as-teacher, norms frozen.
# Drain: echo drain > $OUTD/stage1/control (or runs/v6_onpolicy/ops_drain.sh: registered in runs/v6_qad_onpolicy/active.json).
# Resume = rerun this script (omk_qad resumes from last.pt / the newest snapshot). Lines VB25R_* in runs/v6_ternary/bonsai25_redo.driver.log.
set -uo pipefail
T=/mnt/sdc/omk-model-optimizer/runs/v6_ternary; Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; GPU=${GPU:-0}
OMK=/mnt/sdc/omk-model-optimizer/code/omk-dp1; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
B25=/mnt/sdc/opencoti-models/bonsai2.5/Ternary-Bonsai-2.5-27B-PQ2_0.gguf; MTPG=/mnt/sdc/opencoti-models/bonsai2.5/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf; LAY=$T/layout_pq2_bonsai25_embd_gatef32.pt; IMD=$T/bonsai_imatrix; CACHE=$Q/cache
OUTD=$T/bonsai25_redo; WNAME=v6tern_bonsai25_redo_accum2_mtp25; TLOG=$T/bonsai25_redo.train.log; LOG=$T/bonsai25_redo.driver.log
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
say(){ echo "[vb25r $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
fail(){ say "VB25R_FAIL $*"; exit 1; }
[ -n "${WANDB_API_KEY:-}" ] || export WANDB_API_KEY="$(grep -oE 'WANDB_API_KEY=[^ ;]+' /root/.bashrc | tail -1 | cut -d= -f2- | tr -d "\"'")"
for f in $B25 $MTPG $LAY $IMD/imatrix_combined.gguf $CACHE/eval.pt; do [ -s $f ] || fail "missing $f"; done
[ "$(sha256sum $LAY | cut -c1-12)" = a899b690cb4d ] || fail "layout sha changed"
grep -q b97954cde $OMK/GIT_REV || fail "code rev $(head -1 $OMK/GIT_REV)"
[ -e $IMD/imatrix.folded.pt ] && fail "$IMD/imatrix.folded.pt exists: must be absent or computed under the Bonsai signs"
NSEQ=$(python3 -c "import json;print(json.load(open('$CACHE/cache.json'))['n_seq'])"); [ "$NSEQ" = 6537 ] || fail "cache n_seq $NSEQ"
for g in 0 1; do used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU$g not free ($used MiB)"; done
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -ge 220 ] || fail "only ${free}G free on /mnt/sdc (2 snapshots + last ~186G)"
mkdir -p $OUTD/stage1
python3 - "$OUTD" <<'PY'
import json,sys
o=sys.argv[1]
json.dump({"stage":"bm905-redo","control":o+"/stage1/control","state":o+"/stage1/state.json",
           "relaunch":"bash /mnt/sdc/omk-model-optimizer/runs/v6_ternary/v6tern_bonsai25_redo_dp2.sh",
           "log":"/mnt/sdc/omk-model-optimizer/runs/v6_ternary/bonsai25_redo.train.log"},
          open("/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/active.json.new","w"))
PY
mv /mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/active.json.new /mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/active.json
say "VB25R_START dp2 gpus 0,1 free ${free}G layout $(basename $LAY) a899b690cb4d init $(basename $B25) dp 2 (= accum 2) steps 3268 mtp $(basename $MTPG) out $OUTD code $(head -1 $OMK/GIT_REV)"
cd $OMK && $PY -m omk_qad.train --phase train --mode qad --model /mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6 --layout $LAY \
  --cache $CACHE --data-order cache --device cuda:0 --llama-cpp /mnt/sdc/ml/llama.cpp-b12386 --imatrix $IMD/imatrix_combined.gguf \
  --imatrix-convention msq --ternary-method top:86 --seq 16384 --n-seq $NSEQ --topk 64 --bs 1 --dp 2 --cache-epochs 1 --steps 3268 \
  --lr 1e-5 --fp-lr 1e-5 --min-lr 1e-7 --warmup 50 --beta1 0 --beta2 0.999 --clip 1.0 --loss kl --anchor-as-teacher --mtp train \
  --mtp-weight 0.3 --latent-dtype fp16 --export-only "" --refresh 4 --ggml-refresh 4 --eval-every 100 --save-every 100 \
  --snapshot-every 50 --snapshot-keep 2 --log-every 1 --wandb-project omk-qad-v6-ternary-onpolicy --wandb-name $WNAME \
  --init-from-gguf $B25 --init-fp-from-gguf --init-mtp-from-gguf $MTPG --train-classes attention,linear_attn --train-norms no --allow-change accum dp --out $OUTD >> $TLOG 2>&1 < /dev/null \
  || fail "trainer rc $?: $(tail -3 $TLOG | tr '\n' ' ' | cut -c1-300)"
st=$(python3 -c "import json;print(json.load(open('$OUTD/stage1/state.json')).get('status'))" 2>/dev/null)
say "VB25R_EVALS $(grep -a '^EVAL ' $TLOG | python3 -c "
import json,sys
for l in sys.stdin:
    d=json.loads(l[5:]); print('%s %.4f/%.4f' % (d.get('tag', d.get('step')), d['klk'], d['top1']), end=' | ')")"
[ "$st" = drained ] && { say "VB25R_DRAINED (resume = rerun)"; exit 0; }
say "VB25R_DONE status $st (long run on Bonsai 2: 0.0851 -> 0.0791; 2.5 starts at 0.0845)"
