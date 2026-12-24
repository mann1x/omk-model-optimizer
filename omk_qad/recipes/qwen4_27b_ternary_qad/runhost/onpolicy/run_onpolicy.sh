#!/bin/bash
# bm-926 on-policy KL check on bs2 GPU0: stub from the LCB generations of bf16 / ptq1_0 / ours_iq2xxs -> Q8_0 teacher
# top-k (omk_qad.gguf_reteach) -> per-position KL of the PTQ1_0 and IQ2_XXS GGUFs (score_positions.py, opencoti c14-r32
# llama_topk) -> family_table by generator. Lines OPK_* in $D/onpolicy.log.
set -uo pipefail
D=/mnt/sdc/ml/qwen4/evals/onpolicy; K=/mnt/sdc/ml/qwen4/ternary_v2/kl_by_class; R=/mnt/sdc/ml/qwen4/evals/results
OMK=/mnt/sdc/omk-model-optimizer/code/omk-18ae7d41b; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
BIN=/mnt/sdc/omk-model-optimizer/opencoti_c14r32_cuda/llama_topk; TEACHER=/mnt/sdc/ml/qwen4/gguf_27b/Qwen4-27B-A3B-Coder-Q8_0.gguf
G=${GPU:-0}; mkdir -p $D/parts $D/pos $D/log
export PYTHONPATH=$OMK TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 CUDA_DEVICE_ORDER=PCI_BUS_ID
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $D/onpolicy.log; }
s() { echo "$R/$1/$2/lcb_v6_mix_100/$1/lcb_result.samples.jsonl"; }
say "OPK_START"
[ -s $D/stub.pt ] || $PY $D/build_onpolicy_stub.py $D/stub.pt bf16=$(s bf16 lcb_v6_mix_100) ptq1_0=$(s ptq1_0 lcb_v6_mix_100_cap65536) ours_iq2xxs=$(s ours_iq2xxs lcb_v6_mix_100_cap65536) > $D/log/stub.log 2>&1 \
  || { say "OPK_FAIL stub $(tail -2 $D/log/stub.log)"; exit 1; }
say "OPK_STUB $(grep STUB $D/log/stub.log | cut -c1-200)"
if [ ! -s $D/teacher.pt ]; then
  ( cd $OMK && CUDA_VISIBLE_DEVICES=$G nice -n 5 taskset -c 0-15 $PY -W ignore -m omk_qad.gguf_reteach --gguf $TEACHER --eval $D/stub.pt \
      --out $D/teacher.pt --parts $D/parts/teacher --bin $BIN --n-vocab 248320 --topk 256 --device cuda:0 --ngl 999 --threads 16 ) > $D/log/teacher.log 2>&1 \
    && [ -s $D/teacher.pt ] || { say "OPK_FAIL teacher $(tail -2 $D/log/teacher.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
fi
say "OPK_TEACHER_DONE"
for spec in ptq1_0=/mnt/sdc/ml/qwen4/ternary_v2/export_run8/pub/Qwen4-27B-A3B-Coder-Ternary-PTQ1_0.gguf ours_iq2xxs=/mnt/sdc/ml/qwen4/gguf_27b/Qwen4-27B-A3B-Coder-IQ2_XXS.gguf; do
  n=${spec%%=*}; f=${spec#*=}; o=$D/pos/$n.pos.npz
  [ -s $o ] || CUDA_VISIBLE_DEVICES=$G nice -n 5 taskset -c 0-15 $PY -W ignore $K/score_positions.py --gguf $f --eval $D/teacher.pt --bin $BIN \
      --topk 256 --n-vocab 248320 --device cuda:0 --ngl 999 --threads 16 --parts $D/parts/$n --out $o > $D/log/$n.log 2>&1 \
    || { say "OPK_FAIL score $n $(tail -2 $D/log/$n.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
  say "OPK_SCORED $n $(grep SCOREPOS_DONE $D/log/$n.log | cut -d' ' -f3- | cut -c1-160)"
done
$PY -I $D/analyze.py $D/stub.pt.meta.json ptq1_0=$D/pos/ptq1_0.pos.npz ours_iq2xxs=$D/pos/ours_iq2xxs.pos.npz > $D/family.txt 2>&1
say "OPK_DONE $D/family.txt"
