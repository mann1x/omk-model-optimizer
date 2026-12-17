#!/bin/bash
# bm-926 (owner 2026-12-17: "Export the ternary and test with the protected recipe there too"): what follows the end of
# run1 on bs2, unattended. Waits for Q4TERN_DONE and free GPUs, then
#   exports of final.pt on CPU, one after the other:  $X/Qwen4-27B-A3B-Coder-Ternary-PTQ1_0.gguf, ...-PQ2_0.gguf
#   evals of final.pt on the cache's 316 eval windows (run.sh evalckpt), two at a time, one per GPU:
#     A_plain       the student as trained (must reproduce the run's final EVAL)
#     B_always      attention, linear attention, shared experts, embedding and head at full precision, as trained
#     C_always_t    the same classes with the BF16 model's weights
#     E_always_mtp  B with the draft head too
#     F_plain_dense A with the dense n-gram table (the table's own cost)
#     D_best_dense  the better of B / C with the dense n-gram table
#   OMK=<omk-model-optimizer tree with --eval-ckpt> bs2_after_train.sh
# Markers AT_* in $T/after_train.log. Drain: touch $T/after_train.drain (no new step starts; a running eval or export
# finishes). Resume: run again (a finished eval has its eval_ckpt.json, a finished export its .export.json).
set -uo pipefail
OMK=${OMK:?tree}; T=${T:-/mnt/sdc/ml/qwen4/ternary_v1}; R=${R:-$OMK/omk_qad/recipes/qwen4_27b_ternary_qad/run.sh}
CK=${CK:-$T/run1/stage1/final.pt}; X=$T/export; E=$T/evalckpt; N=Qwen4-27B-A3B-Coder-Ternary; mkdir -p $X $E
ALWAYS=attention,linear_attn,shared_experts,embedding,lm_head
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $T/after_train.log; }
drained() { [ -e $T/after_train.drain ] && { say "AT_DRAINED before $1"; exit 0; }; return 0; }
say "AT_ARMED omk $(cat $OMK/COMMIT 2> /dev/null) ckpt $CK"
n=0; while :; do  # no pipe in a condition: under pipefail `tail | grep -q` fails when grep leaves first
  last=$(tail -n 1 $T/run1.driver.log)
  case $last in
    *Q4TERN_DONE*) break ;;
    *Q4TERN_FAIL*|*Q4TERN_DRAINED*) say "AT_ABORT the run did not finish: ${last:0:160}"; exit 1 ;;
  esac
  n=$((n + 1)); [ $n -gt 1440 ] && { say "AT_ABORT no Q4TERN_DONE within 24 h"; exit 1; }; drained wait; sleep ${POLL:-60}; done
[ -s $CK ] || { say "AT_ABORT no $CK"; exit 1; }
n=0; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)" -lt 2000 ]; do
  n=$((n + 1)); [ $n -gt 120 ] && { say "AT_ABORT GPUs not free 10 min after the end"; exit 1; }; sleep 5; done
say "AT_START $(tail -n 1 $T/run1.driver.log | cut -c1-120) | $(grep -a '^EVAL ' $T/run1.train.log | tail -n 1 | cut -c1-140)"
klk() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['result']['klk'])" $E/$1/stage1/eval_ckpt.json 2> /dev/null; }
ev() {  # NAME GPU PROTECT [TABLE]
  [ -s $E/$1/stage1/eval_ckpt.json ] || OMK=$OMK EVAL_GPU=$2 EVAL_TABLE=${4:-} bash $R evalckpt $CK $1 "$3"
  say "AT_EVAL $1 gpu $2 protect [$3] table ${4:-ternary}: $(grep -a 'EVAL_CKPT' $E/$1.log 2> /dev/null | tail -n 1 | cut -c1-200) $(tail -n 1 $E/$1.log 2> /dev/null | grep -a -v EVAL_CKPT | cut -c1-200)"
}
( for q in PTQ1_0 PQ2_0; do
    [ -e $T/after_train.drain ] && break
    [ -s $X/$N-$q.export.json ] || bash $R export $CK $X/$N-$q.gguf $q > $X/$N-$q.log 2>&1
    say "AT_EXPORT $q rc $? $(ls -la $X/$N-$q.gguf 2> /dev/null | awk '{print $5}') B $(grep -a -o '"verify_failures": [^,]*' $X/$N-$q.log | tail -n 1)"
  done ) &
xp=$!
pair() { ev "$1" 0 "$2" "${3:-}" & local a=$!; ev "$4" 1 "$5" "${6:-}" & wait $a $!; }  # one eval per GPU, both awaited
TEACHER="${ALWAYS//,/=teacher,}=teacher"
drained A; pair A_plain "" "" B_always "$ALWAYS" ""
drained C; pair C_always_t "$TEACHER" "" E_always_mtp "$ALWAYS,mtp" ""
b=$(klk B_always); c=$(klk C_always_t); best="$ALWAYS"
[ -n "$b" ] && [ -n "$c" ] && [ "$(python3 -c "print(int($c < $b))")" = 1 ] && best=$TEACHER
drained D; pair F_plain_dense "" host D_best_dense "$best" host
say "AT_EVALS_DONE A $(klk A_plain) B $(klk B_always) C $(klk C_always_t) E $(klk E_always_mtp) F $(klk F_plain_dense) D $(klk D_best_dense) (klk; D = [$best] + dense table)"
wait $xp
say "AT_DONE"
