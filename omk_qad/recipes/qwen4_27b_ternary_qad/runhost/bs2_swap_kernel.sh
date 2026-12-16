#!/bin/bash
# bm-930: switch the running training (bm-926 run1) to the ternary serve kernels (omk_qad.tern_cuda) at a step.
#   SRC=<omk-model-optimizer tree with the kernels> AT=<step> [VERIFY=12000] [SNAPSHOT_KEEP=4] bs2_swap_kernel.sh
# Waits for step AT in the train log, drains (the run pauses after step AT+1: with AT = an eval step - 2 the resumed
# process computes the eval step, so the eval already runs on the kernels), installs the files into the training tree
# (the files they replace are kept beside them as <file>.<TAG>), builds the extension and resumes with
# OMK_QAD_TERNARY_KERNEL_VERIFY=$VERIFY: the first kernel calls of both ranks are compared with the torch path bit for
# bit on the run's own weights (a difference raises). If the resumed run fails before a new step, it is resumed ONCE
# with OMK_QAD_TERNARY_KERNEL=0 (the torch path it ran before).
# Markers in $T/swap_kernel.log: SWAP_ARMED / SWAP_DRAIN / SWAP_DRAINED / SWAP_INSTALLED / SWAP_BUILT / SWAP_TRAIN /
# SWAP_VERIFIED / SWAP_STEP / SWAP_FALLBACK / SWAP_ABORT.
set -uo pipefail
SRC=${SRC:?tree with the kernels}; AT=${AT:?step}; VERIFY=${VERIFY:-12000}; KEEP=${SNAPSHOT_KEEP:-4}
T=/mnt/sdc/ml/qwen4/ternary_v1; OMK=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad
RUN=$OMK/omk_qad/recipes/qwen4_27b_ternary_qad; TLOG=$T/run1.train.log; DLOG=$T/run1.driver.log
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
FILES="omk_qad/fakequant.py omk_qad/tern_cuda.py omk_qad/kernels/tern.cu omk_qad/kernels/tern.cpp omk_qad/kernels/tern_launch.h"
export TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HOME=/mnt/sdc/envs/hf_home
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $T/swap_kernel.log; }
steps() { tr '\r' '\n' < $TLOG | grep -a "^step " | tail -n 1 | awk '{print $2 + 0}'; }
gpus_free() { for g in 0 1; do u=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${u:-99999}" -lt 2000 ] || return 1; done; }
launch() { ( env SNAPSHOT_KEEP=$KEEP "$@" setsid nohup bash $RUN/runhost/bs2_train.sh > /dev/null 2>&1 < /dev/null & ) > /dev/null 2>&1; }
# watch STEP0 FAILS0 MINUTES: 0 = a step after STEP0 was logged, 1 = a new Q4TERN_FAIL in the driver log, 2 = neither
training() { ps -eo args | awk '/[o]mk_qad.train/{f=1} END{exit !f}'; }  # awk reads to the end: no SIGPIPE to ps
watch() { local i=0 f0=$2
  while [ $i -lt $(( $3 * 6 )) ]; do
    [ "$(steps)" -gt "$1" ] && return 0
    [ "$(grep -a -c Q4TERN_FAIL $DLOG)" -gt "$f0" ] && return 1
    i=$((i + 1)); sleep 10; done; return 2; }

for f in $FILES; do [ -s $SRC/$f ] || { say "SWAP_ABORT no $SRC/$f"; exit 1; }; done
cmp -s $SRC/omk_qad/ternary.py $OMK/omk_qad/ternary.py || { say "SWAP_ABORT ternary.py of $SRC is not the training tree's"; exit 1; }
TAG=${TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
if [ -n "${CHECK:-}" ]; then  # preflight: what the chain would see, nothing is changed
  training && tr=yes || tr=no; gpus_free && gf=yes || gf=no
  ( cd $SRC && timeout 600 $PY -W ignore -c "from omk_qad import tern_cuda; tern_cuda._ext(); print('built')" ) > $T/swap_build.out 2>&1
  say "SWAP_CHECK step $(steps) at $AT trainer $tr gpus_free $gf drained $(grep -a -c Q4TERN_DRAINED $DLOG) fails $(grep -a -c Q4TERN_FAIL $DLOG) build: $(tail -n 1 $T/swap_build.out | cut -c1-80) src $(cat $SRC/COMMIT 2>/dev/null) tree $(cat $OMK/COMMIT)"
  exit 0
fi
say "SWAP_ARMED at step $AT src $SRC verify $VERIFY keep $KEEP now step $(steps) tree $(cat $OMK/COMMIT)"
n=0; while [ "$(steps)" -lt "$AT" ]; do
  n=$((n + 1)); [ $n -gt 2880 ] && { say "SWAP_ABORT step $AT not reached in 8 h (step $(steps))"; exit 1; }
  training || { say "SWAP_ABORT no trainer is running (step $(steps))"; exit 1; }
  sleep 10; done
d0=$(grep -a -c Q4TERN_DRAINED $DLOG)
say "SWAP_DRAIN requested at step $(steps)"
timeout 1800 bash $RUN/run.sh drain > $T/swap_drain.out 2>&1; say "SWAP_DRAIN rc $? $(tail -n 1 $T/swap_drain.out | cut -c1-200)"
n=0; until [ "$(grep -a -c Q4TERN_DRAINED $DLOG)" -gt "$d0" ] && gpus_free; do
  n=$((n + 1)); [ $n -gt 360 ] && { say "SWAP_ABORT not drained / GPUs not free 30 min after the request"; exit 1; }; sleep 5; done
S0=$(steps); say "SWAP_DRAINED at step $S0"
for f in $FILES; do
  [ -e $OMK/$f ] && cp -p $OMK/$f $OMK/$f.$TAG          # the file this run used until now
  cp $SRC/$f $OMK/$f.new && mv $OMK/$f.new $OMK/$f
done
echo "$(cat $OMK/COMMIT) + ternary serve kernels @$(cat $SRC/COMMIT 2>/dev/null || echo "$SRC")" > $OMK/COMMIT.new && mv $OMK/COMMIT.new $OMK/COMMIT
say "SWAP_INSTALLED $(cd $OMK && md5sum $FILES | awk '{printf "%s=%s ", $2, substr($1,1,8)}') previous files *.$TAG"
if ( cd $OMK && timeout 600 $PY -W ignore -c "from omk_qad import tern_cuda; tern_cuda._ext(); print('built')" ) > $T/swap_build.out 2>&1; then
  say "SWAP_BUILT $(tail -n 1 $T/swap_build.out | cut -c1-120)"; ENVV="OMK_QAD_TERNARY_KERNEL_VERIFY=$VERIFY"
else
  say "SWAP_FALLBACK the extension does not build ($(tail -n 2 $T/swap_build.out | tr '\n' ' ' | cut -c1-240)): torch path"
  ENVV="OMK_QAD_TERNARY_KERNEL=0"
fi
f0=$(grep -a -c Q4TERN_FAIL $DLOG); v0=$(grep -a -c TERN_KERNEL_VERIFIED $TLOG)
launch $ENVV; sleep 20; say "SWAP_TRAIN $ENVV: $(tail -n 1 $DLOG | cut -c1-200)"
watch "$S0" "$f0" 40; rc=$?
if [ $rc != 0 ] && [ "$ENVV" != "OMK_QAD_TERNARY_KERNEL=0" ]; then
  say "SWAP_FALLBACK rc $rc: $(grep -a "ternary kernel\|Error\|rror:" $TLOG | tail -n 2 | tr '\n' ' ' | cut -c1-400)"
  if [ $rc = 2 ]; then say "SWAP_ABORT no step and no failure in 40 min: left as it is"; exit 1; fi
  n=0; until gpus_free; do n=$((n + 1)); [ $n -gt 120 ] && { say "SWAP_ABORT GPUs not free after the failure"; exit 1; }; sleep 5; done
  f0=$(grep -a -c Q4TERN_FAIL $DLOG); ENVV="OMK_QAD_TERNARY_KERNEL=0"
  launch $ENVV; sleep 20; say "SWAP_TRAIN $ENVV: $(tail -n 1 $DLOG | cut -c1-200)"
  watch "$S0" "$f0" 40; rc=$?
fi
[ $rc = 0 ] || { say "SWAP_ABORT rc $rc with $ENVV: $(tail -n 2 $TLOG | tr '\r\n' '  ' | cut -c1-300)"; exit 1; }
say "SWAP_VERIFIED $(( $(grep -a -c TERN_KERNEL_VERIFIED $TLOG) - v0 )) rank line(s): $(grep -a TERN_KERNEL_VERIFIED $TLOG | tail -n 1 | cut -c1-160)"
say "SWAP_STEP $ENVV: $(tr '\r' '\n' < $TLOG | grep -a "^step " | tail -n 1 | cut -c1-90)"
