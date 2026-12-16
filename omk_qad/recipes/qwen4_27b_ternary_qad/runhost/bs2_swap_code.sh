#!/bin/bash
# bm-930: install changed code files into the running training (bm-926 run1) at a step, with a way back.
#   SRC=<omk-model-optimizer tree with the new files> AT=<step> [FILES="a b ..."] [VERIFY=N] [SNAPSHOT_KEEP=4] bs2_swap_code.sh
# Waits for step AT in the train log, drains (the run pauses after step AT+1: with AT = an eval step - 2 the resumed
# process computes the eval step), installs FILES into the training tree (the files they replace are kept beside them
# as <file>.<TAG>), imports the tree once (builds the CUDA extension) and resumes. VERIFY=N adds
# OMK_QAD_TERNARY_KERNEL_VERIFY=N: the first N ternary kernel calls of both ranks are compared with the torch path bit
# for bit on the run's own weights. If the import fails, or the resumed run fails before a new step, the previous files
# are put back and the run is resumed ONCE on them.
# Used 2026-12-16 for the ternary serve kernels (default FILES, VERIFY=12000, at step 398) and for the resume that no
# longer keeps last.pt mapped (FILES="omk_qad/train.py omk_qad/fakequant.py").
# Markers in $T/swap_code.log: SWAP_ARMED / SWAP_DRAIN / SWAP_DRAINED / SWAP_INSTALLED / SWAP_BUILT / SWAP_TRAIN /
# SWAP_VERIFIED / SWAP_MAPS / SWAP_STEP / SWAP_RESTORED / SWAP_ABORT.
set -uo pipefail
SRC=${SRC:?tree with the new files}; AT=${AT:?step}; VERIFY=${VERIFY:-0}; KEEP=${SNAPSHOT_KEEP:-4}
T=/mnt/sdc/ml/qwen4/ternary_v1; OMK=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad
RUN=$OMK/omk_qad/recipes/qwen4_27b_ternary_qad; TLOG=$T/run1.train.log; DLOG=$T/run1.driver.log
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
FILES=${FILES:-omk_qad/fakequant.py omk_qad/tern_cuda.py omk_qad/kernels/tern.cu omk_qad/kernels/tern.cpp omk_qad/kernels/tern_launch.h}
export TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HOME=/mnt/sdc/envs/hf_home
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $T/swap_code.log; }
steps() { tr '\r' '\n' < $TLOG | grep -a "^step " | tail -n 1 | awk '{print $2 + 0}'; }
gpus_free() { for g in 0 1; do u=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${u:-99999}" -lt 2000 ] || return 1; done; }
launch() { ( env SNAPSHOT_KEEP=$KEEP "$@" setsid nohup bash $RUN/runhost/bs2_train.sh > /dev/null 2>&1 < /dev/null & ) > /dev/null 2>&1; }
training() { ps -eo args | awk '/[o]mk_qad.train/{f=1} END{exit !f}'; }  # awk reads to the end: no SIGPIPE to ps
imports() { ( cd $OMK && timeout 600 $PY -W ignore -c "from omk_qad import train, fakequant, tern_cuda; tern_cuda._ext(); print('imported')" ) > $T/swap_build.out 2>&1; }
restore() { for f in $FILES; do [ -e $OMK/$f.$TAG ] && cp -p $OMK/$f.$TAG $OMK/$f.new && mv $OMK/$f.new $OMK/$f; done
  cp -p $OMK/COMMIT.$TAG $OMK/COMMIT.new && mv $OMK/COMMIT.new $OMK/COMMIT; say "SWAP_RESTORED the files of $TAG are back: $(cat $OMK/COMMIT | cut -c1-160)"; }
# watch STEP0 FAILS0 MINUTES: 0 = a step after STEP0 was logged, 1 = a new Q4TERN_FAIL in the driver log, 2 = neither
watch() { local i=0 f0=$2
  while [ $i -lt $(( $3 * 6 )) ]; do
    [ "$(steps)" -gt "$1" ] && return 0
    [ "$(grep -a -c Q4TERN_FAIL $DLOG)" -gt "$f0" ] && return 1
    i=$((i + 1)); sleep 10; done; return 2; }
# mapped: how many processes still map a checkpoint of the run (a resume must leave none). Every process is looked at:
# the data-parallel ranks are multiprocessing spawn children, their command line does not name omk_qad.
mapped() { n=0; for m in /proc/[0-9]*/maps; do grep -q "$T/run1/stage1/.*\.pt" $m 2>/dev/null && n=$((n + 1)); done; echo $n; }

for f in $FILES; do [ -s $SRC/$f ] || { say "SWAP_ABORT no $SRC/$f"; exit 1; }; done
TAG=${TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
if [ -n "${CHECK:-}" ]; then  # preflight: what the chain would see, nothing is changed
  training && tr=yes || tr=no; gpus_free && gf=yes || gf=no
  ( cd $SRC && timeout 600 $PY -W ignore -c "from omk_qad import train, fakequant, tern_cuda; tern_cuda._ext(); print('imported')" ) > $T/swap_build.out 2>&1
  say "SWAP_CHECK step $(steps) at $AT trainer $tr gpus_free $gf mapped $(mapped) drained $(grep -a -c Q4TERN_DRAINED $DLOG) fails $(grep -a -c Q4TERN_FAIL $DLOG) import of src: $(tail -n 1 $T/swap_build.out | cut -c1-80) src $(cat $SRC/COMMIT 2>/dev/null) tree $(cat $OMK/COMMIT | cut -c1-200)"
  exit 0
fi
say "SWAP_ARMED at step $AT src $SRC files [$FILES] verify $VERIFY keep $KEEP now step $(steps) tree $(cat $OMK/COMMIT | cut -c1-200)"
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
cp -p $OMK/COMMIT $OMK/COMMIT.$TAG
for f in $FILES; do
  [ -e $OMK/$f ] && cp -p $OMK/$f $OMK/$f.$TAG          # the file this run used until now
  cp $SRC/$f $OMK/$f.new && mv $OMK/$f.new $OMK/$f
done
echo "$(cat $OMK/COMMIT) + [$FILES] @$(cat $SRC/COMMIT 2>/dev/null || echo "$SRC")" > $OMK/COMMIT.new && mv $OMK/COMMIT.new $OMK/COMMIT
say "SWAP_INSTALLED $(cd $OMK && md5sum $FILES | awk '{printf "%s=%s ", $2, substr($1,1,8)}') previous files *.$TAG"
ENVV=(); [ "$VERIFY" -gt 0 ] && ENVV=("OMK_QAD_TERNARY_KERNEL_VERIFY=$VERIFY"); back=0
if imports; then say "SWAP_BUILT $(tail -n 1 $T/swap_build.out | cut -c1-120)"
else say "SWAP_BUILT FAILED: $(tail -n 2 $T/swap_build.out | tr '\n' ' ' | cut -c1-300)"; restore; back=1; ENVV=(); fi
f0=$(grep -a -c Q4TERN_FAIL $DLOG); v0=$(grep -a -c TERN_KERNEL_VERIFIED $TLOG)
launch "${ENVV[@]}"; sleep 20; say "SWAP_TRAIN ${ENVV[*]:-(no extra env)}: $(tail -n 1 $DLOG | cut -c1-200)"
watch "$S0" "$f0" 40; rc=$?
if [ $rc != 0 ] && [ $back = 0 ]; then
  say "SWAP_TRAIN failed rc $rc: $(grep -a "ternary kernel\|Error\|rror:" $TLOG | tail -n 2 | tr '\n' ' ' | cut -c1-400)"
  if [ $rc = 2 ]; then say "SWAP_ABORT no step and no failure in 40 min: left as it is"; exit 1; fi
  n=0; until gpus_free; do n=$((n + 1)); [ $n -gt 120 ] && { say "SWAP_ABORT GPUs not free after the failure"; exit 1; }; sleep 5; done
  restore; back=1; f0=$(grep -a -c Q4TERN_FAIL $DLOG)
  launch; sleep 20; say "SWAP_TRAIN (previous files): $(tail -n 1 $DLOG | cut -c1-200)"
  watch "$S0" "$f0" 40; rc=$?
fi
[ $rc = 0 ] || { say "SWAP_ABORT rc $rc (previous files back: $back): $(tail -n 2 $TLOG | tr '\r\n' '  ' | cut -c1-300)"; exit 1; }
[ "$VERIFY" -gt 0 ] && [ $back = 0 ] && say "SWAP_VERIFIED $(( $(grep -a -c TERN_KERNEL_VERIFIED $TLOG) - v0 )) rank line(s): $(grep -a TERN_KERNEL_VERIFIED $TLOG | tail -n 1 | cut -c1-160)"
say "SWAP_MAPS $(mapped) trainer process(es) map a checkpoint of the run"
say "SWAP_STEP previous files back: $back; $(tr '\r' '\n' < $TLOG | grep -a "^step " | tail -n 1 | cut -c1-90)"
