#!/bin/bash
# v6_ckpt_move.sh -- owner 2026-12-03 ~20:40Z: "Checkpoints to bs2 root". The 60 GB QAD checkpoints (keep 2 + last.pt = ~240G peak)
# do not fit /mnt/sdc (disk guard drained QAD at step 101, 20:23Z). Pre-copy the immutable ckpt_step0000100.pt now; after the v6 QAD
# drains (v6_qad_step_guard.sh, step 190) copy the rest, verify every file byte-identical (cmp), swap stage1 for a symlink at the same
# path, remove the verified sdc source by name, resume with ops_resume.sh. Every wait has a failure exit.
set -u -o pipefail
S=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/qad_v6_onpolicy_e1/stage1
D=/srv/ml/runs/v6_qad_onpolicy/qad_v6_onpolicy_e1/stage1; P=$D.part
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; L=$B/v6_ckpt_move.log; K=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/kfac_chain.log
say(){ echo "[$(date -u +%FT%TZ)] $*" >> $L; }
fail(){ say "CKMV_FAIL $*"; exit 1; }
freeg(){ df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
echo $$ > $B/ckmv.pid; say "CKMV_ARMED pid $$"
[ -L $S ] && fail "$S is already a symlink"
[ -e $D ] && fail "$D exists"
[ "$(freeg /srv/ml)" -ge 400 ] || fail "root free $(freeg /srv/ml)G < 400G"
start=$(wc -l < $K)
mkdir -p $P || fail "mkdir $P"
# 1. pre-copy the numbered snapshot (immutable until pruned at step 300)
PRE=ckpt_step0000100
for f in $PRE.pt $PRE.json; do
  [ -e $P/$f ] && cmp -s $S/$f $P/$f && continue
  cp --preserve=mode,timestamps $S/$f $P/$f && cmp -s $S/$f $P/$f || fail "precopy $f"
done
say "CKMV_PRECOPY $PRE verified; root free $(freeg /srv/ml)G"
# 2. wait for the drain: chain logged V6K_DRAINED after arming, state drained, trainer pid gone
end=$(( $(date +%s) + 4*3600 ))
while :; do
  tail -n +$((start+1)) $K | grep -aq "V6K_FAIL" && fail "chain failed"
  read -r stt spid < <(python3 -c "import json;d=json.load(open('$S/state.json'));print(d.get('status'),d.get('pid'))" 2>/dev/null)
  if tail -n +$((start+1)) $K | grep -aq V6K_DRAINED && [ "${stt:-}" = drained ] && ! kill -0 "${spid:-0}" 2>/dev/null; then break; fi
  [ "$(date +%s)" -gt $end ] && fail "timeout waiting for the QAD drain"
  sleep 20
done
sleep 10; say "CKMV_DRAINED_SEEN trainer pid $spid gone"
# 3. copy the rest (skip pre-copied files that are still identical), verify every file
( cd $S && find . -type f | sort ) > $B/ckmv.src.lst || fail "list src"
while read -r f; do
  if [ -e "$P/$f" ] && [ "$(stat -c %s.%Y "$S/$f")" = "$(stat -c %s.%Y "$P/$f")" ] && [[ "$f" == ./$PRE.* ]]; then continue; fi
  mkdir -p "$(dirname "$P/$f")" && cp --preserve=mode,timestamps "$S/$f" "$P/$f" || fail "cp $f"
done < $B/ckmv.src.lst
( cd $S && find . -type l | sort ) | while read -r l; do mkdir -p "$(dirname "$P/$l")"; cp -P "$S/$l" "$P/$l"; done
( cd $P && find . -type f | sort ) > $B/ckmv.dst.lst
cmp -s $B/ckmv.src.lst $B/ckmv.dst.lst || fail "file lists differ (see ckmv.src.lst / ckmv.dst.lst)"
while read -r f; do cmp -s "$S/$f" "$P/$f" || fail "differs: $f"; done < $B/ckmv.src.lst
say "CKMV_VERIFIED $(wc -l < $B/ckmv.src.lst) files byte-identical"
# 4. swap: same path, now a symlink to root; remove the verified source by name
mv $P $D || fail "mv part"
mv $S $S.src_moved && ln -s $D $S || fail "swap"
say "CKMV_SWAPPED $S -> $D"
rm -r -- "$S.src_moved" || fail "rm src_moved"
say "CKMV_SRC_REMOVED sdc free $(freeg /mnt/sdc)G root free $(freeg /srv/ml)G"
# 5. resume (stage() resets control drain->run; omk_qad resumes from last.pt through the symlink)
( cd $B && bash ops_resume.sh ) >> $L 2>&1 || fail "ops_resume"
say "CKMV_DONE"
