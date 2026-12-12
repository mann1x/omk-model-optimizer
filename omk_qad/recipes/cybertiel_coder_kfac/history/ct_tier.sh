#!/bin/bash
# ct_tier.sh TIER [tmpl] -- one Cyber-Tiel-Coder-27B-A3B K-FAC ladder tier (bm-909, owner 2026-12-05 07:26: 10 tiers, K-FAC
#   attention at every width, no attention lift; the template only as a test arm on IQ2_XS):
#   twin = plain llama-quantize + combined AC+cache imatrix (the release recipe: no overrides) -> kfac_round --stems
#   qwen_moe_attn (routed experts gate/up/down, shared expert, every attention projection; each tensor at the twin's type,
#   every RTN code checked against the twin's bytes) -> both scored on the cache eval rows (KL / top-1 vs the bf16 teacher).
#   "tmpl" = the same with the v6 attention template on the twin (linear attn_qkv/attn_gate iq3_xxs, ssm_out + full
#   attn_q/k/v q4_k, ssm_alpha/beta q8_0) in $LAD/${TIER}_tmpl. Resumable at every stage (a finished file / score is
#   kept; kfac_round resumes its .partial). After scoring the twin GGUF is removed (sha256 + score kept; rebuilt bit-exact
#   from the same command); the K-FAC GGUF stays. Exit 0 done, 75 drained, else failed. CT_* lines in $LAD/tiers.log.
set -uo pipefail
. "$(dirname "$(readlink -f "$0")")/ct_env.sh"
TIER=${1:?tier}; ARM=${2:-}; D=$LAD/$TIER${ARM:+_$ARM}; mkdir -p $D; LOG=$LAD/tiers.log
say(){ echo "[ct $TIER${ARM:+ $ARM} $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "CT_FAIL $*"; exit 1; }
ctl(){ local m; m=$(cat $LAD/control 2>/dev/null || echo run); while [ "$m" = pause ]; do sleep 20; m=$(cat $LAD/control 2>/dev/null || echo run); done
       [ "$m" = drain ] && { say "CT_DRAINED before $1"; exit 75; }; return 0; }
need_disk(){ local a; a=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$a" -ge "$1" ] || die "/mnt/sdc ${a}G < $1G (stage $2)"; }
klk_of(){ python3 -c "import json; r=json.load(open('$1')); print('%.5f/%.4f' % (r['klk'], r['top1']))"; }
mib(){ echo $(( $(stat -c %s $1) / 1048576 )); }
EXPECT=$(cat $LAD/eval_expect_scored)
[ -s $D/kfac.eval.json ] && [ -s $D/ptq.eval.json ] && { say "CT_SKIP done: ptq $(klk_of $D/ptq.eval.json) K-FAC $(klk_of $D/kfac.eval.json)"; exit 0; }
TT=(); case $ARM in tmpl|full) TT=(--tensor-type '\.attn_qkv\.weight=iq3_xxs' --tensor-type '\.attn_gate\.weight=iq3_xxs' \
  --tensor-type '\.attn_q\.weight=q4_k' --tensor-type '\.attn_k\.weight=q4_k' --tensor-type '\.attn_v\.weight=q4_k' \
  --tensor-type 'ssm_out\.weight=q4_k' --tensor-type 'ssm_alpha\.weight=q8_0' --tensor-type 'ssm_beta\.weight=q8_0') ;; esac
# MTP head (blk.40, owner 2026-12-05 08:05): Q3_K on the 2-bit tiers, Q4_K floor on the 3-bit tiers + IQ4_XS, the tier's own
# type from Q4_K_M up. FIRST --tensor-type match wins in llama-quantize, so this goes before the attention template.
case $TIER in IQ2_*|Q2_K) TT=(--tensor-type 'blk\.40\.=q3_k' "${TT[@]}") ;; IQ3_*|Q3_K_*|IQ4_XS) TT=(--tensor-type 'blk\.40\.=q4_k' "${TT[@]}") ;; esac
# lift (owner 10:14 "yes lift too", v6 15:16/15:19): each attention tensor at max(llama-quantize's own type, template type), from
# a --dry-run of this tier with the MTP flag; the exact per-tensor flags go in $D/lift.flags (kept with ptq.cmd).
if [ "$ARM" = lift ] && [ ! -s $D/ptq.eval.json ]; then
  [ -s $D/lift.flags ] || { $TS $QUANT --dry-run --imatrix $IMAT "${TT[@]}" $BASE $TIER $NT > $D/lift.dry.log 2>&1 < /dev/null || die "lift dry-run";
    python3 $(dirname "$(readlink -f "$0")")/ct_lift_flags.py $D/lift.dry.log > $D/lift.flags.tmp 2> $D/lift.plan || die "lift plan: $(cat $D/lift.plan)";
    mv $D/lift.flags.tmp $D/lift.flags; say "CT_LIFT $(cat $D/lift.plan)"; }
  mapfile -t LF < $D/lift.flags; TT=("${TT[@]}" "${LF[@]}")
fi
# disk bound (owner 07:52: never more than ~3 quants): this tier's twin + K-FAC + one earlier tier still publishing. Wait while
# two or more earlier K-FAC GGUFs are still on disk (ct_publish.sh removes each once it is on HF + ollama).
for i in $(seq 1 1440); do
  n=$(ls $LAD/*/kfac.gguf 2>/dev/null | grep -v -e "/${TIER}${ARM:+_$ARM}/" -e "_tmpl" | wc -l)
  [ "$n" -lt 1 ] && break; [ $i -eq 1 ] && say "CT_WAIT_PUBLISH $n earlier K-FAC GGUFs not yet published"; ctl "publish wait"; sleep 60
done
[ "$n" -lt 2 ] || die "12 h waiting for the publisher ($n unpublished K-FAC GGUFs)"
ctl ptq
if [ ! -s $D/ptq.gguf ] && [ ! -s $D/ptq.eval.json ]; then
  # owner 2026-12-09: keep 2 trainer ckpts -> the ladder yields: wait for twin+kfac (2x<=29G) + one 62G trainer save + margin
  for w in $(seq 1 360); do a=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$a" -ge 130 ] && break; [ $w -eq 1 ] && say "CT_DISK_WAIT ${a}G < 130G before ptq"; sleep 30; done
  need_disk 130 ptq; t0=$(date +%s)
  $TS $QUANT --imatrix $IMAT "${TT[@]}" $BASE $D/ptq.partial.gguf $TIER $NT > $D/ptq.log 2>&1 < /dev/null || { tail -4 $D/ptq.log | tee -a $LOG; die ptq; }
  mv $D/ptq.partial.gguf $D/ptq.gguf && sha256sum $D/ptq.gguf > $D/ptq.gguf.sha256
  echo "$QUANT --imatrix $IMAT ${TT[*]} $BASE ptq.gguf $TIER $NT" > $D/ptq.cmd
  say "CT_PTQ $(mib $D/ptq.gguf)MiB $(( $(date +%s) - t0 ))s"
fi
ctl kfac
if [ ! -s $D/kfac.gguf ]; then
  [ -s $D/ptq.gguf ] || die "kfac needs ptq.gguf (removed after scoring? rebuild: rm $D/ptq.eval.json)"
  need_disk 60 kfac; t0=$(date +%s)
  PYTHONPATH=$OMK $TS $PY -m omk_qad.kfac_round --factors $FACT --base $BASE --imatrix $IMAT --qtype auto --stems qwen_moe_attn \
    --ref $D/ptq.gguf --out $D/kfac.gguf --device cuda:0 --llama-cpp $LC --report $D/kfac.json --control $D/kfac.control --cache $LAD/kfac_cache \
    >> $D/kfac.log 2>&1 < /dev/null; rc=$?
  [ $rc -eq 75 ] && { say "CT_DRAINED inside kfac_round; relaunch resumes"; exit 75; }
  [ $rc -eq 0 ] && [ -s $D/kfac.gguf ] || { tail -6 $D/kfac.log | tee -a $LOG; die "kfac_round rc=$rc"; }
  mm=$(awk '/KFACR_START/{saved=c; c=0; st=1; next} /KFACR_RESUME/{if (st) c=saved} {st=0} /KFACR_ENCODER_MISMATCH/{c++} END{print c+0}' $D/kfac.log)  # this attempt only: a fresh KFACR_START resets, a START+RESUME (drained run) keeps the pre-drain count; [ "$mm" -eq 0 ] || die "$mm encoder mismatches (rtn != llama-quantize bytes)"
  [ "$(stat -c %s $D/kfac.gguf)" = "$(stat -c %s $D/ptq.gguf)" ] || die "kfac.gguf size != ptq.gguf size"
  sha256sum $D/kfac.gguf > $D/kfac.gguf.sha256
  say "CT_KFAC $(( $(date +%s) - t0 ))s $(grep KFACR_DONE $D/kfac.log | tail -1 | cut -c1-140)"
fi
for arm in ptq kfac; do
  [ -s $D/$arm.eval.json ] && continue
  ctl "score $arm"
  PYTHONPATH=$OMK $TS $PY $SCORER --gguf $D/$arm.gguf --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 \
    --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $D/$arm.eval.json.tmp > $D/$arm.eval.log 2>&1 < /dev/null \
    && grep -q "GGUF_STUDENT_EVAL OK" $D/$arm.eval.log && mv $D/$arm.eval.json.tmp $D/$arm.eval.json || { tail -5 $D/$arm.eval.log | tee -a $LOG; die "score $arm"; }
done
SZ=$(mib $D/kfac.gguf)
rm -f $D/ptq.gguf
[ "$ARM" = tmpl ] && rm -f $D/kfac.gguf   # tmpl = the test arm (full/lift publish): never published (scores + sha256 kept, rebuilt bit-exact from ptq.cmd)
say "CT_TWIN $TIER${ARM:+ $ARM} size ${SZ}MiB  llama.cpp $(klk_of $D/ptq.eval.json)  K-FAC $(klk_of $D/kfac.eval.json)  (ptq.gguf removed, sha kept)"
exit 0
