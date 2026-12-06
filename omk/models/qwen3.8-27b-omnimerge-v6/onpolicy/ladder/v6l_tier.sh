#!/bin/bash
# v6l_tier.sh TIER -- bm-914: one v6 tier re-rounded with the ON-POLICY recipe, scored, gated, published (owner 2026-12-06 08:31
# "we update one by one measuring the quality and time and updating the k-fac rounding page and the model cards").
#   1 ptq     llama-quantize twin, on-policy combined imatrix, the published type flags (MTP floor, attention lift, _L flags)
#   2 mlp     kfac_round --stems dense, on-policy MLP factors, ref = the twin
#   3 attn    kfac_round --stems attn on top, on-policy attention factors (= the published file's MLP + attention K-FAC recipe)
#   4 score   twin and new K-FAC file on the on-policy eval (owner 11:48: the published files are NOT scored -- proceed as if
#             the old ladder didn't exist, as for the first v6 K-FAC quants)
#   5 gate    new < its twin (else .gate_failed, not published)
#   6 publish v6l_publish_tier.sh (HF replace + hub sha, ollama :<TIER>/:vision-<TIER>, standard sampling); GGUFs removed
# Wall time of every stage -> $D/times.tsv. Control file $LAD/control: run | pause | drain (kfac_round drains between layers).
set -uo pipefail
H="$(dirname "$(readlink -f "$0")")"; . $H/v6l_env.sh
TIER=${1:?tier}; G=0; D=$LAD/$TIER; mkdir -p $D; LOG=$LAD/ladder.log
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True
say(){ echo "[v6l $TIER $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "V6L_FAIL $*"; exit 1; }
ctl(){ local m; m=$(cat $LAD/control 2>/dev/null || echo run); while [ "$m" = pause ]; do sleep 20; m=$(cat $LAD/control 2>/dev/null || echo run); done
       [ "$m" = drain ] && { say "V6L_DRAINED before $1"; exit 75; }; return 0; }
need_disk(){ local a; a=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$a" -ge "$1" ] || die "/mnt/sdc ${a}G < $1G"; }
klk(){ python3 -c "import json; print(json.load(open('$1'))['klk'])"; }
kt(){ python3 -c "import json; r=json.load(open('$1')); print('%.5f/%.4f' % (r['klk'], r['top1']))"; }
tm(){ echo -e "$1\t$2" >> $D/times.tsv; }
EXPECT=$(cat $EXPECT_FILE)
for f in $BASE $IMAT $CACHE/eval.pt; do [ -s $f ] || die "missing $f"; done
[ $(ls $FACT/layer_*.pt 2>/dev/null | wc -l) -eq 64 ] && [ $(ls $FA/layer_*.pt 2>/dev/null | wc -l) -eq 64 ] || die "factors incomplete"
if [ -e $D/.published_ollama ] || [ -e $D/.gate_failed ]; then say "V6L_SKIP done"; exit 0; fi
sc(){ [ -s $2 ] && return 0
  CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$OMK $TS $PY $SCORER --gguf $1 --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 \
    --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $2.tmp > ${2%.json}.log 2>&1 < /dev/null \
    && grep -q "GGUF_STUDENT_EVAL OK" ${2%.json}.log && mv $2.tmp $2; }
ctl ptq
if [ ! -s $D/kfac.gguf ]; then   # a tier whose K-FAC file exists (publish retry) skips straight to scoring/publish
if [ ! -s $D/ptq.gguf ] && [ ! -s $D/mlp.gguf ]; then need_disk 90; t0=$(date +%s)
  ARGS=(--imatrix $IMAT $(mtp_floor $TIER) $(aflags $TIER) $(lflags $TIER))
  $TS $QUANT "${ARGS[@]}" $BASE $D/ptq.partial.gguf $(qbase $TIER) $NT > $D/ptq.log 2>&1 < /dev/null || { tail -4 $D/ptq.log | tee -a $LOG; die ptq; }
  mv $D/ptq.partial.gguf $D/ptq.gguf; tm ptq $(( $(date +%s) - t0 )); say "V6L_PTQ $(du -h $D/ptq.gguf | cut -f1) $(( $(date +%s) - t0 ))s"; fi
rnd(){ # <stems> <factors> <ref> <out> <name>
  [ -s $4 ] && return 0; ctl $5; need_disk 60; local t0=$(date +%s) rc
  PYTHONPATH=$OMK $TS $PY -m omk_qad.kfac_round --factors $2 --base $BASE --imatrix $IMAT --qtype auto --stems $1 --ref $3 \
    --out $4 --device cuda:0 --llama-cpp $LC --report ${4%.gguf}.json --control $D/$5.control >> $D/$5.log 2>&1 < /dev/null; rc=$?
  [ $rc -eq 75 ] && { say "V6L_DRAINED inside $5"; exit 75; }
  [ $rc -eq 0 ] && [ -s $4 ] || { tail -5 $D/$5.log | tee -a $LOG; die "kfac_round $5 rc=$rc"; }
  tm $5 $(( $(date +%s) - t0 )); say "V6L_$5 $(( $(date +%s) - t0 ))s $(grep -a KFACR_DONE $D/$5.log | tail -1 | grep -oE 'kfac rtn [0-9.]+ final [0-9.]+ \([0-9.]+x\)')"; }
ctl "score ptq"; sc $D/ptq.gguf $D/ptq.eval.json || die "score ptq"   # scored early: the twin is deleted once the MLP pass has read it
rnd dense $FACT $D/ptq.gguf $D/mlp.gguf mlp
rm -f $D/ptq.gguf   # disk peak = mlp + kfac (Q8_0: 2 x 28 GB instead of 3); ptq.eval.json + ptq.log keep the twin's record
rnd attn $FA $D/mlp.gguf $D/kfac.gguf attn
fi
rm -f $D/ptq.gguf $D/mlp.gguf   # scratch: only kfac.gguf is published; frees disk before the ollama publisher's 100 G floor
ctl score; t0=$(date +%s)
sc $D/kfac.gguf $D/kfac.eval.json || die "score kfac"
tm score $(( $(date +%s) - t0 ))
say "V6L_SCORES twin $(kt $D/ptq.eval.json) | NEW $(kt $D/kfac.eval.json)"
python3 -c "import sys; sys.exit(0 if $(klk $D/kfac.eval.json) < $(klk $D/ptq.eval.json) else 1)" \
  || { touch $D/.gate_failed; die "K-FAC $(kt $D/kfac.eval.json) not better than its llama-quantize twin $(kt $D/ptq.eval.json): not published"; }
if $PYH -c "import gguf,sys; sys.exit(0 if any(t.name.endswith(('attn_qkv_gate.weight','ssm_beta_alpha.weight')) for t in gguf.GGUFReader('$D/kfac.gguf').tensors) else 1)"; then
  rm -f $D/kfac.split.gguf; $PYH $V/scripts/v6_unmerge.py $D/kfac.gguf $D/kfac.split.gguf > $D/unmerge.log 2>&1 && grep -q UNMERGE_OK $D/unmerge.log || die unmerge
  mv $D/kfac.split.gguf $D/kfac.gguf; fi
sha256sum $D/kfac.gguf > $D/kfac.gguf.sha256
ctl publish; t0=$(date +%s)
bash $H/v6l_publish_tier.sh $TIER; rc=$?; tm publish $(( $(date +%s) - t0 ))
[ $rc -eq 0 ] || die "publish rc=$rc (GGUFs kept for the retry)"
rm -f $D/ptq.gguf $D/mlp.gguf $D/kfac.gguf $LAD/ollama_stage/$STEM-$TIER.gguf
say "V6L_DONE $TIER published; times $(tr '\t\n' '= ' < $D/times.tsv)"
