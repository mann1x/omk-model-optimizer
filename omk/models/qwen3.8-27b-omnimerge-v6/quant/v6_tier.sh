#!/bin/bash
# v6_tier.sh TIER GPU -- one OmniMerge v6 ladder tier: stock twin (llama-quantize, combined AC+cache imatrix, the published
#   v6 recipe overrides) -> K-FAC rounding of the dense MLP (gate/up/down of the 64 decoder layers; attention, linear
#   attention, embeddings and the MTP head keep the twin's bytes) -> both scored on the cache eval rows (KL / top-1 vs the bf16
#   teacher). Resumable at every stage: an existing ptq.gguf is kept, kfac_round resumes its .partial at the first unfinished
#   layer, a scored arm is not re-scored. Then v6_publish_tier.sh (gate K-FAC < stock, HF + ollama) and BOTH GGUFs are removed
#   (owner 2026-11-27 19:24: one quant on disk at a time; the scores, sha256 and logs stay). Pause/drain: $LAD/control (and
#   the rounder's own $D/kfac.control) -- v6_ctl.sh. Exit 0 = tier done, 75 = drained, else failed.  LT_* lines in twins.log.
set -uo pipefail
. "$(dirname "$0")/v6_env.sh"
TIER=${1:?tier}; G=${2:?gpu}; D=$LAD/$TIER; mkdir -p $D; LOG=$LAD/twins.log
say(){ echo "[v6 $TIER gpu$G $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "LT_FAIL $*"; exit 1; }
ctl(){ local m; m=$(cat $LAD/control 2>/dev/null || echo run); while [ "$m" = pause ]; do sleep 20; m=$(cat $LAD/control 2>/dev/null || echo run); done
       [ "$m" = drain ] && { say "LT_DRAINED before $1"; exit 75; }; return 0; }
need_disk(){ local a; a=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$a" -ge "$1" ] || die "/mnt/sdc ${a}G < $1G"; }
klk_of(){ python3 -c "import json; r=json.load(open('$1')); print('%.5f/%.4f' % (r['klk'], r['top1']))"; }
EXPECT=$(cat $V/eval_expect_scored)
if [ -e $D/.published_ollama ] || [ -e $D/.gate_failed ]; then say "LT_SKIP done ($( [ -e $D/.gate_failed ] && echo gate-failed || echo published); K-FAC $(klk_of $D/kfac.eval.json))"; exit 0; fi
ctl ptq
if [ ! -s $D/ptq.gguf ]; then
  need_disk 100; t0=$(date +%s)
  ARGS=(--imatrix $IMAT $(mtp_floor $TIER) $(aflags $TIER) $(lflags $TIER))
  $TS $QUANT "${ARGS[@]}" $BASE $D/ptq.partial.gguf $(qbase $TIER) $NT > $D/ptq.log 2>&1 < /dev/null || { tail -4 $D/ptq.log | tee -a $LOG; die ptq; }
  mv $D/ptq.partial.gguf $D/ptq.gguf && sha256sum $D/ptq.gguf > $D/ptq.gguf.sha256
  say "LT_PTQ $(du -h $D/ptq.gguf | cut -f1) $(( $(date +%s) - t0 ))s args ${ARGS[*]}"
fi
# attention template tiers: the twin's attention types must be the template's (declared != wired)
if [ -n "$(aflags $TIER)" ] && [ ! -e $D/.attn_checked ]; then
  $PYH - $D/ptq.gguf <<'PY' > $D/attn_check.log 2>&1 || { cat $D/attn_check.log | tee -a $LOG; die "attention template not applied"; }
import gguf, re, sys, collections
want = {"attn_qkv_gate": "IQ3_XXS", "attn_q": "Q4_K", "attn_k": "Q4_K", "attn_v": "Q4_K", "ssm_out": "Q4_K", "ssm_beta_alpha": "Q8_0"}
seen = collections.defaultdict(collections.Counter)
for t in gguf.GGUFReader(sys.argv[1]).tensors:
    m = re.match(r"blk\.(\d+)\.(\w+)\.weight$", t.name)
    if m and int(m.group(1)) < 64 and m.group(2) in want:
        seen[m.group(2)][t.tensor_type.name] += 1
bad = {k: dict(v) for k, v in seen.items() if set(v) != {want[k]}}
print("ATTN_CHECK", {k: dict(v) for k, v in seen.items()}, "BAD" if bad or len(seen) != len(want) else "OK")
sys.exit(1 if bad or len(seen) != len(want) else 0)
PY
  touch $D/.attn_checked; say "LT_ATTN_CHECK $(cat $D/attn_check.log)"
fi
ctl kfac
if [ ! -s $D/kfac.gguf ]; then
  need_disk 60; t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$OMK $TS $PY -m omk_qad.kfac_round --factors $FACT --base $BASE --imatrix $IMAT --qtype auto \
    --stems dense --ref $D/ptq.gguf --out $D/kfac.gguf --device cuda:0 --llama-cpp $LC --report $D/kfac.json \
    --control $D/kfac.control >> $D/kfac.log 2>&1 < /dev/null; rc=$?
  [ $rc -eq 75 ] && { say "LT_DRAINED inside kfac_round ($(grep -c KFACR_LAYER $D/kfac.log) layer-stems logged); relaunch resumes"; exit 75; }
  [ $rc -eq 0 ] && [ -s $D/kfac.gguf ] || { tail -6 $D/kfac.log | tee -a $LOG; die "kfac_round rc=$rc"; }
  mm=$(grep -c KFACR_ENCODER_MISMATCH $D/kfac.log); [ "$mm" -eq 0 ] || die "$mm encoder mismatches (rtn != llama-quantize bytes)"
  sha256sum $D/kfac.gguf > $D/kfac.gguf.sha256
  say "LT_KFAC $(( $(date +%s) - t0 ))s $(grep KFACR_DONE $D/kfac.log | tail -1 | cut -c1-140)"
fi
for arm in ptq kfac; do
  [ -s $D/$arm.eval.json ] && continue
  ctl "score $arm"
  CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$OMK $TS $PY $SCORER --gguf $D/$arm.gguf --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 \
    --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $D/$arm.eval.json.tmp > $D/$arm.eval.log 2>&1 < /dev/null \
    && grep -q "GGUF_STUDENT_EVAL OK" $D/$arm.eval.log && mv $D/$arm.eval.json.tmp $D/$arm.eval.json || { tail -5 $D/$arm.eval.log | tee -a $LOG; die "score $arm"; }
done
# attention template tiers: the same files with the tier-default (stock) attention, for the per-tier template check
if [ -n "$(aflags $TIER)" ] && [ ! -s $D/kfac_stockattn.eval.json ]; then
  ctl "stock-attention arms"
  if [ ! -s $D/ptq_stockattn.gguf ]; then
    $TS $QUANT --imatrix $IMAT $(mtp_floor $TIER) $(lflags $TIER) $BASE $D/ptq_stockattn.partial.gguf $(qbase $TIER) $NT > $D/ptq_stockattn.log 2>&1 < /dev/null \
      && mv $D/ptq_stockattn.partial.gguf $D/ptq_stockattn.gguf || die "ptq_stockattn"
  fi
  RXA='^blk\.([0-9]|[1-5][0-9]|6[0-3])\.(attn_(q|k|v|output|qkv_gate)|ssm_(out|beta_alpha))\.weight$'
  [ -s $D/kfac_stockattn.gguf ] || $PYH $(dirname "$(readlink -f "$0")")/v6_splice.py $D/kfac.gguf $D/ptq_stockattn.gguf $D/kfac_stockattn.gguf "$RXA" > $D/splice_stockattn.log 2>&1 || die "splice stockattn"
  for arm in ptq_stockattn kfac_stockattn; do
    [ -s $D/$arm.eval.json ] && continue
    CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$OMK $TS $PY $SCORER --gguf $D/$arm.gguf --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 \
      --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $D/$arm.eval.json.tmp > $D/$arm.eval.log 2>&1 < /dev/null \
      && grep -q "GGUF_STUDENT_EVAL OK" $D/$arm.eval.log && mv $D/$arm.eval.json.tmp $D/$arm.eval.json || die "score $arm"
  done
  say "LT_ATTN $TIER stock-attn: ptq $(( $(stat -c %s $D/ptq_stockattn.gguf) / 1048576 ))MiB $(klk_of $D/ptq_stockattn.eval.json) K-FAC $(klk_of $D/kfac_stockattn.eval.json) | template: ptq $(( $(stat -c %s $D/ptq.gguf) / 1048576 ))MiB $(klk_of $D/ptq.eval.json) K-FAC $(klk_of $D/kfac.eval.json)"
  rm -f $D/ptq_stockattn.gguf $D/kfac_stockattn.gguf
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/kfac.eval.json'))['klk'] < json.load(open('$D/kfac_stockattn.eval.json'))['klk'] else 1)" \
    || die "attention template K-FAC not better than stock-attention K-FAC (not published; owner decides)"
fi
say "LT_TWIN $TIER size $(( $(stat -c %s $D/ptq.gguf) / 1048576 ))MiB kfac $(( $(stat -c %s $D/kfac.gguf) / 1048576 ))MiB  llama.cpp $(klk_of $D/ptq.eval.json)  K-FAC $(klk_of $D/kfac.eval.json)"
# split b12386's merged qwen35 tensors back to the names older loaders need (opencoti c14 failed on attn_qkv_gate /
# ssm_beta_alpha, owner 2026-11-28 15:20 "go ahead with the split"): byte-exact row slice, b12386 loads both forms
if $PYH -c "import gguf,sys; sys.exit(0 if any(t.name.endswith(('attn_qkv_gate.weight','ssm_beta_alpha.weight')) for t in gguf.GGUFReader('$D/kfac.gguf').tensors) else 1)"; then
  rm -f $D/kfac.split.gguf $D/kfac.split.gguf.partial; $PYH $(dirname "$(readlink -f "$0")")/v6_unmerge.py $D/kfac.gguf $D/kfac.split.gguf > $D/unmerge.log 2>&1 \
    && grep -q UNMERGE_OK $D/unmerge.log || { tail -4 $D/unmerge.log | tee -a $LOG; die "unmerge"; }
  mv $D/kfac.gguf.sha256 $D/kfac.gguf.sha256.merged; mv $D/kfac.split.gguf $D/kfac.gguf; sha256sum $D/kfac.gguf > $D/kfac.gguf.sha256
  say "LT_SPLIT $(cat $D/unmerge.log)"
fi
ctl publish
bash $(dirname "$(readlink -f "$0")")/v6_publish_tier.sh $TIER; rc=$?
[ $rc -eq 0 ] || [ $rc -eq 3 ] || die "publish rc=$rc (GGUFs kept for the retry)"
rm -f $D/ptq.gguf $D/kfac.gguf $V/ollama_stage/$STEM-$TIER.gguf; say "LT_REMOVED ptq.gguf + kfac.gguf ($( [ $rc -eq 0 ] && echo published || echo 'gate failed, not published'))"
exit 0
