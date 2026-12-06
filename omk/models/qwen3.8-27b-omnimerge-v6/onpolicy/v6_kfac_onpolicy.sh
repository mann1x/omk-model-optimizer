#!/bin/bash
# v6_kfac_onpolicy.sh -- bm-903: v6 K-FAC factors -> attention+MLP K-FAC IQ2_XXS seed -> QAD, ALL measured on the on-policy corpus
# v1 cache (runs/v6_qad_onpolicy/cache, 6537 x 16k, approved card 518af5eb). Owner 2026-12-03: "we need to redo from scratch the
# factors for QAD and K-FAC so remove the old v6 factors"; "everything ... must be possible to drain it and resume it quickly".
# Old recipe = v6_kfac/scripts v6_chain.sh (grow probe, MLP factors), v6_attn_kfac.sh (attention factors), v6_qad_seed.sh (seed),
# v6_qad_iq2xxs.sh (QAD). Same args everywhere (windows 512, seq 2048 = the densest-scored 2048 span of each row, seed 1, down-g
# diag, dense, LPP 3/7 with OOM back-off, --qtype auto, published IQ2_XXS as --ref for the tensor types, fp16 latents, bm-892 qad_C).
# Changes vs the old recipe (shown to the owner before launch):
#   - cache: on-policy v1 cache instead of the v6_kfac ladder cache (Gemma-mix FAMS corpus) for the grow probe, both factor sets,
#     the combined imatrix and the eval rows;
#   - combined imatrix = AtomicChat (ac_b12386_fused.reread) + the NEW cache imatrix (256 x 16k seqs), same llama-imatrix --in-file;
#   - seed gates: the old ones compared with the published ladder (same predicted loss, KL within 1 %) and cannot apply to new
#     factors. New: MLP seed KL <= published IQ2_XXS KL, attention+MLP seed KL <= MLP seed KL, attention RTN == published bytes,
#     size == published; all scored on the NEW eval.pt; the old seed (attnk.gguf) is scored on it too, for the report;
#   - code: omk-v6attn for both factor sets (superset of omk-v6kfac; --groups attn needs it anyway);
#   - seed latents on /mnt/sdc (root disk 74 G free), BF16 base re-converted (deleted in the disk cleanup) and sha-checked
#     against its recorded a13c03ca.
# Drain/resume: every stage writes runs/v6_qad_onpolicy/active.json {stage, control, state, relaunch, log}; ops_drain.sh writes
# "drain" to the stage's control (kfac: between passes; kfac_round: between layers; QAD: next step + checkpoint); the stage exits,
# this script marks the chain state drained and exits 3; ops_resume.sh reruns it and every finished stage is skipped.
set -uo pipefail
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; W=$Q/kfac; mkdir -p $W/seed; LOG=$Q/kfac_chain.log; ST=$W/chain_state.json
V=/mnt/sdc/omk-model-optimizer/runs/v6_kfac; B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy
HF=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6; CACHE=$Q/cache
BASE=$W/Qwen3.8-27B-Omnimerge-v6-BF16.gguf; BASE_SHA=a13c03ca2cb0cbfe977aa5b7ff0915c724f74fd68d98bccb94411b9d73ee11a6
AC=$V/ac_b12386_fused.reread.gguf; IMAT=$W/imatrix_combined.gguf
FACT=$W/factors_w512_s2048; FA=$W/factors_attn_w512_s2048; SEED=$W/seed/latents
PUB=/srv/ml/tmp/v6_qad/dl/Qwen3.8-27B-Omnimerge-v6-IQ2_XXS.gguf; OLDSEED=/srv/ml/tmp/v6_qad/seed/attnk.gguf
OMKA=/mnt/sdc/omk-model-optimizer/code/omk-v6attn; OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6kfac
LC=/mnt/sdc/ml/llama.cpp-b12386; BIN=$LC/build/bin; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk; SCORER=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k/step0_gguf_student_eval.py
NVOCAB=248320; TS="taskset -c 16-31"; NT=16
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT \
       OMK_GGML_THREADS=$NT TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
RELAUNCH="bash $B/v6_kfac_onpolicy.sh"
say(){ echo "[v6k $(date -u +%FT%TZ)] $*" >> $LOG; }  # stdout of the chain is appended to $LOG by its launcher: no tee
state(){ python3 -c "import json,sys; json.dump({'status':sys.argv[1],'stage':sys.argv[2],'at':sys.argv[3]},open('$ST','w'))" "$1" "$2" "$(date -u +%FT%TZ)"; }
active(){ python3 -c "import json,sys; json.dump(dict(stage=sys.argv[1],control=sys.argv[2],state=sys.argv[3],relaunch='$RELAUNCH',log='$LOG'),open('$Q/active.json.tmp','w'))" "$1" "$2" "$3" && mv $Q/active.json.tmp $Q/active.json; }
stage(){ STG=$1; CTL=$2; : > /dev/null; [ -e "$CTL" ] && [ "$(cat $CTL)" = drain ] && echo run > $CTL; state running $STG; active $STG $CTL $ST; }
fail(){ say "V6K_FAIL ${STG:-init}: $*"; state failed ${STG:-init}; exit 1; }
drained(){ say "V6K_DRAINED ${STG}: $*; resume = ops_resume.sh"; state drained $STG; exit 3; }
grep -q V6CACHE_OK $Q/cache.log 2>/dev/null || fail "cache not done (no V6CACHE_OK in $Q/cache.log)"
[ -s $CACHE/eval.pt ] && [ -s $CACHE/imatrix.gguf ] || fail "cache eval.pt / imatrix.gguf missing"
say "V6K_START $(git -C /srv/ml/repos/omnimergekit rev-parse --short HEAD 2>/dev/null) cache $(python3 -c "import json;print(json.load(open('$CACHE/identity.json')).get('identity','?'))" 2>/dev/null)"

# 0. BF16 base (re-convert of $HF, b12386; must reproduce the recorded sha)
STG=base; if [ ! -f $BASE.ok ]; then stage base $W/base.control
  rm -f $BASE.partial
  PYTHONPATH=$LC/gguf-py $TS $PY $LC/convert_hf_to_gguf.py $HF --outtype bf16 --outfile $BASE.partial > $W/convert.log 2>&1 < /dev/null || fail "convert: $(tail -2 $W/convert.log | tr '\n' ' ')"
  s=$(sha256sum $BASE.partial | cut -c1-64); [ "$s" = "$BASE_SHA" ] || fail "BF16 base sha $s != recorded $BASE_SHA (kept as $BASE.partial)"
  mv $BASE.partial $BASE && touch $BASE.ok && say "V6K_BASE sha ok ${BASE_SHA:0:16}"; fi

# 1. combined imatrix: AC + new cache imatrix
STG=imatrix; if [ ! -s $IMAT ]; then stage imatrix $W/imatrix.control
  # the split-layout cache writes qwen35's linear-attention pairs separately (attn_qkv+attn_gate, ssm_alpha+ssm_beta); b12386 fuses
  # them: v6_imatrix_remap.py (old recipe, used on the AC imatrix) asserts each pair bit-equal and writes it under the fused name
  PYTHONPATH=$LC/gguf-py $PY $V/scripts/v6_imatrix_remap.py $CACHE/imatrix.gguf $W/cache_imatrix_fused.gguf > $W/imatrix_remap.log 2>&1     || fail "cache imatrix remap: $(tail -2 $W/imatrix_remap.log | tr '\n' ' ')"
  $TS $BIN/llama-imatrix -m $BASE --in-file $AC,$W/cache_imatrix_fused.gguf -o $IMAT.partial.gguf -t $NT > $W/imatrix_combine.log 2>&1 < /dev/null || fail "imatrix combine"
  PYTHONPATH=$LC/gguf-py $PY $V/scripts/v6_imatrix_check.py $BASE $IMAT.partial.gguf > $W/imatrix_check.log 2>&1 || fail "imatrix check: $(tail -2 $W/imatrix_check.log | tr '\n' ' ')"
  mv $IMAT.partial.gguf $IMAT && sha256sum $IMAT > $IMAT.sha256 && say "V6K_IMATRIX $(tail -1 $W/imatrix_check.log | cut -c1-160)"; fi

# 2. grow probe -> drop-grow cut (pooled p99, as the old recipe)
STG=grow; if [ ! -s $W/grow_probe/grow_probe.json ]; then stage grow $W/grow_probe/control
  PYTHONPATH=$OMKA $TS $PY -m omk_qad.kfac --model $HF --cache $CACHE --out $W/grow_probe --device cuda:0 --seq 2048 --seed 1 \
    --dense --probe-grow 64 > $W/grow_probe.log 2>&1 < /dev/null || fail "grow probe: $(tail -3 $W/grow_probe.log | tr '\n' ' ')"; fi
CUT=$(python3 -c "import json; print('%.4g' % json.load(open('$W/grow_probe/grow_probe.json'))['pooled']['q0.99'])")
say "V6K_GROW cut $CUT (old recipe 1.475)"

# 3. MLP factors (dense), resumable per pass, OOM -> fewer layers per pass
STG=factors_mlp; LPP=${LPP:-3}
while [ $(ls $FACT/layer_*.pt 2>/dev/null | wc -l) -lt 64 ]; do stage factors_mlp $FACT/control
  PYTHONPATH=$OMKA $TS $PY -m omk_qad.kfac --model $HF --cache $CACHE --out $FACT --device cuda:0 --windows 512 --seq 2048 \
    --seed 1 --layers-per-pass $LPP --down-g diag --dense --drop-grow $CUT >> $W/factors.log 2>&1 < /dev/null; rc=$?
  tail -3 $W/factors.log | grep -q KFAC_DRAINED && drained "$(ls $FACT/layer_*.pt 2>/dev/null | wc -l)/64 layers"
  if [ $rc -ne 0 ]; then
    tail -30 $W/factors.log | grep -q OutOfMemoryError && [ $LPP -gt 1 ] && { LPP=$((LPP - 1)); say "factors OOM -> layers-per-pass $LPP"; continue; }
    fail "factors rc=$rc: $(tail -3 $W/factors.log | tr '\n' ' ')"; fi
done
grep -q KFAC_DONE $W/factors.log || fail "MLP factors: 64 layers but no KFAC_DONE"; say "V6K_FACTORS_MLP $(du -sh $FACT | cut -f1)"

# 4. attention factors, same cache / windows / seed / cut (--match-factors)
STG=factors_attn; LPP=${LPPA:-7}; tries=0
while [ $(ls $FA/layer_*.pt 2>/dev/null | wc -l) -lt 64 ]; do stage factors_attn $FA/control
  tries=$((tries + 1)); [ $tries -gt 6 ] && fail "6 launches, $(ls $FA/layer_*.pt 2>/dev/null | wc -l)/64 layers"
  PYTHONPATH=$OMKA $TS $PY -m omk_qad.kfac --model $HF --cache $CACHE --out $FA --device cuda:0 --windows 512 --seq 2048 --seed 1 \
    --layers-per-pass $LPP --down-g diag --drop-grow $CUT --groups attn --match-factors $FACT >> $W/factors_attn.log 2>&1 < /dev/null; rc=$?
  tail -3 $W/factors_attn.log | grep -q KFAC_DRAINED && drained "$(ls $FA/layer_*.pt 2>/dev/null | wc -l)/64 layers"
  if [ $rc -ne 0 ]; then
    tail -40 $W/factors_attn.log | grep -q OutOfMemoryError && [ $LPP -gt 2 ] && { LPP=$((LPP - 2)); say "attn factors OOM -> $LPP"; continue; }
    fail "attn factors rc=$rc: $(tail -3 $W/factors_attn.log | tr '\n' ' ')"; fi
done
grep -aq KFAC_MATCH $W/factors_attn.log || fail "attention factors: no KFAC_MATCH line"; say "V6K_FACTORS_ATTN $(du -sh $FA | cut -f1)"

# 5. scoring on the NEW eval rows: the expected scored count is fixed by the first scored file (every later score must match it)
EXP=$W/eval_expect_scored
sc(){ [ -s $2 ] && return 0; local e; e=$(cat $EXP 2>/dev/null || echo 0)
  PYTHONPATH=$OMK $TS $PY $SCORER --gguf $1 --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 --n-vocab $NVOCAB --expect-scored $e \
    --device cuda:0 --out $2.tmp > ${2%.json}.log 2>&1 < /dev/null
  if [ ! -s $EXP ]; then n=$(grep -aoE "SCORED_MISMATCH [0-9]+" ${2%.json}.log | awk '{print $2}'); [ -n "$n" ] || return 1; echo $n > $EXP; say "V6K_EXPECT scored $n"; sc $1 $2; return; fi
  grep -aq "GGUF_STUDENT_EVAL OK" ${2%.json}.log && mv $2.tmp $2; }
kl(){ python3 -c "import json; r=json.load(open('$1')); print('%.5f' % r['klk'])"; }
STG=baselines; stage baselines $W/baselines.control
sc $PUB $W/pub_iq2xxs.eval.json || fail "score published IQ2_XXS"
sc $OLDSEED $W/oldseed_attnk.eval.json || fail "score old seed"
say "V6K_BASELINES published IQ2_XXS (old MLP K-FAC) klk $(kl $W/pub_iq2xxs.eval.json); old attn+MLP seed klk $(kl $W/oldseed_attnk.eval.json)"

# 6. seed MLP, then 7. attention on top (resumable per layer via --control; latents saved for the QAD student)
pl(){ grep -a "^KFACR_DONE" $1 | grep -oE "kfac rtn [0-9.]+ final [0-9.]+"; }
STG=seed_mlp; if [ ! -s $W/seed/mlp.gguf ]; then stage seed_mlp $W/seed/mlp.control
  PYTHONPATH=$OMKA $TS $PY -m omk_qad.kfac_round --factors $FACT --base $BASE --imatrix $IMAT --qtype auto --stems dense --ref $PUB \
    --out $W/seed/mlp.gguf --device cuda:0 --llama-cpp $LC --report $W/seed/mlp.json --save-latents $SEED --control $W/seed/mlp.control \
    >> $W/seed/mlp.log 2>&1 < /dev/null; rc=$?
  grep -aq KFACR_DRAINED <(tail -3 $W/seed/mlp.log) && drained "seed MLP"
  [ $rc -eq 0 ] && [ -s $W/seed/mlp.gguf ] || fail "kfac_round mlp rc=$rc: $(tail -3 $W/seed/mlp.log | tr '\n' ' ')"; fi
sc $W/seed/mlp.gguf $W/seed/mlp.eval.json || fail "score seed mlp"
python3 -c "import sys; sys.exit(0 if $(kl $W/seed/mlp.eval.json) <= $(kl $W/pub_iq2xxs.eval.json) else 1)" \
  || fail "new MLP K-FAC klk $(kl $W/seed/mlp.eval.json) worse than the published IQ2_XXS $(kl $W/pub_iq2xxs.eval.json)"
say "V6K_SEED_MLP klk $(kl $W/seed/mlp.eval.json) ($(pl $W/seed/mlp.log))"
STG=seed_attn; if [ ! -s $W/seed/attnk.gguf ]; then stage seed_attn $W/seed/attnk.control
  PYTHONPATH=$OMKA $TS $PY -m omk_qad.kfac_round --factors $FA --base $BASE --imatrix $IMAT --qtype auto --stems attn --ref $W/seed/mlp.gguf \
    --out $W/seed/attnk.gguf --device cuda:0 --llama-cpp $LC --report $W/seed/attnk.json --save-latents $SEED --control $W/seed/attnk.control \
    >> $W/seed/attnk.log 2>&1 < /dev/null; rc=$?
  grep -aq KFACR_DRAINED <(tail -3 $W/seed/attnk.log) && drained "seed attention"
  [ $rc -eq 0 ] && [ -s $W/seed/attnk.gguf ] || fail "kfac_round attn rc=$rc: $(tail -3 $W/seed/attnk.log | tr '\n' ' ')"; fi
# encoder check (bug-1048): only imatrix-free types (Q8_0) must reproduce the reference bytes; every imatrix type differs by
# design because the seed uses the COMBINED AC+cache imatrix while the published/ref tensors used AC only.
grep -a "^KFACR_LAYER" $W/seed/attnk.log | grep -a " Q8_0 " | grep -aq "rtn==ref 0/1" && fail "a Q8_0 (imatrix-free) attention tensor's RTN differs from the reference bytes"
say "V6K_ENCODER Q8_0 rtn==ref $(grep -a "^KFACR_LAYER" $W/seed/attnk.log | grep -a " Q8_0 " | grep -ac "rtn==ref 1/1")/$(grep -a "^KFACR_LAYER" $W/seed/attnk.log | grep -ac " Q8_0 ") (imatrix types differ by design: combined imatrix)"
[ "$(stat -c %s $W/seed/attnk.gguf)" = "$(stat -c %s $PUB)" ] || fail "attnk size != published"
sc $W/seed/attnk.gguf $W/seed/attnk.eval.json || fail "score seed attnk"
python3 -c "import sys; sys.exit(0 if $(kl $W/seed/attnk.eval.json) <= $(kl $W/seed/mlp.eval.json) else 1)" || fail "attention K-FAC made it worse"
say "SEED_DONE attention+MLP K-FAC IQ2_XXS klk $(kl $W/seed/attnk.eval.json) (MLP-only $(kl $W/seed/mlp.eval.json), published $(kl $W/pub_iq2xxs.eval.json), old seed $(kl $W/oldseed_attnk.eval.json))"

# 8. QAD (one epoch over the 6537 windows); the trainer drains at the next step and resumes from its checkpoint
STG=qad; NAME=${QAD_NAME:-qad_v6_onpolicy_e1}; RUN=$Q/$NAME/stage1
[ -e $RUN/final.pt ] && { say "V6K_DONE QAD already complete ($RUN/final.pt)"; state done qad; exit 0; }
active qad $RUN/control $RUN/state.json
SEED_DIR=$SEED SEED_LOG=$LOG IMAT=$IMAT bash $B/v6_qad_onpolicy.sh $NAME ${QAD_STEPS:-6537} 0; rc=$?
[ "$(python3 -c "import json;print(json.load(open('$RUN/state.json')).get('status'))" 2>/dev/null)" = drained ] && drained "QAD step $(python3 -c "import json;print(json.load(open('$RUN/state.json')).get('step'))")"
[ $rc -eq 0 ] && [ -e $RUN/final.pt ] || fail "QAD rc=$rc"
state done qad; say "V6K_DONE QAD $RUN/final.pt"
