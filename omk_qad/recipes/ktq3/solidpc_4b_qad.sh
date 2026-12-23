#!/bin/bash
# bm-934 step 3: Qwen3.5-4B QAD + eval test of the KTQ3_0 dual-trit "r15" grid vs PTQ1_0, solidpc RTX 3090.
# Plan: backup_models/docs/plans/plan_bm934_ktq3_screen_and_4b_qad.md (Part B). LOW PRIORITY: drains on request.
#
#   solidpc_4b_qad.sh status            stage, markers, current process, last log lines, claim
#   solidpc_4b_qad.sh drain             stop the running stage at its next safe boundary (runctl drain / control file /
#                                       kill an eval: its sqlite cache resumes it), wait for exit, release the GPU claim
#   solidpc_4b_qad.sh resume            re-claim solidpc/gpu0 (exclusive, no-perf) if needed, relaunch the chain detached
#   solidpc_4b_qad.sh chain             (what resume runs) every stage in order; finished stages are skipped by marker
#   solidpc_4b_qad.sh smoke             BF16 greedy HE+15 / LCB-5 / BFCL-5 smoke (eval setup sanity)
#   solidpc_4b_qad.sh preflight ARM BS ACCUM   5 train steps of ARM (ptq1|r15) into $W/preflight/ARM_bsBS_aACCUM
#
# Stages (chain log $W/logs/chain.log, marker lines K4B_<STAGE> START|DONE|FAIL|DRAINED):
#   CACHE   teacher top-64 cache = the committed M6 recipe (omk/models/qwen3.5-4b/recipe_m6.yaml cache: block),
#           corpus verified against the committed manifests (logs/corpus_verify.log), paths -> $W/data
#   BASE    BF16 GGUF of the HF model (kfac_round W0, the eval BF16 model, the stock-quant source)
#   GROW    K-FAC drop-grow probe (64 windows) -> pooled q0.99 = --drop-grow
#   FACTORS K-FAC factors, dense MLP + attention (omk_qad.kfac --dense --groups mlp,attn), 512 windows x 1024
#   SEED_<ARM>  kfac_round GPTQ + STE 40 @ 0.01 in the layout's folded basis: PTQ1_0 (arm ptq1) / R15 (arm r15)
#   TRAIN_<ARM> omk_qad.train 2,400 steps, M6 tern recipe (lr 6e-5 kl warmup 200 guard 3.0/3/25), seeded, lm_head
#               (tied embedding, Q6_K) frozen in both arms
#   EXPORT_<ARM> served weights in the model basis (fp32 HF) -> F16 GGUF (stock llama.cpp)
#   QUANTS  Q6_K / Q5_K_M / Q4_K_M / Q3_K_M of the BF16 GGUF with the cache imatrix (archived next to them)
#   EVAL_<MODEL>_<TEMPLATE>  omk_eval --backend llama, greedy frozen templates, sqlite cache (resumable)
set -uo pipefail

W=${K4B_W:-/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b}
OMK=${K4B_OMK:-$(cat "$W/CODE" 2>/dev/null)}         # a git-archived tree of omk-model-optimizer (COMMIT inside)
PY=/root/anaconda3/envs/omk-modelopt-q4/bin/python
EPY=/root/anaconda3/envs/omnimergekit/bin/python
EVAL=/shared/dev/omnimergekit/eval/omk_eval.py
LC=/opt/llama.cpp
MODEL=$W/models/Qwen3.5-4B
D=$W/data
LAYOUT=$W/layout/layout_ptq1.pt
CACHE=$W/cache
BASE=$W/gguf/Qwen3.5-4B-BF16.gguf
K=$W/kfac
FACT=$K/factors_mlp_attn_w512_s1024
LOG=$W/logs/chain.log
PORT=8131
CLAIM_RES=solidpc/gpu0
ARMS=(ptq1 r15)
STEPS=${K4B_STEPS:-2400}
BS=$(cat "$W/BS" 2>/dev/null || echo 2)
ACCUM=$(cat "$W/ACCUM" 2>/dev/null || echo 4)
SDT=$(cat "$W/STATE_DTYPE" 2>/dev/null || echo fp32)   # --state-dtype of the --accum gradient sum (fp32 = 14.3 GB here)
BFCL_TPL=$OMK/omk_qad/recipes/ktq3/templates/agentic_bfcl_composite_k4b.yaml
# cohort order: $W/ORDER overrides (one line of variants, e.g. owner 2026-12-21: q4_k_m q3_k_m first)
# cohort templates: $W/TEMPLATES overrides (one line, space separated), e.g. humanevalplus_full_think for HE+ with thinking
# an entry TEMPLATE:off = served with omk_eval's llama default (--reasoning off) into evals/<model>_reasoning_off; plain
# HE+ entries get thinking ON (THINK_META). BF16 smoke 2026-12-19: HE+15 off 13/15, thinking-on 5/15 with 7/15 stuck at
# the 12,287-token budget -> both HE+ bases are kept in the cohort until the owner picks one.
[ -s "$W/TEMPLATES" ] && read -r -a TEMPLATES < "$W/TEMPLATES" \
  || TEMPLATES=(humanevalplus_full:off humanevalplus_full lcb_medium_100_v4 "$BFCL_TPL")
# BFCL V3 composite: the canonical template + the 'cache' key omk_eval's loader requires (recipes/ktq3/templates/);
# harness env (inspect_ai 0.3.263, inspect_evals @360484a0, openai) built on the array: $W/harness/venv
tname() { basename "${1%.yaml}"; }  # results dir name of a template (a path's file stem)
purge_lcb() {  # cached null LCB rows a killed eval leaves (see lcb_purge_null.py)
  local dbs; mapfile -t dbs < <(ls "$W"/evals/*/lcb_*/*/sqlite_cache/*.db "$W"/smoke/*/lcb_*/*/sqlite_cache/*.db 2>/dev/null)
  [ ${#dbs[@]} -gt 0 ] && "$EPY" "$OMK/omk_qad/recipes/ktq3/lcb_purge_null.py" "${dbs[@]}" | tee -a "$LOG"
}
# $W/EVAL_ARGS (one line): extra omk_eval args for every cohort cell, e.g. a sampler profile if the owner picks one
# (BF16 greedy thinking-on smoke loops on LCB: 2 of 3 fresh problems ran to the 16k cap repeating a line)
# HE+ thinking ON on llama (owner: thinking on; plan B.5): omk_eval's llama default for code benches is --reasoning off,
# so the HE+ templates get the same override lcb_medium_100_v4 carries (deepseek reasoning format + budget 12288)
THINK_META='{"backend_args.llama_extra_replace": true, "backend_args.llama_extra": ["--reasoning-format", "deepseek", "--reasoning-budget", "12288"]}'
meta_for() { case "$1" in humanevalplus*) printf '%s\n' --metadata "$THINK_META";; esac; }
# solidpc omnimergekit env: lm-eval imports torch (system libstdc++) before sqlite3 (conda ICU needs CXXABI_1.3.15)
EVAL_ENV=(CUDA_VISIBLE_DEVICES=0 OMK_AGENTIC_ENV=$W/harness/venv LD_PRELOAD=/root/anaconda3/envs/omnimergekit/lib/libstdc++.so.6
          LM_EVAL_BIN=/root/anaconda3/envs/omnimergekit/bin/lm-eval PATH=/root/anaconda3/envs/omnimergekit/bin:$PATH)
QUANTS=(Q6_K Q5_K_M Q4_K_M Q3_K_M)
GPU_ENV=(CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.6
         PATH=/usr/local/cuda-12.6/bin:$PATH PYTHONPATH=$OMK OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
         TOKENIZERS_PARALLELISM=false WANDB_MODE=offline)
NICE=(nice -n 10 ionice -c2 -n7)

# the committed M6 cache recipe (recipe_m6.yaml / runs/m6_qwen35_4b/cache/cache.json), data paths -> $D
DATA="$D/atomicchat/ornith-1.5-9b/calib_train.txt=0.248,$D/fineweb/sample_10BT_000_00000.parquet=0.20,$D/corpus_v1/train_code.jsonl=0.08,$D/corpus_v1/train_tech.jsonl=0.04,$D/corpus_v1/train_general.jsonl=0.05,$D/corpus_v1/agent_train.jsonl=0.03,$D/mix_v1/opencode.train.jsonl=0.15,$D/mix_v1/swe_agentless.train.jsonl=0.075,$D/mix_v1/cp_reasoning.train.jsonl=0.075,$D/mix_v1/exercism_sql.train.jsonl=0.05"
EDATA="$D/corpus_v1/eval_code.jsonl,$D/corpus_v1/eval_tech.jsonl,$D/corpus_v1/eval_general.jsonl,$D/corpus_v1/agent_eval.jsonl,$D/mix_v1/opencode.eval.jsonl,$D/mix_v1/swe_agentless.eval.jsonl,$D/mix_v1/cp_reasoning.eval.jsonl,$D/mix_v1/exercism_sql.eval.jsonl"

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
mark() { [ -f "$W/markers/$1.done" ]; }
done_() { mkdir -p "$W/markers"; date -u +%FT%TZ > "$W/markers/$1.done"; say "K4B_$1 DONE ${2:-}"; }
drained() { [ -f "$W/DRAIN" ]; }
stage() { echo "$1 ${2:-}" > "$W/STAGE"; }   # name + how to drain it (runctl dir | control file | eval)

run_stage() {  # NAME DRAINKIND:TARGET LOGFILE cmd...  -> 0 ok, 75 drained, else fail (the chain stops)
  local name=$1 how=$2 lf=$3; shift 3
  say "K4B_$name START $(printf '%q ' "$@" | cut -c1-600)"
  stage "$name" "$how"
  setsid "$@" >> "$lf" 2>&1 < /dev/null 9>&- &  # no job control: setsid makes the child its own group leader (pid == pgid)
  local pid=$!
  echo "$pid" > "$W/PID"
  wait "$pid"; local rc=$?
  rm -f "$W/PID"
  if drained; then say "K4B_$name DRAINED rc $rc (resume: $0 resume)"; return 75; fi
  if [ "$rc" != 0 ]; then say "K4B_$name FAIL rc $rc: $(tail -n 3 "$lf" | tr '\n' ' ' | cut -c1-400)"; return "$rc"; fi
  return 0
}

perf_wait() {  # CPU-heavy work beside another session's measurement on solidpc: wait (logged)
  while ! claude-hooks-res perf-check solidpc > /dev/null 2>&1; do
    say "K4B_PERF_WAIT a perf measurement runs on solidpc; retry in 5 min"; sleep 300; drained && return 1
  done
}

train_args() {  # ARM -> the trainer flags of that arm (preflight and the real run share them)
  local arm=$1
  local extra=()
  [ "$arm" = r15 ] && extra=(--grid-table r15)
  echo --phase train --mode qad --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" --device cuda:0 \
    --llama-cpp "$LC" --lr 6e-5 --loss kl --steps "$STEPS" --warmup 200 --eval-every 300 --save-every 100 \
    --ternary-method top:86 --guard-ratio 3.0 --guard-patience 3 --guard-every 25 --seed 0 \
    --init-latents "$W/seeds/$arm" --train-classes attention,dense_mlp,linear_attn,other,small_proj,vectors \
    --train-norms yes "${extra[@]}"
}

maybe_reexec() {  # a newer code tree in $W/CODE (pushed fix) takes over at the next stage boundary
  local cur; cur=$(cat "$W/CODE" 2>/dev/null)
  local me; me=$(readlink -f "$0")  # a relaunch through an older script copy (e.g. a watcher that cached its path) counts too
  if [ -n "$cur" ] && [ -f "$cur/COMMIT" ] && { [ "$cur" != "$OMK" ] || [ "$me" != "$(readlink -f "$cur/omk_qad/recipes/ktq3/solidpc_4b_qad.sh")" ]; }; then
    say "K4B_CHAIN REEXEC $(cat "$OMK/COMMIT") -> $(cat "$cur/COMMIT")"
    exec 9>&-
    exec bash "$cur/omk_qad/recipes/ktq3/solidpc_4b_qad.sh" chain
  fi
}

chain() {
  mkdir -p "$W/logs" "$W/markers" "$W/gguf" "$K" "$W/seeds" "$W/runs" "$W/export" "$W/evals"
  [ -n "$OMK" ] && [ -f "$OMK/COMMIT" ] || { say "K4B_CHAIN FAIL no code tree (\$W/CODE -> archived tree with COMMIT)"; exit 1; }
  cd "$W" || exit 1
  exec 9> "$W/chain.lock"; flock -n 9 || { say "K4B_CHAIN REFUSED another chain holds $W/chain.lock"; exit 1; }
  echo $$ > "$W/CHAIN_PID"
  say "K4B_CHAIN START code $(cat "$OMK/COMMIT") tree $OMK bs $BS accum $ACCUM state $SDT steps $STEPS"
  grep -q ALL_OK.True "$W/logs/corpus_verify.log" 2>/dev/null || { say "K4B_CHAIN FAIL corpus not verified"; exit 1; }

  if ! mark CACHE; then
    perf_wait || exit 0
    run_stage CACHE "runctl:$CACHE" "$W/logs/cache.log" env "${GPU_ENV[@]}" "${NICE[@]}" \
      claude-hooks-res run solidpc:shared -r "bm-934 4B teacher cache (CPU data prep + GPU)" --ttl 3h --no-perf -- \
      "$PY" -W ignore -m omk_qad.train --phase cache --mode qad --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" \
      --data "$DATA" --eval-data "$EDATA" --n-seq 19500 --n-eval 16 --seq 1024 --shard 1000 --topk 64 --seed 0 \
      --cache-bs 4 --imatrix-seqs 256 --imatrix auto --device cuda:0 --llama-cpp "$LC" || exit $?
    [ -s "$CACHE/eval.pt" ] && [ -s "$CACHE/imatrix.gguf" ] && [ -s "$CACHE/imatrix.folded.pt" ] \
      || { say "K4B_CACHE FAIL eval.pt / imatrix.gguf / imatrix.folded.pt missing"; exit 1; }
    done_ CACHE "$(ls "$CACHE"/train_*.pt | wc -l) shards"
  fi
  drained && exit 0

  if ! mark BASE; then
    run_stage BASE "kill" "$W/logs/base_gguf.log" "${NICE[@]}" "$EPY" "$LC/convert_hf_to_gguf.py" "$MODEL" \
      --outtype bf16 --outfile "$BASE.partial" || exit $?
    mv "$BASE.partial" "$BASE" && done_ BASE "$(stat -c %s "$BASE") bytes"
  fi

  if ! mark GROW; then
    run_stage GROW "kill" "$W/logs/grow_probe.log" env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac --model "$MODEL" \
      --cache "$CACHE" --out "$K/grow_probe" --device cuda:0 --seq 1024 --seed 1 --dense --groups mlp,attn \
      --probe-grow 64 || exit $?
    done_ GROW "pooled q0.99 $("$PY" -c "import json;print(json.load(open('$K/grow_probe/grow_probe.json'))['pooled']['q0.99'])")"
  fi
  DROP_GROW=$("$PY" -c "import json;print(json.load(open('$K/grow_probe/grow_probe.json'))['pooled']['q0.99'])")

  if ! mark FACTORS; then
    run_stage FACTORS "runctl:$FACT" "$W/logs/factors.log" env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac \
      --model "$MODEL" --cache "$CACHE" --out "$FACT" --device cuda:0 --windows 512 --seq 1024 --seed 1 \
      --layers-per-pass 4 --down-g diag --dense --groups mlp,attn --drop-grow "$DROP_GROW" || exit $?
    done_ FACTORS "drop-grow $DROP_GROW $(ls "$FACT"/layer_*.pt | wc -l) layers"
  fi
  drained && exit 0

  for arm in "${ARMS[@]}"; do
    local qt=PTQ1_0; [ "$arm" = r15 ] && qt=R15
    if ! mark "SEED_$arm"; then
      run_stage "SEED_$arm" "control:$W/seeds/$arm.control" "$W/logs/seed_$arm.log" env "${GPU_ENV[@]}" "$PY" -W ignore \
        -m omk_qad.kfac_round --factors "$FACT" --base "$BASE" --imatrix "$CACHE/imatrix.gguf" --qtype "$qt" \
        --stems dense_attn --ternary-layout "$LAYOUT" --imatrix-folded "$CACHE/imatrix.folded.pt" --method gptq \
        --ste 40 --lr 0.01 --save-latents "$W/seeds/$arm" --report "$W/seeds/$arm.report.json" \
        --control "$W/seeds/$arm.control" --device cuda:0 --llama-cpp "$LC" || exit $?
      done_ "SEED_$arm" "$(ls "$W/seeds/$arm"/layer_*.pt | wc -l) files; $(grep KFACR_DONE "$W/logs/seed_$arm.log" | tail -1)"
    fi
    drained && exit 0
  done

  maybe_reexec
  if ! mark SMOKE; then  # owner: a short greedy BF16 HE+/LCB smoke (thinking on) before the cohort; BFCL 5 as setup check
    stage SMOKE eval
    smoke
    drained && exit 0
    # BFCL is not gated: omnimergekit's template_loader (bd0b9de) lacks backend 'agentic' in KNOWN_BACKENDS, so
    # omk_eval refuses every agentic template on this host until that one-word fix lands (owner/repo decision)
    for t in bf16_reasoning_off/humanevalplus_15 bf16/humanevalplus_15 bf16/lcb_medium_100_v4; do
      python3 -c "import json,glob,sys;sys.exit(json.load(open(glob.glob('$W/smoke/$t/*/summary.json')[0])).get('score') is None)" \
        2>/dev/null || { say "K4B_SMOKE FAIL $t has no score (logs/smoke_$t.log)"; exit 1; }
    done
    done_ SMOKE "$(for f in "$W"/smoke/bf16/*/*/summary.json; do python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[1].split('/')[-3],d.get('score'),d.get('metric'),(d.get('sampler') or {}).get('name'),end='; ')" "$f"; done)"
  fi

  maybe_reexec
  if ! mark PREFLIGHT; then  # 5 steps per arm at bs 2 x accum 4; bs 1 x accum 8 if either arm fails or peaks > 23 GiB
    local cfg ok
    # 3090 measured 2026-12-19: bs 2 x 4 and bs 1 x 8 both OOM with the fp32 accumulation buffer (3.57B trained params
    # x 4 B = 14.3 GB next to the 7.85 GiB of latents) -> bf16 gradient sum (same for both arms)
    # bf16 state still OOMs (bs 2x4, 1x8: 20.6 GiB allocated, dies in the loss). accum 1 has no buffer at all (on_grad
    # applies the update at once) -> bs 8 x accum 1 = M6's own recipe setting (recipe_m6.yaml train.bs 8), 8 rows/update
    for cfg in "8 1 fp32"; do  # tried: fp32 2x4/1x8, bf16 2x4/1x8 -> preflight/ptq1_bs*_a*.log, all OOM
      set -- $cfg; ok=1
      for arm in "${ARMS[@]}"; do
        stage "PREFLIGHT_$arm" "kill"; say "K4B_PREFLIGHT_$arm START bs $1 accum $2 state $3"
        preflight "$arm" "$1" "$2" "$3" >> "$LOG"
        local pl="$W/preflight/${arm}_bs$1_a$2_$3.log" res
        res=$(grep -a PEAK_MEM "$pl" | tail -1 | grep -oE 'reserved=[0-9.]+' | cut -d= -f2)
        say "K4B_PREFLIGHT_$arm bs $1 accum $2 state $3 peak reserved ${res:-none} GiB; $(grep -a -E '^.{0,40}step [0-9]+ loss' "$pl" | tail -1 | cut -c1-240)"
        drained && exit 0
        if [ -z "$res" ] || [ ! -s "$W/preflight/${arm}_bs$1_a$2_$3/stage1/last.pt" ] \
           || python3 -c "import sys; sys.exit(0 if float('$res') > 23.0 else 1)"; then ok=0; break; fi
      done
      [ "$ok" = 1 ] && break
    done
    [ "$ok" = 1 ] || { say "K4B_PREFLIGHT FAIL bs 8 x accum 1 does not fit either (logs $W/preflight/)"; exit 1; }
    echo "$1" > "$W/BS"; echo "$2" > "$W/ACCUM"; echo "$3" > "$W/STATE_DTYPE"; BS=$1; ACCUM=$2; SDT=$3
    # the export path of the grid arm on the 5-step checkpoint (the approved --grid-table export) before any long run
    run_stage EXPORT_SMOKE "kill" "$W/logs/export_smoke.log" env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train \
      --phase export --mode qad --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" --device cuda:0 --llama-cpp "$LC" \
      --ternary-method top:86 --load "$W/preflight/r15_bs$1_a$2_$3/stage1/last.pt" --out-hf "$W/preflight/r15_export_hf" \
      --out-hf-dtype fp32 --out "$W/preflight/r15_bs$1_a$2_$3" --grid-table r15 || exit $?
    run_stage EXPORT_SMOKE_GGUF "kill" "$W/logs/export_smoke.log" "${NICE[@]}" "$EPY" "$LC/convert_hf_to_gguf.py" \
      "$W/preflight/r15_export_hf" --outtype f16 --outfile "$W/preflight/r15_export_smoke-F16.gguf" || exit $?
    done_ PREFLIGHT "bs $BS accum $ACCUM state $SDT; export smoke $W/preflight/r15_export_smoke-F16.gguf"
  fi
  drained && exit 0

  for arm in "${ARMS[@]}"; do
    mark "TRAIN_$arm" || maybe_reexec
    if ! mark "TRAIN_$arm"; then
      # shellcheck disable=SC2046
      run_stage "TRAIN_$arm" "runctl:$W/runs/$arm" "$W/logs/train_$arm.log" env "${GPU_ENV[@]}" "$PY" -W ignore \
        -m omk_qad.train $(train_args "$arm") --bs "$BS" --accum "$ACCUM" --state-dtype "$SDT" --out "$W/runs/$arm" || exit $?
      [ -s "$W/runs/$arm/stage1/final.pt" ] || { say "K4B_TRAIN_$arm FAIL no final.pt"; exit 1; }
      done_ "TRAIN_$arm" "$(grep -E 'EVAL|eval' "$W/logs/train_$arm.log" | tail -1 | cut -c1-300)"
    fi
    drained && exit 0
  done

  for arm in "${ARMS[@]}"; do
    mark "EXPORT_$arm" || maybe_reexec
    if ! mark "EXPORT_$arm"; then
      local extra=(); [ "$arm" = r15 ] && extra=(--grid-table r15)
      rm -rf "$W/export/${arm}_hf.partial"
      run_stage "EXPORT_$arm" "kill" "$W/logs/export_$arm.log" env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train \
        --phase export --mode qad --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" --device cuda:0 --llama-cpp "$LC" \
        --ternary-method top:86 --load "$W/runs/$arm/stage1/final.pt" --out-hf "$W/export/${arm}_hf.partial" \
        --out-hf-dtype fp32 --out "$W/runs/$arm" "${extra[@]}" || exit $?
      rm -rf "$W/export/${arm}_hf" && mv "$W/export/${arm}_hf.partial" "$W/export/${arm}_hf"
      run_stage "GGUF_$arm" "kill" "$W/logs/export_$arm.log" "${NICE[@]}" "$EPY" "$LC/convert_hf_to_gguf.py" \
        "$W/export/${arm}_hf" --outtype f16 --outfile "$W/gguf/Qwen3.5-4B-$arm-qad-F16.gguf.partial" || exit $?
      mv "$W/gguf/Qwen3.5-4B-$arm-qad-F16.gguf.partial" "$W/gguf/Qwen3.5-4B-$arm-qad-F16.gguf"
      done_ "EXPORT_$arm" "$W/gguf/Qwen3.5-4B-$arm-qad-F16.gguf"
    fi
    drained && exit 0
  done

  maybe_reexec
  if ! mark QUANTS; then
    cp -n "$CACHE/imatrix.gguf" "$W/gguf/imatrix.Qwen3.5-4B.cache_m6.gguf"
    for q in "${QUANTS[@]}"; do
      local f="$W/gguf/Qwen3.5-4B-$q.gguf"
      [ -s "$f" ] && continue
      run_stage "QUANT_$q" "kill" "$W/logs/quant_$q.log" "${NICE[@]}" "$LC/build/bin/llama-quantize" \
        --imatrix "$W/gguf/imatrix.Qwen3.5-4B.cache_m6.gguf" "$BASE" "$f.partial" "$q" 12 || exit $?
      mv "$f.partial" "$f"
    done
    done_ QUANTS "${QUANTS[*]}"
  fi
  drained && exit 0

  local -A GG=([bf16]=$BASE [q6_k]=$W/gguf/Qwen3.5-4B-Q6_K.gguf [q5_k_m]=$W/gguf/Qwen3.5-4B-Q5_K_M.gguf
               [q4_k_m]=$W/gguf/Qwen3.5-4B-Q4_K_M.gguf [q3_k_m]=$W/gguf/Qwen3.5-4B-Q3_K_M.gguf
               [ptq1_qad]=$W/gguf/Qwen3.5-4B-ptq1-qad-F16.gguf [r15_qad]=$W/gguf/Qwen3.5-4B-r15-qad-F16.gguf
               [r15s16_c2_qad]=$W/gguf/Qwen3.5-4B-r15s16-c2-step800-F16.gguf  # bm-934 owner 12-22 07:03 "eval ktq3"
               [r15s16_c2_2400_qad]=$W/gguf/Qwen3.5-4B-r15s16-c2_2400-step2400-F16.gguf  # bm-934 c2 2400-step rerun
               [r15s16_c2_lr3e6_qad]=$W/gguf/Qwen3.5-4B-r15s16-c2_lr3e6-step800-F16.gguf)  # bm-934 owner 12-23 LR 3e-6 test
  local order=(r15_qad ptq1_qad bf16 q4_k_m q3_k_m q5_k_m q6_k)  # $W/ORDER (one line) overrides; unknown names refuse
  [ -s "$W/ORDER" ] && read -r -a order < "$W/ORDER"
  for v in "${order[@]}"; do [ -n "${GG[$v]:-}" ] || { say "K4B_CHAIN FAIL ORDER names unknown variant $v"; exit 1; }; done
  for v in "${order[@]}"; do
    for tm in "${TEMPLATES[@]}"; do
      local t=${tm%%:*} rd="$W/evals/$v" tag meta=()
      tag=$(tname "$t")
      if [ "$tm" != "$t" ]; then rd="$W/evals/${v}_reasoning_off"; tag="${tag}_reasoning_off"
      else mapfile -t meta < <(meta_for "$t"); fi
      mark "EVAL_${v}_$tag" && continue
      maybe_reexec
      local quant=$v; case $v in *_qad) quant=f16;; esac
      purge_lcb
      local extra=(); [ -s "$W/EVAL_ARGS" ] && read -r -a extra < "$W/EVAL_ARGS"  # owner's sampler choice etc.
      run_stage "EVAL_${v}_$tag" "eval" "$W/logs/eval_${v}_$tag.log" env "${EVAL_ENV[@]}" \
        "$EPY" "$EVAL" --backend llama --template "$t" --quant "$quant" --model "${GG[$v]}" --tokenizer "$MODEL" \
        --served-name "qwen35_4b_$v" --port "$PORT" --results-dir "$rd" --gpus 0 "${meta[@]}" "${extra[@]}"
      local rc=$?
      drained && exit 0
      local s; s=$(ls "$rd/$(tname "$t")"/*/summary.json 2>/dev/null | head -1)
      if ! { [ -n "$s" ] && python3 -c "import json,sys;sys.exit(json.load(open('$s')).get('score') is None)"; }; then
        case "$tag" in agentic*) say "K4B_EVAL_${v}_$tag WARN rc $rc no score (BFCL is non-blocking; retried on the next chain run)"; continue;; esac
        say "K4B_EVAL_${v}_$tag FAIL rc $rc no score in summary.json ($s)"; exit 1
      fi
      done_ "EVAL_${v}_$tag" "$(python3 -c "import json;d=json.load(open('$s'));print('score',d.get('score'),d.get('metric'),d.get('filter'),'sampler',(d.get('sampler') or {}).get('name'))")"
    done
  done
  say "K4B_CHAIN DONE all stages"
}

drain() {
  touch "$W/DRAIN"
  read -r name how < "$W/STAGE" 2>/dev/null || { echo "no stage recorded"; }
  local pid; pid=$(cat "$W/PID" 2>/dev/null)
  say "K4B_DRAIN requested: stage ${name:-?} ($how) pid ${pid:-none}"
  case "$how" in
    runctl:*) env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl drain "${how#runctl:}" --wait ;;
    control:*) echo drain > "${how#control:}" ;;
    *) # an eval: stop the LCB shim BEFORE its server, or every pending problem is cached as a failure
       for p in $(ps -ww -eo pid,args | awk '/[l]cb_llama_server.py/ && /localhost:'"$PORT"'/ {print $1}'); do
         kill -KILL "$p" 2>/dev/null; done
       [ -n "$pid" ] && kill -TERM -- "-$pid" 2>/dev/null ;;
  esac
  # wait for the stage process group, then make sure no eval llama-server of this chain is left on $PORT
  for _ in $(seq 1 360); do [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || break; sleep 5; done
  for p in $(ps -ww -eo pid,args | awk -v port="--port $PORT" '/[l]lama-server/ && index($0, port) {print $1}'); do
    kill -TERM "$p" 2>/dev/null; done
  purge_lcb
  local cp; cp=$(cat "$W/CHAIN_PID" 2>/dev/null)
  for _ in $(seq 1 60); do [ -n "$cp" ] && kill -0 "$cp" 2>/dev/null || break; sleep 5; done
  local claim; claim=$(cat "$W/CLAIM" 2>/dev/null)
  if [ -n "$claim" ]; then
    claude-hooks-res release --claim "$claim" && say "K4B_DRAIN released claim $claim" \
      || say "K4B_DRAIN could not release claim $claim (release it from the owning session)"
  fi
  say "K4B_DRAIN done: GPU free (nvidia-smi: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 0))"
}

resume() {
  if ! claude-hooks-res status 2>/dev/null | grep -q "HELD  $CLAIM_RES:exclusive.*bm-934"; then
    local out; out=$(claude-hooks-res acquire "$CLAIM_RES:exclusive" -r "bm-934 KTQ3 4B QAD test (LOW PRIORITY: drains on request for opencoti/xollama)" --ttl 48h --no-perf 2>&1) \
      || { echo "claim refused: $out"; exit 1; }
    echo "$out" | grep -oE '[0-9a-f]{12}' | head -1 > "$W/CLAIM"
  fi
  rm -f "$W/DRAIN"
  cd "$W" || exit 1  # never the repo checkout: python -m puts the cwd first on sys.path (the archived tree must win)
  ( setsid nohup bash "$0" chain < /dev/null >> "$W/logs/chain.out" 2>&1 & ) > /dev/null 2>&1
  sleep 2; echo "chain relaunched: $(cat "$W/CHAIN_PID" 2>/dev/null); log $LOG"
}

status() {
  echo "stage: $(cat "$W/STAGE" 2>/dev/null)  pid: $(cat "$W/PID" 2>/dev/null)  chain: $(cat "$W/CHAIN_PID" 2>/dev/null) \
$(kill -0 "$(cat "$W/CHAIN_PID" 2>/dev/null)" 2>/dev/null && echo alive || echo not-running)  drain flag: $([ -f "$W/DRAIN" ] && echo yes || echo no)"
  echo "markers: $(ls "$W/markers" 2>/dev/null | sed 's/.done//' | tr '\n' ' ')"
  echo "claim: $(cat "$W/CLAIM" 2>/dev/null)  code: $(cat "$OMK/COMMIT" 2>/dev/null)"
  grep -E "K4B_" "$LOG" 2>/dev/null | tail -n 8
  read -r name _ < "$W/STAGE" 2>/dev/null
  case "$name" in TRAIN_*) grep -E "^step|STEP|loss" "$W/logs/train_${name#TRAIN_}.log" | tail -n 3;; esac
}

smoke() {  # HE+ 15 both bases (llama canonical = reasoning off; _think = thinking on), LCB-100-v4 x5 (the cohort template, thinking on; lcb_medium_5 is reasoning off on llama), BFCL-5
  local spec t lim rc
  local meta
  purge_lcb
  for spec in humanevalplus_15:off humanevalplus_15:think lcb_medium_100_v4:5 "$BFCL_TPL:5"; do
    t=${spec%:*}; lim=(); meta=(); local rd="$W/smoke/bf16"
    case "${spec##*:}" in off) rd="$W/smoke/bf16_reasoning_off";; think) mapfile -t meta < <(meta_for "$t");;
                         *) lim=(--limit "${spec##*:}");; esac
    if [ "$t" = lcb_medium_100_v4 ]; then  # the llama LCB shim ignores --limit (runs all 100, one at a time, ~5 min each):
      lim=(); meta=(--metadata "$("$EPY" -c "import json;print(json.dumps({'selection.task_ids': json.load(open('/shared/dev/omnimergekit/eval/lcb/lcb_medium_100_taskids.json'))[:${spec##*:}]}))")")
    fi  # the first N ids of the cohort list via selection.task_ids (inline wins over task_ids_file)
    ls "$rd/$(tname "$t")"/*/summary.json > /dev/null 2>&1 \
      && python3 -c "import json,glob,sys;sys.exit(json.load(open(glob.glob('$rd/$(tname "$t")/*/summary.json')[0])).get('score') is None)" \
      && continue
    say "K4B_SMOKE START $(tname "$t") ${spec##*:}"
    env "${EVAL_ENV[@]}" "$EPY" "$EVAL" 9>&- --backend llama --template "$t" --quant bf16 \
      --model "$BASE" --tokenizer "$MODEL" --served-name qwen35_4b_bf16 --port "$PORT" --results-dir "$rd" \
      --gpus 0 "${lim[@]}" "${meta[@]}" >> "$W/logs/smoke_$(tname "$t")_${spec##*:}.log" 2>&1 < /dev/null
    rc=$?
    local sl="$W/logs/smoke_$(tname "$t")_${spec##*:}.log"
    say "K4B_SMOKE END $(tname "$t") ${spec##*:} rc $rc $(grep -a OMK_BENCH_FINISH "$sl" | tail -1 | grep -oE 'score=[^ ]+ dur_s=[^ ]+') $(grep -a 'llama extras' "$sl" | tail -1 | grep -oE "\[.*\]" | head -1)"
    drained && return
  done
}

preflight() {  # ARM BS ACCUM STATE_DTYPE
  local arm=$1 bs=$2 acc=$3 sdt=${4:-fp32} out="$W/preflight/${1}_bs${2}_a${3}_${4:-fp32}"
  mkdir -p "$W/preflight"
  # shellcheck disable=SC2046
  env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train $(train_args "$arm") --bs "$bs" --accum "$acc" --state-dtype "$sdt" --stop-at 5 \
    --out "$out" > "$out.log" 2>&1 < /dev/null 9>&-
  echo "rc $? log $out.log"
}

case "${1:-}" in
  chain) chain ;;
  drain) drain ;;
  resume) resume ;;
  status) status ;;
  smoke) smoke ;;
  preflight) shift; preflight "$@" ;;
  *) sed -n 2,26p "$0"; exit 2 ;;
esac
