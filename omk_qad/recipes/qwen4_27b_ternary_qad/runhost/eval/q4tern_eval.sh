#!/bin/bash
# bm-926 benchmark cohort for Qwen4-27B-A3B-Coder ternary (owner 2026-12-24 "go"): one GGUF on one bs2 GPU, opencoti r35
# engine (2612240941001, copied from opencoti's RC dir), greedy, MTP OFF (--spec-type none) on every file so scores compare.
# Two server phases: THINK ON (--reasoning-format deepseek --reasoning-budget 12288): humanevalplus_full_think,
# lcb_v6_mix_100, ifeval_100. THINK OFF (--reasoning off): mbpp_plus_full, multipl_e_100 (+ reasoning_effort off kwargs as
# in gguf27_canary_gpu.sh), cybermetric_500, wmdp_cyber_500. Each phase starts with a reasoning probe (must reason / must
# not). Results $OUT/NAME/<template>/summary.json. RESUMABLE: a bench with summary.json is skipped; a partial bench resumes
# from the omk_eval SQLite cache. DRAIN: touch $OUT/DRAIN (stops after the running bench) or `q4tern_eval.sh stop NAME`
# (stops the server now; rerun = resume). Lines Q4E_* in $OUT/q4tern_eval.log.
#   q4tern_eval.sh NAME GGUF GPU PORT [SRV_EXTRA...]
set -u
OUT=${Q4E_OUT:-/mnt/sdc/ml/qwen4/evals/results}; ENG=/mnt/sdc/omk-model-optimizer/opencoti_c14r35rc/eng; BUILD=2612240941001
REPO=/mnt/sdc/ml/qwen4/evals/omk-3c25744; PYO=/srv/ml/envs/envs/omnimergekit/bin/python; META=/mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder
L=$OUT/q4tern_eval.log; mkdir -p "$OUT"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
if [ "${1:-}" = stop ]; then PORT=${3:?usage: stop NAME PORT}; e=$(ps -eo pid,args | awk -v p="--port $PORT " '/[o]pencoti-llamafile-0\.10\.5-c14-bare/ && index($0, p) {print $1}'); [ -n "$e" ] && kill -TERM $e && echo "stopped engine $e"; exit 0; fi
N=${1:?name}; F=${2:?gguf}; G=${3:?gpu}; PORT=${4:?port}; shift 4; SRV_EXTRA=("$@")
O=$OUT/$N; mkdir -p "$O" "$O/home"
export HF_ALLOW_CODE_EVAL=1 XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp HF_HOME=/mnt/sdc/envs/.cache/huggingface
PYLIB=$(dirname "$(dirname "$PYO")")/lib
# datasets 4.8.5 overlay (pip --target, --no-deps): the env's 4.3.0 cannot read the Hub's dataset_info for google/IFEval
# (feature type "Json", added after 4.3; "Feature type 'Json' not found", bs2 2026-12-24)
DSO=/mnt/sdc/ml/qwen4/evals/pydeps_ds485
EVENV=(env "PATH=$(dirname "$PYO"):$PATH" "LD_LIBRARY_PATH=$PYLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "PYTHONPATH=$DSO")
score() { python3 -I -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));d=json.load(open(f[-1])) if f else {};print(d.get('score','no-summary'), d.get('metric',''), (d.get('sampler') or {}).get('name',''))" "$1" 2>/dev/null; }
done_bench() {  # a bench is done only when a summary.json carries a score (omk_eval writes one with score null on failure)
  python3 -I -c "import json,glob,sys;f=glob.glob(sys.argv[1]+'/**/summary.json',recursive=True);sys.exit(0 if any(json.load(open(x)).get('score') is not None for x in f) else 1)" "$O/$1" 2>/dev/null; }
[ -s "$F" ] || { say "Q4E_ABORT $N no file $F"; exit 1; }
[ -s "$ENG/ggml-cuda.so" ] || { say "Q4E_ABORT no engine $ENG"; exit 1; }
spid=""
# The engine (.ape) is not the pid we record (setsid/sh/ape re-parenting; killing the recorded pid left the BF16 engine
# holding GPU0, 2026-12-24): find it by its command line (this engine + "--port PORT ") and signal those pids.
engine_pids() { ps -eo pid,args | awk -v p="--port $PORT " '/[o]pencoti-llamafile-0\.10\.5-c14-bare/ && index($0, p) {print $1}'; }
stop() { local e; e=$(engine_pids); [ -n "$e" ] || { spid=""; return; }; kill -TERM $e 2>/dev/null
  for _ in $(seq 1 30); do [ -n "$(engine_pids)" ] || break; sleep 2; done; e=$(engine_pids); [ -n "$e" ] && kill -KILL $e 2>/dev/null; spid=""; }
trap 'say "Q4E_SIGNAL $N"; stop; exit 2' TERM INT
phase() {  # $1 on|off ; rest = templates
  local mode=$1; shift; local todo=()
  for T in "$@"; do Tc=$T; case "$T" in lcb_*) [ -n "${LCB_MAXGEN:-}" ] && Tc=${T}_cap$LCB_MAXGEN;; esac
    done_bench "$Tc" && say "Q4E_SKIP $N $Tc done $(score "$O/$Tc")" || todo+=("$T"); done
  [ ${#todo[@]} -eq 0 ] && return 0
  [ -e "$OUT/DRAIN" ] && { say "Q4E_DRAINED $N before phase $mode"; exit 0; }
  used=$(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt "${Q4E_GPU_MAX_USED:-2000}" ] || { say "Q4E_ABORT $N gpu$G busy ${used} MiB"; exit 3; }  # Q4E_GPU_MAX_USED: diagnostic 2nd server beside a running one
  # on = thinking budget 12288 (the templates' thinking_token_budget); on49 = 49152 for aime_30_qwen (65536 gen / 49152
  # thinking: the server enforces the budget, so AIME needs its own server phase)
  case "$mode" in on) RS=(--reasoning-format deepseek --reasoning-budget 12288);; on49) RS=(--reasoning-format deepseek --reasoning-budget 49152);; *) RS=(--reasoning off);; esac
  ( cd "$ENG" && HOME=$O/home CUDA_VISIBLE_DEVICES=$G setsid nohup sh ./opencoti-llamafile-0.10.5-c14-bare.llamafile --server --nologo \
      --host 127.0.0.1 --port "$PORT" -m "$F" --gpu nvidia -ngl 99 -c 262144 --kv-unified --parallel 4 -ctk q8_0 -ctv q8_0 \
      --spec-type none --jinja --alias "$N" "${RS[@]}" "${SRV_EXTRA[@]}" >> "$O/server.$mode.log" 2>&1 < /dev/null & echo $! > "$O/server.pid" )
  sleep 3; spid=$(cat "$O/server.pid")
  for _ in $(seq 1 360); do curl -s -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status":"ok"' && break
    kill -0 "$spid" 2>/dev/null || { say "Q4E_SERVER_FAIL $N $mode: $(tail -n 3 "$O/server.$mode.log" | tr '\n' ' ' | cut -c1-300)"; exit 1; }; sleep 5; done
  curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "Q4E_SERVER_FAIL $N $mode not ready"; stop; exit 1; }
  bid=$(curl -s -m 10 "http://127.0.0.1:$PORT/props" | python3 -I -c "import json,sys;d=json.load(sys.stdin);print(d.get('build_id') or d.get('build_info') or '?', d.get('default_generation_settings',{}).get('n_ctx','?'))")
  grep -q "CUDA0" "$O/server.$mode.log" || { say "Q4E_ABORT $N log does not name CUDA0"; stop; exit 1; }
  case "$bid" in *$BUILD*) ;; *) say "Q4E_ABORT $N build '$bid' != $BUILD"; stop; exit 1;; esac
  p=$(curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "{\"model\": \"$N\", \"max_tokens\": 4000, \"temperature\": 0, \"messages\": [{\"role\": \"user\", \"content\": \"How many prime numbers are there between 100 and 150? Answer with the number.\"}]}" \
    | python3 -I -c "import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; r=(m.get('reasoning') or m.get('reasoning_content') or ''); c=m.get('content') or ''; t=j.get('timings') or {}; print(len(r), len(c), int('<think>' in c), round(t.get('predicted_per_second', 0)), repr(c[-40:]))")
  say "Q4E_SERVER_UP $N $mode gpu$G $(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader) build/n_ctx $bid probe (reasoning chars / content chars / think tag / tok/s / tail) $p"
  if [ "$mode" != off ]; then case "$p" in "0 "*|"") say "Q4E_ABORT $N: think on but no reasoning"; stop; exit 1;; [1-9]*" "[1-9]*" 0 "*) ;; *) say "Q4E_ABORT $N: reasoning leaks / empty answer"; stop; exit 1;; esac
  else case "$p" in "0 "[1-9]*" 0 "*) ;; *) say "Q4E_ABORT $N: still reasons with --reasoning off"; stop; exit 1;; esac; fi
  for T in "${todo[@]}"; do
    [ -e "$OUT/DRAIN" ] && { say "Q4E_DRAINED $N before $T"; stop; exit 0; }
    MX=(); case "$T" in multipl_e*) MX=(--metadata 'backend_args.chat_template_kwargs={"reasoning_effort": "off", "enable_thinking": false}');;
      # LCB_MAXGEN (owner 2026-12-24 "check if ptq1 is ending up in limit, we have to adjust"): PTQ1_0 hit the 32k cap on
      # ~20 % of problems (BF16 0 %) -> ternary files run LCB at a 64k cap; results dir gets a _cap<N> suffix.
      lcb_*) [ -n "${LCB_MAXGEN:-}" ] && MX=(--metadata "generation.max_gen_toks=$LCB_MAXGEN" --metadata generation.http_timeout=3600);; esac
    RD=$O/$T; case "$T" in lcb_*) [ -n "${LCB_MAXGEN:-}" ] && RD=$O/${T}_cap$LCB_MAXGEN;; esac
    X=(); [ "${LIMIT:-0}" != 0 ] && X=(--limit "$LIMIT")
    say "Q4E_BENCH_START $N $T"
    ( cd "$REPO/eval" && "${EVENV[@]}" "$PYO" omk_eval.py --model "$META" --tokenizer "$META/tokenizer-compat" --served-name "$N" --template "$T" \
        --backend llama --no-server --port "$PORT" --results-dir "$RD" "${MX[@]}" "${X[@]}" ) > "$RD.log" 2>&1 \
      && say "Q4E_OK $N $T $(score "$RD") max_gen ${LCB_MAXGEN:-template}" || say "Q4E_FAIL $N $T $(tail -n 1 "$O/$T.log" | cut -c1-200)"
  done
  stop
}
say "Q4E_START $N $F gpu$G port $PORT repo $(cat $REPO/COMMIT) extra ${SRV_EXTRA[*]:-none} limit ${LIMIT:-0}"
phase on ${ON_BENCHES:-humanevalplus_full_think lcb_v6_mix_100 ifeval_100}
phase off ${OFF_BENCHES:-mbpp_plus_full multipl_e_100 cybermetric_500 wmdp_cyber_500}
# owner 2026-12-24 17:29 "add to the evals from omk the subset templates of gsm8k, math, aime and HE": the Qwen-family
# variants (stop "Question:"/"Problem:" dropped: Qwen CoT verbalizes it; T177 / 2026-08-20 RCA) + HumanEval thinking
phase on ${ON2_BENCHES:-gsm8k_100_qwen math500_100_qwen humaneval_full_think}
phase on49 ${ON49_BENCHES:-aime_30_qwen}
say "Q4E_DONE $N"
