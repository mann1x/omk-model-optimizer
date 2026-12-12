#!/bin/bash
# nm_kfac_chain.sh -- bm-911 Neuromancer K-FAC stages after the cache, PORTED 2026-12-09 from ct_coder_qad/ct_coder_kfac_chain.sh
#   (unchanged logic; owner 2026-12-09: Neuromancer imatrix = the Cyber-Tiel imatrix sliced to its kept experts
#   (release/<N>/imatrix.cybertiel_sliced_nm_rwA.gguf, sha = release imatrix.dat) + its cache imatrix; the combine check below fails
#   on any orphan/missing name). Also waits for nm_base.sh (NMB_DONE: the published BF16 + sampler copy), and after CTK_DONE
#   starts the ladder (ct_ladder.sh, 7 tiers) + ct_publish.sh (HF per tier; ollama holds until $LAD/.ollama_ok). Original header:
# nm_kfac_chain.sh -- bm-909 Coder quantization, stages after the cache (owner 2026-12-04 17:47 order: cache -> combined AC+cache
#   imatrix -> K-FAC factors attn+MLP -> ladder). Waits for NMCACHE_OK, then:
#   1. combined imatrix = AC (release/Cyber-Tiel-Neuromancer-27B-A3B/imatrix.ac_ornith-1.5-moe.gguf) + cache imatrix, llama-imatrix --in-file
#      on the release BF16 GGUF (no linear-attention remap: the Coder's AC and cache imatrices share every name, checked 20:31Z);
#      check: every quantizable trunk weight of blk 0..39 (2-D and 3-D experts) has an entry, no orphan;
#   2. grow probe -> drop-grow cut (pooled p99); 3. MLP (routed + shared expert via --dense) AND attention factors in one sweep
#   (--groups mlp,attn), OOM -> fewer layers/pass. Same args as v6 (windows 512, seq 2048, seed 1, down-g diag).
#   Code omk-snapw (= omk-ctcoder + Qwen3.5-MoE kfac/kfac_round, tiny-MoE e2e smoke E2E_OK 20:06Z). GPU1. Stops after the factors:
#   the ladder rounding comes next (tier list from the plan). Drain: echo drain > the stage control (active.json); rerun skips
#   finished stages. Sentinels CTK_START / CTK_IMATRIX / CTK_GROW / CTK_FACTORS / CTK_DONE / CTK_FAIL / CTK_DRAINED.
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; W=$R/kfac; mkdir -p $W; LOG=$R/kfac_chain.log; CACHE=$R/cache
M=/mnt/sdc/ml/models/Cyber-Tiel-Neuromancer-27B-A3B; REL=/mnt/sdc/ml/cybertiel/release/Cyber-Tiel-Neuromancer-27B-A3B
BASE=$REL/Cyber-Tiel-Neuromancer-27B-A3B-BF16.sampler-20261208.gguf; AC=$REL/imatrix.cybertiel_sliced_nm_rwA.gguf; IMAT=$W/imatrix_combined.gguf
FACT=$W/factors_mlp_attn_w512_s2048; NL=40
OMK=/mnt/sdc/omk-model-optimizer/code/omk-snapw; LC=/mnt/sdc/ml/llama.cpp-b12386; BIN=$LC/build/bin; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
TS="taskset -c 0-15"; NT=16
export CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT \
       OMK_GGML_THREADS=$NT TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
RELAUNCH="bash $R/nm_kfac_chain.sh"
say(){ echo "[ctk $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
active(){ python3 -c "import json,sys; json.dump(dict(stage=sys.argv[1],control=sys.argv[2],state=sys.argv[3],relaunch='$RELAUNCH',log='$LOG'),open('$R/active.json.tmp','w'))" "$1" "$2" "$3" && mv $R/active.json.tmp $R/active.json; }
stage(){ STG=$1; [ -e "$2" ] && [ "$(cat $2)" = drain ] && echo run > $2; active $1 $2 ${3:-$2}; }
fail(){ say "CTK_FAIL ${STG:-init}: $*"; exit 1; }
drained(){ say "CTK_DRAINED ${STG}: $*; resume = $RELAUNCH"; exit 3; }
cur(){ awk '/NMCACHE_START/{b=""} {b=b $0 "\n"} END{printf "%s", b}' $R/cache.log; }  # lines of the latest cache attempt only (a resumed cache leaves the old DRAINED line)
# 0. wait for the cache (8 h max)
for i in $(seq 960); do
  grep -q NMCACHE_OK <<<"$(cur)" && break
  grep -q NMCACHE_FAIL <<<"$(cur)" && fail "cache failed: $(grep NMCACHE_FAIL <<<"$(cur)" | tail -1)"
  grep -q NMCACHE_DRAINED <<<"$(cur)" && { say "CTK_DRAINED wait: cache drained; resume the cache, then $RELAUNCH"; exit 3; }
  sleep 30
done
grep -q NMCACHE_OK <<<"$(cur)" || fail "no NMCACHE_OK after 8 h"
for i in $(seq 240); do grep -q NMB_DONE $R/nm_base.log 2>/dev/null && break; grep -q NMB_FAIL $R/nm_base.log 2>/dev/null && fail "base: $(grep NMB_FAIL $R/nm_base.log | tail -1)"; sleep 30; done
grep -q NMB_DONE $R/nm_base.log || fail "no NMB_DONE after 2 h"
[ -s $CACHE/eval.pt ] && [ -s $CACHE/imatrix.gguf ] && [ -s $BASE ] && [ -s $AC ] || fail "inputs missing"
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU1 not free ($used MiB)"
say "CTK_START code $OMK"

# 1. combined imatrix
STG=imatrix; if [ ! -s $IMAT ]; then stage imatrix $W/imatrix.control
  $TS $BIN/llama-imatrix -m $BASE --in-file $AC,$CACHE/imatrix.gguf -o $IMAT.partial.gguf -t $NT > $W/imatrix_combine.log 2>&1 < /dev/null \
    || fail "imatrix combine: $(tail -2 $W/imatrix_combine.log | tr '\n' ' ')"
  PYTHONPATH=$LC/gguf-py $PY - $BASE $IMAT.partial.gguf $NL > $W/imatrix_check.log 2>&1 <<'PYC' || fail "imatrix check: $(tail -2 $W/imatrix_check.log | tr '\n' ' ')"
import sys, gguf
base = {t.name: t for t in gguf.GGUFReader(sys.argv[1]).tensors}; nl = int(sys.argv[3])
ents = {t.name.rsplit(".", 1)[0] for t in gguf.GGUFReader(sys.argv[2]).tensors}
orphan = sorted(ents - set(base))
need = sorted(n for n, t in base.items() if n.startswith("blk.") and n.endswith(".weight") and len(t.shape) >= 2
              and int(n.split(".")[1]) < nl and "ffn_gate_inp" not in n and "norm" not in n
              and any(k in n for k in ("ffn_", "attn_", "ssm_out", "ssm_beta", "ssm_alpha")))
missing = [n for n in need if n not in ents]
print(f"IMATRIX_CHECK {len(ents)} entries, orphan {len(orphan)} {orphan[:5]}, trunk weights {len(need)}, missing {len(missing)} "
      f"{missing[:5]}, mtp entries {sum(n.startswith(f'blk.{nl}.') for n in ents)}")
sys.exit(1 if orphan or missing else 0)
PYC
  mv $IMAT.partial.gguf $IMAT && sha256sum $IMAT > $IMAT.sha256 && say "CTK_IMATRIX $(tail -1 $W/imatrix_check.log | cut -c1-200)"; fi

# 2. grow probe
STG=grow; if [ ! -s $W/grow_probe/grow_probe.json ]; then stage grow $W/grow_probe/control
  PYTHONPATH=$OMK $TS $PY -m omk_qad.kfac --model $M --cache $CACHE --out $W/grow_probe --device cuda:0 --seq 2048 --seed 1 \
    --dense --probe-grow 64 > $W/grow_probe.log 2>&1 < /dev/null || fail "grow probe: $(tail -3 $W/grow_probe.log | tr '\n' ' ')"; fi
CUT=$(python3 -c "import json; print('%.4g' % json.load(open('$W/grow_probe/grow_probe.json'))['pooled']['q0.99'])")
say "CTK_GROW cut $CUT (v6 on-policy: see v6 kfac_chain.log)"

# 3. MLP + attention factors in ONE sweep (owner 2026-12-04 21:39 CET "can't we gather attention and mlp factors together?"):
#    --groups mlp,attn -> each layer file carries the routed gu/dn, the shared-expert dense_* and the attn_* factors, all from the
#    same 512 windows (v6 ran two sweeps only because attention K-FAC came after its MLP factors). Attention adds ~0.1 GB/layer to
#    the ~4 GB/layer of routed factors; LPP 2, OOM -> 1. The tiny-MoE e2e smoke (E2E_OK 20:06Z) used exactly --groups mlp,attn.
STG=factors; LPP=${LPP:-2}
while [ $(ls $FACT/layer_*.pt 2>/dev/null | wc -l) -lt $NL ]; do stage factors $FACT/control
  PYTHONPATH=$OMK $TS $PY -m omk_qad.kfac --model $M --cache $CACHE --out $FACT --device cuda:0 --windows 512 --seq 2048 \
    --seed 1 --layers-per-pass $LPP --down-g diag --dense --groups mlp,attn --drop-grow $CUT >> $W/factors.log 2>&1 < /dev/null; rc=$?
  tail -3 $W/factors.log | grep -q KFAC_DRAINED && drained "$(ls $FACT/layer_*.pt 2>/dev/null | wc -l)/$NL layers"
  if [ $rc -ne 0 ]; then
    tail -30 $W/factors.log | grep -q OutOfMemoryError && [ $LPP -gt 1 ] && { LPP=$((LPP - 1)); say "factors OOM -> layers-per-pass $LPP"; continue; }
    fail "factors rc=$rc: $(tail -3 $W/factors.log | tr '\n' ' ')"; fi
done
grep -q KFAC_DONE $W/factors.log || fail "factors: $NL layers but no KFAC_DONE"; say "CTK_FACTORS mlp+attn $(du -sh $FACT | cut -f1)"
say "CTK_DONE factors ready; next: ladder rounding (tier list from the plan)"

# 4. ladder + publish (as ct_ladder_after_factors.sh for the Coder)
sleep 20; used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU1 busy before the ladder ($used MiB)"
mkdir -p $R/ladder; ( cd $R && setsid nohup bash $R/ct_ladder.sh >> $R/ladder.nohup.out 2>&1 < /dev/null & )
sleep 60; ( cd $R && setsid nohup bash $R/ct_publish.sh >> $R/publish.nohup.out 2>&1 < /dev/null & )
sleep 5; say "CTK_LADDER_STARTED $(tail -1 $R/ladder/ladder.log 2>/dev/null | cut -c1-200)"
