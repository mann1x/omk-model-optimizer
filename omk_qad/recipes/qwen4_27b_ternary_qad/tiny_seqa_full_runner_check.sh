#!/bin/bash
# CPU check of runhost/bs2_seqa_full.sh's drain / resume contract (bm-926 v2, owner 2026-12-18 19:23 CET), on a tiny
# 4-layer stand-in (tiny_seqa_full_fake.py: the real kfac_seqa run_pass / snapshot / _save_layer / merge, a stub
# kfac_round with its control + per-layer done markers, a stub nvidia-smi). Two trees, compared at the end:
#   ref  0,1 uninterrupted
#   int  0,1 -> `drain --wait` mid-collect (both parts snapshot)  -> exit 75, SQF_DRAINED stage collect
#        0   -> resumes BOTH parts on one GPU (split kept); kill -9 of the collect after a periodic snapshot
#               -> SQF_FAIL (a crash), nothing taken as done
#        0   -> resumes from the last snapshot; SIGTERM to the runner during the round -> exit 75, SQF_DRAINED round
#        0,1 -> finishes: SQF_DROPIN OK, SQF_SCORER_CHECK OK, SQF_DONE
#   collected A (gu_A, dn_A, n, every layer) bitwise equal; same seed files; same SQF_TOTAL line.
# usage: bash tiny_seqa_full_runner_check.sh [PYTHON]   (prints SQF_RUNNER_CHECK OK)
set -uo pipefail
REAL=${1:-/root/anaconda3/envs/omk-modelopt/bin/python}
HERE=$(cd "$(dirname "$0")" && pwd); OMK=$(cd "$HERE/../../.." && pwd)
RUNNER=$HERE/runhost/bs2_seqa_full.sh
T=$(mktemp -d "${TMPDIR:-/tmp}/sqf_check_XXXX")
fail() { echo "SQF_RUNNER_CHECK FAIL: $*"; echo "tree: $T"; exit 1; }
printf '#!/bin/bash\nexec %q %q "$@"\n' "$REAL" "$HERE/tiny_seqa_full_fake.py" > "$T/py"
printf '#!/bin/bash\necho 0\n' > "$T/nvsmi"
chmod +x "$T/py" "$T/nvsmi"

mk() {  # a tiny V tree: BF16 factors for layers 0-3, 12 current seed files
  PYTHONPATH=$OMK "$REAL" - "$T/$1" <<'PY'
import json, sys, types, torch, torch.nn.functional as F
from pathlib import Path
from omk_qad import kfac
V = Path(sys.argv[1]); (V / "kfac/factors").mkdir(parents=True); (V / "seeds").mkdir()
for j in range(4):
    ex = types.SimpleNamespace(num_experts=4, hidden_dim=8, intermediate_dim=6)
    b = kfac.LayerAcc(ex, None, "cpu", "diag", False)
    b.f["gu_A"] += torch.eye(8); b.f["dn_A"] += torch.eye(6); b.f["gu_G"] += torch.eye(12); b.f["dn_G"] += 1.0; b.n += 3
    kfac._save_layer(b, V / f"kfac/factors/layer_{j:02d}.pt", {"layer": j, "scored": 1})
    for st in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        torch.save({"stem": st, "layer": j, "qtype": "PTQ1_0", "method": "gptq", "basis": "folded", "block": 512,
                    "sign_tag": "s", "ternary_method": "top:86", "latent": torch.zeros(2, 3, 4, dtype=torch.float16)},
                   V / f"seeds/layer_{j:02d}.{st}.pt")
(V / "kfac/factors/meta.json").write_text(json.dumps({"args": {}, "cache_identity": "c", "rows": [1, 2]}))
PY
}
run() {  # run TREE ARGS... (background with &)
  local v=$T/$1; shift
  env SQF_V="$v" SQF_MODEL="$T/model" SQF_PY="$T/py" SQF_NVSMI="$T/nvsmi" SQF_LAYERS=0-3 SQF_WINDOWS=60 \
    FAKE_REAL_PY="$REAL" FAKE_SNAP_S="${FAKE_SNAP_S:-0.5}" FAKE_LAYER_S="${FAKE_LAYER_S:-0.3}" \
    bash "$RUNNER" "$@" > /dev/null 2>&1
}
waitfor() {  # waitfor SECONDS CMD...: poll until CMD succeeds
  local n=$(($1 * 10)); shift
  for ((i = 0; i < n; i++)); do "$@" && return 0; sleep 0.1; done
  return 1
}
nolive() { ! ps -eo args | grep -v grep | grep -q -- "$T/$1"; }

mk ref; mk int
run ref 0,1; rc=$?
[ "$rc" = 0 ] || fail "ref run exit $rc ($(tail -n 3 "$T/ref/seqa_full.log"))"
grep -q "SQF_DONE" "$T/ref/seqa_full.log" || fail "ref: no SQF_DONE"
echo "ref: uninterrupted run done"

# 1. drain mid-collect
run int 0,1 & rp=$!
waitfor 60 test -s "$T/int/kfac/seqa_full.parts/p1/snapshot/head.json" || fail "no periodic snapshot of part 1"
run int drain --wait
wait $rp; rc=$?
[ "$rc" = 75 ] || fail "drain: runner exit $rc"
grep -q "SQF_DRAINED stage collect" "$T/int/seqa_full.log" || fail "drain: no SQF_DRAINED stage collect"
for p in 0 1; do
  [ -s "$T/int/kfac/seqa_full.parts/p$p/snapshot/head.json" ] || fail "drain: part $p has no snapshot"
  [ -e "$T/int/kfac/seqa_full.parts/p$p/DONE.json" ] && fail "drain: part $p marked done"
done
nolive int || fail "drain: a stage process is still alive"
echo "case drain: both collect parts stopped with snapshots (window $(grep -o '"w": [0-9]*' \
  "$T/int/kfac/seqa_full.parts/p0/snapshot/head.json")), exit 75"

# 2. resume on ONE GPU, crash (kill -9) the collect after a periodic snapshot
FAKE_SNAP_S=0.3 run int 0 & rp=$!
waitfor 60 grep -q KSEQ_RESUME "$T/int/seqa_full.collect.p0.log" || fail "resume: part 0 did not resume"
sleep 1
pid=$(ps -eo pid,args | grep -v grep | grep -- "$T/int/kfac/seqa_full.parts" | grep collect | awk '{print $1}' | head -n 1)
[ -n "$pid" ] || fail "crash: no collect process to kill"
kill -9 "$pid"
wait $rp; rc=$?
[ "$rc" = 1 ] || fail "crash: runner exit $rc (expected the SQF_FAIL of a crash)"
grep -q "SQF_WORKER_FAILED collect" "$T/int/seqa_full.log" || fail "crash: no SQF_WORKER_FAILED"
[ -e "$T/int/kfac/seqa_full/DONE.json" ] && fail "crash: assembled after a crash"
echo "case crash: kill -9 of the collect -> SQF_FAIL, nothing marked done"

# 3. resume again; SIGTERM to the runner during the round
FAKE_LAYER_S=1.5 run int 0 & rp=$!
waitfor 120 test -e "$T/int/seeds_seqa_full/layer_00.done.json" || fail "round never started"
grep -q "KSEQ_RESUME" "$T/int/seqa_full.collect.p0.log" || fail "crash resume: not from a snapshot"
runner=$(pgrep -P "$rp" | head -n 1)  # env exec'd the runner: the background job's one child
[ -n "$runner" ] || fail "sigterm: no runner process"
kill -TERM "$runner"  # the runner itself (not this script's background subshell)
wait $rp; rc=$?
[ "$rc" = 75 ] || fail "sigterm: runner exit $rc"
grep -q "SQF_DRAINED stage round" "$T/int/seqa_full.log" || fail "sigterm: no SQF_DRAINED stage round"
nolive int || fail "sigterm: a stage process is still alive"
nd=$(find "$T/int/seeds_seqa_full" -name 'layer_*.done.json' | wc -l)
echo "case sigterm: drained in the round after $nd layer(s), exit 75"

# 4. finish on two GPUs
run int 0,1; rc=$?
[ "$rc" = 0 ] || fail "final run exit $rc ($(tail -n 3 "$T/int/seqa_full.log"))"
grep -q "SQF_SKIP collect + assemble" "$T/int/seqa_full.log" || fail "final: collect not skipped"
grep -q "SQF_DROPIN OK" "$T/int/seqa_full.log" || fail "no SQF_DROPIN OK"
grep -q "SQF_SCORER_CHECK.* OK" "$T/int/seqa_full.log" || fail "no SQF_SCORER_CHECK OK"
[ -e "$T/int/seqa_full.drain" ] && fail "drain file left"

# 5. compare with the uninterrupted tree
PYTHONPATH=$OMK "$REAL" - "$T/ref" "$T/int" <<'PY' || fail "interrupted != uninterrupted"
import sys, torch
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
for j in range(4):
    x, y = (torch.load(d / f"kfac/seqa_full/layer_{j:02d}.pt", weights_only=False) for d in (a, b))
    for k in ("gu_A", "gu_A_scale", "dn_A", "dn_A_scale", "n"):
        assert torch.equal(x[k], y[k]), (j, k)
    x, y = (torch.load(d / f"kfac/factors_seqa_full/layer_{j:02d}.pt", weights_only=False) for d in (a, b))
    for k in ("gu_A", "dn_A", "gu_G", "dn_G", "n"):
        assert torch.equal(x[k], y[k]), ("merged", j, k)
sa = sorted(p.name for p in (a / "seeds_seqa_full").glob("layer_*")); sb = sorted(p.name for p in (b / "seeds_seqa_full").glob("layer_*"))
assert sa == sb and len(sa) == 16, (sa, sb)
print("collected + merged A bitwise equal, same 12 seed files + 4 done markers")
PY
ta=$(grep -a SQF_TOTAL "$T/ref/seqa_full.log" | sed 's/^.*SQF_TOTAL/SQF_TOTAL/'); tb=$(grep -a SQF_TOTAL "$T/int/seqa_full.log" | tail -n 1 | sed 's/^.*SQF_TOTAL/SQF_TOTAL/')
[ -n "$ta" ] && [ "$ta" = "$tb" ] || fail "tables differ: $ta / $tb"
echo "table: $tb"
rm -rf "$T"
echo "SQF_RUNNER_CHECK OK"
