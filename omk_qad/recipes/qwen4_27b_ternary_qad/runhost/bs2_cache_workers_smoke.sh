#!/bin/bash
# Smoke of the multi-worker teacher cache (omk_qad --cache-workers, run.sh CACHE_GPUS): a tiny cache (8 sequences,
# 4 shards of 2, 2 eval rows, imatrix from 2 sequences) of the Razor 27B on its windows, built once by one process and
# once by 2 workers run one after the other on the same GPU (worker 1 first: worker 0 then finds every shard and writes
# cache.json). PASS = the same shard files and eval set bit for bit, cache.json + imatrix.pt in both, worker 1 did only
# its 2 shards. Lines SMK_*. GPU: SMK_GPU (1). Scratch under ternary_v2/smoke_cache_workers (removed by hand).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
export CORPUS=/mnt/sdc/ml/qwen4/corpus_27b_razor RUN=/mnt/sdc/ml/qwen4/ternary_v2
export WINDOWS=$RUN/windows_27b_razor_16384 LAYOUT=$RUN/layout/layout_ptq1_full_mtp.v1.pt
export N_TRAIN=8 N_EVAL=2 CACHE_SHARD=2 IMATRIX_SEQS=2 CACHE_GPUS=${SMK_GPU:-1} CACHE_CPU0=${SMK_CPU0:-16}
SM=$RUN/smoke_cache_workers; mkdir -p "$SM"
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "SMK_START code $(cat "$OMK/COMMIT" 2>/dev/null) gpu $CACHE_GPUS"
CACHE=$SM/single CACHE_LOG=$SM/single.log bash "$R/run.sh" cache || { say "SMK_FAIL single rc $?"; exit 1; }
say "SMK_SINGLE_DONE"
CACHE=$SM/workers CACHE_LOG=$SM/workers.log CACHE_NW=2 CACHE_WORKER_IDS=1 bash "$R/run.sh" cache \
  || { say "SMK_FAIL worker1 rc $?"; exit 1; }
say "SMK_W1_DONE"
CACHE=$SM/workers CACHE_LOG=$SM/workers.log CACHE_NW=2 CACHE_WORKER_IDS=0 bash "$R/run.sh" cache \
  || { say "SMK_FAIL worker0 rc $?"; exit 1; }
say "SMK_W0_DONE"
/mnt/sdc/envs/omk-modelopt-q4/bin/python - "$SM" <<'PY' && say "SMK_PASS" || { say "SMK_FAIL compare"; exit 1; }
import sys, torch
from pathlib import Path
sm = Path(sys.argv[1]); a, b = sm / "single", sm / "workers"; bad = 0
for f in ["eval.pt"] + [f"train_{i:04d}.pt" for i in range(4)]:
    x, y = torch.load(a / f), torch.load(b / f)
    for k in ("x", "idx", "val", "role"):
        if k in x or k in y:
            same = k in x and k in y and x[k].shape == y[k].shape and torch.equal(x[k], y[k])
            d = "" if same or k not in x or k not in y or x[k].shape != y[k].shape else \
                f" max|diff| {(x[k].float() - y[k].float()).abs().max().item():.3g}"
            print(f, k, "same" if same else "DIFFERENT" + d); bad += not same
for d in (a, b):
    for f in ("cache.json", "imatrix.pt"):
        ok = (d / f).exists(); print(d.name, f, "present" if ok else "MISSING"); bad += not ok
w1 = (b / "cache.w1.log").read_text()
ok = "CACHE_WORKER_DONE worker 1/2: 2 shards" in w1 and w1.count("cached ") == 2
print("worker 1 did its 2 shards only:", ok); bad += not ok
sys.exit(1 if bad else 0)
PY
