#!/bin/bash
# bm-926: archive the run-8 ternary QAD assets (cache, seeds, layout, windows, PLE tables, final.pt, W&B export) to a
# private HF repo. Stage = hardlinks on /mnt/sdc (no extra space). hf upload-large-folder is resumable: rerun = resume.
# Verify = every staged file present on the Hub with the same size; final.pt also by sha256 (LFS oid). Markers AA_* in log.
set -uo pipefail
V=/mnt/sdc/ml/qwen4/ternary_v2; S=/mnt/sdc/ml/qwen4/assets_stage/run8; R=ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-QAD-assets
L=/mnt/sdc/ml/qwen4/assets_stage/archive_run8.log; mkdir -p $S
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $L; }
say "AA_START -> $R"
ln_dir() { mkdir -p "$S/$2"; for f in "$1"/*; do [ -f "$f" ] || continue; case "$(basename "$f")" in *.lock*|control|*.log|*.tmp.json) continue;; esac; ln -f "$f" "$S/$2/"; done; }
ln_dir $V/cache_27b_razor cache
ln_dir $V/seeds_seqa_full seeds
ln_dir $V/layout layout
ln_dir $V/windows_27b_razor_16384 windows
ln_dir $V/ple_table ple_table
mkdir -p $S/checkpoint; for f in final.pt final.json identity.json state.json summary.json log.txt; do ln -f $V/run8/stage1/$f $S/checkpoint/; done
cp -r $V/wandb_export $S/ 2>/dev/null
[ -s $S/README.md ] || cp /mnt/sdc/ml/qwen4/assets_stage/README.run8.md $S/README.md
say "AA_STAGED $(find $S -type f -not -path '*/.cache/*' | wc -l) files $(du -sh --apparent-size $S | cut -f1)"
hf repos create $R --private --exist-ok >/dev/null 2>&1 || hf repo create $R --private --exist-ok >/dev/null 2>&1
nice -n 10 hf upload-large-folder $R $S --repo-type model --num-workers 4 >> $L.upload 2>&1 || { say "AA_FAIL upload rc $? (rerun to resume)"; exit 1; }
say "AA_UPLOADED"
/mnt/sdc/envs/omk-modelopt-q4/bin/python - $S $R <<'PY' | tee -a $L
import os, sys, hashlib
from huggingface_hub import HfApi
S, R = sys.argv[1], sys.argv[2]
remote = {f.path: f for f in HfApi().list_repo_tree(R, recursive=True) if hasattr(f, "size")}
bad = []
for root, _, fs in os.walk(S):
    if "/.cache" in root: continue
    for n in fs:
        p = os.path.join(root, n); rel = os.path.relpath(p, S)
        r = remote.get(rel)
        if r is None or r.size != os.path.getsize(p): bad.append(rel)
fp = os.path.join(S, "checkpoint/final.pt"); h = hashlib.sha256()
with open(fp, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
oid = remote["checkpoint/final.pt"].lfs.sha256 if remote["checkpoint/final.pt"].lfs else None
print(("AA_VERIFIED" if not bad and oid == h.hexdigest() else "AA_VERIFY_FAIL"), "files", len(remote), "missing/size", bad[:10], "final.pt sha", h.hexdigest()[:12], "hub", (oid or "")[:12])
PY
