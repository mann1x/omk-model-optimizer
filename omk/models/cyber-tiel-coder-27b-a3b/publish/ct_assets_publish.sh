#!/bin/bash
# ct_assets_publish.sh Coder|Neuromancer -- the public K-FAC + QAD assets dataset of a Cyber-Tiel 27B-A3B model (owner 2026-12-05
#   08:40, "like we have for gemma and v6", public). Mirrors ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets: corpus_v1/,
#   cache/, kfac/ (combined imatrix, factors mlp+attn, grow probe, logs), ladder/ (per-tier eval JSONs + logs, no GGUFs), README.
#   Staged as hard links (nothing copied), gitleaks over every non-tensor file BEFORE upload (a hit stops it: trace first),
#   hf upload-large-folder (resumable), remote size check. Rerun = refresh (new logs / ladder scores, later the QAD run).
set -uo pipefail
k=${1:?Coder|Neuromancer}; N=Cyber-Tiel-$k-27B-A3B; REPO=ManniX-ITA/$N-KFAC-QAD-assets
HFB=/srv/ml/envs/envs/omnimergekit/bin/hf; PYH=/srv/ml/envs/envs/omnimergekit/bin/python
case $k in Coder) R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad; C=/mnt/sdc/ml/cybertiel/onpolicy_corpus/corpus_v1 ;;
           *) R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; C=/mnt/sdc/ml/cybertiel/onpolicy_corpus_neuromancer/corpus_v1 ;; esac
S=/mnt/sdc/ml/cybertiel/assets_stage/$N; L=/mnt/sdc/ml/cybertiel/assets_$k.log; mkdir -p $S
say(){ echo "[cta $(date -u +%FT%TZ)] $*" | tee -a $L; }
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
lnk(){ [ -e "$1" ] || return 0; mkdir -p "$S/$2"; cp -al "$1" "$S/$2/" 2>/dev/null || cp -rl "$1" "$S/$2/"; }
rm -rf $S/corpus_v1 $S/cache $S/kfac $S/ladder   # the stage holds only hard links (re-made each run)
lnk $C .; lnk $R/cache .
mkdir -p $S/kfac; for f in $R/kfac/*.log $R/kfac/*.gguf $R/kfac/*.sha256 $R/kfac_chain.log $R/cache.log; do [ -e $f ] && ln -f $f $S/kfac/; done
lnk $R/kfac/grow_probe kfac; lnk $R/kfac/factors_mlp_attn_w512_s2048 kfac
if [ -d $R/ladder ]; then mkdir -p $S/ladder; ( cd $R/ladder && find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.sha256' -o -name '*.cmd' -o -name 'eval_expect_scored' \) \
    -not -path './pub/*' -print0 | while IFS= read -r -d '' f; do mkdir -p "$S/ladder/$(dirname "$f")"; ln -f "$f" "$S/ladder/$f"; done ); fi
# owner 2026-12-09: the K-FAC ROUNDING cache (ladder/kfac_cache/*/*.npy) is an asset too -> public HF, then freed from bs2
if [ -d $R/ladder/kfac_cache ]; then ( cd $R/ladder && find kfac_cache -type f -name '*.npy' -print0 | while IFS= read -r -d '' f; do mkdir -p "$S/ladder/$(dirname "$f")"; ln -f "$f" "$S/ladder/$f"; done ); fi
cp /mnt/sdc/ml/cybertiel/assets_cards/$N-KFAC-QAD-assets.README.md $S/README.md || { say "CTA_FAIL no card"; exit 1; }
say "CTA_STAGED $(du -sh --apparent-size $S | cut -f1) $(find $S -type f | wc -l) files"
# gitleaks over every non-tensor file (no git history: a fresh dataset; the scan is of what will be pushed)
G=$S.gitleaks; rm -rf $G; mkdir -p $G
( cd $S && find . -type f -not -name '*.pt' -not -name '*.npy' -not -name '*.gguf' -not -name '*.safetensors' -print0 | while IFS= read -r -d '' f; do mkdir -p "$G/$(dirname "$f")"; ln -f "$f" "$G/$f"; done )
gitleaks dir $G --no-banner --report-path $L.gitleaks.json > $L.gitleaks.out 2>&1; gl=$?
rm -rf $G
[ $gl -eq 0 ] || { say "CTA_ABORT gitleaks rc=$gl: $(grep -c '"RuleID"' $L.gitleaks.json) findings in $L.gitleaks.json -- trace before uploading"; exit 1; }
say "CTA_GITLEAKS clean"
$HFB repo create $REPO --repo-type dataset --exist-ok >> $L 2>&1 || { say "CTA_FAIL repo create"; exit 1; }
$PYH -c "from huggingface_hub import HfApi; i=HfApi().dataset_info('$REPO'); print('private', i.private)" | tee -a $L
taskset -c 16-23 $HFB upload-large-folder $REPO $S --repo-type dataset --num-workers 8 > $L.upload.out 2>&1 || { say "CTA_FAIL upload (rerun resumes)"; exit 1; }
$PYH - $REPO $S >> $L 2>&1 <<'PYV' || { say "CTA_FAIL verify"; exit 1; }
import os, sys
from huggingface_hub import HfApi
repo, d = sys.argv[1], sys.argv[2]
remote = {s.rfilename: s.size for s in HfApi().dataset_info(repo, files_metadata=True).siblings}
local = {os.path.relpath(os.path.join(r, f), d): os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs
         if not os.path.relpath(os.path.join(r, f), d).startswith(".cache")}
bad = [f for f, sz in local.items() if remote.get(f) != sz]
print(f"verify {repo}: {len(local)} local, {len(remote)} remote, mismatches {len(bad)} {bad[:5]}")
sys.exit(1 if bad else 0)
PYV
say "CTA_DONE https://huggingface.co/datasets/$REPO"
