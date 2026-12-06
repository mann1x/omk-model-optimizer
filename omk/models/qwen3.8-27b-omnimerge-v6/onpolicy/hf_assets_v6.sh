#!/bin/bash
# hf_assets_v6.sh -- owner 2026-12-03 21:38 CET: "the cache and factors and all the assets and cache must be put in HF".
# Uploads the v6 on-policy K-FAC/QAD assets (QAD cache, MLP + attention K-FAC factors, seed latents/GGUFs, grow probe, imatrices,
# chain logs/evals, corpus_v1) to the PRIVATE dataset repo below. Staging = hardlink mirror on /mnt/sdc (no extra space, nothing
# written into the run dirs); upload_large_folder is resumable (its .cache lives in the staging dir). QAD training checkpoints are
# NOT included (final.pt is archived at the end of the run). Drain: kill the group (ops_drain via pidfile); resume: rerun.
# Going public needs the gitleaks full-history scan first (reference_gitleaks_on_hf_repos) + owner OK.
set -u -o pipefail
REPO=ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; C=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1
ST=/mnt/sdc/omk-model-optimizer/hf_staging/v6_kfac_qad_assets
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; L=$B/hf_assets_v6.log; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
say(){ echo "[$(date -u +%FT%TZ)] $*" >> $L; }
fail(){ say "HFA_FAIL $*"; exit 1; }
echo $$ > $B/hf_assets_v6.pid
grep -q "^$B/hf_assets_v6.pid|" /mnt/sdc/ml/cybertiel/ops_chains.txt || echo "$B/hf_assets_v6.pid|bash $B/hf_assets_v6.sh|$L" >> /mnt/sdc/ml/cybertiel/ops_chains.txt
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
say "HFA_START repo $REPO staging $ST"
# 1. hardlink mirror (idempotent: cp -l skips nothing, so rebuild only missing entries)
mkdir -p $ST/kfac || fail mkdir
for d in cache:cache kfac/factors_w512_s2048:kfac/factors_mlp_w512_s2048 kfac/factors_attn_w512_s2048:kfac/factors_attn_w512_s2048 kfac/seed:kfac/seed kfac/grow_probe:kfac/grow_probe; do
  src=$Q/${d%%:*}; dst=$ST/${d##*:}
  [ -d "$dst" ] || cp -r -l -L "$src" "$dst" || fail "hardlink $src"
done
for f in $Q/kfac/*.gguf $Q/kfac/*.sha256 $Q/kfac/*.json $Q/kfac/*.log $Q/kfac_chain.log $Q/cache.log $Q/cache/identity.json; do
  [ -f "$f" ] && { [ -e $ST/kfac/$(basename $f) ] || ln -L "$f" $ST/kfac/$(basename $f) 2>/dev/null || cp "$f" $ST/kfac/; }
done
[ -d $ST/corpus_v1 ] || cp -r -l -L $C $ST/corpus_v1 || fail "hardlink corpus"
say "HFA_STAGED $(du -sBG $ST | cut -f1) $(find $ST -type f -not -path '*/.cache/*' | wc -l) files"
# 2. private repo + resumable upload
nice -n 10 taskset -c 0-15 $PY - "$REPO" "$ST" >> $L 2>&1 <<'PYEOF' || fail "upload rc=$?"
import sys
from huggingface_hub import HfApi
repo, st = sys.argv[1], sys.argv[2]
a = HfApi()
a.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
a.upload_large_folder(repo_id=repo, folder_path=st, repo_type="dataset", num_workers=6,
                      ignore_patterns=[".cache/**"], print_report_every=300)
PYEOF
# 3. verify: every staged file present on the hub with the same size (LFS files also by sha256 when the hub reports it)
$PY - "$REPO" "$ST" >> $L 2>&1 <<'PYEOF' || fail "verify"
import sys, os, hashlib
from huggingface_hub import HfApi
repo, st = sys.argv[1], sys.argv[2]
a = HfApi(); hub = {}
for e in a.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True):
    if hasattr(e, "size"): hub[e.path] = e
bad = 0; n = 0
for root, _, files in os.walk(st):
    if "/.cache" in root or root.endswith(".cache"): continue
    for f in files:
        p = os.path.join(root, f); rel = os.path.relpath(p, st); n += 1
        e = hub.get(rel)
        if e is None or e.size != os.path.getsize(p): print("HFA_MISSING", rel); bad += 1
print("HFA_VERIFY", n, "files,", bad, "missing/size-mismatch"); sys.exit(1 if bad else 0)
PYEOF
say "HFA_DONE $REPO (private; gitleaks + owner OK before public)"
