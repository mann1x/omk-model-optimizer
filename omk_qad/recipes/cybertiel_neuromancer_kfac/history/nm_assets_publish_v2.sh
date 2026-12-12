#!/bin/bash
# nm_assets_publish_v2.sh -- Neuromancer K-FAC/QAD assets to HF in ARCHIVED form (owner 2026-12-10 15:06 + 15:37 CET: assets on HF only
#   archived; factors lossless triangle-packed (omk_qad.asset_pack, 2.00x, bit-exact); QAD cache zstd -3 (2.0x); imatrix zstd;
#   rounding-cache .npy NOT uploaded (byte-identical to the published GGUF tensors; JSON metadata + scope.json only); corpus not
#   duplicated (= the Coder's corpus_v1, which lives in the Coder assets repo). Waits for the ladder's CTL_DONE, stages, gitleaks over
#   every non-tensor file, upload-large-folder, verifies sizes on the Hub, then frees bs2 root: /srv/ml/tmp/nm_factors (assets now on
#   HF) and /srv/ml/tmp/nm_safetensors (owner-approved at CTL_DONE; bug-1081). Lines NMA_* in nm_assets_v2.log. Rerun = resume.
set -uo pipefail
N=Cyber-Tiel-Neuromancer-27B-A3B; REPO=ManniX-ITA/$N-KFAC-QAD-assets; R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad
S=/mnt/sdc/ml/asset_rearchive/stage_$N; L=$R/nm_assets_v2.log; PY=/srv/ml/envs/envs/omnimergekit/bin/python; HFB=/srv/ml/envs/envs/omnimergekit/bin/hf
F=$R/kfac/factors_mlp_attn_w512_s2048
say(){ echo "[nma $(date -u +%FT%TZ)] $*" | tee -a $L; }
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
say "NMA_START waiting for CTL_DONE"
cur(){ awk '/CTL_START/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' $R/ladder/ladder.log; }   # lines since the latest CTL_START
until cur | grep -aq "CTL_DONE"; do cur | grep -aq "CTL_FAIL" && { say "NMA_FAIL ladder CTL_FAIL (current run)"; exit 1; }; sleep 120; done
a=$(df -BG --output=avail /mnt/sdc | tail -1 | tr -dc 0-9); [ $a -ge 130 ] || { say "NMA_FAIL /mnt/sdc ${a}G < 130G (need ~65G stage + GPU0 trainer saves)"; exit 1; }
mkdir -p $S/kfac/factors_mlp_attn_w512_s2048 $S/cache $S/ladder
# 1) factors: lossless triangle pack + zstd -3 (resumable; reads through the root symlinks)
PYTHONPATH=/srv/ml/bm917/omk-refit taskset -c 24-31 $PY -m omk_qad.asset_pack pack $F $S/kfac/factors_mlp_attn_w512_s2048 --zstd 3 --threads 8 >> $L 2>&1 \
  || { say "NMA_FAIL factor pack"; exit 1; }
for f in $F/*; do b=$(basename $f); case $b in layer_*.pt|control) ;; *) cp -L $f $S/kfac/factors_mlp_attn_w512_s2048/ ;; esac; done
say "NMA_FACTORS $(grep -a KFPACK_DONE $L | tail -1)"
# 2) QAD cache: train_*.pt / eval.pt -> .zst, small files as is
for f in $R/cache/*; do b=$(basename $f); [ "$b" = control ] && continue
  if [ $(stat -c %s $f) -ge 1000000 ]; then [ -s $S/cache/$b.zst ] || taskset -c 24-31 zstd -3 -T8 -q -f $f -o $S/cache/$b.zst || { say "NMA_FAIL zstd $b"; exit 1; }
  else cp -L $f $S/cache/; fi; done
( cd $R/cache && for f in *; do [ -f $f ] && [ $(stat -c %s $f) -ge 1000000 ] && echo "$(sha256sum < $f | cut -c1-64)  $f"; done ) > $S/cache/SHA256SUMS.orig
say "NMA_CACHE $(du -sh $R/cache | cut -f1) -> $(du -sh $S/cache | cut -f1)"
# 3) kfac dir: imatrix zstd + sha, logs; grow probe
for f in $R/kfac/*.gguf; do b=$(basename $f); [ -s $S/kfac/$b.zst ] || zstd -19 -T8 -q -f $f -o $S/kfac/$b.zst; sha256sum $f | sed "s#$R/kfac/##" > $S/kfac/$b.sha256; done
for f in $R/kfac/*.log $R/kfac/*.sha256 $R/kfac_chain.log $R/cache.log; do [ -e $f ] && cp -L $f $S/kfac/; done
[ -d $R/kfac/grow_probe ] && cp -rL $R/kfac/grow_probe $S/kfac/
# 4) ladder: eval JSONs, logs, shas, cmds + rounding-cache JSON metadata (no .npy payloads)
( cd $R/ladder && find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.sha256' -o -name '*.cmd' -o -name 'eval_expect_scored' \) -not -path './pub/*' -print0 \
  | while IFS= read -r -d '' f; do mkdir -p "$S/ladder/$(dirname "$f")"; cp -L "$f" "$S/ladder/$f"; done )
cp /mnt/sdc/ml/cybertiel/assets_cards/$N-KFAC-QAD-assets.README.md $S/README.md || { say "NMA_FAIL no card"; exit 1; }
say "NMA_STAGED $(du -sh --apparent-size $S | cut -f1) $(find $S -type f | wc -l) files"
# 5) gitleaks over every non-tensor / non-archive file
G=$S.gitleaks; rm -rf $G; mkdir -p $G
( cd $S && find . -type f -not -name '*.zst' -not -name '*.pt' -not -name '*.npy' -not -name '*.gguf' -print0 | while IFS= read -r -d '' f; do mkdir -p "$G/$(dirname "$f")"; cp "$f" "$G/$f"; done )
gitleaks dir $G --no-banner --report-path $L.gitleaks.json > $L.gitleaks.out 2>&1; gl=$?; rm -rf $G
[ $gl -eq 0 ] || { say "NMA_ABORT gitleaks rc=$gl ($L.gitleaks.json) -- trace before uploading"; exit 1; }
say "NMA_GITLEAKS clean"
# 6) upload + verify
taskset -c 16-23 $HFB upload-large-folder $REPO $S --repo-type dataset --num-workers 8 > $L.upload.out 2>&1 || { say "NMA_FAIL upload (rerun resumes)"; exit 1; }
$PY - $REPO $S >> $L 2>&1 <<'PYV' || { say "NMA_FAIL verify"; exit 1; }
import os, sys
from huggingface_hub import HfApi
repo, d = sys.argv[1], sys.argv[2]
remote = {s.rfilename: s.size for s in HfApi().dataset_info(repo, files_metadata=True).siblings}
local = {os.path.relpath(os.path.join(r, f), d): os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs
         if ".cache" not in r}
bad = [f for f, sz in local.items() if remote.get(f) != sz]
print(f"verify {repo}: {len(local)} local, {len(remote)} remote, mismatches {len(bad)} {bad[:5]}")
sys.exit(1 if bad else 0)
PYV
say "NMA_UPLOADED https://huggingface.co/datasets/$REPO $(tail -1 $L)"
# 7) free bs2 root (assets verified on HF; safetensors owner-approved at CTL_DONE)
for d in /srv/ml/tmp/nm_factors /srv/ml/tmp/nm_safetensors; do du -sh $d >> /mnt/sdc/omk-model-optimizer/DELETED.log; rm -rf -- $d; done
echo "$(date -u +%FT%TZ) owner-approved 2026-12-10: bs2 root nm_factors (Neuromancer K-FAC factors, archived on HF $REPO, verified) + nm_safetensors (on HF, approved at CTL_DONE) removed" >> /mnt/sdc/omk-model-optimizer/DELETED.log
say "NMA_DONE root freed: $(df -BG --output=avail / | tail -1 | tr -d ' ') free; stage kept at $S until the card is final"
