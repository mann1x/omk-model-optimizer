#!/bin/bash
# ct_publish.sh -- publish each finished Cyber-Tiel K-FAC tier to HF + ollama, then remove it locally (bm-909, owner
#   2026-12-05 07:52: "the GGUF repo is already public, it's waiting for the quants as they come ... once uploaded to both,
#   erase the quant uploaded ... never more than the space of 3 quants"). Watches $LAD in ladder order (template test arms
#   are never published). Per tier:
#   gate   K-FAC KL < twin KL on the same eval rows (else .gate_failed, K-FAC GGUF removed, scores kept, nothing published)
#   HF     hf upload <STEM>-<TIER>.gguf to $REPO (replaces the stock Q4_K_M / Q8_0), remote LFS sha256 == local sha256
#   ollama (only after $LAD/.ollama_ok: the embedded-template + tool-call check of the first tag) Modelfile = FROM the GGUF,
#          NO TEMPLATE / RENDERER / PARSER (owner: the embedded Sharp template), PARAMETER temperature 0.8 / top_k 45 /
#          top_p 0.95 / min_p 0 / repeat_last_n 96 / repeat_penalty 1.045 / presence_penalty 0 (owner 2026-12-08 22:23; no num_ctx),
#          draft_num_predict 3 (MTP head). The tier GGUF must carry the same sampler in general.sampling.* (else CTP_FAIL). create -> the local GGUF is removed
#          (HF has it, the store holds the blob) -> push (OUTPUT is the success signal: ollama push exits 0 on auth errors)
#          -> registry manifest's model layer digest == the GGUF sha256 -> Q4_K_M also :latest -> rm tags + orphan-blob GC.
#   Resumable: .published_hf / .published_ollama markers. Drain: echo drain > $LAD/publish.control. CTP_* in $LAD/publish.log.
set -uo pipefail
. "$(dirname "$(readlink -f "$0")")/ct_env.sh"
REPO=${REPO:-ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-GGUF}; OL=${OL:-mannix/cyber-tiel-neuromancer-27b-a3b}; STEM=${STEM:-Cyber-Tiel-Neuromancer-27B-A3B}
HFB=/srv/ml/envs/envs/omnimergekit/bin/hf; PYH=/srv/ml/envs/envs/omnimergekit/bin/python; GCPY=/srv/ml/scripts/ollama_gc_orphans.py
PUB=$LAD/pub; mkdir -p $PUB; LOG=$LAD/publish.log
# vision (owner 2026-12-05 "probe, then add vision" -> probe PASS 09:15Z; 10:35 "we also do the vision tags"): every text tag
# gets :vision-<tier> = the same GGUF + peculiar-ragdoll's mmproj-BF16 (Ornith projector, sha d9ce3102...); Q4_K_M also :vision.
MMPROJ=${MMPROJ:-/mnt/sdc/ml/cybertiel/mmproj/mmproj-BF16.gguf}; MMSHA=$(cut -d' ' -f1 $MMPROJ.sha256)
BLOBS=${OLLAMA_MODELS:-/mnt/sdc/ollama/models}/blobs
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
say(){ echo "[ctp $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
klk(){ python3 -c "import json; print(json.load(open('$1'))['klk'])"; }
AUTHMARK='need to be signed in|not authenticated|unauthorized|sign in to|push failed|forbidden|access denied|HTTP 401|status 401'
# owner 2026-12-09: keep 2 trainer ckpts -> ollama create (store copy + validation temp = 2x GGUF) waits for room + one 62G trainer save
disk_room(){ local need=$(( $(stat -c %s $1) * 2 / 1073741824 + 70 )) a w; for w in $(seq 1 360); do a=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$a" -ge $need ] && return 0; [ $w -eq 1 ] && say "CTP_DISK_WAIT ${a}G < ${need}G before ollama create"; sleep 30; done; say "CTP_FAIL disk room ${a}G < ${need}G after 3 h"; return 1; }
push_ok(){  # $1 tag
  local out; out=$(ollama push "$1" 2>&1 | sed -e 's/\x1b\[[0-9;?]*[a-zA-Z]//g' -e 's/\r/\n/g' | grep -v '^[[:space:]]*$')
  echo "$out" | tail -3 >> $LOG
  grep -qiE "$AUTHMARK" <<<"$out" && { say "CTP_FAIL auth on push $1"; exit 3; }
  grep -qF "You can find your model at" <<<"$out"
}
remote_layers(){  # $1 tag -> "mediaType digest" lines of the registry manifest
  curl -s -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' "https://registry.ollama.ai/v2/$OL/manifests/$1" \
    | python3 -c "import json,sys; [print(l['mediaType'], l['digest']) for l in json.load(sys.stdin)['layers']]" 2>/dev/null
}
local_digest(){  # $1 tag -> model layer digest in the local store's manifest
  python3 -c "import json; print(next(l['digest'] for l in json.load(open('${OLLAMA_MODELS:-/mnt/sdc/ollama/models}/manifests/registry.ollama.ai/$OL/$1'))['layers'] if l['mediaType'].endswith('.model')))" 2>/dev/null
}
stage_mmproj(){  # pre-stage the projector blob (v6 2026-09-03: a concurrent prune deleted it mid-create -> no projector layer)
  [ -f $BLOBS/sha256-$MMSHA ] && return 0
  cp -f $MMPROJ $BLOBS/.stage_$MMSHA && mv -f $BLOBS/.stage_$MMSHA $BLOBS/sha256-$MMSHA \
    && chown --reference=$BLOBS $BLOBS/sha256-$MMSHA 2>/dev/null; [ -f $BLOBS/sha256-$MMSHA ]
}
remote_digest(){  # $1 tag -> the model layer digest the registry serves
  curl -s -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' "https://registry.ollama.ai/v2/$OL/manifests/$1" \
    | python3 -c "import json,sys; d=json.load(sys.stdin); print(next(l['digest'] for l in d['layers'] if l['mediaType'].endswith('.model')))" 2>/dev/null
}
publish_tier(){
  local T=${1%%:*} A= D G sha; [[ $1 == *:* ]] && A=${1#*:}; D=$LAD/$T${A:+_$A}   # full/lift dirs publish under the tier name
  [ -e $D/.published_ollama ] || [ -e $D/.gate_failed ] && return 0
  [ -s $D/kfac.eval.json ] && [ -s $D/ptq.eval.json ] && [ -s $D/kfac.gguf.sha256 ] || return 2   # not finished yet
  sha=$(cut -d' ' -f1 $D/kfac.gguf.sha256)
  if ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/kfac.eval.json'))['klk'] < json.load(open('$D/ptq.eval.json'))['klk'] else 1)"; then
    touch $D/.gate_failed; rm -f $D/kfac.gguf; say "CTP_GATE_FAIL $T K-FAC $(klk $D/kfac.eval.json) >= twin $(klk $D/ptq.eval.json): not published (stock stays on HF)"; return 0
  fi
  G=$PUB/$STEM-$T.gguf
  if [ ! -e $D/.published_hf ]; then
    [ -s $D/kfac.gguf ] || { say "CTP_FAIL $T kfac.gguf missing before the HF upload"; return 1; }
    smp=$($PYH -c "
import sys; sys.path.insert(0, '$LC/gguf-py')
from gguf import GGUFReader
f = GGUFReader('$D/kfac.gguf').fields
g = lambda k: f['general.sampling.' + k].contents() if 'general.sampling.' + k in f else None
ok = g('top_k') == 45 and g('penalty_last_n') == 96 and abs((g('penalty_repeat') or 0) - 1.045) < 1e-4 and abs((g('temp') or 0) - 0.8) < 1e-4
print('ok' if ok else 'bad %s' % {k: g(k) for k in ('temp', 'top_k', 'top_p', 'min_p', 'penalty_last_n', 'penalty_repeat')})")
    [ "$smp" = ok ] || { say "CTP_FAIL $T GGUF sampler metadata ($smp): base must be the sampler-20261208 BF16"; return 1; }
    ln -f $D/kfac.gguf $G
    taskset -c 0-15 $HFB upload $REPO $G $STEM-$T.gguf --repo-type model \
      --commit-message "K-FAC $T: KL $(klk $D/kfac.eval.json) vs llama-quantize $(klk $D/ptq.eval.json) (same imatrix, same size)" >> $LAD/publish_hf.log 2>&1 \
      || { say "CTP_FAIL $T hf upload (rerun resumes)"; return 1; }
    r=$($PYH -c "
from huggingface_hub import HfApi
i = HfApi().get_paths_info('$REPO', ['$STEM-$T.gguf'], expand=True)
print(i[0].lfs.sha256 if i and getattr(i[0], 'lfs', None) else '')")
    [ "$r" = "$sha" ] || { say "CTP_FAIL $T HF sha $r != local $sha"; return 1; }
    touch $D/.published_hf; say "CTP_HF $T https://huggingface.co/$REPO/blob/main/$STEM-$T.gguf sha $sha"
  fi
  [ -e $LAD/.ollama_ok ] || { [ -e $D/.hold_said ] || { touch $D/.hold_said; say "CTP_HOLD $T ollama waits for the template check (\$LAD/.ollama_ok)"; }; return 2; }
  local tags=($T vision-$T); [ $T = Q4_K_M ] && tags+=(latest vision)
  if [ -s $D/kfac.gguf ] || [ -s $G ]; then
    [ -s $G ] || ln -f $D/kfac.gguf $G
    printf 'FROM %s\nPARAMETER temperature 0.8\nPARAMETER top_k 45\nPARAMETER top_p 0.95\nPARAMETER min_p 0\nPARAMETER repeat_last_n 96\nPARAMETER repeat_penalty 1.045\nPARAMETER presence_penalty 0\nPARAMETER draft_num_predict 3\n' $G > $PUB/Modelfile.$T
    disk_room "$(sed -n "s/^FROM //p" $PUB/Modelfile.$T | head -1)" || return 1
    ollama create $OL:$T -f $PUB/Modelfile.$T > $PUB/create.$T.log 2>&1 || { say "CTP_FAIL $T ollama create: $(tail -2 $PUB/create.$T.log | tr '\n' ' ')"; return 1; }
    { cat $PUB/Modelfile.$T; echo "FROM $MMPROJ"; } > $PUB/Modelfile.vision-$T
    stage_mmproj || { say "CTP_FAIL $T mmproj blob staging"; return 1; }
    ollama create $OL:vision-$T -f $PUB/Modelfile.vision-$T > $PUB/create.vision-$T.log 2>&1 || { say "CTP_FAIL $T vision create: $(tail -2 $PUB/create.vision-$T.log | tr '\n' ' ')"; return 1; }
    caps=$(ollama show $OL:vision-$T 2>/dev/null || true)   # capture first, then match (never ollama show | grep -q under pipefail)
    grep -qi vision <<<"$caps" || { say "CTP_FAIL $T vision tag has no vision capability"; return 1; }
    # ollama re-serialises on create (blob sha != file sha, same length): prove the blob is this GGUF by size + tensor-data
    # sha256, then the registry is checked against the LOCAL digest (memory feedback_ollama_reserialises_gguf_on_import)
    ld=$(local_digest $T); [ -n "$ld" ] || { say "CTP_FAIL $T no local manifest digest"; return 1; }
    chk=$($PYH $R/ct_blob_check.py $BLOBS/${ld/:/-} $G 2>&1) || { say "CTP_FAIL $T blob != GGUF: $chk"; return 1; }
    echo "$ld" > $D/.ollama_model_digest; say "CTP_BLOB $T $ld $chk"
    rm -f $G $D/kfac.gguf   # HF has it; the ollama store holds the blob for the push
    say "CTP_CREATED $T (local GGUF removed)"
  fi
  for tg in "${tags[@]}"; do
    [ $tg = latest ] && ollama cp $OL:$T $OL:latest >> $LOG 2>&1
    [ $tg = vision ] && ollama cp $OL:vision-$T $OL:vision >> $LOG 2>&1
    push_ok $OL:$tg || { say "CTP_FAIL $T push $tg (no confirmation)"; return 1; }
    want=$(cat $D/.ollama_model_digest 2>/dev/null); [ -n "$want" ] || { say "CTP_FAIL $T no verified local digest (.ollama_model_digest)"; return 1; }
    [ "$(remote_digest $tg)" = "$want" ] || { say "CTP_FAIL $T registry digest of :$tg $(remote_digest $tg) != local verified $want"; return 1; }
    if [[ $tg == vision* ]]; then remote_layers $tg | grep -q "projector sha256:$MMSHA" || { say "CTP_FAIL $T :$tg has no projector layer sha256:$MMSHA on the registry"; return 1; }; fi
  done
  for tg in "${tags[@]}"; do ollama rm $OL:$tg >> $LOG 2>&1; done   # the mmproj blob goes with the GC; stage_mmproj restores it
  $PYH $GCPY --apply >> $LAD/publish_gc.log 2>&1 || say "CTP_WARN orphan GC failed (see publish_gc.log)"
  touch $D/.published_ollama; say "CTP_OLLAMA $T https://ollama.com/$OL:$(IFS=,; echo "${tags[*]}") model blob $(cat $D/.ollama_model_digest) = GGUF sha256:$sha tensor data (vision: + projector sha256:$MMSHA)"
}
say "CTP_START repo $REPO ollama $OL"
while :; do
  [ "$(cat $LAD/publish.control 2>/dev/null)" = drain ] && { say "CTP_DRAINED"; exit 75; }
  pending=0
  for e in $TIERS; do [[ $e == *:tmpl ]] && continue; publish_tier $e; rc=$?; [ $rc -ne 0 ] && pending=1; [ $rc -eq 1 ] && sleep 120; done
  if [ $pending -eq 0 ]; then say "CTP_DONE every tier published (or gate-failed)"; exit 0; fi
  grep -q CTL_FAIL <(sed -n '/CTL_START/h;/CTL_START/!H;${x;p}' $LAD/ladder.log) && ! pgrep -F $R/ladder.pid >/dev/null 2>&1 && { say "CTP_STOP ladder failed; nothing more will come"; exit 1; }
  sleep 60
done
