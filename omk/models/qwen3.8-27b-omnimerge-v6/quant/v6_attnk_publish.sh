#!/bin/bash
# v6_attnk_publish.sh TIER... -- owner 2026-11-29 22:04 CET: "the kfac attention is a go, run the evaluations, replace it and update in all
#   the quants where it's worth it". For each TIER, in order, waits for v6_attn_kfac.sh's score ($LAD/T/attnk/kfac.eval.json), then:
#   gate: attention K-FAC KL < 0.998 x the published file's KL (owner 22:08 CET: re-publish when more than 0.2 % better, above noise);
#   HF replaces <stem>-T.gguf (+ .sha256; hub sha checked), ollama :T + :vision-T (olpub, same identity as every v6 tag).
#   ollama-cloud is claimed by the session that launched this (claude-hooks-res 8232dbfd1781). Markers attnk/.published_hf / .published_ollama /
#   .gate_skipped; lines AKP_* in $LAD/twins.log (the docs watcher reads them). One failure stops the batch. Resumable.
set -uo pipefail
H="$(dirname "$(readlink -f "$0")")"; . $H/v6_env.sh
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
LOG=$LAD/twins.log; AKL=$LAD/attnk.log
for T in "$@"; do
  D=$LAD/$T; A=$D/attnk; F=$STEM-$T.gguf
  say(){ echo "[akp $T $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
  [ -e $A/.published_ollama ] && { say "AKP_SKIP already published"; continue; }
  [ -e $A/.gate_skipped ] && { say "AKP_SKIP gate already said not worth it"; continue; }
  while [ ! -s $A/kfac.eval.json ]; do
    grep -aq "\[ak $T .*AK_FAIL" $AKL && { say "AKP_NOSCORE attention K-FAC failed for $T (see attnk.log): published file kept"; continue 2; }
    alive=0; for p in $(cat /srv/ml/tmp/v6_attnk.pid /srv/ml/tmp/v6_attnk2.pid 2>/dev/null); do kill -0 $p 2>/dev/null && alive=1; done  # no pgrep -f on bs2
    [ $alive = 1 ] || { [ -s $A/kfac.eval.json ] || { say "AKP_NOSCORE no attention K-FAC run left for $T: published file kept"; continue 2; }; }
    sleep 60
  done
  if [ -e $D/attn/.published_hf ]; then PUBEVAL=$D/attn/kfac.eval.json; else PUBEVAL=$D/kfac.eval.json; fi
  read -r KN KP G <<< "$(python3 -c "import json; a=json.load(open('$A/kfac.eval.json'))['klk']; p=json.load(open('$PUBEVAL'))['klk']; print('%.5f %.5f %d' % (a, p, a < 0.998 * p))")"
  DK=$(python3 -c "print('%+.1f %%' % (100 * ($KN / $KP - 1)))")
  [ "$G" = 1 ] || { touch $A/.gate_skipped; say "AKP_GATE_SKIP $T KL $KN vs published $KP ($DK): not more than 0.2 %, published file kept"; continue; }
  [ -s $A/kfac.gguf ] || { say "AKP_FAIL $A/kfac.gguf missing"; exit 1; }
  [ "$(sha256sum $A/kfac.gguf | cut -c1-64)" = "$(cut -c1-64 $A/kfac.gguf.sha256)" ] || { say "AKP_FAIL local sha != recorded"; exit 1; }
  SHA=$(cut -c1-64 $A/kfac.gguf.sha256)
  if [ ! -e $A/.published_hf ]; then
    echo "$SHA  $F" > $A/$F.sha256
    hf upload $REPO $A/kfac.gguf $F --repo-type model --commit-message "K-FAC $T: attention also K-FAC rounded (KL $KN vs $KP, $DK, same size)" > $A/hf_upload.log 2>&1 \
      && hf upload $REPO $A/$F.sha256 $F.sha256 --repo-type model --commit-message "K-FAC $T attention K-FAC sha256" >> $A/hf_upload.log 2>&1 \
      || { say "AKP_FAIL HF upload: $(tail -2 $A/hf_upload.log | tr '\n' ' ')"; exit 1; }
    [ "$(hub_sha $F)" = "$SHA" ] || { say "AKP_FAIL hub sha != local $SHA"; exit 1; }
    touch $A/.published_hf; say "AKP_HF $F KL $KN vs $KP ($DK)"
  fi
  mkdir -p $V/ollama_pub_attnk $V/ollama_stage; ln -f $A/kfac.gguf $V/ollama_stage/$F
  rm -f $V/ollama_pub_attnk/$T.done
  olpub $V/ollama_pub_attnk $T
  [ -e $V/ollama_pub_attnk/$T.done ] || { say "AKP_FAIL ollama ($V/ollama_pub_attnk/publish.log)"; exit 1; }
  touch $A/.published_ollama; say "AKP_OLLAMA mannix/omnimerge-v6:$T + :vision-$T"
  rm -f $A/kfac.gguf $V/ollama_stage/$F; say "AKP_DONE $T KL $KN vs $KP ($DK)"
done
echo "[akp $(date -u +%FT%TZ)] AKP_ALL_DONE $*" | tee -a $LOG
