#!/bin/bash
# v6_iq2xxs_attnk_pub.sh -- step B of the IQ2_XXS attention K-FAC (owner 2026-11-30 09:00 CET "update it and publish it on HF and ollama").
#   = v6_attnk_publish.sh for T=IQ2_XXS (gate KL < 0.998 x published; HF replace + hub sha check; ollama :IQ2_XXS + :vision-IQ2_XXS),
#   except the ollama tags keep the IQ2_XXS anti-repetition sampling (owner 2026-11-29: repeat_last_n 128, repeat_penalty 1.043); olpub in
#   v6_env.sh hard-codes repeat_penalty 1. Needs the ollama-cloud claim (taken by the launching session). Lines AKP_* in $LAD/twins.log.
set -uo pipefail
H="$(dirname "$(readlink -f "$0")")"; . $H/v6_env.sh
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
LOG=$LAD/twins.log; T=IQ2_XXS; D=$LAD/$T; A=$D/attnk; F=$STEM-$T.gguf; W=$V/ollama_pub_attnk
say(){ echo "[akp $T $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
fail(){ say "AKP_FAIL $*"; exit 1; }
[ -e $A/.published_ollama ] && { say "AKP_SKIP already published"; exit 0; }
[ -s $A/kfac.eval.json ] || fail "no score $A/kfac.eval.json"
read -r KN KP G <<< "$(python3 -c "import json; a=json.load(open('$A/kfac.eval.json'))['klk']; p=json.load(open('$D/kfac.eval.json'))['klk']; print('%.5f %.5f %d' % (a, p, a < 0.998 * p))")"
DK=$(python3 -c "print('%+.1f %%' % (100 * ($KN / $KP - 1)))")
[ "$G" = 1 ] || { touch $A/.gate_skipped; say "AKP_GATE_SKIP KL $KN vs published $KP ($DK): published file kept"; exit 0; }
[ -s $A/kfac.gguf ] || fail "$A/kfac.gguf missing"
[ "$(sha256sum $A/kfac.gguf | cut -c1-64)" = "$(cut -c1-64 $A/kfac.gguf.sha256)" ] || fail "local sha != recorded"
SHA=$(cut -c1-64 $A/kfac.gguf.sha256)
if [ ! -e $A/.published_hf ]; then
  echo "$SHA  $F" > $A/$F.sha256
  hf upload $REPO $A/kfac.gguf $F --repo-type model --commit-message "K-FAC $T: attention also K-FAC rounded (KL $KN vs $KP, $DK, same size)" > $A/hf_upload.log 2>&1 \
    && hf upload $REPO $A/$F.sha256 $F.sha256 --repo-type model --commit-message "K-FAC $T attention K-FAC sha256" >> $A/hf_upload.log 2>&1 \
    || fail "HF upload: $(tail -2 $A/hf_upload.log | tr '\n' ' ')"
  [ "$(hub_sha $F)" = "$SHA" ] || fail "hub sha != local $SHA"
  touch $A/.published_hf; say "AKP_HF $F KL $KN vs $KP ($DK)"
fi
mkdir -p $W $V/ollama_stage; ln -f $A/kfac.gguf $V/ollama_stage/$F; rm -f $W/$T.done
PY=$PYH HF_REPO=$REPO OL_BASE=mannix/omnimerge-v6 GGUF_STEM=$STEM MMPROJ=/mnt/sdc/omnimerge_v6/mmproj/mmproj-Qwen3.8-27B-Omnimerge-v6-F16.gguf \
  WORK=$W STAGE=$V/ollama_stage LATEST_TIER=Q4_K_M TIERS="$T" OL_RENDERER=qwen3.8 OL_PARSER=qwen3.5 OL_REQUIRES=0.32.12 \
  OL_NUM_CTX=32768 OL_TEMPERATURE=1 OL_TOP_P=0.95 OL_TOP_K=20 OL_MIN_P=0.05 OL_PRESENCE_PENALTY=0 OL_REPEAT_PENALTY=1.043 OL_REPEAT_LAST_N=128 DRAFT_N=4 \
  bash /srv/ml/scripts/ollama_publish_tiers.sh >> $W/publish.log 2>&1 < /dev/null
[ -e $W/$T.done ] || fail "ollama ($W/publish.log)"
for tag in $T vision-$T; do  # the publisher removes its local tags after the push: read the REGISTRY's params layer
  pj=$($PYH - "$tag" <<'PY'
import json, sys, urllib.request
tag = sys.argv[1]; base = "https://registry.ollama.ai/v2/mannix/omnimerge-v6"
req = urllib.request.Request(f"{base}/manifests/{tag}", headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
m = json.load(urllib.request.urlopen(req))
d = [l["digest"] for l in m["layers"] if l["mediaType"].endswith("params")][0]
print(urllib.request.urlopen(f"{base}/blobs/{d}").read().decode())
PY
)
  python3 -c "import json,sys; p=json.loads(sys.argv[1]); sys.exit(0 if p.get('repeat_penalty')==1.043 and p.get('repeat_last_n')==128 else 1)" "$pj" \
    || fail ":$tag registry params lack the anti-repetition values: $pj"
done
touch $A/.published_ollama; say "AKP_OLLAMA mannix/omnimerge-v6:$T + :vision-$T (repeat_penalty 1.043, repeat_last_n 128)"
rm -f $A/kfac.gguf $V/ollama_stage/$F; say "AKP_DONE $T KL $KN vs $KP ($DK)"
