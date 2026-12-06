#!/bin/bash
# v6_qad_onpolicy_pub.sh -- bm-903 (owner 2026-12-06 06:17 CET "auto-export and publish when done"): the on-policy QAD IQ2_XXS
#   (v6_qad_onpolicy_final_export.sh -> runs/v6_qad_onpolicy/export_final) replaces the published IQ2_XXS.
#   = v6_iq2xxs_attnk_pub.sh (HF replace + hub sha check; canonical omnimergekit ollama_publish_tiers.sh -> :IQ2_XXS + :vision-IQ2_XXS
#   with the SAME sampling as every other tier (owner 2026-12-06 07:31: the QAD IQ2_XXS needs no anti-repetition sampling, so the
#   2026-11-29 mitigation repeat_last_n 128 / repeat_penalty 1.043 is dropped); registry params verified),
#   except: input = the QAD export; gate = GGUF KL on the on-policy eval.pt < 0.998 x the published IQ2_XXS on the SAME eval
#   (kfac/pub_iq2xxs.eval.json); the export's combined imatrix is uploaded beside it (<stem>-IQ2_XXS.imatrix.gguf). Needs the
#   ollama-cloud claim (taken by the launching session). Lines QADP_* in runs/v6_qad_onpolicy/export_final/publish.driver.log.
set -uo pipefail
H="$(dirname "$(readlink -f "$0")")"; . $H/v6_env.sh
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; X=$Q/export_final; T=IQ2_XXS; F=$STEM-$T.gguf; W=$V/ollama_pub_qad
G=$X/$STEM-$T-qad.gguf; LOG=$X/publish.driver.log
say(){ echo "[qadp $T $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
fail(){ say "QADP_FAIL $*"; exit 1; }
[ -e $X/.published_ollama ] && { say "QADP_SKIP already published"; exit 0; }
grep -q V6FX_DONE $X/export.driver.log || fail "export not done"
[ -s $X/qad.eval.json ] || fail "no score $X/qad.eval.json"
read -r KN KP GT <<< "$(python3 -c "import json; a=json.load(open('$X/qad.eval.json'))['klk']; p=json.load(open('$Q/kfac/pub_iq2xxs.eval.json'))['klk']; print('%.5f %.5f %d' % (a, p, a < 0.998 * p))")"
DK=$(python3 -c "print('%+.1f %%' % (100 * ($KN / $KP - 1)))")
[ "$GT" = 1 ] || { touch $X/.gate_failed; fail "GATE KL $KN vs published $KP ($DK): published file kept"; }
[ -s $G ] || fail "$G missing"
[ "$(sha256sum $G | cut -c1-64)" = "$(cut -c1-64 $G.sha256)" ] || fail "local sha != recorded"
SHA=$(cut -c1-64 $G.sha256)
if [ ! -e $X/.published_hf ]; then
  echo "$SHA  $F" > $X/$F.sha256
  IM=$X/$STEM-$T-qad.imatrix.gguf
  hf upload $REPO $G $F --repo-type model --commit-message "$T: on-policy QAD (K-FAC attention+MLP seed, QAD on the on-policy corpus) -- KL $KN vs $KP ($DK), same size" > $X/hf_upload.log 2>&1 \
    && hf upload $REPO $X/$F.sha256 $F.sha256 --repo-type model --commit-message "$T on-policy QAD sha256" >> $X/hf_upload.log 2>&1 \
    && hf upload $REPO $IM $STEM-$T.imatrix.gguf --repo-type model --commit-message "$T on-policy QAD: the combined imatrix it was exported with" >> $X/hf_upload.log 2>&1 \
    || fail "HF upload: $(tail -2 $X/hf_upload.log | tr '\n' ' ')"
  [ "$(hub_sha $F)" = "$SHA" ] || fail "hub sha != local $SHA"
  touch $X/.published_hf; say "QADP_HF $F KL $KN vs $KP ($DK)"
fi
mkdir -p $W $V/ollama_stage; ln -f $G $V/ollama_stage/$F; rm -f $W/$T.done
PY=$PYH HF_REPO=$REPO OL_BASE=mannix/omnimerge-v6 GGUF_STEM=$STEM MMPROJ=/mnt/sdc/omnimerge_v6/mmproj/mmproj-Qwen3.8-27B-Omnimerge-v6-F16.gguf \
  WORK=$W STAGE=$V/ollama_stage LATEST_TIER=Q4_K_M TIERS="$T" OL_RENDERER=qwen3.8 OL_PARSER=qwen3.5 OL_REQUIRES=0.32.12 \
  OL_NUM_CTX=32768 OL_TEMPERATURE=1 OL_TOP_P=0.95 OL_TOP_K=20 OL_MIN_P=0.05 OL_PRESENCE_PENALTY=0 OL_REPEAT_PENALTY=1 DRAFT_N=4 \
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
  python3 -c "import json,sys; p=json.loads(sys.argv[1]); sys.exit(0 if p.get('repeat_penalty') in (1, 1.0) and 'repeat_last_n' not in p else 1)" "$pj" \
    || fail ":$tag registry params are not the standard tier params (repeat_penalty 1, no repeat_last_n): $pj"
done
touch $X/.published_ollama; say "QADP_OLLAMA mannix/omnimerge-v6:$T + :vision-$T (standard tier sampling: repeat_penalty 1, no repeat_last_n)"
rm -f $V/ollama_stage/$F; say "QADP_DONE $T KL $KN vs $KP ($DK) (export kept: $G)"
