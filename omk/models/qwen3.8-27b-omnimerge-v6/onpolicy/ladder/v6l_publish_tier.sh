#!/bin/bash
# v6l_publish_tier.sh TIER -- bm-914 on-policy redo copy of v6_publish_tier.sh (own LAD/ollama dirs via v6l_env.sh,
#   commit message names the on-policy recipe). Original: publish one scored K-FAC tier of OmniMerge v6 (owner 2026-11-27 19:24: "create one quant, publish to
#   HF and ollama, remove it and go next"). Gate: K-FAC KL < its stock twin's. HF: <stem>-<TIER>.gguf (+ .sha256) REPLACES the
#   same-named file of ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF, hub LFS sha == local (.published_hf). Ollama: canonical
#   omnimergekit ollama_publish_tiers.sh on a hard link of the local file -> :<TIER> + :vision-<TIER> (:latest = Q4_K_M), the
#   published v6 identity (renderer qwen3.8, parser qwen3.5, requires 0.32.12, draft 4) with min_p 0.05 (.published_ollama).
#   Exit 0 = published, 3 = gate failed (not published), 1 = error (retry). Lines V6PUB_* in $LAD/twins.log.
set -uo pipefail
H="$(dirname "$(readlink -f "$0")")"; . $H/v6l_env.sh
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
T=${1:?tier}; D=$LAD/$T; F=$STEM-$T.gguf
say(){ echo "[pub $T $(date -u +%FT%TZ)] $*" | tee -a $LAD/twins.log; }
[ -e $D/.published_ollama ] && { say "V6PUB already published"; exit 0; }
python3 -c "import json,sys; k=json.load(open('$D/kfac.eval.json'))['klk']; p=json.load(open('$D/ptq.eval.json'))['klk']; sys.exit(0 if k < p else 1)" \
  || { touch $D/.gate_failed; say "V6PUB_GATE_FAIL K-FAC not better than its stock twin: not published, the stock file stays"; exit 3; }
SHA=$(cut -d' ' -f1 $D/kfac.gguf.sha256)
if [ ! -e $D/.published_hf ]; then
  K=$(python3 -c "import json; k=json.load(open('$D/kfac.eval.json')); p=json.load(open('$D/ptq.eval.json')); print('KL %.5f vs stock %.5f, top-1 %.4f' % (k['klk'], p['klk'], k['top1']))")
  echo "$SHA  $F" > $D/$F.sha256
  hf upload $REPO $D/kfac.gguf $F --repo-type model --commit-message "K-FAC $T on-policy recipe ($K; v6 own-traffic factors + imatrix)" > $D/hf_upload.log 2>&1 \
    && hf upload $REPO $D/$F.sha256 $F.sha256 --repo-type model --commit-message "K-FAC $T sha256" >> $D/hf_upload.log 2>&1 \
    || { say "V6PUB_HF_FAIL upload: $(tail -2 $D/hf_upload.log | tr '\n' ' ')"; exit 1; }
  [ "$(hub_sha $F)" = "$SHA" ] || { say "V6PUB_HF_FAIL hub sha != local $SHA"; exit 1; }
  touch $D/.published_hf; say "V6PUB_HF $F $K"
fi
mkdir -p $LAD/ollama_pub $LAD/ollama_stage; ln -f $D/kfac.gguf $LAD/ollama_stage/$F
# ollama-cloud claim: requested from the solidpc broker (v6l_claim_broker.sh; claims can only be taken on solidpc)
rm -f $LAD/ollama_pub/claim.granted $LAD/ollama_pub/claim.done; echo "$T" > $LAD/ollama_pub/claim.want
for i in $(seq 1 720); do [ -e $LAD/ollama_pub/claim.granted ] && break; sleep 10; done
[ -e $LAD/ollama_pub/claim.granted ] || { rm -f $LAD/ollama_pub/claim.want; say "V6PUB_OLLAMA_FAIL no ollama-cloud claim in 2 h"; exit 1; }
olpub $LAD/ollama_pub $T
rm -f $LAD/ollama_pub/claim.want; touch $LAD/ollama_pub/claim.done
[ -e $LAD/ollama_pub/$T.done ] || { say "V6PUB_OLLAMA_FAIL ($LAD/ollama_pub/publish.log)"; exit 1; }
touch $D/.published_ollama; say "V6PUB_OLLAMA mannix/omnimerge-v6:$T + :vision-$T (min_p 0.05)"
