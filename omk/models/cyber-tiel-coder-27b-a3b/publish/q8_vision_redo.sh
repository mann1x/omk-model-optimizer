#!/bin/bash
# bm-910: vision-Q8_0 redo -- the Q8_0 GGUF was removed (disk emergency 12-09 14:40) before its vision create; fetch it back
# from HF (sha must equal ladder/Q8_0/kfac.gguf.sha256), then the one-tier publish (HF part skipped: .published_hf exists)
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad; Q=$R/ladder/Q8_0
eval "$(grep -m1 "^export HF_TOKEN=" ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?}" HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p $Q/dl && /srv/ml/envs/envs/omnimergekit/bin/hf download ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf --local-dir $Q/dl > $Q/dl.log 2>&1 || { echo Q8V_FAIL download; exit 1; }
s=$(sha256sum $Q/dl/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf | cut -c1-64); want=$(cut -c1-64 $Q/kfac.gguf.sha256)
[ "$s" = "$want" ] || { echo "Q8V_FAIL sha $s != $want"; exit 1; }
mv $Q/dl/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf $Q/kfac.gguf && rm -rf $Q/dl
echo "Q8V_FETCHED sha $s"; rm -f $Q/.published_ollama
bash $R/ct_publish_q8once.sh >> $R/publish.nohup.out 2>&1; echo "Q8V_PUBLISH_RC $?"
