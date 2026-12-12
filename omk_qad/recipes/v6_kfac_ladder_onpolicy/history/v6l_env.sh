# v6l_env.sh -- bm-914 on-policy K-FAC ladder redo: the published v6 ladder env (v6_env.sh: tiers, type flags, repo, encoders)
# with every DATA input switched to the on-policy assets, and its own ladder / ollama dirs (the old ones hold .done markers).
. /mnt/sdc/omk-model-optimizer/runs/v6_kfac/scripts/v6_env.sh
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; W=$Q/kfac
CACHE=$Q/cache; IMAT=$W/imatrix_combined.gguf; BASE=$W/Qwen3.8-27B-Omnimerge-v6-BF16.gguf
FACT=$W/factors_w512_s2048; FA=$W/factors_attn_w512_s2048        # on-policy, drop-grow cut 1.263 (grow_probe pooled p99)
OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6attn                   # the code that built the on-policy seed (attn stems)
LAD=$Q/ladder; EXPECT_FILE=$W/eval_expect_scored                   # 211,855 scored positions
# the two biggest tiers last: an ollama push peaks at ~3x the file size on /mnt/sdc (Q6_K: 107 G -> 38 G free, 12-06 13:19Z)
TIERS="Q4_K_M Q6_K Q5_K_M Q4_K_L Q5_K_L IQ4_XS IQ4_NL Q5_K_S Q4_K_S Q3_K_XL Q3_K_L Q3_K_M Q3_K_S IQ3_M IQ3_XS IQ3_XXS Q2_K IQ2_M IQ2_S IQ2_XS Q6_K_L Q8_0"
olpub(){  # same canonical publisher + identity as v6_env.sh, own work/stage dirs
  PY=$PYH HF_REPO=$REPO OL_BASE=mannix/omnimerge-v6 GGUF_STEM=$STEM MMPROJ=/mnt/sdc/omnimerge_v6/mmproj/mmproj-Qwen3.8-27B-Omnimerge-v6-F16.gguf \
    WORK=$1 STAGE=$LAD/ollama_stage LATEST_TIER=Q4_K_M TIERS="$2" OL_RENDERER=qwen3.8 OL_PARSER=qwen3.5 OL_REQUIRES=0.32.12 \
    OL_NUM_CTX=32768 OL_TEMPERATURE=1 OL_TOP_P=0.95 OL_TOP_K=20 OL_MIN_P=0.05 OL_PRESENCE_PENALTY=0 OL_REPEAT_PENALTY=1 DRAFT_N=4 \
    bash /srv/ml/scripts/ollama_publish_tiers.sh >> $1/publish.log 2>&1 < /dev/null; }
