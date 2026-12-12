#!/bin/bash
# omk_qad recipe: Cyber-Tiel-Coder-27B-A3B K-FAC ladder, 9 tiers, no QAD (bm-909 / bm-910, published 2026-12-09). README.md.
#   run.sh card                    corpus approval of corpus_v1                                    (omk_qad.corpus_card check)
#   run.sh layout                  default layout of the model (the cache phase needs one)          (omk_qad.layout)
#   run.sh cache                   bf16 teacher cache top-64 + eval rows + cache imatrix   (omk_qad.train --phase cache)
#   run.sh imatrix                 combined imatrix = release AC imatrix + cache imatrix           (llama-imatrix --in-file)
#   run.sh grow                    drop-grow probe: grow_probe.json pooled q0.99 -> DROP_GROW    (omk_qad.kfac --probe-grow)
#   run.sh factors                 routed + shared-expert MLP AND attention K-FAC factors, one sweep        (omk_qad.kfac)
#   run.sh ptq TIER                llama-quantize twin, combined imatrix + the tier's flags         -> $LAD/<dir>/ptq.gguf
#   run.sh round TIER              K-FAC rounding: experts, shared expert, attention (omk_qad.kfac_round) -> <dir>/kfac.gguf
#   run.sh score GGUF OUT.json     klk / top-1 on the cache eval rows (147,831 positions)              (omk_qad.gguf_score)
#   run.sh drain|pause|continue|status RUN     run control, RUN = $FACT or a tier's kfac.gguf             (omk_qad.runctl)
# Gates (README): corpus card approved, base gate klk < 0.02, per tier kfac klk < ptq klk. Publishing: not in omk_qad.
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout (as ran: one commit per stage, README)
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
MODEL=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B                 # HF ManniX-ITA/Cyber-Tiel-Coder-27B-A3B (repaired r5s50)
CORPUS=/mnt/sdc/ml/cybertiel/onpolicy_corpus/corpus_v1            # approved on-policy corpus (assets repo corpus_v1/)
N_SEQ=6446                                                        # corpus_v1/train.roles.stats.json windows = one epoch
R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad
LAYOUT=$R/layout_default.pt
CACHE=$R/cache
REL=/mnt/sdc/ml/cybertiel/release/Cyber-Tiel-Coder-27B-A3B
BF16=$REL/Cyber-Tiel-Coder-27B-A3B-BF16.gguf                      # published BF16 GGUF (the imatrix combine ran on it)
BASE=$REL/Cyber-Tiel-Coder-27B-A3B-BF16.sampler-20261208.gguf     # BF16 + owner sampler keys, same 753 tensors (d99215dc)
AC_IMATRIX=$REL/imatrix.ac_ornith-1.5-moe.gguf                    # release AC imatrix (= release imatrix.dat)
IMAT=$R/kfac/imatrix_combined.gguf                                # sha256 79a17f817bec3aa4
GROW=$R/kfac/grow_probe
DROP_GROW=1.103                                                   # $GROW/grow_probe.json pooled q0.99 (CTK_GROW, as ran)
FACT=$R/kfac/factors_mlp_attn_w512_s2048
LAD=$R/ladder                                                     # one dir per tier (TDIR)
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386                            # llama.cpp c6c0ec6d5, built
LLAMA_TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk   # recipes/llama_topk, LLAMA_SRC = $LLAMA_CPP
N_VOCAB=248320
EXPECT_SCORED=147831                                              # eval.pt role[:, 1:] > 0 (ladder/eval_expect_scored)
THREADS=16
CACHE_ENV=(CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=16
           PYTORCH_ALLOC_CONF=expandable_segments:True)
GPU_ENV=(CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=$THREADS
         MKL_NUM_THREADS=$THREADS OMK_GGML_THREADS=$THREADS TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True)
CPU_PREFIX=(taskset -c 0-15)

# tier -> ladder dir (as ran: _full = v6 attention template, _lift = widen-only lift) and llama-quantize flags (ptq.cmd of each
# tier). MTP head blk.40: q3_k on the 2-bit tiers, q4_k on IQ3_XXS / Q3_K_M / IQ4_XS, the tier's own type from Q4_K_M up; the
# MTP flag comes first (first --tensor-type match wins). LIFT = ct_lift_flags.py of the tier's dry run (history/lift.flags,
# identical for IQ4_XS and Q3_K_M): 110 of 180 attention tensors raised to the template type, never narrowed.
declare -A TDIR=([Q4_K_M]=Q4_K_M [IQ2_XS]=IQ2_XS_full [IQ4_XS]=IQ4_XS_lift [Q3_K_M]=Q3_K_M_lift [Q5_K_M]=Q5_K_M [Q6_K]=Q6_K
                 [IQ2_M]=IQ2_M_full [IQ3_XXS]=IQ3_XXS_full [Q8_0]=Q8_0)
TMPL='--tensor-type \.attn_qkv\.weight=iq3_xxs --tensor-type \.attn_gate\.weight=iq3_xxs --tensor-type \.attn_q\.weight=q4_k
  --tensor-type \.attn_k\.weight=q4_k --tensor-type \.attn_v\.weight=q4_k --tensor-type ssm_out\.weight=q4_k
  --tensor-type ssm_alpha\.weight=q8_0 --tensor-type ssm_beta\.weight=q8_0'
LIFT='--tensor-type ^blk\.0\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.0\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.0\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.1\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.1\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.1\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.2\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.2\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.2\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.3\.attn_k\.weight$=q4_k --tensor-type ^blk\.3\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.4\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.4\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.4\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.5\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.5\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.5\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.6\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.6\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.6\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.7\.attn_k\.weight$=q4_k --tensor-type ^blk\.7\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.8\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.8\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.8\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.9\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.9\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.9\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.10\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.10\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.10\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.11\.attn_k\.weight$=q4_k --tensor-type ^blk\.11\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.12\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.12\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.12\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.13\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.13\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.13\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.14\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.14\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.14\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.15\.attn_k\.weight$=q4_k --tensor-type ^blk\.15\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.16\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.16\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.16\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.17\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.17\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.17\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.18\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.18\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.18\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.19\.attn_k\.weight$=q4_k --tensor-type ^blk\.19\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.20\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.20\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.20\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.21\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.21\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.21\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.22\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.22\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.22\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.23\.attn_k\.weight$=q4_k --tensor-type ^blk\.23\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.24\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.24\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.24\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.25\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.25\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.25\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.26\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.26\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.26\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.27\.attn_k\.weight$=q4_k --tensor-type ^blk\.27\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.28\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.28\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.28\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.29\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.29\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.29\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.30\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.30\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.30\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.31\.attn_k\.weight$=q4_k --tensor-type ^blk\.31\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.32\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.32\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.32\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.33\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.33\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.33\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.34\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.34\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.34\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.35\.attn_k\.weight$=q4_k --tensor-type ^blk\.35\.attn_q\.weight$=q4_k
  --tensor-type ^blk\.36\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.36\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.36\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.37\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.37\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.37\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.38\.ssm_alpha\.weight$=q8_0 --tensor-type ^blk\.38\.ssm_beta\.weight$=q8_0 --tensor-type ^blk\.38\.ssm_out\.weight$=q4_k
  --tensor-type ^blk\.39\.attn_k\.weight$=q4_k --tensor-type ^blk\.39\.attn_q\.weight$=q4_k'
declare -A QFLAGS=([IQ2_XS]='--tensor-type blk\.40\.=q3_k '"$TMPL" [IQ2_M]='--tensor-type blk\.40\.=q3_k '"$TMPL"
                   [IQ3_XXS]='--tensor-type blk\.40\.=q4_k '"$TMPL"
                   [IQ4_XS]='--tensor-type blk\.40\.=q4_k '"$LIFT" [Q3_K_M]='--tensor-type blk\.40\.=q4_k '"$LIFT")
# ------------------------------------------------------------------------------- end of template --

export PYTHONPATH=$OMK
CTL=("$PY" -m omk_qad.runctl)
cd "$OMK"

case "${1:-}" in
  card)     "$PY" -m omk_qad.corpus_card check "$CORPUS/corpus_card.json" ;;
  layout)   env CUDA_VISIBLE_DEVICES= "${CPU_PREFIX[@]}" "$PY" -m omk_qad.layout --model "$MODEL" --out "$LAYOUT" \
              --llama-cpp "$LLAMA_CPP" > "$R/layout_default.log" 2>&1 < /dev/null ;;
  cache)    env "${CACHE_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m omk_qad.train --phase cache --mode qad --model "$MODEL" \
              --cache "$CACHE" --layout "$LAYOUT" --data "$CORPUS/train.roles.jsonl" \
              --eval-data "$CORPUS/eval_part1.roles.jsonl,$CORPUS/eval_part2.roles.jsonl,$CORPUS/eval_part3.roles.jsonl" \
              --eval-roles --n-eval 16 --seq 16384 --n-seq "$N_SEQ" --topk 64 --shard 64 --imatrix-seqs 256 --mtp train \
              --device cuda:0 --llama-cpp "$LLAMA_CPP" >> "$R/cache.log" 2>&1 < /dev/null ;;
  imatrix)  mkdir -p "$R/kfac"; "${CPU_PREFIX[@]}" "$LLAMA_CPP/build/bin/llama-imatrix" -m "$BF16" --in-file "$AC_IMATRIX,$CACHE/imatrix.gguf" \
              -o "$IMAT.partial.gguf" -t "$THREADS" > "$R/kfac/imatrix_combine.log" 2>&1 < /dev/null \
              && mv "$IMAT.partial.gguf" "$IMAT" ;;
  grow)     env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m omk_qad.kfac --model "$MODEL" --cache "$CACHE" --out "$GROW" \
              --device cuda:0 --seq 2048 --seed 1 --dense --probe-grow 64 > "$R/kfac/grow_probe.log" 2>&1 < /dev/null ;;
  factors)  env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m omk_qad.kfac --model "$MODEL" --cache "$CACHE" --out "$FACT" \
              --device cuda:0 --windows 512 --seq 2048 --seed 1 --layers-per-pass 2 --down-g diag --dense --groups mlp,attn \
              --drop-grow "$DROP_GROW" >> "$R/kfac/factors.log" 2>&1 < /dev/null ;;
  ptq)      mkdir -p "$LAD/${TDIR[$2]}"; set -f
            "${CPU_PREFIX[@]}" "$LLAMA_CPP/build/bin/llama-quantize" --imatrix "$IMAT" ${QFLAGS[$2]:-} "$BASE" \
              "$LAD/${TDIR[$2]}/ptq.partial.gguf" "$2" "$THREADS" > "$LAD/${TDIR[$2]}/ptq.log" 2>&1 < /dev/null \
              && mv "$LAD/${TDIR[$2]}/ptq.partial.gguf" "$LAD/${TDIR[$2]}/ptq.gguf" ;;
  round)    env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m omk_qad.kfac_round --factors "$FACT" --base "$BASE" --imatrix "$IMAT" \
              --qtype auto --stems qwen_moe_attn --ref "$LAD/${TDIR[$2]}/ptq.gguf" --out "$LAD/${TDIR[$2]}/kfac.gguf" \
              --device cuda:0 --llama-cpp "$LLAMA_CPP" --report "$LAD/${TDIR[$2]}/kfac.json" --cache "$LAD/kfac_cache" \
              >> "$LAD/${TDIR[$2]}/kfac.log" 2>&1 < /dev/null ;;
  score)    env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m omk_qad.gguf_score --gguf "$2" --eval "$CACHE/eval.pt" \
              --bin "$LLAMA_TOPK" --topk 256 --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 \
              --out "$3" > "${3%.json}.log" 2>&1 < /dev/null ;;
  drain)    "${CTL[@]}" drain "$2" --wait ;;
  pause)    "${CTL[@]}" pause "$2" ;;
  continue) "${CTL[@]}" run "$2" ;;
  status)   "${CTL[@]}" status "$2" ;;
  *)        sed -n 2,13p "$0"; exit 2 ;;
esac
