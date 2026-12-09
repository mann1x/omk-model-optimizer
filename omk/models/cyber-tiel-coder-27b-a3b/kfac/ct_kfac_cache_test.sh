#!/bin/bash
# ct_kfac_cache_test.sh -- owner 2026-12-05 10:21 "ok do the cache": kfac_round --cache must give byte-identical GGUFs. Tiny MoE of
# ct_kfac_e2e_smoke (factors routed+shared+attn, base, combined imatrix), CPUs 8-15:
#   A Q4_K_M no cache | B Q4_K_M cold cache | C Q4_K_M warm cache (every tensor a hit) -> A == B == C
#   D Q3_K_M no cache | E Q3_K_M with the same cache (hits only where Q3_K_M carries a Q4_K_M type) -> D == E
# Sentinel CKC_OK / CKC_FAIL in $T/test.log.
set -uo pipefail
W=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad/smoke_kfac_e2e; T=$W/cache_test; rm -rf $T; mkdir -p $T; cd $T
OMK=/mnt/sdc/omk-model-optimizer/code/omk-cache; LC=/mnt/sdc/ml/llama.cpp-b12386; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
TS="taskset -c 8-15"; export CUDA_VISIBLE_DEVICES=""
fail(){ echo "CKC_FAIL $*" | tee -a test.log; exit 1; }
STEMS=qwen_moe_attn; [ -s $W/factors/meta.json ] || fail "no tiny factors"
$PY -c "import torch; d=torch.load('$W/factors/layer_00.pt',map_location='cpu',weights_only=False); import sys; sys.exit(0 if any(k.startswith('attn') or 'qkv' in k for k in d) else 1)" || STEMS=qwen_moe
$TS $LC/build/bin/llama-quantize --imatrix $W/combined.gguf $W/base.gguf q3.gguf Q3_K_M 8 > q3.log 2>&1 || fail "Q3_K_M ref"
kr(){ local ref=$1 out=$2; shift 2; PYTHONPATH=$OMK $TS $PY -m omk_qad.kfac_round --factors $W/factors --base $W/base.gguf \
  --imatrix $W/combined.gguf --qtype auto --stems $STEMS --ref $ref --out $out --device cpu --llama-cpp $LC "$@" > $out.log 2>&1 \
  || fail "$out: $(tail -3 $out.log)"; echo "$out $(grep -o 'KFACR_DONE [0-9]* layers [0-9]*s' $out.log) $(grep -o 'KFACR_CACHE_HITS [0-9]*' $out.log)" | tee -a test.log; }
kr $W/ref.gguf a.gguf
kr $W/ref.gguf b.gguf --cache cache
kr $W/ref.gguf c.gguf --cache cache
kr q3.gguf d.gguf
kr q3.gguf e.gguf --cache cache
cmp -s a.gguf b.gguf || fail "cold cache b != a"
cmp -s a.gguf c.gguf || fail "warm cache c != a"
cmp -s d.gguf e.gguf || fail "shared cache e != d"
nt=$(grep -c "^KFACR_LAYER" a.gguf.log); hc=$(grep -o 'KFACR_CACHE_HITS [0-9]*' c.gguf.log | cut -d' ' -f2)
[ "$hc" = "$nt" ] || fail "warm run hit $hc of $nt tensors"
he=$(grep -o 'KFACR_CACHE_HITS [0-9]*' e.gguf.log | cut -d' ' -f2); [ "$he" -gt 0 ] || fail "Q3_K_M re-used nothing"
echo "CKC_OK stems $STEMS: a==b==c ($nt tensors, warm = $hc hits), d==e (Q3_K_M re-used $he of $(grep -c '^KFACR_LAYER' d.gguf.log))" | tee -a test.log
