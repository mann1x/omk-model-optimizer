#!/bin/bash
# ct_kfac_e2e_smoke.sh -- bm-909: CPU end-to-end smoke of the K-FAC chain on a tiny random Qwen3.5-MoE (qwen3_5_moe_text, the
#   Cyber-Tiel-Coder-27B-A3B shape: hybrid linear/full attention, routed experts + shared expert, 1 MTP layer stored per expert),
#   before any GPU hour: layout -> QAD cache (per-expert MTP fused) -> K-FAC factors (routed + shared expert via --dense, attention)
#   with a forced DRAIN + resume -> b12386 convert + imatrix combine + Q4_K_M ref -> kfac_round --stems qwen_moe (split gate/up G
#   halves) drained mid-run, resumed, byte-identical to an uninterrupted run, 0 encoder mismatches -> llama.cpp loads it.
#   Sentinels E2E_OK / E2E_FAIL. Never touches a GPU.
set -uo pipefail
W=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad/smoke_kfac_e2e; R=/mnt/sdc/omk-model-optimizer/runs/v6_kfac/render_test
OMK=${OMK:-/mnt/sdc/omk-model-optimizer/code/omk-snapw}; LC=/mnt/sdc/ml/llama.cpp-b12386; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$OMK OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OMK_GGML_THREADS=8 TOKENIZERS_PARALLELISM=false
TS="taskset -c 8-15"; BIN=$LC/build/bin
fail(){ echo "E2E_FAIL $(date -u +%FT%TZ) $*"; exit 1; }
[ -e $W ] && fail "$W exists"; mkdir -p $W; cd $W
step(){ echo "== $(date -u +%T) $*"; }
# hidden + expert width 512 (not the tiny default 256): GPTQ moves error between 256-column groups, so a 256-wide input has
# nothing to move (rtn == gptq byte for byte, the 1st run of this smoke) -- 512 makes every qwen_moe stem a real GPTQ case
step "tiny (hidden 512, experts 512)"; $TS $PY - $W/tiny > tiny.log 2>&1 <<'PYT' || fail "tiny: $(tail -3 tiny.log)"
import sys
from pathlib import Path
import omk_qad.tiny as T
T.SHRINK = {**T.SHRINK, "hidden_size": 512}
T.SHRINK_MOE = {**T.SHRINK_MOE, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512}
print(T.make_tiny("moe", Path(sys.argv[1]), mtp=True))
PYT
step "MTP per expert"; $TS $PY - $W/tiny > unfuse.log 2>&1 <<'PYX' || fail "unfuse: $(tail -3 unfuse.log)"
import sys, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
f = Path(sys.argv[1]) / "model-mtp.safetensors"; sd = load_file(str(f)); out = {}
for k, t in sd.items():
    if k.endswith(".experts.gate_up_proj"):
        b = k.rsplit(".", 1)[0]; i = t.shape[1] // 2
        for e in range(t.shape[0]):
            out[f"{b}.{e}.gate_proj.weight"] = t[e, :i].contiguous(); out[f"{b}.{e}.up_proj.weight"] = t[e, i:].contiguous()
    elif k.endswith(".experts.down_proj"):
        b = k.rsplit(".", 1)[0]
        for e in range(t.shape[0]):
            out[f"{b}.{e}.down_proj.weight"] = t[e].contiguous()
    else:
        out[k] = t
save_file(out, str(f)); print("per-expert MTP tensors:", sum(".experts." in k for k in out))
PYX
cat unfuse.log
step layout; $TS $PY -m omk_qad.layout --model $W/tiny --out $W/layout.pt --llama-cpp $LC > layout.log 2>&1 || fail "layout: $(tail -3 layout.log)"
step cache; $TS $PY -m omk_qad.train --phase cache --mode qad --model $W/tiny --cache $W/cache --layout $W/layout.pt \
  --data "$R/agentic.eval.roles.jsonl=1,$R/opencode.eval.roles.jsonl=1" --eval-data "$R/hermes.eval.roles.jsonl,$R/ifchat_v1.eval.roles.jsonl" \
  --eval-roles --n-eval 2 --seq 16384 --n-seq 8 --shard 4 --topk 16 --imatrix-seqs 4 --mtp train --device cpu --llama-cpp $LC > cache.log 2>&1 \
  || fail "cache: $(grep -v -E 'Warn|^args' cache.log | tail -4)"
[ -f cache/imatrix.gguf ] && [ -f cache/eval.pt ] || fail "cache: no imatrix.gguf / eval.pt"
kf(){ exec $TS $PY -m omk_qad.kfac --model $W/tiny --cache $W/cache --out $W/factors --device cpu --windows 6 --seq 2048 --seed 1 --layers-per-pass 1 --dense --groups mlp,attn "$@"; }
step "factors (drain after pass 1)"; kf > kfac1.log 2>&1 & P=$!
for i in $(seq 600); do grep -q "KFAC_LAYER" kfac1.log && break; kill -0 $P 2>/dev/null || break; sleep 1; done
kill -USR1 $P 2>/dev/null; wait $P; grep -q KFAC_DRAINED kfac1.log || fail "factors: no KFAC_DRAINED ($(tail -3 kfac1.log))"
n1=$(ls factors/layer_*.pt | wc -l); (kf) > kfac2.log 2>&1 || fail "factors resume: $(tail -3 kfac2.log)"
grep -q "KFAC_DONE" kfac2.log && grep -q "already written" kfac2.log || fail "factors resume: $(tail -3 kfac2.log)"
echo "factors: drained with $n1 layers, resumed -> $(ls factors/layer_*.pt | wc -l) ($(grep KFAC_START kfac2.log | cut -c1-200))"
$TS $PY -c "
import torch,glob; f=torch.load(sorted(glob.glob('$W/factors/layer_*.pt'))[0],weights_only=False)
need=['gu_A','gu_G','dn_A','dn_G','dense_mlp_in_A','dense_gate_G','dense_up_G','dense_down_A','dense_down_G']
miss=[k for k in need if k not in f]; print('factor keys missing:', miss); assert not miss
print('gu_G', tuple(f['gu_G'].shape), 'dense_gate_G', tuple(f['dense_gate_G'].shape))" || fail "factor keys"
step convert; PYTHONPATH=$LC/gguf-py $TS $PY $LC/convert_hf_to_gguf.py $W/tiny --outtype bf16 --outfile $W/base.gguf > convert.log 2>&1 || fail "convert: $(tail -3 convert.log)"
head -c 300000 /mnt/sdc/omk-model-optimizer/g4_recovery/sft11_build/hub_conv_20261121/conv/hermes.eval.conv.jsonl > calib.txt
step "imatrix AC-like + combine"; $TS $BIN/llama-imatrix -m base.gguf -f calib.txt -c 256 --chunks 8 -t 8 -o ac.gguf > imat_ac.log 2>&1 || fail "imatrix: $(tail -3 imat_ac.log)"
$TS $BIN/llama-imatrix -m base.gguf --in-file ac.gguf,cache/imatrix.gguf -o combined.gguf -t 8 > imat_comb.log 2>&1 || fail "combine: $(tail -3 imat_comb.log)"
step "ref Q4_K_M"; $TS $BIN/llama-quantize --imatrix combined.gguf base.gguf ref.gguf Q4_K_M 8 > quant.log 2>&1 || fail "quantize: $(tail -3 quant.log)"
kr(){ exec $TS $PY -m omk_qad.kfac_round --factors $W/factors --base base.gguf --imatrix combined.gguf --qtype auto --stems qwen_moe --ref ref.gguf --device cpu --llama-cpp $LC "$@"; }
step "kfac_round qwen_moe (drain after layer 0)"; kr --out k1.gguf --control k1.control --report k1.json > kr1.log 2>&1 & P=$!
for i in $(seq 900); do grep -q "KFACR_LAYER 0 ffn_down_shexp" kr1.log && break; kill -0 $P 2>/dev/null || break; sleep 1; done
kill -USR1 $P 2>/dev/null; wait $P; rc=$?; [ $rc -eq 75 ] && grep -q KFACR_DRAINED kr1.log || fail "round: drain rc=$rc ($(tail -3 kr1.log))"
[ -e k1.gguf ] && fail "round: k1.gguf exists after a drain"
(kr --out k1.gguf --control k1.control --report k1.json) > kr2.log 2>&1 || fail "round resume: $(tail -3 kr2.log)"
grep -q KFACR_RESUME kr2.log && grep -q KFACR_DONE kr2.log || fail "round resume: $(tail -3 kr2.log)"
(kr --out k2.gguf --report k2.json) > kr3.log 2>&1 || fail "round straight: $(tail -3 kr3.log)"
cmp -s k1.gguf k2.gguf || fail "resumed k1.gguf != uninterrupted k2.gguf"
mm=$(cat kr1.log kr2.log kr3.log | grep -c KFACR_ENCODER_MISMATCH); [ "$mm" -eq 0 ] || fail "$mm encoder mismatches"
cmp -s k1.gguf ref.gguf && fail "k1.gguf == ref.gguf (nothing rounded)"
grep KFACR_LAYER kr3.log | awk '{print $3, $(NF-9)}' | sort | uniq -c | head -12   # stem, gptq/rtn ratio
python3 -c "
import json; r=json.load(open('$W/k1.json')); st=set()
for j,v in r['per_layer'].items(): st|=set(v['stems'])
print('rounded stems:', sorted(st)); assert {'ffn_gate_exps','ffn_up_exps','ffn_down_exps','ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp'} <= st" || fail "not every qwen_moe stem rounded"
step "llama.cpp load"; $TS $BIN/llama-perplexity -m k1.gguf -f calib.txt -c 128 --chunks 2 -t 8 > ppl.log 2>&1 || fail "llama load: $(tail -3 ppl.log)"
echo "E2E_OK $(date -u +%FT%TZ) $(grep KFACR_DONE kr2.log | cut -c1-160) | $(grep -o 'Final estimate.*' ppl.log)"
