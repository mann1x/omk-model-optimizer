#!/bin/bash
# base_sampler.sh -- bm-910 owner 2026-12-08 22:23 CET new Cyber-Tiel sampler: write a copy of the Coder BF16 GGUF with
# general.sampling.* = temp 0.8 / top_k 45 / top_p 0.95 / min_p 0 / penalty_last_n 96 / penalty_repeat 1.045 (tensors byte-identical,
# checked), for the K-FAC ladder base (tiers inherit the keys via llama-quantize -> kfac_round). The original file is kept. Lines BSM_*.
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad; P=/srv/ml/envs/envs/omnimergekit/bin/python; GP=/mnt/sdc/ml/llama.cpp-b12386/gguf-py
REL=/mnt/sdc/ml/cybertiel/release/Cyber-Tiel-Coder-27B-A3B; I=$REL/Cyber-Tiel-Coder-27B-A3B-BF16.gguf; O=$REL/Cyber-Tiel-Coder-27B-A3B-BF16.sampler-20261208.gguf
L=$R/base_sampler.log; say(){ echo "[bsm $(date -u +%FT%TZ)] $*" >> $L; }
say "BSM_START $I -> $O"
taskset -c 0-7 $P $R/gguf_set_sampling.py $I $O.partial --gguf-py $GP --temp 0.8 --top-k 45 --top-p 0.95 --min-p 0 --penalty-last-n 96 --penalty-repeat 1.045 > $R/base_sampler.set.log 2>&1 || { say "BSM_FAIL set: $(tail -2 $R/base_sampler.set.log)"; exit 1; }
id=$(taskset -c 0-7 $P /srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune/gguf_tensor_identity.py $I $O.partial 2>&1 | tail -1)
case "$id" in *differ=0\ only_a=0\ only_b=0*) ;; *) say "BSM_FAIL identity: $id"; exit 1;; esac
mv $O.partial $O && sha256sum $O > $O.sha256 && say "BSM_DONE $id; $(grep -a "^SET" $R/base_sampler.set.log | tr "\n" " "); sha $(cut -c1-12 $O.sha256)"
