#!/bin/bash
# bm-926 owner 2026-12-24 09:31/09:32: "check it doesn't have an impact on kld/top-1, skewing from training could decrease
# quality instead of increasing it" / "test first". PrismML keeps hc_, ssm_alpha, ssm_beta, ple_conv1d at full precision.
# A/B on the trainer's eval set (cache_27b_razor eval.pt, 305 windows, 1,202,514 positions, BF16 teacher, opencoti c14-r32
# llama_topk), per family:
#   ternary  run8final_ptq1     (published PTQ1_0: small trained tensors Q8_0)            GPU0, launched by hand 08:32Z
#            run8final_smallf32 (same checkpoint, those tensors F32 of their trained Q8_0 values; shared experts Q8_0) GPU1
#   classic  IQ2_XXS            (published protected IQ2_XXS, scored 2026-12-22, eval.IQ2_XXS.pos.npz)
#            IQ2_XXS_ctlf16     (same recipe, hc_/ssm_alpha/ssm_beta F16)                  GPU0 after the baseline
# Runs on solidpc; all work on bs2 under claims bs2/gpu0 9f4fe8d16221 + bs2/gpu1 23673ee91265. Lines CAB_* in ctl_ab.log.
set -u
E=/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/scripts/qwen4_tern/ctl_ab; L=$E/ctl_ab.log
V=/mnt/sdc/ml/qwen4/ternary_v2; X=$V/export_run8; K=$V/kl_by_class; O=/mnt/sdc/ml/qwen4/gguf_27b/ctl_f16
F32=Qwen4-27B-A3B-Coder-Ternary-run8-final-PTQ1_0-smallf32.gguf; CTL=$O/Qwen4-27B-A3B-Coder-IQ2_XXS-ctlf16.gguf
say(){ echo "[cab $(date -u +%FT%TZ)] $*" >> $L; }
b(){ timeout 120 ssh -n bs2 "$1"; }
waitfor(){ # $1 remote test command, $2 label, $3 hours
  local end=$(( $(date +%s) + $3*3600 ))
  until b "$1" > /dev/null 2>&1; do [ $(date +%s) -gt $end ] && { say "CAB_FAIL timeout waiting for $2"; exit 1; }; sleep 60; done; }
say "CAB_START"
# 1. F32-small export -> verify -> score on GPU1
waitfor "grep -q EXPORT_RC $X/export_final_smallf32.log" "smallf32 export" 3
R=$(b "grep EXPORT_RC $X/export_final_smallf32.log; grep -a -o '\"verify_failures\": \[[^]]*\]' $X/${F32%.gguf}.export.json; grep -a -o '\"type_mismatches\": \[[^]]*\]' $X/${F32%.gguf}.export.json; grep -a EXPORT_SMALL_FLOAT $X/export_final_smallf32.log | cut -c1-200" | tr '\n' ' ')
say "CAB_F32_EXPORT $R"
echo "$R" | grep -q "EXPORT_RC 0" && echo "$R" | grep -q '"verify_failures": \[\]' || { say "CAB_FAIL smallf32 export"; exit 1; }
b "( setsid nohup bash $K/bs2_kl_by_class.sh eval 1 run8final_smallf32=$X/$F32 < /dev/null > $K/val_smallf32.nohup 2>&1 & ) > /dev/null 2>&1"
say "CAB_SCORE_START run8final_smallf32 gpu1"
# 2. classic ctl-F16 build -> score on GPU0 once the baseline is done
waitfor "grep -q CTL_RC $O/build.log" "IQ2_XXS ctlf16 build" 2
b "grep -q 'CTL_RC 0' $O/build.log" || { say "CAB_FAIL ctlf16 build $(b "tail -3 $O/quantize.log" | tr '\n' ' ' | cut -c1-200)"; exit 1; }
say "CAB_CTL_BUILT $(b "ls -la $CTL | awk '{print \$5}'; cut -c1-16 $CTL.sha256")"
waitfor "grep -q 'KLC_RESULT eval run8final_ptq1 ' $K/klc.log" "baseline score" 3
b "( setsid nohup bash $K/bs2_kl_by_class.sh eval 0 IQ2_XXS_ctlf16=$CTL < /dev/null > $K/val_ctlf16.nohup 2>&1 & ) > /dev/null 2>&1"
say "CAB_SCORE_START IQ2_XXS_ctlf16 gpu0"
for n in run8final_smallf32 IQ2_XXS_ctlf16; do
  waitfor "grep -q -E 'KLC_(RESULT|FAIL) eval $n ' $K/klc.log" "$n score" 3
done
say "CAB_RESULTS $(b "grep -a -E 'KLC_(RESULT|FAIL) eval (run8final_ptq1|run8final_smallf32|IQ2_XXS|IQ2_XXS_ctlf16) ' $K/klc.log | cut -d' ' -f3-9" | tr '\n' ';')"
b "cd $K && PYTHONPATH=/mnt/sdc/omk-model-optimizer/code/omk-31833f15d /mnt/sdc/envs/omk-modelopt-q4/bin/python family_table.py --cache $V/cache_27b_razor run8final_ptq1=pos/eval.run8final_ptq1.pos.npz run8final_smallf32=pos/eval.run8final_smallf32.pos.npz IQ2_XXS=pos/eval.IQ2_XXS.pos.npz IQ2_XXS_ctlf16=pos/eval.IQ2_XXS_ctlf16.pos.npz --json $K/ctl_ab.family.json" > $E/ctl_ab.family.txt 2>&1
say "CAB_TABLE $E/ctl_ab.family.txt rc $?"
say "CAB_DONE"
