#!/bin/bash
# v6_final_publish_orch.sh -- bm-903 (owner 2026-12-06 06:17 CET "auto-export and publish when done"), runs on SOLIDPC (claims):
#   1. wait for V6K_DONE (QAD final.pt) in bs2 runs/v6_qad_onpolicy/kfac_chain.log
#   2. bs2: v6_qad_onpolicy_final_export.sh on GPU0 (claim afc2cac06066 = ours) -> wait V6FX_DONE
#   3. take the ollama-cloud claim AT THE MOMENT OF USE (wait if busy), bs2: v6_qad_onpolicy_pub.sh -> wait QADP_DONE|SKIP
#   2b. bs2: v6_qad_onpolicy_crossscore.sh (QAD on the old eval, published IQ2_XS on the on-policy eval; GPU0, beside 3)
#   4. release ollama-cloud. Every wait has a failure exit. Sentinels ORCH_* on stdout.
set -u
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; S=/mnt/sdc/omk-model-optimizer/runs/v6_kfac/scripts
say(){ echo "ORCH $(date -u +%FT%TZ) $*"; }
waitfor(){  # <max minutes> <file> <ok regex> <fail regex>
  for i in $(seq 1 $1); do
    o=$(timeout 30 ssh -n bs2 "grep -aE '$3|$4' $2 2>/dev/null | tail -1")
    echo "$o" | grep -qE "$4" && { say "ORCH_FAIL $o"; exit 1; }
    echo "$o" | grep -qE "$3" && { say "seen: $o"; return 0; }
    sleep 60
  done
  say "ORCH_FAIL timeout waiting for $3 in $2"; exit 1; }
waitfor 480 $Q/kfac_chain.log "V6K_DONE" "V6K_FAIL qad"  # older V6K_FAIL lines (12-03 seed_attn, before the rerun) stay in the log
timeout 60 ssh -n bs2 "( setsid nohup bash $S/v6_qad_onpolicy_final_export.sh > $Q/export_final.nohup.out 2>&1 < /dev/null & )" || { say "ORCH_FAIL export launch"; exit 1; }
say "ORCH_EXPORT launched"
sleep 60
waitfor 150 $Q/export_final/export.driver.log "V6FX_DONE" "V6FX_FAIL"
timeout 60 ssh -n bs2 "( setsid nohup bash $S/v6_qad_onpolicy_crossscore.sh > $Q/crossscore.nohup.out 2>&1 < /dev/null & )" \
  && say "ORCH_CROSSSCORE launched (GPU0, beside the CPU/network publish)" || say "ORCH_WARN crossscore launch failed (publish continues)"
if ! claude-hooks-res acquire ollama-cloud -r "bm-903 v6 on-policy QAD IQ2_XXS ollama push (owner 06:17 authorized)" --ttl 3h --no-perf; then
  say "ollama-cloud busy, waiting"
  claude-hooks-res wait ollama-cloud -r "bm-903 v6 on-policy QAD IQ2_XXS ollama push (owner 06:17 authorized)" --ttl 3h --no-perf || { say "ORCH_FAIL ollama-cloud claim"; exit 1; }
fi
say "ORCH_CLAIM ollama-cloud held"
timeout 60 ssh -n bs2 "( setsid nohup bash $S/v6_qad_onpolicy_pub.sh > $Q/publish_final.nohup.out 2>&1 < /dev/null & )" || { say "ORCH_FAIL publish launch"; claude-hooks-res release ollama-cloud; exit 1; }
sleep 30
waitfor 240 $Q/export_final/publish.driver.log "QADP_DONE|QADP_SKIP" "QADP_FAIL"
claude-hooks-res release ollama-cloud
say "ORCH_DONE"
