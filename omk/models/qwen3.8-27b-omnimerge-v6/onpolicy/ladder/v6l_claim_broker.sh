#!/bin/bash
# v6l_claim_broker.sh (runs on solidpc) -- takes the ollama-cloud claim at the point of use for the bs2 v6l lane: sees
# ladder/ollama_pub/claim.want, acquires ollama-cloud:exclusive (waits behind others), writes claim.granted, releases on claim.done.
# Exits when the lane logs V6LANE_DONE/DRAINED or its pid is gone.
L=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/ladder
while :; do
  st=$(timeout 30 ssh -n bs2 "cd $L; ls ollama_pub/claim.want ollama_pub/claim.granted ollama_pub/claim.done 2>/dev/null | tr '\n' ' '; grep -cE 'V6LANE_(DONE|DRAINED)' ladder.log; kill -0 \$(cat lane.pid) 2>/dev/null && echo alive || echo dead")
  case "$st" in *claim.want*) case "$st" in *claim.granted*) ;; *)
      T=$(timeout 30 ssh -n bs2 "cat $L/ollama_pub/claim.want")
      out=$(claude-hooks-res wait ollama-cloud:exclusive -r "v6 on-policy K-FAC $T ollama push (bm-914)" --ttl 2h --no-perf 2>&1); echo "$out"
      CID=$(echo "$out" | grep -o 'id [0-9a-f]\{12\}\|GRANTED [0-9a-f]\{12\}' | grep -o '[0-9a-f]\{12\}' | head -1)
      [ -n "$CID" ] && timeout 30 ssh -n bs2 "touch $L/ollama_pub/claim.granted" && echo "granted $T $CID $(date -u +%T)"
      for i in $(seq 1 720); do timeout 30 ssh -n bs2 "[ -e $L/ollama_pub/claim.done ]" && break; sleep 10; done
      [ -n "$CID" ] && claude-hooks-res release --claim $CID; echo "released $T $(date -u +%T)" ;; esac ;; esac
  case "$st" in *dead*) echo "lane gone $(date -u +%T)"; exit 0 ;; esac
  sleep 60
done
