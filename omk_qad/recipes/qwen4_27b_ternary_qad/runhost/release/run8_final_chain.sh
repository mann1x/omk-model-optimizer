#!/bin/bash
# bm-926 owner 2026-12-24 06:44 CET: "yes I want to test asap the final and also in iq4t".
# run8 final.pt (step 5318, hardlinked as export_run8/ckpt_final.pt) -> on bs2, ONE detached script (polled; template
# fixes from s3500: no long step inside a 120 s ssh, done-marker written only AFTER the .sha256 files):
#   PTQ1_0 export (code omk-31833f15d, n-gram table Q2_0) -> sha -> iq4t swap (table -> IQ4_NL type 20, raw sha cd720cc0
#   checked by gguf_swap_tensor) -> sha -> ALL_RC
# -> export verify/type gate + layout gates (table 42 / 20) -> solidPC copies (sha)
# -> solidPC xollama :11434 tags (each only if the spool has size + 20 GB) -> eleven2go (claim at point of use) tags
#    (each only if C: has 2x size + 5 GB). Nothing is removed. Lines R8F_* in run8_final.log.
set -u
D=/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models; E=$D/scripts/qwen4_tern/e2g; L=$E/run8_final.log
S=$D/google/qwen4-tern-v2; Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; X=$V/export_run8; C=/mnt/sdc/omk-model-optimizer/code/omk-31833f15d
B=Qwen4-27B-A3B-Coder-Ternary-run8-final-PTQ1_0; G=$B.gguf; GI=$B-iq4t.gguf
TAG=qwen4-27b-a3b-coder-tb:ptq1_0-tern-run8-final; TAGI=$TAG-iq4t
REF=$Q/ktq3_v2_27b/Qwen4-27B-A3B-Coder-PTQ1_0.gguf
RAW=$V/ple_table/Qwen4-27B-A3B-Coder.ple_iq4_nl.from_IQ2_M.raw; RAWSHA=cd720cc0146767267d846b745fe9f2b70387e768f77801dea57b92cdcf4c53da
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
SPOOL=/srv/dev-disk-by-uuid-92295e2c-12bd-4d15-a50c-1d80e1a33ee8
say(){ echo "[r8f $(date -u +%FT%TZ)] $*" >> $L; }
b(){ timeout 120 ssh -n bs2 "$1"; }
rel(){ [ -n "${1:-}" ] && claude-hooks-res release --claim "$1" > /dev/null 2>&1; }
say "R8F_START"
b "[ -s $V/run8/stage1/final.pt ] && grep -q 31833f15d $C/COMMIT && { [ -e $X/ckpt_final.pt ] || ln $V/run8/stage1/final.pt $X/ckpt_final.pt; } && [ $X/ckpt_final.pt -ef $V/run8/stage1/final.pt ]" \
  || { say "R8F_FAIL final.pt / code / hardlink"; exit 1; }
HC=$(claude-hooks-res wait bs2/build:shared -r "bm-926 run8 final PTQ1_0 export + iq4t swap (CPU)" --ttl 3h --no-perf 2>&1 | grep -oE '[0-9a-f]{12}' | head -1)
say "R8F_HOST_CLAIM $HC"
timeout 60 ssh bs2 "cat > $X/export_final.sh" <<EOS
#!/bin/bash
set -u
export OMK=$C RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$V/windows_27b_razor_16384 CACHE=$V/cache_27b_razor
export LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_q2_0.raw
export OMK_QAD_TERNARY_FUSED=1
export N_TRAIN=\$(wc -l < \$WINDOWS/train.roles.jsonl) N_EVAL=\$(wc -l < \$WINDOWS/eval.roles.jsonl)
unset SMALL_FLOAT SMALL_FLOAT_KEEP
cd $C && bash omk_qad/recipes/qwen4_27b_ternary_qad/run.sh export $X/ckpt_final.pt $X/$G PTQ1_0
rc=\$?; [ \$rc = 0 ] && { (cd $X && sha256sum $G > $G.sha256) || rc=91; }; echo "EXPORT_RC \$rc"; [ \$rc = 0 ] || { echo "ALL_RC \$rc"; exit \$rc; }
cd $C && CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m omk_qad.gguf_swap_tensor $X/$G $X/$GI --tensor per_layer_token_embd.weight --type 20 --raw $RAW --raw-sha256 $RAWSHA > $X/swap_iq4t_final.log 2>&1 \
  && (cd $X && sha256sum $GI > $GI.sha256) && echo "IQ4T_RC 0" || echo "IQ4T_RC 1"
echo "ALL_RC 0"
EOS
b "grep -q ALL_RC $X/export_final.sh" || { say "R8F_FAIL export script not written"; rel "$HC"; exit 1; }
b "rm -f $X/$G $X/$G.sha256 $X/$GI $X/$GI.sha256; ( setsid nohup bash $X/export_final.sh < /dev/null > $X/export_final.log 2>&1 & ) > /dev/null 2>&1"
say "R8F_EXPORT_START"
end=$(( $(date +%s) + 3*3600 ))
until b "grep -q ALL_RC $X/export_final.log" > /dev/null 2>&1; do [ $(date +%s) -gt $end ] && { say "R8F_FAIL export not done in 3 h"; rel "$HC"; exit 1; }; sleep 60; done
rel "$HC"
R=$(b "grep -E 'EXPORT_RC|IQ4T_RC|ALL_RC' $X/export_final.log; grep -a -o '\"verify_failures\": \[[^]]*\]' $X/$B.export.json; grep -a -o '\"type_mismatches\": \[[^]]*\]' $X/$B.export.json; grep -a -o '\"seconds\": [0-9.]*' $X/$B.export.json; cat $X/$G.sha256" | tr '\n' ' ')
say "R8F_EXPORT $R"
echo "$R" | grep -q "EXPORT_RC 0" && echo "$R" | grep -q '"verify_failures": \[\]' && echo "$R" | grep -q '"type_mismatches": \[\]' \
  || { say "R8F_FAIL export/verify (bs2 $X/export_final.log)"; exit 1; }
LC=$(b "cd $X/chk && python3 check_layout.py $X/$G $REF 42")
echo "$LC" > $E/run8_final.layout.txt
say "R8F_LAYOUT $(echo "$LC" | tr '\n' ' ' | cut -c1-600)"
echo "$LC" | grep -q "^LAYOUT_OK" || { say "R8F_FAIL layout; NOT delivered"; exit 1; }
IQ=0
if echo "$R" | grep -q "IQ4T_RC 0"; then
  LI=$(b "cd $X/chk && python3 check_layout.py $X/$GI $REF 20")
  echo "$LI" > $E/run8_final_iq4t.layout.txt
  say "R8F_LAYOUT_IQ4T $(echo "$LI" | tr '\n' ' ' | cut -c1-400)"
  echo "$LI" | grep -q "^LAYOUT_OK" && IQ=1 || say "R8F_WARN iq4t layout failed: iq4t NOT delivered"
else
  say "R8F_WARN iq4t swap failed (bs2 $X/swap_iq4t_final.log): iq4t NOT delivered"
fi
# solidPC copies
for g in $G $([ $IQ = 1 ] && echo $GI); do
  SH=$(b "cut -d' ' -f1 $X/$g.sha256")
  timeout 7200 rsync -a --partial bs2:$X/$g $S/$g.partial && mv $S/$g.partial $S/$g || { say "R8F_FAIL copy $g"; exit 1; }
  [ "$(sha256sum $S/$g | cut -d' ' -f1)" = "$SH" ] || { say "R8F_FAIL solidpc sha $g"; exit 1; }
  say "R8F_SOLIDPC $g sha ${SH:0:12}"
done
mk(){  # $1 FROM path, $2 out file
  sed "s#^FROM .*#FROM $1#" $E/Modelfile.run8-s1900.lf > "$2"; grep -q "^FROM $1\$" "$2"
}
# eleven2go first (the owner's test box), claim at the point of use
say "R8F_E2G_WAIT"
EC=$(claude-hooks-res wait eleven2go:exclusive -r "bm-926 deliver run8 final tags (copy + xollama create, ~25 min)" --ttl 1h --no-perf 2>&1 | grep -oE '[0-9a-f]{12}' | head -1)
say "R8F_E2G_CLAIM $EC"
XE='"C:\Users\ManniX\AppData\Local\Programs\xOllama\xollama.exe"'
for v in q2t iq4t; do
  [ $v = iq4t ] && [ $IQ = 0 ] && continue
  g=$G; t=$TAG; [ $v = iq4t ] && { g=$GI; t=$TAGI; }
  SH=$(sha256sum $S/$g | cut -d' ' -f1)
  FREE=$(timeout 30 ssh eleven2go "fsutil volume diskfree C:" < /dev/null | awk -F: '/Total free bytes/{gsub(/[ ,]/,"",$2); sub(/\(.*/,"",$2); print $2}')
  NEED=$(( $(stat -c %s $S/$g) * 2 + 5000000000 ))
  [ "${FREE:-0}" -gt $NEED ] || { say "R8F_E2G_SKIP $t: C: free ${FREE:-?} < $NEED"; continue; }
  mk "C:\\\\ollama_stage\\\\qwen4_tern\\\\$g" $E/Modelfile.run8-final-$v.lf
  grep -q "^FROM C:\\\\ollama_stage\\\\qwen4_tern\\\\$g\$" $E/Modelfile.run8-final-$v.lf || { say "R8F_FAIL e2g Modelfile $v"; rel "$EC"; exit 1; }
  printf '@echo off\r\nset OLLAMA_HOST=127.0.0.1:22434\r\n%s create %s -f C:\\ollama_stage\\qwen4_tern\\Modelfile.run8-final-%s.lf > C:\\ollama_stage\\qwen4_tern\\create_final_%s.log 2>&1\r\necho rc %%ERRORLEVEL%% >> C:\\ollama_stage\\qwen4_tern\\create_final_%s.log\r\n' "$XE" "$t" "$v" "$v" "$v" > $E/create_run8_final_$v.cmd
  scp -q $S/$g $E/Modelfile.run8-final-$v.lf $E/create_run8_final_$v.cmd eleven2go:C:/ollama_stage/qwen4_tern/ || { say "R8F_FAIL scp e2g $v"; rel "$EC"; exit 1; }
  P=$(timeout 900 ssh eleven2go "certutil -hashfile C:\\ollama_stage\\qwen4_tern\\$g SHA256" < /dev/null | sed -n 2p | tr -d ' \r')
  [ "$P" = "$SH" ] || { say "R8F_FAIL e2g sha $v $P"; timeout 60 ssh eleven2go "del C:\\ollama_stage\\qwen4_tern\\$g" < /dev/null; rel "$EC"; exit 1; }
  timeout 1800 ssh eleven2go "C:\\ollama_stage\\qwen4_tern\\create_run8_final_$v.cmd" < /dev/null
  timeout 60 ssh eleven2go "type C:\\ollama_stage\\qwen4_tern\\create_final_$v.log" < /dev/null | tr -d '\r' | tail -c 300 > $E/create_final_$v.e2g.out
  timeout 60 ssh eleven2go "del C:\\ollama_stage\\qwen4_tern\\$g" < /dev/null
  grep -q success $E/create_final_$v.e2g.out && say "R8F_E2G_TAG_OK $t (staged copy deleted)" || { say "R8F_FAIL e2g create $t: $(tr '\n' ' ' < $E/create_final_$v.e2g.out)"; rel "$EC"; exit 1; }
done
rel "$EC"
# solidPC xollama
for v in q2t iq4t; do
  [ $v = iq4t ] && [ $IQ = 0 ] && continue
  g=$G; t=$TAG; [ $v = iq4t ] && { g=$GI; t=$TAGI; }
  FREE=$(df -B1 --output=avail $SPOOL | tail -1); NEED=$(( $(stat -c %s $S/$g) + 20000000000 ))
  [ "$FREE" -gt $NEED ] || { say "R8F_SOLIDPC_SKIP $t: spool free $FREE < $NEED"; continue; }
  mk "$S/$g" $E/Modelfile.run8-final-$v.solidpc.lf || { say "R8F_FAIL Modelfile $v"; exit 1; }
  timeout 1800 claude-hooks-res run solidpc:shared -r "bm-926 xollama create $t (disk copy)" --ttl 1h --no-perf -- \
    env OLLAMA_HOST=127.0.0.1:11434 /usr/local/bin/xollama create $t -f $E/Modelfile.run8-final-$v.solidpc.lf > $E/create_final_$v.solidpc.out 2>&1
  grep -q success $E/create_final_$v.solidpc.out && say "R8F_SOLIDPC_TAG_OK $t" || say "R8F_WARN solidpc create $t failed ($E/create_final_$v.solidpc.out)"
done
say "R8F_DONE"
