#!/bin/bash
# nm_factor_mover.sh -- bm-911 disk relief (2026-12-10 00:40 CET): the Neuromancer K-FAC factors (~2.35 GB/layer, 40 layers) would take
#   /mnt/sdc below the GPU0 top:86 run's ~58 GB checkpoint saves. Every finished layer_NN.pt (regular file, untouched > 3 min, not open)
#   is copied to bs2 root /srv/ml/tmp/nm_factors/, compared byte-for-byte (cmp), and replaced by a symlink (atomic mv). Nothing is
#   deleted: the data lives on root, the factors dir keeps the same names (kfac resume + ladder read through the links). Stops after
#   CTK_DONE / CTK_FAIL / CTK_DRAINED of the latest chain run, or when root free < 110 G (floor 100 G temporarily, owner). Lines NFM_*.
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; F=$R/kfac/factors_mlp_attn_w512_s2048; D=/srv/ml/tmp/nm_factors; L=$R/nm_factor_mover.log
mkdir -p $D; say(){ echo "[nfm $(date -u +%FT%TZ)] $*" >> $L; }; n0=$(wc -l < $R/kfac_chain.log)
say "NFM_START $F -> $D"
while :; do
  for f in $F/layer_*.pt; do
    [ -f "$f" ] && [ ! -L "$f" ] || continue
    [ $(( $(date +%s) - $(stat -c %Y "$f") )) -gt 180 ] || continue
    fuser "$f" >/dev/null 2>&1 && continue
    r=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ "$r" -ge 110 ] || { say "NFM_STOP root ${r}G < 110G"; exit 1; }
    b=$(basename $f); cp --preserve=timestamps "$f" "$D/$b.partial" && cmp -s "$f" "$D/$b.partial" && mv "$D/$b.partial" "$D/$b" \
      && ln -s "$D/$b" "$F/.$b.lnk" && mv -T "$F/.$b.lnk" "$f" && say "NFM_MOVED $b $(stat -c %s $D/$b) B (sdc $(df --output=avail -BG /mnt/sdc | tail -1 | tr -d ' '), root $(df --output=avail -BG / | tail -1 | tr -d ' '))" \
      || { say "NFM_FAIL $b"; rm -f "$D/$b.partial" "$F/.$b.lnk"; exit 1; }
  done
  tail -n +$((n0+1)) $R/kfac_chain.log | grep -aqE "CTK_(DONE|FAIL|DRAINED)" && { say "NFM_END chain finished: $(tail -1 $R/kfac_chain.log | cut -c1-120)"; exit 0; }
  sleep 120
done
