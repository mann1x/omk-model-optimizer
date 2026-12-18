#!/bin/bash
# bm-926 v2: the experts-only layout. Routed experts (and the MTP head's, --mtp-type trunk) PTQ1_0; every always-on
# class at its protected type, as v1's "variant C" eval served it: attention / linear attention / embedding / head
# Q6_K, shared experts Q8_0, the rest (hyper-connections, ssm_alpha/beta, n-gram projections, dense MLP) Q8_0.
# Then compares its Hadamard block and folded set with v1's layout (the cache's imatrix.folded.pt was made with v1's).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
export RUN=/mnt/sdc/ml/qwen4/ternary_v2 LAYOUT=/mnt/sdc/ml/qwen4/ternary_v2/layout/layout_v2_experts_ptq1_mtp.pt
export LAYOUT_FIXED=routed_experts=PTQ1_0,shared_experts=Q8_0,dense_mlp=Q8_0
export LAYOUT_OVERRIDE=attention=Q6_K,linear_attn=Q6_K,embedding=Q6_K,lm_head=Q6_K
[ -s "$LAYOUT" ] || bash "$R/run.sh" layout || { echo "LV2_FAIL layout"; exit 1; }
cd "$OMK" && PYTHONPATH=$OMK /mnt/sdc/envs/omk-modelopt-q4/bin/python - "$LAYOUT" "$RUN/layout/layout_ptq1_full_mtp.v1.pt" <<'PY'
import collections, sys, torch
from omk_qad.imatrix import folded_candidates
from omk_qad.ternary import install_layout_signs
out = {}
for name, path in (("v2", sys.argv[1]), ("v1", sys.argv[2])):
    lay = torch.load(path, weights_only=False)
    c = collections.Counter((str(t["cls"]), str(t["type"])) for t in lay["targets"].values())
    print(name, "hadamard_block", lay.get("hadamard_block"), "signs table", "hadamard_signs" in lay, "basis", install_layout_signs(lay))
    for k, v in sorted(c.items()):
        print("  ", k, v)
    f, b = folded_candidates(lay)
    out[name] = (b, f)
    print("  folded", len(f), "block", b)
(b2, f2), (b1, f1) = out["v2"], out["v1"]
def eq(x, y):
    return (x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))
hit = sum(1 for k, v in f2.items() if k in f1 and eq(f1[k], v))
same = b1 == b2 and hit == len(f2)
print("LV2_SAME_BASIS" if same else "LV2_BASIS_DIFFERS", "block v1", b1, "v2", b2, "v2 folded", len(f2),
      "same column order in v1:", hit)
PY
