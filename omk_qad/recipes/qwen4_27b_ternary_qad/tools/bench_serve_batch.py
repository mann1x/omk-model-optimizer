# SPDX-License-Identifier: Apache-2.0
"""bm-930: time and compare the serving of one ternary expert tensor per chunk and in batches, on a real device.

Builds a ternary latent of the given shape (default: a Qwen4-27B ``gate_up_proj``, 192 experts x 1024 x 2048) with an
imatrix, serves it with fakequant.SERVE_BATCH_ELEMS = 0 (one call per expert, the previous path) and with each
``--elems`` value, and prints seconds for a fresh encode and for a cache hit, the peak extra memory, and whether the
served weight and the payload are the reference's bits.

  python bench_serve_batch.py --device cuda:0 [--experts 192 --rows 1024 --cols 2048] [--elems 8388608 33554432 ...]
"""

import argparse
import time

import torch
import torch.nn as nn

from omk_qad import fakequant
from omk_qad.fakequant import Codec, Control, Latent, Segment, expert_chunks


def main() -> None:
    """CLI: see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--experts", type=int, default=192)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--elems", type=int, nargs="+", default=[1 << 23, 1 << 25, 1 << 27, 1 << 29])
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    dev, (e, r, c) = torch.device(a.device), (a.experts, a.rows, a.cols)
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(e, r, c, generator=g) * 0.02).half()
    perm = torch.randperm(c, generator=g)
    seg = Segment("blk.0.ffn_gate_up_exps.weight", "PQ2_0", slice(0, e * r), perm, torch.argsort(perm), e * r)
    seg.chunks = expert_chunks(torch.arange(e * r), [e, r, c])
    codec = object.__new__(Codec)
    codec.ternary_method = "top:86"
    ctl = Control(hadamard_block=a.block, track_move=False, compute_dtype=torch.bfloat16)
    lat = Latent("model.layers.0.mlp.experts.gate_up_proj", nn.Parameter(w.to(dev)), [seg], ctl, codec, torch.float16)
    if lat.basis is None:
        lat._init_folded()
    lat.set_imatrix((torch.rand(e, c, generator=g) ** 4).to(dev), folded=True)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda *_: None)
    ref = None
    print(f"tensor {e} x {r} x {c} = {e * r * c / 1e6:.0f}M values, {len(seg.chunks)} chunks, device {dev}")
    for elems in [0, *a.elems]:
        fakequant.SERVE_BATCH_ELEMS = elems
        fresh, hit, peak = [], [], 0
        for _ in range(a.repeat):
            lat.touch()
            sync()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
                base = torch.cuda.memory_allocated(dev)
            t0 = time.perf_counter()
            out = lat.served()
            sync()
            fresh.append(time.perf_counter() - t0)
            if dev.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated(dev) - base)
            t0 = time.perf_counter()
            out2 = lat.served()
            sync()
            hit.append(time.perf_counter() - t0)
        pay = torch.cat(lat.payloads()[seg.gguf])
        same = "reference"
        if ref is None:
            ref = (out.clone(), pay.clone())
        else:
            eq = ["==" if torch.equal(x, y) else "!=" for x, y in ((out, ref[0]), (pay, ref[1]))]
            same = f"served {eq[0]} payload {eq[1]}"
        same += "" if torch.equal(out, out2) else " HIT!=FRESH"
        print(f"batch elems {elems:>10}: fresh {min(fresh):7.3f} s  hit {min(hit):7.3f} s  "
              f"peak +{peak / 2**30:5.2f} GiB  {same}")
        del out, out2, pay


if __name__ == "__main__":
    main()
