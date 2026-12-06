#!/usr/bin/env python3
"""How much is a QAD run still moving the network? (owner 2026-12-05 20:52, bm-903)

  gguf  A.gguf B.gguf              exact shipped-code movement: per tensor, the fraction of quantized BLOCKS whose bytes
                                    differ between two exports (IQ2_XXS block = 256 weights), grouped by tensor kind
  ckpt  A.pt B.pt [--sample N]      latent movement between two omk_qad checkpoints: relative L2 |B-A|/|A| per tensor
                                    (fp16 latents, mmap; N tensors spread over the layers, default all)

The two answer different questions: `ckpt` = how far the trainable latents still travel (continuous); `gguf` = how
much of that crosses a grid boundary and actually changes the model people download (discrete). A run has stopped
mattering when the gguf block-flip rate per 100 steps -> ~0 while eval KL is flat.
"""
import argparse
import collections
import re
import sys

import numpy as np


def kind(name):
    n = re.sub(r"blk\.\d+\.|model\.layers\.\d+\.", "", name)
    return n.replace(".weight", "")


def cmd_gguf(a):
    import gguf
    A = {t.name: t for t in gguf.GGUFReader(a.a).tensors}
    B = {t.name: t for t in gguf.GGUFReader(a.b).tensors}
    # per kind: weights, weights changed, |dW|^2, |W|^2, blocks, blocks changed
    agg = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0, 0])
    for n, ta in A.items():
        tb = B.get(n)
        if tb is None or ta.tensor_type != tb.tensor_type:
            print("SKIP", n, "missing or type differs")
            continue
        qt = ta.tensor_type
        bs, tsz = gguf.GGML_QUANT_SIZES[qt]
        da = np.asarray(ta.data).reshape(-1).view(np.uint8)
        db = np.asarray(tb.data).reshape(-1).view(np.uint8)
        nb = da.size // tsz
        bchg = (da[:nb * tsz].reshape(nb, tsz) != db[:nb * tsz].reshape(nb, tsz)).any(axis=1)
        wa = gguf.dequantize(ta.data, qt).reshape(-1).astype(np.float32)
        wb = gguf.dequantize(tb.data, qt).reshape(-1).astype(np.float32)
        s = agg[f"{kind(n)}:{qt.name}"]
        s[0] += wa.size
        s[1] += int((wa != wb).sum())
        s[2] += float(((wb - wa).astype(np.float64) ** 2).sum())
        s[3] += float((wa.astype(np.float64) ** 2).sum())
        s[4] += nb
        s[5] += int(bchg.sum())
    print(f"{'tensor kind:type':36s} {'params':>9s} {'weights changed':>16s} {'rel L2 dW/W':>12s} {'blocks chg':>11s}")
    for k in sorted(agg, key=lambda k: -agg[k][0]):
        w, c, d2, w2, nb, cb = agg[k]
        print(f"{k:36s} {w / 1e6:8.1f}M {100 * c / w:15.2f}% {(d2 / max(w2, 1e-30)) ** 0.5:12.3e} {100 * cb / max(nb, 1):10.2f}%")
    T = [sum(v[i] for v in agg.values()) for i in range(6)]
    print(f"MOVE_GGUF weights changed {100 * T[1] / T[0]:.2f}% of {T[0] / 1e9:.2f}B, rel L2 {(T[2] / T[3]) ** 0.5:.3e}, "
          f"blocks changed {100 * T[5] / T[4]:.2f}%")


def cmd_ckpt(a):
    import torch
    A = torch.load(a.a, map_location="cpu", mmap=True, weights_only=False)
    B = torch.load(a.b, map_location="cpu", mmap=True, weights_only=False)
    sa, sb = A["step"], B["step"]
    names = [n for n in A["latents"] if n in B["latents"]]
    if a.sample:
        idx = np.linspace(0, len(names) - 1, a.sample).round().astype(int)
        names = [names[i] for i in sorted(set(idx))]
    agg = collections.defaultdict(lambda: [0.0, 0.0])
    for n in names:
        x = A["latents"][n].float()
        y = B["latents"][n].float()
        d = float((y - x).norm()) ** 2
        w = float(x.norm()) ** 2
        k = kind(n)
        agg[k][0] += d
        agg[k][1] += w
        del x, y
    td = sum(v[0] for v in agg.values())
    tw = sum(v[1] for v in agg.values())
    per = 100.0 / max(sb - sa, 1)
    print(f"steps {sa} -> {sb} ({len(names)} latents)")
    for k in sorted(agg, key=lambda k: -agg[k][1]):
        r = (agg[k][0] / agg[k][1]) ** 0.5
        print(f"{k:40s} rel L2 {r:.3e}  per 100 steps {r * per:.3e}")
    r = (td / tw) ** 0.5
    print(f"MOVE_CKPT total rel L2 {r:.3e} over {sb - sa} steps = {r * per:.3e} per 100 steps")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gguf")
    g.add_argument("a")
    g.add_argument("b")
    c = sp.add_parser("ckpt")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    {"gguf": cmd_gguf, "ckpt": cmd_ckpt}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
