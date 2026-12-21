"""bm-934: CUDA r15s16 kernel vs torch ``_subscale_quant`` over every seed latent of a dir: bit-exact + time.

Usage (solidpc, CUDA 12.6): ``PYTHONPATH=<omk> python r15s16_seed_sweep.py <seed dir>`` -> JSON on stdout.
Each latent (key "latent", reshaped [-1, last]) plain and with ``ktq3_cuda.seed_importance``, iters 4: q, d, D, k and
the values compared bit for bit; seconds summed per path (synchronised wall clock, one call each).
"""

import json
import sys
import time
from pathlib import Path

import torch

from omk_qad.ktq3_cuda import seed_importance, table_quant_r15s16
from omk_qad.ternary import _subscale_quant


def _bits(a: torch.Tensor) -> torch.Tensor:
    return a.view(torch.int32) if a.dtype == torch.float32 else a


def main(seeds: Path) -> dict:
    """The sweep's report."""
    out = {"tensors": 0, "weights": 0, "mismatch": [], "skipped": []}
    secs = {"torch": 0.0, "cuda_qd": 0.0, "cuda_values": 0.0}

    def timed(key, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        secs[key] += time.perf_counter() - t0
        return r

    for f in sorted(seeds.glob("*.pt")):
        lat = torch.load(f, map_location="cpu", weights_only=False)["latent"]
        x = lat.reshape(-1, lat.shape[-1]).to("cuda")
        rows, n = x.shape
        if n % 256:
            out["skipped"].append(f"{f.stem}:{n}")
            continue
        out["tensors"] += 1
        out["weights"] += x.numel()
        for kind in ("plain", "weighted"):
            ready = None if kind == "plain" else seed_importance(n, rows, x.device)
            ref = timed("torch", lambda ready=ready: _subscale_quant(x, "r15s16", ready, 4))
            table_quant_r15s16(x, ready, 4, False)  # warm-up
            got = timed("cuda_qd", lambda ready=ready: table_quant_r15s16(x, ready, 4, False, full=True))
            v = timed("cuda_values", lambda ready=ready: table_quant_r15s16(x, ready, 4, False))
            same = all(torch.equal(_bits(a), _bits(b)) for a, b in zip(ref, got, strict=True))
            same &= torch.equal(_bits(v), _bits((ref[0] * ref[1][..., None]).reshape(rows, n)))
            if not same:
                out["mismatch"].append(f"{f.stem}:{kind}")
    out["s"] = {k: round(v, 3) for k, v in secs.items()}
    out["bit_identical"] = not out["mismatch"]
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
