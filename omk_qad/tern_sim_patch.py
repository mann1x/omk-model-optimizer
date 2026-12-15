# SPDX-License-Identifier: Apache-2.0
"""bm-917 learned-rotation smoke: GPTQ ternary with TWLA's KOTMS rotation vs the Hadamard fold, simulated in F16.

Owner 2026-12-10: measure what a learned per-tensor rotation buys END TO END before any engine work. A KOTMS rotation is
an online activation op the engine does not have, so the ternary result is "un-rotated" back into ordinary weights:

  hadamard  y = F(W[:, perm]); A_lat = Fᵀ A[perm][:, perm] F; Ŵ = decode(GPTQ-ternary(y, A_lat))          (stored as is)
  kotms     R = KOTMS(W) (learned on W, TWLA defaults); Ŵ_R = decode(GPTQ-ternary(W R, Rᵀ A R)); W_eff = Ŵ_R Rᵀ;
            stored = F(W_eff[:, perm])     -- the same fold as the ternary tensor it replaces

Both arms keep every attention tensor in the layout basis and keep its name in prism.hadamard.weight_names (opencoti #2737:
the engine applies [ssm_out grouped permutation ->] signs -> Hadamard to the activation for every listed tensor whatever its
ggml type), so the engine sees exactly the function a ternary kernel with that rotation would compute. Storage is F16
(ternary values d·{-1,0,1} with fp16 d are exact in F16, so the hadamard arm must score like the real PTQ1_0 GPTQ GGUF).
The GGUF is REWRITTEN (tensor types/sizes change): KV section copied byte for byte, tensor infos re-laid with the file's
alignment, untouched tensors copied verbatim; ssm_norm.weight (the only other trained non-MTP param) reset to --reset-from.

  python -m omk_qad.tern_sim_patch --gguf in.gguf --out out.gguf --layout layout.pt --model <HF dir> \
      --factors <attention factor dir> --rotation kotms|hadamard --reset-from bonsai.gguf --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

from . import ternary
from .kfac_round import HfWeights
from .tern_ptq_patch import gptq_ternary
from .tern_refit import A_KEY, ATTN, factor, rel
from .ternary import HadamardBasis, fold_colperm, install_layout_signs

F16 = 1
GTYPE_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF KV scalar sizes (8 str, 9 array)


def kotms(w: torch.Tensor, iters: int = 100, lr: float = 1e-2, sigma0_ratio: float = 0.25,
          sigma1_ratio: float = 0.25, balance_w: float = 0.1) -> torch.Tensor:
    """TWLA KOTMS (Apache-2.0 port, identical to omk_qad.ptq_proxy.kotms): dense R [in, in] with W_rot = W @ R."""
    oc, ic = w.shape
    r0 = max(1, min(math.isqrt(max(1, (oc * ic) // 64)), ic))
    r = next(k for k in range(r0, 0, -1) if ic % k == 0)
    l = ic // r  # noqa: E741 -- TWLA's name for the left factor size
    s_r = torch.zeros(r, r, device=w.device, requires_grad=True)
    s_l = torch.zeros(l, l, device=w.device, requires_grad=True)
    opt = torch.optim.Adam([s_r, s_l], lr=lr)

    def ortho(s):
        a = s - s.T
        eye = torch.eye(a.shape[0], device=a.device)
        return torch.linalg.solve(eye + a, eye - a)

    log2pi = math.log(2 * math.pi)
    target = torch.full((3,), 1 / 3, device=w.device)
    for _ in range(iters):
        opt.zero_grad()
        b, c = ortho(s_r), ortho(s_l)
        x = torch.einsum("lm,omr,rs->ols", c, w.view(oc, l, r), b).reshape(oc, ic)
        x = x - x.mean(1, keepdim=True)
        with torch.no_grad():
            cc = x.abs().mean(1, keepdim=True).clamp_min(1e-10)
            s0, s1 = sigma0_ratio * cc, sigma1_ratio * cc
        lp = torch.stack([-0.5 * (log2pi + 2 * torch.log(s1) + (x + cc) ** 2 / s1 ** 2),
                          -0.5 * (log2pi + 2 * torch.log(s0) + x ** 2 / s0 ** 2),
                          -0.5 * (log2pi + 2 * torch.log(s1) + (x - cc) ** 2 / s1 ** 2)], -1)
        loss = -(torch.logsumexp(lp, -1) - math.log(3)).mean() \
            + balance_w * (torch.softmax(lp, -1).mean((0, 1)) - target).square().sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        b, c = ortho(s_r), ortho(s_l)
        return torch.kron(c.T.contiguous(), b.contiguous())


def parse_gguf(path: Path) -> dict:
    """Header of a GGUF v3: KV byte range, tensor infos (name, dims, type, rel offset), alignment, data start."""
    with open(path, "rb") as f:
        buf = f.read(64 << 20)
    p = 0

    def rd(fmt):
        nonlocal p
        v = struct.unpack_from("<" + fmt, buf, p)
        p += struct.calcsize("<" + fmt)
        return v[0]

    def rstr():
        nonlocal p
        n = rd("Q")
        s = buf[p:p + n].decode()
        p += n
        return s

    def skip_val(t):
        nonlocal p
        if t == 8:
            rstr()
        elif t == 9:
            et, n = rd("I"), rd("Q")
            for _ in range(n):
                skip_val(et)
        else:
            p += GTYPE_SIZE[t]

    if buf[:4] != b"GGUF":
        raise SystemExit(f"TSP_FAIL {path}: not a GGUF")
    p = 4
    ver, nt, nkv = rd("I"), rd("Q"), rd("Q")
    kv0, align = p, 32
    for _ in range(nkv):
        k = rstr()
        t = rd("I")
        if k == "general.alignment":
            align = rd("I") if t == 4 else (rd("Q") if t == 10 else align)
        else:
            skip_val(t)
    kv1 = p
    tensors = []
    for _ in range(nt):
        name = rstr()
        nd = rd("I")
        dims = [rd("Q") for _ in range(nd)]
        typ, off = rd("I"), rd("Q")
        tensors.append({"name": name, "dims": dims, "type": typ, "off": off})
    data0 = (p + align - 1) // align * align
    return {"version": ver, "nkv": nkv, "kv": (kv0, kv1), "tensors": tensors, "align": align, "data0": data0}


def write_gguf(src: Path, out: Path, hdr: dict, repl: dict[str, tuple[int, bytes]]) -> None:
    """Copy src -> out, replacing tensors in ``repl`` (name -> (ggml type, raw bytes)); offsets re-laid."""
    al = hdr["align"]
    pad = lambda n: (n + al - 1) // al * al  # noqa: E731
    fsize = src.stat().st_size
    ts = sorted(hdr["tensors"], key=lambda t: t["off"])
    span = {t["name"]: (ts[i + 1]["off"] if i + 1 < len(ts) else fsize - hdr["data0"]) - t["off"] for i, t in enumerate(ts)}
    infos, off = [], 0
    for t in hdr["tensors"]:
        typ, size = (repl[t["name"]][0], pad(len(repl[t["name"]][1]))) if t["name"] in repl else (t["type"], pad(span[t["name"]]))
        infos.append((t, typ, off))
        off += size
    with open(src, "rb") as fi, open(out, "wb") as fo:
        fi.seek(hdr["kv"][0])
        kv = fi.read(hdr["kv"][1] - hdr["kv"][0])
        fo.write(b"GGUF" + struct.pack("<IQQ", hdr["version"], len(hdr["tensors"]), hdr["nkv"]) + kv)
        for t, typ, o in infos:
            nb = t["name"].encode()
            fo.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"]))
                     + b"".join(struct.pack("<Q", d) for d in t["dims"]) + struct.pack("<IQ", typ, o))
        fo.write(b"\0" * (pad(fo.tell()) - fo.tell()))
        d0 = fo.tell()
        for t, typ, o in infos:
            assert fo.tell() == d0 + o, t["name"]
            if t["name"] in repl:
                b = repl[t["name"]][1]
                fo.write(b)
                fo.write(b"\0" * (pad(len(b)) - len(b)))
            else:
                fi.seek(hdr["data0"] + t["off"])
                n = span[t["name"]]
                while n:
                    chunk = fi.read(min(n, 256 << 20))
                    fo.write(chunk)
                    n -= len(chunk)
                fo.write(b"\0" * (pad(span[t["name"]]) - span[t["name"]]))


def main(argv=None) -> None:
    """CLI: F16 simulation of GPTQ ternary attention with a Hadamard or a learned KOTMS rotation; TSP_* lines."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--factors", required=True)
    ap.add_argument("--rotation", choices=("hadamard", "kotms"), required=True)
    ap.add_argument("--kotms-iters", type=int, default=100)
    ap.add_argument("--reset-from", required=True, help="GGUF with the step-0 ssm_norm.weight (F32, copied)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"TSP_FAIL {out} exists (never overwrite)")
    dev = torch.device(a.device)
    torch.manual_seed(0)
    layout = torch.load(a.layout, weights_only=False)
    tag = install_layout_signs(layout)
    hf = HfWeights(a.model)
    hdr = parse_gguf(Path(a.gguf))
    gidx = {t["name"]: t for t in hdr["tensors"]}
    names = [g for g, t in layout["targets"].items()
             if t["type"] == "PTQ1_0" and t.get("src") and ATTN.search(t["src"]) and g in gidx]
    if a.layers:
        keep = {int(x) for x in a.layers.split(",")}
        names = [g for g in names if int(ATTN.search(layout["targets"][g]["src"]).group(1)) in keep]
    print(f"TSP_START {len(names)} attention tensors, rotation {a.rotation}, signs {tag}, block {layout['hadamard_block']}",
          flush=True)
    repl, report, cache, t0 = {}, [], {}, time.time()
    for g in sorted(names, key=lambda s: (int(s.split(".")[1]), s)):
        t = layout["targets"][g]
        m = ATTN.search(t["src"])
        layer, stem = int(m.group(1)), (m.group(3) or m.group(4))
        n, nrows_g = gidx[g]["dims"][0], gidx[g]["dims"][1]
        rows = t["rows"].long()
        basis = HadamardBasis(n, dev, block=layout["hadamard_block"])
        perm = fold_colperm(layout, g)
        pidx = None if perm is None else perm.long().to(dev)
        w = hf.get(layer, t["src"].split(f".layers.{layer}.")[1].removesuffix(".weight")).to(dev).float().reshape(-1, n)[rows]
        af = factor(Path(a.factors), layer, A_KEY[stem], cache).to(dev)
        fold = lambda x: basis.fold(x if pidx is None else x[:, pidx])  # noqa: E731
        y = fold(w)
        ap_ = af if pidx is None else af[pidx][:, pidx]
        a_lat = basis.fold(basis.fold(ap_).T)
        a_lat = 0.5 * (a_lat + a_lat.T)
        t1 = time.time()
        if a.rotation == "hadamard":
            stored = ternary.decode(*gptq_ternary(y, a_lat))
        else:
            r = kotms(w, iters=a.kotms_iters)
            ar = r.T @ af @ r
            w_eff = ternary.decode(*gptq_ternary(w @ r, 0.5 * (ar + ar.T))) @ r.T
            stored = fold(w_eff)
            del r, ar, w_eff
        if tuple(stored.shape) != (nrows_g, n):
            raise SystemExit(f"TSP_FAIL {g}: stored {tuple(stored.shape)} != GGUF ({nrows_g}, {n})")
        s16 = stored.half()
        if not torch.isfinite(s16).all():
            raise SystemExit(f"TSP_FAIL {g}: non-finite F16 values")
        e = {"tensor": g, "rotation": a.rotation, "rel": rel(y, s16.float(), a_lat), "sec": round(time.time() - t1, 1)}
        report.append(e)
        repl[g] = (F16, s16.cpu().numpy().tobytes())
        print(f"TSP {g:28s} rel {e['rel']:.5f} {e['sec']}s", flush=True)
    rh = parse_gguf(Path(a.reset_from))
    ridx = {t["name"]: t for t in rh["tensors"]}
    resets = 0
    with open(a.reset_from, "rb") as fr:
        for g, info in gidx.items():
            if not g.endswith("ssm_norm.weight"):
                continue
            r_ = ridx.get(g)
            if r_ is None or r_["type"] != 0 or info["type"] != 0 or r_["dims"] != info["dims"]:
                raise SystemExit(f"TSP_FAIL reset {g}: missing / not F32 / dims differ")
            fr.seek(rh["data0"] + r_["off"])
            repl[g] = (0, fr.read(4 * int(np.prod(info["dims"]))))
            resets += 1
    tmp = out.with_suffix(out.suffix + ".partial")
    write_gguf(Path(a.gguf), tmp, hdr, repl)
    chk = parse_gguf(tmp)
    ok = {t["name"]: t["type"] for t in chk["tensors"]}
    if any(ok[g] != F16 for g in names) or len(chk["tensors"]) != len(hdr["tensors"]):
        raise SystemExit("TSP_FAIL rewritten GGUF does not re-parse as expected")
    tmp.rename(out)
    Path(str(out) + ".sim.json").write_text(json.dumps({"rotation": a.rotation, "src": a.gguf, "resets": resets,
                                                         "tensors": report}, indent=1))
    print(f"TSP_DONE {out} {len(report)} tensors F16, {resets} ssm_norm reset, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
