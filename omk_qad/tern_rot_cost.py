# SPDX-License-Identifier: Apache-2.0
"""bm-917 items 4, 6, 7: what the online Hadamard rotation buys per tensor, and whether it can move into the weights.

For every projection of a layer (HF order; weights W [rows, n], input second moment A [n, n], output factor G
[rows, rows] where the K-FAC set has one) the K-FAC GPTQ ternary error under

  none      no rotation (item 7c: which tensors could drop the online rotation)
  had       blocked Hadamard on the input side, standard block (1024 where it divides) and seeded signs = shipped
  had256    the same with 256-wide blocks (item 7e: 8 butterfly stages instead of 10)
  sgnK      K-th random sign table, standard block (item 4: is there anything to search in the sign table?)
  fold      residual-stream READERS only (q/k/v, in_proj_qkv/z, gate/up): the stream itself is Hadamard-rotated and the
            RMSNorm gain gamma = 1 + weight is folded into the weight (QuaRot): stored W diag(gamma) Rᵀ, input
            R x_hat, NO online rotation. Metric in that basis: A_hat = diag(1/gamma) A diag(1/gamma), rotated.
  gain      readers only: the gain folded but no rotation at all (reference for ``fold``).
  rowrot    residual-stream WRITERS only (o_proj / out_proj / down_proj): what the same fold does to them -- rows
            rotated (stored R W), input side still Hadamard-folded online; G rotated with the rows.

Errors: rel = tr(Δ A Δᵀ)/tr(W A Wᵀ) (the Phase-A proxy) and, where G exists, relg = tr(G Δ A Δᵀ)/tr(G W A Wᵀ).
The rotations are orthogonal, so both are comparable across variants of one tensor. Lines TRC ...; JSON per layer.

  python -m omk_qad.tern_rot_cost --model HF_DIR --factors DIR_ATTN DIR_MLP --layers 30,31 --out OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .kfac_round import HfWeights
from .tern_ptq_patch import gptq_ternary
from .ternary import HadamardBasis, decode

# tensor -> (A key, G key or None, role, RMSNorm whose output it reads)
TENSORS = {
    "linear_attn.in_proj_qkv": ("attn_in_A", None, "reader", "input_layernorm"),
    "linear_attn.in_proj_z": ("attn_in_A", None, "reader", "input_layernorm"),
    "linear_attn.out_proj": ("attn_out_A", "attn_out_G", "writer", None),
    "self_attn.q_proj": ("attn_in_A", None, "reader", "input_layernorm"),
    "self_attn.k_proj": ("attn_in_A", None, "reader", "input_layernorm"),
    "self_attn.v_proj": ("attn_in_A", None, "reader", "input_layernorm"),
    "self_attn.o_proj": ("attn_out_A", "attn_out_G", "writer", None),
    "mlp.gate_proj": ("dense_mlp_in_A", None, "reader", "post_attention_layernorm"),
    "mlp.up_proj": ("dense_mlp_in_A", None, "reader", "post_attention_layernorm"),
    "mlp.down_proj": ("dense_down_A", "dense_down_G", "writer", None),
}


def get_w(hf: HfWeights, layer: int, name: str) -> torch.Tensor:
    """float32 trunk ``…layers.<layer>.<name>.weight`` (HfWeights.get refuses layer 0: the MTP head has one too)."""
    from safetensors import safe_open

    suf = f"layers.{layer}.{name}.weight"
    keys = [k for k in hf.map if k.endswith("." + suf) and "visual" not in k and not k.startswith("mtp.")]
    if len(keys) != 1:
        raise SystemExit(f"TRC_FAIL {len(keys)} trunk tensors end in {suf}: {keys[:4]}")
    with safe_open(str(hf.dir / hf.map[keys[0]]), "pt") as fh:
        return fh.get_tensor(keys[0]).float()


def load_factors(dirs: list[str], layer: int) -> dict:
    """All factor tensors of a layer from the given sets (attention + MLP), merged."""
    out = {}
    for d in dirs:
        p = Path(d) / f"layer_{layer:02d}.pt"
        if p.exists():
            out.update(torch.load(p, map_location="cpu", weights_only=False))
    return out


def fac(f: dict, key: str, dev) -> torch.Tensor:
    """fp32 symmetric factor with its scale applied."""
    t = f[key].float()
    if key + "_scale" in f:
        t = t * f[key + "_scale"].float()
    t = (t[0] if t.dim() == 3 else t).to(dev)
    return 0.5 * (t + t.T)


def fold2(hb: HadamardBasis, a: torch.Tensor) -> torch.Tensor:
    """R a Rᵀ for the basis' rotation R."""
    x = hb.fold(hb.fold(a).T)
    return 0.5 * (x + x.T)


def errs(y: torch.Tensor, q: torch.Tensor, a: torch.Tensor, g: torch.Tensor | None) -> tuple[float, float | None]:
    """(rel, relg) of the quantized q against y under A and (optionally) the row factor G."""
    d, yd, ad = (q - y).double(), y.double(), a.double()
    da, ya = d @ ad, yd @ ad
    r = float((da * d).sum() / (ya * yd).sum())
    if g is None:
        return r, None
    gd = g.double()
    return r, float(((gd @ d) * da).sum() / ((gd @ yd) * ya).sum())


def main(argv=None) -> None:
    """CLI: TRC lines per (layer, tensor, variant) and OUT_DIR/layer_NN.json (finished layers are skipped)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--factors", required=True, nargs="+")
    ap.add_argument("--layers", required=True)
    ap.add_argument("--tensors", default=",".join(TENSORS))
    ap.add_argument("--signs", type=int, default=2, help="random sign tables tried per tensor")
    ap.add_argument("--sign-layers", default="", help="comma list of layers that get the sign trials (default: none)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hf = HfWeights(a.model)
    want = a.tensors.split(",")
    sign_layers = {int(x) for x in a.sign_layers.split(",") if x}
    for layer in [int(x) for x in a.layers.split(",")]:
        op = out / f"layer_{layer:02d}.json"
        if op.exists():
            print(f"TRC_SKIP layer {layer} (done)", flush=True)
            continue
        if (out / "stop").exists():
            print("TRC_STOPPED", flush=True)
            return
        f = load_factors(a.factors, layer)
        res = []
        for name in want:
            akey, gkey, role, norm = TENSORS[name]
            suf = f"layers.{layer}.{name}.weight"
            if akey not in f or not any(k.endswith("." + suf) and "visual" not in k and not k.startswith("mtp.")
                                        for k in hf.map):
                continue
            w = get_w(hf, layer, name).to(dev)
            rows, n = w.shape
            am = fac(f, akey, dev)
            gm = fac(f, gkey, dev) if gkey and gkey in f else None
            hb = HadamardBasis(n, dev)
            var = {"none": (w, am, gm), "had": (hb.fold(w), fold2(hb, am), gm)}
            if hb.block > 256:
                h2 = HadamardBasis(n, dev, block=256)
                var["had256"] = (h2.fold(w), fold2(h2, am), gm)
            if layer in sign_layers:
                gen = torch.Generator().manual_seed(1000 + layer)
                for k in range(a.signs):
                    s = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).float()
                    hk = HadamardBasis(n, dev, signs=s)
                    var[f"sgn{k}"] = (hk.fold(w), fold2(hk, am), gm)
            if role == "reader":
                # Qwen3.5-family RMSNorm: output = x_hat * (1 + weight) (weight is zero-initialised)
                gam = 1.0 + get_w(hf, layer, norm).to(dev).reshape(-1)
                gs = torch.where(gam.abs() < 1e-6, torch.full_like(gam, 1e-6), gam)
                ah = am / (gs[:, None] * gs[None, :])
                var["gain"] = (w * gs, ah, None)
                var["fold"] = (hb.fold(w * gs), fold2(hb, ah), None)
            else:
                hr = HadamardBasis(rows, dev)
                wr = hr.fold(w.T.contiguous()).T.contiguous()
                var["rowrot"] = (hb.fold(wr), fold2(hb, am), None if gm is None else fold2(hr, gm))
            for vk, (y, av, gv) in var.items():
                t0 = time.time()
                q = decode(*gptq_ternary(y, av))
                r, rg = errs(y, q, av, gv)
                row = {"layer": layer, "tensor": name, "role": role, "shape": [rows, n], "block": hb.block,
                       "variant": vk, "rel": r, "relg": rg, "sec": round(time.time() - t0, 1)}
                res.append(row)
                print(f"TRC L{layer:02d} {name:24s} {vk:7s} rel {r:.5f}" + ("" if rg is None else f" relg {rg:.5f}")
                      + f"  {row['sec']}s", flush=True)
                del q
            del var, w, am, gm
            torch.cuda.empty_cache()
        tmp = op.with_name(op.name + ".partial")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(op)
        print(f"TRC_LAYER_DONE {layer} {len(res)} rows", flush=True)
    print(f"TRC_DONE {out}", flush=True)


if __name__ == "__main__":
    main()
