# SPDX-License-Identifier: Apache-2.0
"""Delta seed for a PrismML-seeded ternary QAD (bm-905, owner 2026-12-08 13:00 CET).

The step-0 student of the Bonsai arm is Ternary-Bonsai-2's encoding of the stock Qwen3.8-27B; the teacher is v6 (a
merge on the same base). The delta seed moves every ternary latent by the fine-tune delta, in the latent's own basis:

    latent = trits x d (Bonsai, folded)  +  alpha * fold((W_v6 - W_base)[:, fold order])

``fold`` is the installed (Bonsai) sign table + the model's Hadamard block, and the fold order is the latent's own
column order (layout GGUF colperm, composed with the grouped order of a gdn_v_grouped ssm_out): exactly the transform
the latent of W_v6 itself is built with, so v6 and the base go through identical code (:func:`hf_rows`).

    python -m omk_qad.delta_seed stats --model V6_DIR --base BASE_DIR --layout L.pt --gguf BONSAI.gguf
        [--alphas 0.5,1.0] [--method top:86] [--out stats.json]

streams tensor by tensor (CPU): per class ||delta|| / ||W_v6||, and for each alpha the share of 128-groups whose first
re-ternarization (trits or scale) differs from the pure Bonsai encoding.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch


class HFCheckpoint:
    """Tensors of an HF safetensors directory by STUDENT parameter name (one mapping for every directory)."""

    def __init__(self, path):
        """Index ``path`` (``model.safetensors.index.json`` or a single ``model.safetensors``)."""
        self.path = Path(path)
        idx = self.path / "model.safetensors.index.json"
        if idx.exists():
            self.files = {k: self.path / f for k, f in json.loads(idx.read_text())["weight_map"].items()}
        else:
            from safetensors import safe_open

            one = self.path / "model.safetensors"
            with safe_open(str(one), "pt") as f:
                self.files = dict.fromkeys(f.keys(), one)

    def key(self, name: str) -> str:
        """The checkpoint key of a student parameter: itself, or under ``model.language_model.`` (Qwen3.x VL dirs)."""
        cands = [name]
        if name.startswith("model."):
            cands.append("model.language_model." + name[len("model."):])
        hits = [c for c in cands if c in self.files]
        if len(hits) != 1:
            raise SystemExit(f"DELTA_FAIL {self.path}: {name} -> {hits or 'no key'} (candidates {cands})")
        return hits[0]

    def get(self, name: str) -> torch.Tensor:
        """float32 tensor of a student parameter."""
        from safetensors import safe_open

        k = self.key(name)
        with safe_open(str(self.files[k]), "pt") as f:
            return f.get_tensor(k).float()


def hf_rows(ck: HFCheckpoint, name: str, shape) -> torch.Tensor:
    """A parameter as [rows, cols] float32, its shape checked against the layout's."""
    w = ck.get(name)
    if list(w.shape) != list(shape):
        raise SystemExit(f"DELTA_FAIL {ck.path}: {name} shape {list(w.shape)} != layout {list(shape)}")
    return w.reshape(-1, w.shape[-1])


def folded_delta(model: HFCheckpoint, base: HFCheckpoint, name: str, shape, basis, fold_perm) -> torch.Tensor:
    """fold((W_model - W_base)[:, fold_perm]) as [rows, cols] float32, in the latent's row order (HF rows)."""
    d = hf_rows(model, name, shape) - hf_rows(base, name, shape)
    if fold_perm is not None:
        d = d[:, fold_perm.long()]
    return basis.fold(d)


def delta_stats(model_dir, base_dir, layout_path, gguf, alphas=(0.5, 1.0), method="top:86", log=print) -> dict:
    """Per class ||delta||/||W_model|| and the re-ternarization change share vs pure Bonsai for each alpha."""
    from .ternary import (
        TYPES,
        HadamardBasis,
        decode,
        fold_colperm,
        gguf_raw_rows,
        gguf_tensor_index,
        install_layout_signs,
        ternarize,
        unpack,
    )

    layout = torch.load(layout_path, weights_only=False)
    install_layout_signs(layout, log)
    model, base = HFCheckpoint(model_dir), HFCheckpoint(base_dir)
    index, _ = gguf_tensor_index(Path(gguf))
    inv = {v: k for k, v in TYPES.items()}
    norms = collections.defaultdict(lambda: [0.0, 0.0])  # class -> [sum ||D||^2, sum ||W||^2]
    ch = {a: collections.defaultdict(lambda: [0, 0]) for a in alphas}  # alpha -> class -> [changed, groups]
    by_src = collections.defaultdict(list)
    for g, t in layout["targets"].items():
        if t["type"] in TYPES:
            by_src[t["src"]].append(g)
    for p, gs in sorted(by_src.items()):
        shape = layout["params"][p]
        cls = layout["targets"][gs[0]].get("cls") or "?"
        perm = fold_colperm(layout, gs[0])
        if any(not torch.equal(_or_none(fold_colperm(layout, g)), _or_none(perm)) for g in gs[1:]):
            raise SystemExit(f"DELTA_FAIL {p}: targets with different column orders")
        basis = HadamardBasis(shape[-1], block=layout["hadamard_block"])
        w = hf_rows(model, p, shape)
        dlt = w - hf_rows(base, p, shape)
        norms[cls][0] += float(dlt.double().square().sum())
        norms[cls][1] += float(w.double().square().sum())
        df = basis.fold(dlt if perm is None else dlt[:, perm.long()])
        del w, dlt
        for g in gs:
            t, info = layout["targets"][g], index[g]
            fmt, n = inv[info["type"]], info["shape"][0]
            tr, d = unpack(fmt, gguf_raw_rows(Path(gguf), info, fmt), n)
            y = decode(tr, d)
            rows = t["rows"].long()
            nb = n // 128
            for a in alphas:
                t2, d2 = ternarize(y + a * df[rows], method)
                diff = (t2 != tr).reshape(-1, nb, 128).any(-1) | (d2 != d)
                ch[a][cls][0] += int(diff.sum())
                ch[a][cls][1] += diff.numel()
        log(f"DELTA_STATS {p} ({cls}) done")
    out = {"model": str(model_dir), "base": str(base_dir), "layout": str(layout_path), "gguf": str(gguf),
           "method": method, "classes": {}}
    for cls, (dd, ww) in sorted(norms.items()):
        out["classes"][cls] = {"rel_delta": (dd / ww) ** 0.5 if ww else None,
                               **{f"changed_a{a}": ch[a][cls][0] / max(ch[a][cls][1], 1) for a in alphas},
                               "groups": ch[alphas[0]][cls][1]}
    tot_d, tot_w = sum(v[0] for v in norms.values()), sum(v[1] for v in norms.values())
    out["total"] = {"rel_delta": (tot_d / tot_w) ** 0.5 if tot_w else None,
                    **{f"changed_a{a}": sum(v[0] for v in ch[a].values()) / max(sum(v[1] for v in ch[a].values()), 1)
                       for a in alphas}}
    return out


FLOAT_GGUF = {0: np.float32, 1: np.float16, 30: None}  # F32 / F16 / BF16


def gguf_float(path, info) -> torch.Tensor:
    """A float GGUF tensor (F32 / F16 / BF16) as float32, numpy order (reversed ne)."""
    n = int(np.prod(info["shape"], dtype=np.int64))
    shape = list(reversed(info["shape"]))
    t = info["type"]
    if t not in FLOAT_GGUF:
        raise SystemExit(f"{path}: tensor type {t} is not F32/F16/BF16")
    if t == 30:
        raw = np.memmap(path, dtype=np.uint16, mode="r", offset=info["offset"], shape=(n,))
        return torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy())
    return torch.from_numpy(np.array(np.memmap(path, dtype=FLOAT_GGUF[t], mode="r", offset=info["offset"],
                                               shape=(n,))).astype(np.float32).reshape(shape))


def gguf_q8_0(path, info) -> torch.Tensor:
    """Dequantized Q8_0 tensor (34-byte blocks: fp16 d + 32 int8) as float32, numpy order."""
    n = int(np.prod(info["shape"], dtype=np.int64))
    raw = np.array(np.memmap(path, dtype=np.uint8, mode="r", offset=info["offset"], shape=(n // 32 * 34,)))
    blk = raw.reshape(-1, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    q = blk[:, 2:].copy().view(np.int8).astype(np.float32)
    return torch.from_numpy((q * d).reshape(list(reversed(info["shape"]))))


# GGUF suffix -> (HF student suffix, transform the qwen35 converter applies, colperm source suffix). Measured on the
# v6 step-0 export (exact): RMSNorm weights are stored +1 (the HF norm is x * (1 + w)), ssm_a = -exp(A_log) in the
# V-head order of ssm_dt.bias; everything else the layout maps directly (rows / colperm, identity).
FP_RULES = {
    "attn_norm.weight": ("input_layernorm.weight", "+1", None),
    "post_attention_norm.weight": ("post_attention_layernorm.weight", "+1", None),
    "attn_q_norm.weight": ("self_attn.q_norm.weight", "+1", None),
    "attn_k_norm.weight": ("self_attn.k_norm.weight", "+1", None),
    "ssm_a": ("linear_attn.A_log", "-exp", "ssm_dt.bias"),
}
FP_TOP = {"output_norm.weight": ("model.norm.weight", "+1")}


# What the training forward computes from the stored parameter (transformers qwen3_5: RMSNorm ``1.0 + w.float()``,
# GatedDeltaNet ``-A_log.float().exp()``), and whether that value rises with the parameter.
FP_FORWARD = {"+1": lambda w: 1.0 + w.float(), "-exp": lambda w: -(w.float().exp()), "id": lambda w: w.float()}
FP_RISING = {"+1": True, "-exp": False, "id": True}


def fp_exact_seed(fn: str, w: torch.Tensor, target: torch.Tensor, device, max_ulps: int = 64):
    """bm-905: nudge float32 ``w`` by ulps until ``FP_FORWARD[fn](w)`` on ``device`` equals ``target`` bit for bit.

    ``log(-ssm_a)`` then ``-exp`` (and ``g - 1`` then ``1 + w``) can land one ulp off the file's value, so a model
    seeded the plain way trains against values the engine never serves (13 of 2,304 ssm_a in Bonsai 2.5). The
    forward's own kernels decide (CUDA ``exp`` is not CPU ``exp``), so ``device`` must be the training device.
    Returns (w on CPU, nudged elements, max ulps moved, elements still off). A value with no exact preimage
    oscillates and stays off: the caller refuses.
    """
    f, rising = FP_FORWARD[fn], FP_RISING[fn]
    t = target.detach().to(device, torch.float32)
    w = w.detach().to(device, torch.float32).clone()
    w0 = w.clone()
    inf = torch.full_like(w, float("inf"))
    for _ in range(max_ulps):
        y = f(w)
        off = y != t
        if not bool(off.any()):
            break
        up = (y < t) == rising
        w = torch.where(off, torch.nextafter(w, torch.where(up, inf, -inf)), w)
    still = int((f(w) != t).sum())
    moved = (w.view(torch.int32).long() - w0.view(torch.int32).long()).abs()
    return w.cpu(), int((moved > 0).sum()), int(moved.max()) if moved.numel() else 0, still


class ExactExpParameter(torch.nn.Parameter):
    """A FROZEN ``A_log`` whose ``exp()`` is the seed file's exact ``-ssm_a`` (bm-905).

    transformers' GatedDeltaNet computes the decay as ``-self.A_log.float().exp()``; ``.float()`` of a float32
    parameter is the parameter itself, so this override is what the forward uses. ``log`` then CUDA ``exp`` misses
    the file's float32 in 657 of Bonsai 2.5's 2,304 ``ssm_a`` values and no ``A_log`` reaches 481 of them, so the
    exact value is carried instead of recomputed. The stored data stays the plain ``log(-ssm_a)`` (the export sees
    an untouched parameter and writes the file's bytes). Frozen only: the override has no gradient.
    """

    def exp(self):  # noqa: D102
        e = self.__dict__["_omk_exp_exact"]
        return e if e.device == self.device else e.to(self.device)


def make_exp_exact(p: torch.nn.Parameter, ssm_a: torch.Tensor) -> None:
    """Make frozen float32 ``A_log`` ``p`` return ``-ssm_a`` (file values in ``p``'s layout) from ``exp()``.

    In place (:class:`ExactExpParameter`): modules, DDP and optimizers keep the same object.
    """
    if p.requires_grad:
        raise SystemExit("SEED_EXACT_FAIL an exact decay needs a frozen A_log (it carries no gradient)")
    if p.dtype != torch.float32 or ssm_a.shape != p.shape:
        raise SystemExit(f"SEED_EXACT_FAIL A_log {p.dtype} {list(p.shape)} vs ssm_a {list(ssm_a.shape)}")
    p.__class__ = ExactExpParameter
    p.__dict__["_omk_exp_exact"] = (-ssm_a.detach().float()).to(p.device)


def fp_seed_plan(layout: dict, index: dict, skip_classes=("mtp", "embedding")) -> list[dict]:
    """Every non-ternary tensor of a PrismML file the student seeds from it: GGUF name -> student param + transform.

    SystemExit on a file tensor that is neither ternary, skipped (``skip_classes``: MTP stays the model's, the
    embedding is the layout's own), nor mapped by FP_RULES / the layout's direct mappings.
    """
    from .ternary import TYPES

    tc = set(TYPES.values())
    plan, bad = [], []
    for g, info in sorted(index.items()):
        if info["type"] in tc:
            continue
        t = layout["targets"].get(g)
        if t is None:
            bad.append(f"{g}: not in the layout")
            continue
        if t.get("cls") in skip_classes or g == "token_embd.weight":
            continue
        parts = g.split(".")
        rule = FP_RULES.get(".".join(parts[2:])) if g.startswith("blk.") else None
        if g in FP_TOP:
            plan.append({"gguf": g, "param": FP_TOP[g][0], "fn": FP_TOP[g][1], "rows": None, "colperm": None})
        elif rule is not None:
            sib = layout["targets"].get(f"blk.{parts[1]}.{rule[2]}") if rule[2] else None
            if rule[2] and sib is None:
                bad.append(f"{g}: needs the column order of blk.{parts[1]}.{rule[2]}, absent from the layout")
                continue
            cp = sib["colperm"] if sib is not None else None
            plan.append({"gguf": g, "param": f"model.layers.{parts[1]}.{rule[0]}", "fn": rule[1], "rows": None,
                         "colperm": cp})
        elif t["mapping"] == "direct":
            plan.append({"gguf": g, "param": t["src"], "fn": "id", "rows": t["rows"], "colperm": t["colperm"]})
        else:
            bad.append(f"{g}: {t['mapping']}")
    if bad:
        raise SystemExit(f"FP_SEED_FAIL {len(bad)} PrismML tensors without a mapping: {bad[:6]}")
    return plan


def fp_to_hf(y: torch.Tensor, entry: dict, current: torch.Tensor) -> torch.Tensor:
    """Invert the converter for one plan entry: GGUF values -> the student parameter (shape of ``current``)."""
    fn = entry["fn"]
    if fn == "+1":
        y = y - 1
    elif fn == "-exp":
        if bool((y >= 0).any()):
            raise SystemExit(f"FP_SEED_FAIL {entry['gguf']}: ssm_a has non-negative values (not -exp(A_log))")
        y = torch.log(-y)
    elif fn != "id":
        raise ValueError(fn)
    out = current.detach().float().clone()
    if entry["rows"] is None:
        y = y.reshape(-1)
        if entry["colperm"] is not None:
            y = y[torch.argsort(entry["colperm"].long())]
        if y.numel() != out.numel():
            raise SystemExit(f"FP_SEED_FAIL {entry['gguf']}: {y.numel()} values vs {entry['param']} {out.numel()}")
        return y.reshape(out.shape)
    flat = out.reshape(-1, out.shape[-1]) if out.dim() > 1 else out.reshape(1, -1)
    x = y.reshape(-1, flat.shape[-1]) if y.numel() % flat.shape[-1] == 0 else None
    rows = entry["rows"].long()
    if x is None or x.shape[0] != rows.numel():
        raise SystemExit(f"FP_SEED_FAIL {entry['gguf']}: shape {list(y.shape)} vs {entry['param']} {list(out.shape)}")
    if entry["colperm"] is not None:
        x = x[:, torch.argsort(entry["colperm"].long())]
    flat[rows] = x
    cover = torch.zeros(flat.shape[0], dtype=torch.bool)
    cover[rows] = True
    if not bool(cover.all()):
        raise SystemExit(f"FP_SEED_FAIL {entry['gguf']}: covers {int(cover.sum())}/{flat.shape[0]} rows")
    return flat.reshape(out.shape)


def compare_fp(export, ref, skip=("token_embd.weight",)) -> dict:
    """Per tensor kind, max |export - ref| over the non-ternary tensors both GGUFs hold (F32/F16/BF16/Q8_0)."""
    from .ternary import TYPES, gguf_tensor_index

    ie, _ = gguf_tensor_index(Path(export))
    ir, _ = gguf_tensor_index(Path(ref))
    tc = set(TYPES.values())
    out = collections.defaultdict(lambda: {"n": 0, "max_abs": 0.0, "types": set()})

    def read(path, info):
        return gguf_q8_0(path, info) if info["type"] == 8 else gguf_float(path, info)

    for g in sorted(set(ie) & set(ir)):
        if g in skip or ie[g]["type"] in tc or ir[g]["type"] in tc:
            continue
        a, b = read(export, ie[g]), read(ref, ir[g])
        kind = ".".join(g.split(".")[2:]) if g.startswith("blk.") else g
        o = out[kind]
        o["n"] += 1
        o["max_abs"] = max(o["max_abs"], float((a - b).abs().max()))
        o["types"].add(f"{ie[g]['type']}<-{ir[g]['type']}")
    return {k: dict(v, types=sorted(v["types"])) for k, v in sorted(out.items())}


def _or_none(x):
    return torch.tensor([-1]) if x is None else x.long()


def main(argv=None) -> None:
    """CLI: ``stats`` (see the module docstring) / ``compare``."""
    ap = argparse.ArgumentParser(prog="omk_qad.delta_seed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stats", help="per-class delta norms + re-ternarization change share, streaming, CPU")
    st.add_argument("--model", required=True, help="the teacher / merged HF dir (v6)")
    st.add_argument("--base", required=True, help="the stock base HF dir (Qwen3.8-27B)")
    st.add_argument("--layout", required=True)
    st.add_argument("--gguf", required=True, help="the PrismML ternary GGUF (Bonsai-2)")
    st.add_argument("--alphas", default="0.5,1.0")
    st.add_argument("--method", default="top:86")
    st.add_argument("--out", default="")
    cp = sub.add_parser("compare", help="per-kind max |export - ref| over the non-ternary tensors of two GGUFs")
    cp.add_argument("--export", required=True)
    cp.add_argument("--ref", required=True)
    fz = sub.add_parser("freeze-census", help="the TRAINABLE census --train-classes gives on a layout (no model)")
    fz.add_argument("--layout", required=True)
    fz.add_argument("--train-classes", required=True)
    fz.add_argument("--train-norms", choices=["yes", "no"], default="no")
    fz.add_argument("--mtp", choices=["train", "freeze"], default="train")
    a = ap.parse_args(argv)
    if a.cmd == "freeze-census":
        from .train import freeze_plan

        lay = torch.load(a.layout, weights_only=False)
        params = {n: (int(np.prod(s)), "?") for n, s in lay["params"].items()}
        _, census = freeze_plan(lay, params, a.train_classes.split(","), a.train_norms == "yes", a.mtp == "train")
        tot = [sum(v["train"][1] for v in census.values()), sum(v["frozen"][1] for v in census.values())]
        print("TRAINABLE " + json.dumps({"train_classes": a.train_classes, "train_norms": a.train_norms == "yes",
                                         "mtp": a.mtp, "trainable_params": tot[0], "frozen_params": tot[1],
                                         "by_class": census}))
        return
    if a.cmd == "compare":
        res = compare_fp(a.export, a.ref)
        print("FP_COMPARE " + json.dumps(res))
        return
    res = delta_stats(a.model, a.base, a.layout, a.gguf, tuple(float(x) for x in a.alphas.split(",")), a.method)
    txt = json.dumps(res, indent=1)
    print("DELTA_STATS_DONE " + json.dumps(res["total"]))
    print(txt)
    if a.out:
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists")
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
