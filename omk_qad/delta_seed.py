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


def _or_none(x):
    return torch.tensor([-1]) if x is None else x.long()


def main(argv=None) -> None:
    """CLI: ``stats`` (see the module docstring)."""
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
    a = ap.parse_args(argv)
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
