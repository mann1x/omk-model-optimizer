# SPDX-License-Identifier: Apache-2.0
"""Importance matrix (llama.cpp imatrix): collect from the teacher, save in llama.cpp's format, feed the encoders.

Collected per HF weight as the per-input-column sum of x^2 and the number of rows seen -- per expert for fused
3-D expert weights (llama.cpp's ``nmat``). Linear layers are hooked on their input; fused experts by
intercepting ``F.linear`` inside the experts module and recovering the expert from the weight slice's storage
offset (the HF fused-expert loop calls F.linear on ``param[expert]`` views).

Saved twice, always (the imatrix is part of every quant's provenance):
  * ``imatrix.pt``   -- by HF parameter name: {"sums": [E, C] float64, "counts": [E] int64}
  * ``imatrix.gguf`` -- llama.cpp's GGUF imatrix (``<gguf name>.in_sum2`` [E, C], ``<gguf name>.counts`` [E, 1],
    ``imatrix.datasets/chunk_count/chunk_size``), keyed by GGUF tensor names through the layout (column
    permutation applied), so ``llama-quantize --imatrix`` reads it too.

Encoder conventions: libggml takes E[x^2] (sum / count; 1 where count is 0, as llama-quantize); ModelOpt's
weighted IQ encoders take sqrt(E[x^2]) floored at 1e-4 of its mean (ModelOpt's measured choice).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Collector:
    """Accumulates sum(x^2) per input column and row counts for every 2-D+ weight of ``model``.

    ``folded`` {weight name: GGUF column order or None} also accumulates the ternary students' statistic,
    sum((H s x)^2) with x in GGUF column order (omk_qad.ternary.HadamardBasis, seeded signs): a ternary latent
    lives in that basis, and the rotation mixes columns, so the model-basis diagonal does not carry over.
    """

    def __init__(self, model: nn.Module, names: set[str] | None = None,
                 folded: dict[str, torch.Tensor | None] | None = None, block: int | None = None):
        """Hook every Linear (and fused-experts module) whose weight name is in ``names`` (default: all)."""
        self.sums: dict[str, torch.Tensor] = {}
        self.counts: dict[str, torch.Tensor] = {}
        self.fsums: dict[str, torch.Tensor] = {}
        self.folded = {n: (None if perm is None else perm.long(), None) for n, perm in (folded or {}).items()}
        self._bases: dict = {}  # input width -> omk_qad.ternary.HadamardBasis
        self.block = block  # the model's one Hadamard block (omk_qad.ternary.model_block)
        self.handles = []
        # transformers' fused experts default to grouped_mm (torch._grouped_mm, no F.linear): the per-expert
        # eager loop computes the same thing and is what F.linear interception sees; restored by close()
        self._config = model.config
        self._impl = getattr(model.config, "_experts_implementation", None)
        self.n_fused = 0
        named = dict(model.named_parameters())
        want = names if names is not None else set(named)
        # by identity, not by module path: a tied head's weight is registered once, under the embedding's name
        # (lm_head.weight is model.embed_tokens.weight), and its input -- the final hidden state -- belongs there
        name_of = {id(p): n for n, p in named.items()}
        for mod_name, mod in model.named_modules():
            prefix = f"{mod_name}." if mod_name else ""
            wname = name_of.get(id(mod.weight)) if isinstance(mod, nn.Linear) else None
            if wname is not None and wname in want:
                self.handles.append(mod.register_forward_pre_hook(self._linear_hook(wname)))
            fused = [(f"{prefix}{p}", getattr(mod, p)) for p in ("gate_up_proj", "up_proj", "down_proj")
                     if isinstance(getattr(mod, p, None), torch.Tensor) and getattr(mod, p).ndim == 3]
            fused = [(n, p) for n, p in fused if n in want]
            if fused and not isinstance(mod, nn.Linear):
                self._wrap_experts(mod, fused)
                self.n_fused += 1
        if self.n_fused and self._impl not in (None, "eager"):
            model.config._experts_implementation = "eager"

    def basis(self, width: int):
        """The seeded Hadamard basis of an input width (shared by every weight of that width)."""
        from .ternary import HadamardBasis

        if width not in self._bases:
            self._bases[width] = HadamardBasis(width, block=self.block)
        return self._bases[width]

    CHUNK = 8192

    def _add(self, name: str, x: torch.Tensor, expert: int, n_expert: int) -> None:
        x = x.detach().reshape(-1, x.shape[-1])
        if name not in self.sums:
            self.sums[name] = torch.zeros(n_expert, x.shape[-1], dtype=torch.float64, device=x.device)
            self.counts[name] = torch.zeros(n_expert, dtype=torch.int64, device=x.device)
            if name in self.folded:
                self.fsums[name] = torch.zeros(n_expert, x.shape[-1], dtype=torch.float64, device=x.device)
        self.counts[name][expert] += x.shape[0]
        # row chunks: a 4 x 16k cache batch of a 17k-wide input is 8.5 GiB as float64 (v6 cache OOM 2026-11-28)
        perm = self.folded[name][0] if name in self.folded else None
        for i in range(0, x.shape[0], self.CHUNK):
            xc = x[i : i + self.CHUNK]
            self.sums[name][expert] += xc.double().square().sum(0)
            if name in self.folded:
                xf = xc.float()[:, perm.to(x.device)] if perm is not None else xc.float()
                self.fsums[name][expert] += self.basis(x.shape[-1]).fold(xf).double().square().sum(0)

    def _linear_hook(self, name: str):
        def hook(module, args):
            del module
            self._add(name, args[0], 0, 1)

        return hook

    def _wrap_experts(self, mod: nn.Module, fused: list[tuple[str, torch.Tensor]]) -> None:
        collector = self
        real_forward = mod.forward

        def forward(*args, **kwargs):
            def linear(inp, weight, bias=None):
                for name, param in fused:
                    if weight.untyped_storage().data_ptr() == param.untyped_storage().data_ptr():
                        e = (weight.storage_offset() - param.storage_offset()) // param.stride(0)
                        collector._add(name, inp, int(e), param.shape[0])
                        break
                return real_linear(inp, weight, bias)

            real_linear = F.linear
            F.linear = linear
            try:
                return real_forward(*args, **kwargs)
            finally:
                F.linear = real_linear

        mod.forward = forward
        self.handles.append(_Restore(mod))

    def close(self) -> None:
        """Remove the hooks and restore the experts implementation."""
        for h in self.handles:
            h.remove()
        self.handles = []
        if self.n_fused and self._impl is not None:
            self._config._experts_implementation = self._impl

    def state(self) -> dict:
        """{param name: {"sums", "counts"}} on CPU."""
        return {n: {"sums": self.sums[n].cpu(), "counts": self.counts[n].cpu()} for n in self.sums}

    def folded_state(self) -> dict:
        """{param name: {"sums" (folded basis, GGUF column order), "counts", "block"}} on CPU."""
        return {n: {"sums": self.fsums[n].cpu(), "counts": self.counts[n].cpu(),
                    "block": self.basis(self.fsums[n].shape[-1]).block} for n in self.fsums}


class _Restore:
    """Handle that drops an instance-level ``forward`` override (back to the class forward)."""

    def __init__(self, mod: nn.Module):
        self.mod = mod

    def remove(self) -> None:
        self.mod.__dict__.pop("forward", None)


def mean_sq(entry: dict) -> torch.Tensor:
    """E[x^2] per expert and column [E, C] (float32); 1 where an expert saw no rows (as llama-quantize)."""
    c = entry["counts"].double().clamp(min=1)[:, None]
    m = (entry["sums"] / c).float()
    m[entry["counts"] == 0] = 1.0
    return m


CONVENTIONS = ("modelopt", "msq")
_convention = "modelopt"


def set_convention(name: str) -> None:
    """``--imatrix-convention``: what the ModelOpt encoders get (modelopt = floored sqrt, msq = E[x^2])."""
    global _convention
    if name not in CONVENTIONS:
        raise ValueError(f"imatrix convention {name!r} not in {CONVENTIONS}")
    _convention = name


def importance_for(qtype: str, msq: torch.Tensor | None) -> torch.Tensor | None:
    """Importance vector an encoder of ``qtype`` takes from E[x^2] ``msq`` [C] (see module doc)."""
    if msq is None:
        return None
    from .fakequant import MODELOPT_TYPES

    if qtype in MODELOPT_TYPES:
        from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
        from modelopt.torch.quantization.ggml.common import floored_second_moments

        if not GGML_FORMAT_REGISTRY[qtype.lower()].weighted:
            return None
        if _convention == "msq":
            return msq.float()
        floored = floored_second_moments(msq)
        return None if floored is None else floored.sqrt()
    return msq.float()


def per_gguf(imat: dict, layout: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """llama.cpp imatrix entries by GGUF name: (in_sum2 [E, C] float32, counts [E] float32)."""
    out = {}
    for g, t in layout["targets"].items():
        p = t["src"]
        if p is None or p not in imat or len(t["shape"]) < 2:
            continue
        sums, counts = imat[p]["sums"], imat[p]["counts"]
        if t["colperm"] is not None:
            sums = sums[:, t["colperm"].long()]
        out[g] = (sums.float().numpy(), counts.float().numpy())
    return out


def save(imat: dict, layout: dict | None, out_dir: Path, datasets: list[str], chunk_size: int, chunks: int,
         llama_cpp: Path, extra: dict | None = None) -> list[Path]:
    """Write ``imatrix.pt`` and (with a layout) llama.cpp's ``imatrix.gguf`` into ``out_dir``.

    Both atomically, the GGUF first: ``imatrix.pt`` is the completion marker callers test for.
    """
    from .runctl import atomic_torch_save

    out_dir = Path(out_dir)
    paths = [out_dir / "imatrix.pt"]
    if layout is not None:
        from .gguf_export import _import_llama_cpp

        gguf = _import_llama_cpp(Path(llama_cpp))[0]
        part = out_dir / f"imatrix.gguf.{os.getpid()}.part"
        w = gguf.GGUFWriter(str(part), arch="imatrix")
        w.add_string("general.type", "imatrix")
        w.add_array("imatrix.datasets", datasets)
        w.add_uint32("imatrix.chunk_count", chunks)
        w.add_uint32("imatrix.chunk_size", chunk_size)
        for g, (s, c) in sorted(per_gguf(imat, layout).items()):
            w.add_tensor(f"{g}.in_sum2", np.ascontiguousarray(s, dtype=np.float32))
            w.add_tensor(f"{g}.counts", np.ascontiguousarray(c.reshape(-1, 1), dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        os.replace(part, out_dir / "imatrix.gguf")
        paths.append(out_dir / "imatrix.gguf")
    atomic_torch_save({"entries": imat, "datasets": datasets, "chunk_size": chunk_size, "chunk_count": chunks,
                       **(extra or {})}, paths[0])
    return paths


def load(path: Path) -> dict:
    """``imatrix.pt`` record: {"entries": by HF parameter name, "datasets", "chunk_size", "chunk_count"}."""
    rec = torch.load(path, map_location="cpu", weights_only=False)
    rec["path"] = str(path)
    return rec


# qwen35 (llama.cpp >= b12386) fuses these pairs; the QAD layout keeps them split (bm-903). Both halves project the same
# input, so a split target's statistics ARE the fused tensor's (an AtomicChat imatrix remapped to the fused names).
FUSED_OF = {"attn_qkv": "attn_qkv_gate", "attn_gate": "attn_qkv_gate", "ssm_beta": "ssm_beta_alpha",
            "ssm_alpha": "ssm_beta_alpha"}


def fused_name(g: str) -> str | None:
    """``blk.N.attn_qkv.weight`` -> ``blk.N.attn_qkv_gate.weight`` (None for a tensor that is never fused)."""
    parts = g.split(".")
    if len(parts) == 4 and parts[0] == "blk" and parts[2] in FUSED_OF:
        return ".".join([parts[0], parts[1], FUSED_OF[parts[2]], parts[3]])
    return None


def from_gguf(path: Path, layout: dict, llama_cpp: Path) -> dict:
    """A llama.cpp GGUF imatrix as an ``imatrix.pt`` record (by HF parameter name, through the layout).

    The inverse of ``per_gguf``: each target's columns go back through its column permutation; targets that share
    a source (fused gate/up halves, a tied head) saw the same input and must agree. Tensors the layout does not map
    to a source are skipped (counted in ``unmapped``).
    """
    from .gguf_export import _import_llama_cpp

    gguf = _import_llama_cpp(Path(llama_cpp))[0]
    r = gguf.GGUFReader(str(path))
    gtype = r.fields["general.type"].contents() if "general.type" in r.fields else None
    if gtype != "imatrix":
        raise SystemExit(f"{path}: not a GGUF imatrix (general.type {gtype!r})")
    ten = {t.name: t for t in r.tensors}
    entries: dict[str, dict] = {}
    mapped = set()
    for g, t in sorted(layout["targets"].items()):
        p = t["src"]
        k = g if p is not None and f"{g}.in_sum2" in ten else fused_name(g) if p is not None else None
        if k is None or f"{k}.in_sum2" not in ten:
            continue
        c = np.asarray(ten[f"{k}.counts"].data, dtype=np.float64).reshape(-1)
        sm = np.asarray(ten[f"{k}.in_sum2"].data, dtype=np.float64).reshape(c.shape[0], -1)
        if t["colperm"] is not None:
            back = np.empty_like(sm)
            back[:, t["colperm"].long().numpy()] = sm
            sm = back
        e = {"sums": torch.from_numpy(sm), "counts": torch.from_numpy(np.rint(c).astype(np.int64))}
        mapped |= {f"{k}.in_sum2", f"{k}.counts"}
        if p in entries:
            o = entries[p]
            if o["sums"].shape != e["sums"].shape or not torch.equal(o["counts"], e["counts"]) or not torch.allclose(
                    o["sums"], e["sums"], rtol=1e-5, atol=0):
                raise SystemExit(f"{path}: {g} disagrees with another target of {p} (same input, different stats)")
            continue
        entries[p] = e
    if not entries:
        raise SystemExit(f"{path}: no tensor maps to this layout (another model's imatrix?)")

    def kv(k, default):
        return r.fields[k].contents() if k in r.fields else default

    return {"entries": entries, "datasets": list(kv("imatrix.datasets", [])),
            "chunk_size": int(kv("imatrix.chunk_size", 0)), "chunk_count": int(kv("imatrix.chunk_count", 0)),
            "path": str(path), "unmapped": len({k for k in ten if k.endswith(".in_sum2")} - mapped)}


def load_any(path: Path, layout: dict, llama_cpp: Path) -> dict:
    """``imatrix.pt`` (by HF name) or a llama.cpp GGUF imatrix (by GGUF name, mapped through the layout)."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"GGUF":
        return from_gguf(Path(path), layout, llama_cpp)
    if Path(path).suffix == ".dat":
        raise SystemExit(f"{path}: legacy imatrix .dat; convert it with llama-imatrix --in-file {path} -o X.gguf")
    return load(Path(path))


def combine(paths: list[Path], layout: dict, out_dir: Path, llama_cpp: Path, log=print) -> Path:
    """Sum several imatrices into ``out_dir`` (``imatrix.pt`` + ``imatrix.gguf``): sum(x^2) and counts add.

    The same as ``llama-imatrix --in-file A --in-file B`` without a prompt: a token-weighted mean of E[x^2]. Each
    input is ``imatrix.pt`` or a GGUF imatrix (e.g. an AtomicChat ``imatrix.dat`` in GGUF format, or a cache's
    ``imatrix.gguf``). The record keeps every input's file identity (``combined_from``).
    """
    from .runctl import file_id

    if len(paths) < 2:
        raise SystemExit("imatrix combine: needs at least two imatrices")
    recs = [load_any(Path(p), layout, llama_cpp) for p in paths]
    entries: dict[str, dict] = {}
    for r in recs:
        for n, e in r["entries"].items():
            if n not in entries:
                entries[n] = {"sums": e["sums"].double().clone(), "counts": e["counts"].long().clone()}
            elif entries[n]["sums"].shape != e["sums"].shape:
                raise SystemExit(f"imatrix combine: {n} is {tuple(e['sums'].shape)} in {r['path']}, "
                                 f"{tuple(entries[n]['sums'].shape)} before (different models?)")
            else:
                entries[n]["sums"] += e["sums"].double()
                entries[n]["counts"] += e["counts"].long()
    # the token share of each input, on the most-seen dense tensor (counts = the tokens that reached it)
    dense = [n for n in entries if entries[n]["counts"].numel() == 1 and all(n in r["entries"] for r in recs)]
    ref = max(dense, key=lambda n: int(entries[n]["counts"].sum())) if dense else None
    sources = []
    for r in recs:
        tok = int(r["entries"][ref]["counts"].sum()) if ref else None
        sources.append({"path": r["path"], "file": file_id(r["path"]), "entries": len(r["entries"]),
                        "tokens": tok, "chunk_size": r.get("chunk_size"), "chunk_count": r.get("chunk_count"),
                        "datasets": list(r.get("datasets") or [])})
        log(f"IMATRIX_COMBINE input {r['path']}: {len(r['entries'])} entries, {tok} tokens"
            + (f", {r['unmapped']} GGUF tensors not in this layout" if r.get("unmapped") else ""))
    only = {r["path"]: len(set(entries) - set(r["entries"])) for r in recs}
    for pth, k in only.items():
        if k:
            log(f"IMATRIX_COMBINE {pth} lacks {k} of {len(entries)} entries: those carry the other inputs only")
    sizes = {s["chunk_size"] for s in sources}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save(entries, layout, out_dir, datasets=[d for s in sources for d in s["datasets"]],
         chunk_size=sizes.pop() if len(sizes) == 1 else 0,  # 0 = mixed: per input in combined_from
         chunks=sum(int(s["chunk_count"] or 0) for s in sources), llama_cpp=llama_cpp,
         extra={"combined_from": sources})
    tot = sum(s["tokens"] or 0 for s in sources)
    log(f"IMATRIX_COMBINE {out_dir / 'imatrix.pt'}: {len(entries)} entries, token shares "
        + " / ".join(f"{(s['tokens'] or 0) / max(tot, 1):.0%}" for s in sources))
    return out_dir / "imatrix.pt"


def folded_candidates(layout: dict) -> tuple[dict[str, torch.Tensor | None], int | None]:
    """Weights a ternary student could fold, and the model's Hadamard block.

    2-D+ sources whose every GGUF target the runtime folds (omk_qad.ternary.foldable), with one GGUF column order;
    the block is the one ``prism.hadamard.block_size`` that divides all their input widths.
    """
    from .ternary import foldable, model_block

    out: dict[str, torch.Tensor | None] = {}
    for p, gs in layout["by_param"].items():
        shape = layout["params"][p]
        if len(shape) < 2 or shape[-1] % 256 or not all(foldable(g) for g in gs):
            continue
        perms = {None if layout["targets"][g]["colperm"] is None else tuple(layout["targets"][g]["colperm"].tolist())
                 for g in gs}
        if len(perms) == 1:
            perm = next(iter(perms))
            out[p] = None if perm is None else torch.tensor(perm)
    block = model_block(layout["params"][p][-1] for p in out) if out else None
    return out, block


def save_folded(fimat: dict, out_dir: Path, datasets: list[str], chunk_size: int, chunks: int) -> Path:
    """``imatrix.folded.pt``: the ternary students' statistic, with the basis it was computed in."""
    from .runctl import atomic_torch_save
    from .ternary import sign_basis_tag

    path = Path(out_dir) / "imatrix.folded.pt"
    atomic_torch_save({"entries": fimat, "datasets": datasets, "chunk_size": chunk_size, "chunk_count": chunks,
                       "basis": sign_basis_tag()}, path)
    return path
