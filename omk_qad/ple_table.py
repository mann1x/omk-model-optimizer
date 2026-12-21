# SPDX-License-Identifier: Apache-2.0
"""Qwen4's n-gram (PLE) row table outside the trainer's weights: frozen, on the host, or packed per-row ternary.

The table is 160M rows x 128 (20.5B weights, 41 GB as bf16): more than the rest of the model. Only the rows a
sequence hashes to are read, so it never has to be a dense tensor on the GPU, and it is no latent: a per-row ternary
PTQ of it alone costs +0.022 nats on the stock model (bm-926, 2026-12-16), and it is read only by the PLE block's key
and value projections. The trainer therefore replaces the ``nn.Embedding`` by one of two frozen modules (buffers, not
parameters, not in any state dict):

  FrozenRows    the checkpoint's values, wherever they are put (the teacher keeps them on the host: transformers
                looks rows up on the table's device and moves the result)
  TernaryRows   2-bit packed trits + one fp16 scale per row (5.1 GB + 0.3 GB for the real table): what the student
                sees, and what the runtime will serve

Row rule (``ternary_rows``): the exact optimum of ``min ||x - s t||^2`` over ``t in {-1,0,1}^n, s > 0`` per row, the
scale rounded to fp16 -- the rule measured in omnimergekit ``recipes/qwen4_35b_a3b_prune/ngram_table_quant.py``
(scheme ``tern``).

  python -m omk_qad.ple_table build --model DIR --out table.safetensors [--device cuda:0]
      streams the checkpoint's ``shard_N`` tensors (the model is not loaded); writes ``packed.<name>`` uint8
      [rows, dim / 4], ``scale.<name>`` fp16 [rows] per table and the relative error in the metadata
  python -m omk_qad.ple_table check --model DIR --table table.safetensors [--rows 200000]
      re-derives random rows from the checkpoint and compares
"""

import argparse
import json
import re
from pathlib import Path

import torch
from torch import nn

FORMAT = "omk_ple_ternary_v1"
TABLE_MODULE_SUFFIX = ".ple_embedding.ngram_embedding"
POLICIES = ("dense", "host", "tern")  # or the path of a built table file
_SHARD = re.compile(r"^(?P<base>.*\.ple_embedding\.ngram_embedding)\.shard_(?P<n>\d+)(?:\.weight)?$")


def ternary_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(trits int8 [n, d], scale fp16 [n]) of float rows ``x``: the exact per-row optimum (see the module docstring)."""
    x = x.float()
    a = x.abs()
    srt, _ = torch.sort(a, dim=1, descending=True)
    cs = torch.cumsum(srt, dim=1)
    k = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)
    best = torch.argmax(cs * cs / k, dim=1, keepdim=True)
    scale = (torch.gather(cs, 1, best) / (best + 1).to(x.dtype)).to(torch.float16)
    thr = torch.gather(srt, 1, best)
    trits = torch.where(a >= thr, torch.sign(x), torch.zeros_like(x)).to(torch.int8)
    return trits, scale[:, 0]


def pack(trits: torch.Tensor) -> torch.Tensor:
    """uint8 [n, d / 4]: four trits per byte, 2 bits each (0 -> 0, +1 -> 1, -1 -> 2), the first trit in the low bits."""
    n, d = trits.shape
    if d % 4:
        raise ValueError(f"row width {d} is not a multiple of 4")
    code = torch.where(trits < 0, torch.full_like(trits, 2), trits).to(torch.uint8).view(n, d // 4, 4)
    return code[..., 0] | (code[..., 1] << 2) | (code[..., 2] << 4) | (code[..., 3] << 6)


def _lut() -> torch.Tensor:
    """int8 [256, 4]: the four trits of every packed byte."""
    b = torch.arange(256, dtype=torch.int16)
    code = torch.stack([(b >> s) & 3 for s in (0, 2, 4, 6)], dim=1)
    return torch.where(code == 2, torch.full_like(code, -1), code).to(torch.int8)


def unpack(packed: torch.Tensor, lut: torch.Tensor | None = None) -> torch.Tensor:
    """int8 [..., 4 * bytes]: the inverse of :func:`pack`."""
    lut = _lut().to(packed.device) if lut is None else lut
    return lut[packed.long()].flatten(-2)


class FrozenRows(nn.Module):
    """The checkpoint's rows as a buffer: an ``nn.Embedding`` that is no parameter and in no state dict."""

    def __init__(self, weight: torch.Tensor):
        """Take ``weight`` [rows, dim] as it is (dtype and device)."""
        super().__init__()
        self.num_embeddings, self.embedding_dim = weight.shape
        self.register_buffer("rows", weight.detach(), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        """The table (transformers reads its device to place the lookup)."""
        return self.rows

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Rows of ``ids``."""
        return self.rows[ids]


class TernaryRows(nn.Module):
    """A row table served as per-row ternary: 2-bit packed trits and one fp16 scale per row, decoded at lookup."""

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16):
        """``packed`` uint8 [rows, dim / 4], ``scale`` fp16 [rows]; lookups return ``dtype``."""
        super().__init__()
        if packed.dtype != torch.uint8 or scale.dtype != torch.float16 or packed.shape[0] != scale.shape[0]:
            raise ValueError(f"packed {packed.dtype} {tuple(packed.shape)} / scale {scale.dtype} {tuple(scale.shape)}")
        self.num_embeddings, self.embedding_dim = packed.shape[0], packed.shape[1] * 4
        self.out_dtype = dtype
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("lut", _lut(), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        """The packed table (transformers reads its device to place the lookup); not the dense values."""
        return self.packed

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """De-quantized rows of ``ids`` [...] -> [..., dim]."""
        trits = self.lut[self.packed[ids].long()].flatten(-2)
        return (trits.to(torch.float32) * self.scale[ids].to(torch.float32).unsqueeze(-1)).to(self.out_dtype)

    def gguf_rows(self, fmt: str, chunk: int = 1 << 20) -> "torch.Tensor":
        """The table as GGUF ``PQ2_0`` / ``PTQ1_0`` bytes, uint8 [rows, block bytes]: one 128-wide group per row.

        Both formats hold one fp16 scale per 128 weights, so a 128-wide row is exactly one block: the same trits and
        the same scale, unfolded (no Hadamard basis; a row is looked up, never multiplied by an activation).
        """
        from .ternary import BLOCK_BYTES, G
        from .ternary import pack as gguf_pack

        if self.embedding_dim != G:
            raise SystemExit(f"a {self.embedding_dim}-wide table row is not one {G}-weight ternary block")
        out = torch.empty(self.num_embeddings, BLOCK_BYTES[fmt], dtype=torch.uint8)
        for i in range(0, self.num_embeddings, chunk):
            trits = self.lut[self.packed[i:i + chunk].long()].flatten(-2)
            out[i:i + chunk] = gguf_pack(fmt, trits, self.scale[i:i + chunk].float().unsqueeze(1)).cpu()
        return out

    @classmethod
    def from_dense(cls, weight: torch.Tensor, dtype: torch.dtype = torch.bfloat16, chunk: int = 1 << 20,
                   device: str | torch.device | None = None) -> tuple["TernaryRows", float]:
        """Ternarize ``weight`` [rows, dim] in chunks (on ``device``, default its own); also the relative error."""
        packed = torch.empty(weight.shape[0], weight.shape[1] // 4, dtype=torch.uint8)
        scale = torch.empty(weight.shape[0], dtype=torch.float16)
        err = ref = 0.0
        for i in range(0, weight.shape[0], chunk):
            x = weight[i:i + chunk].to(device or weight.device, torch.float32)
            trits, s = ternary_rows(x)
            packed[i:i + chunk], scale[i:i + chunk] = pack(trits).cpu(), s.cpu()
            err += float(((trits.float() * s.float().unsqueeze(1) - x) ** 2).sum())
            ref += float((x ** 2).sum())
        return cls(packed, scale, dtype), (err / ref) ** 0.5 if ref else 0.0


class Q2Rows(nn.Module):
    """A row table served as GGML ``Q2_0`` (omk_qad.ple_q2_0): the file's exact block bytes, decoded at lookup.

    bm-926 (owner 2026-12-21 14:53 "use q2_0"): the frozen n-gram is held during training at EXACTLY the table the
    export ships, so the bytes are kept as they are (uint8 [rows, 36] = two ``block_q2_0`` per 128-wide row) and a
    lookup applies ``dequantize_row_q2_0``: value = (code - 1) x d, d the block's fp16 scale. The export writes the
    same bytes back (type 42), so served = trained by construction.
    """

    BLOCK = 18  # fp16 d + 16 bytes of 2-bit codes, 64 values

    def __init__(self, raw: torch.Tensor, dim: int, dtype: torch.dtype = torch.bfloat16):
        """``raw`` uint8 [rows, dim / 64 * 18]; lookups return ``dtype``."""
        super().__init__()
        nb = dim // 64
        if raw.dtype != torch.uint8 or raw.dim() != 2 or dim % 64 or raw.shape[1] != nb * self.BLOCK:
            raise ValueError(f"Q2_0 rows: raw {raw.dtype} {tuple(raw.shape)} for dim {dim}")
        self.num_embeddings, self.embedding_dim, self.nb = raw.shape[0], dim, nb
        self.out_dtype = dtype
        self.register_buffer("raw", raw, persistent=False)
        self.register_buffer("shifts", torch.tensor([0, 2, 4, 6], dtype=torch.uint8), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        """The raw table (transformers reads its device to place the lookup); not the dense values."""
        return self.raw

    def decode(self, raw: torch.Tensor) -> torch.Tensor:
        """float32 [..., dim] of rows' bytes [..., nb * 18] (``dequantize_row_q2_0``)."""
        b = raw.reshape(*raw.shape[:-1], self.nb, self.BLOCK)
        d = b[..., :2].contiguous().view(torch.float16).to(torch.float32)  # [..., nb, 1]
        codes = (b[..., 2:].unsqueeze(-1) >> self.shifts) & 3  # [..., nb, 16, 4]: value j in bits 2*(j%4) of byte j/4
        vals = (codes.reshape(*b.shape[:-1], 64).to(torch.float32) - 1.0) * d
        return vals.reshape(*raw.shape[:-1], self.embedding_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """De-quantized rows of ``ids`` [...] -> [..., dim]."""
        return self.decode(self.raw[ids]).to(self.out_dtype)


class IQ4NLRows(Q2Rows):
    """A row table served as GGML ``IQ4_NL`` (type 20): the file's exact block bytes, decoded at lookup.

    bm-926 (owner 2026-12-21 21:55 "eval at step400 run6 also with n-gram at quality level iq4_nl"): the IQ4_NL table
    sliced from the IQ2_M donor GGUF (``ple_iq4_nl.from_IQ2_M.raw``), held like :class:`Q2Rows`. A 32-wide block is
    fp16 d + 16 bytes of 4-bit indices into ``kvalues_iq4nl``; values 0..15 are the low nibbles, 16..31 the high.
    """

    BLOCK = 18  # fp16 d + 16 bytes of 4-bit codes, 32 values
    QK = 32
    KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

    def __init__(self, raw: torch.Tensor, dim: int, dtype: torch.dtype = torch.bfloat16):
        """``raw`` uint8 [rows, dim / 32 * 18]; lookups return ``dtype``."""
        nn.Module.__init__(self)
        nb = dim // self.QK
        if raw.dtype != torch.uint8 or raw.dim() != 2 or dim % self.QK or raw.shape[1] != nb * self.BLOCK:
            raise ValueError(f"IQ4_NL rows: raw {raw.dtype} {tuple(raw.shape)} for dim {dim}")
        self.num_embeddings, self.embedding_dim, self.nb = raw.shape[0], dim, nb
        self.out_dtype = dtype
        self.register_buffer("raw", raw, persistent=False)
        self.register_buffer("kv", torch.tensor(self.KVALUES, dtype=torch.float32), persistent=False)

    def decode(self, raw: torch.Tensor) -> torch.Tensor:
        """float32 [..., dim] of rows' bytes [..., nb * 18] (``dequantize_row_iq4_nl``)."""
        b = raw.reshape(*raw.shape[:-1], self.nb, self.BLOCK)
        d = b[..., :2].contiguous().view(torch.float16).to(torch.float32)  # [..., nb, 1]
        qs = b[..., 2:].long()
        idx = torch.cat([qs & 15, qs >> 4], dim=-1)  # [..., nb, 32]
        vals = self.kv.to(raw.device)[idx] * d
        return vals.reshape(*raw.shape[:-1], self.embedding_dim)


def read_q2_table(path: str | Path) -> tuple[torch.Tensor, dict]:
    """(raw uint8 [rows, row_bytes], metadata) of an ``omk_qad.ple_q2_0 build`` file (``.raw`` + ``.raw.json``)."""
    import numpy as np

    p = Path(path)
    meta = json.loads(Path(str(p) + ".json").read_text())
    if meta.get("format") != "omk_ple_q2_0_v1":
        raise SystemExit(f"{p}: not an omk_ple_q2_0_v1 table (format {meta.get('format')!r})")
    rows, rb = int(meta["rows"]), int(meta["row_bytes"])
    if p.stat().st_size != rows * rb:
        raise SystemExit(f"{p}: {p.stat().st_size} bytes, the metadata says {rows} x {rb}")
    raw = torch.from_numpy(np.fromfile(p, dtype=np.uint8).reshape(rows, rb))
    return raw, meta


def read_row_table(path: str | Path) -> tuple[torch.Tensor, dict, str]:
    """(raw uint8 [rows, row_bytes], metadata, "q2_0" | "iq4_nl") of a ``.raw`` n-gram table + its ``.raw.json``."""
    import numpy as np

    p = Path(path)
    meta = json.loads(Path(str(p) + ".json").read_text())
    if meta.get("format") == "omk_ple_q2_0_v1":
        raw, meta = read_q2_table(p)
        return raw, meta, "q2_0"
    if int(meta.get("type", -1)) == 20:  # IQ4_NL slice of a donor GGUF (dims [dim, rows], 18 bytes per 32 values)
        dim, rows = (int(x) for x in meta["dims"])
        rb = dim // IQ4NLRows.QK * IQ4NLRows.BLOCK
        if p.stat().st_size != rows * rb or int(meta.get("bytes", rows * rb)) != rows * rb:
            raise SystemExit(f"{p}: {p.stat().st_size} bytes, IQ4_NL {rows} x {rb} expected")
        meta = {**meta, "rows": rows, "row_bytes": rb}
        return torch.from_numpy(np.fromfile(p, dtype=np.uint8).reshape(rows, rb)), meta, "iq4_nl"
    raise SystemExit(f"{p}: unknown .raw table (format {meta.get('format')!r}, type {meta.get('type')!r})")


def table_modules(model: nn.Module) -> dict[str, tuple[nn.Module, str]]:
    """{module path: (parent module, attribute)} of every n-gram table of ``model`` (none for other models)."""
    mods = dict(model.named_modules())
    return {n: (mods[n.rsplit(".", 1)[0]], n.rsplit(".", 1)[1]) for n in mods if n.endswith(TABLE_MODULE_SUFFIX)}


def param_shapes(model: nn.Module) -> dict[str, list[int]]:
    """{parameter name: shape} as the checkpoint has them: a replaced table still counts, under its ``.weight`` name.

    What a layout's ``params`` is compared with: the layout describes the checkpoint, table included.
    """
    out = {n: list(p.shape) for n, p in model.named_parameters()}
    for name, (parent, attr) in table_modules(model).items():
        mod = getattr(parent, attr)
        if isinstance(mod, (FrozenRows, TernaryRows, Q2Rows)):
            out[name + ".weight"] = [mod.num_embeddings, mod.embedding_dim]
    return out


def trainable_tables(model: nn.Module) -> list[str]:
    """Tables still held as an ``nn.Embedding`` parameter (a student must have none: it would train 20B weights)."""
    held = (FrozenRows, TernaryRows, Q2Rows)
    return [n for n, (p, a) in table_modules(model).items() if not isinstance(getattr(p, a), held)]


def read_table_file(path: str | Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict]:
    """({table module path: (packed, scale)}, metadata) of a file written by ``build``."""
    from safetensors import safe_open

    out = {}
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise SystemExit(f"{path}: not a {FORMAT} file (format {meta.get('format')!r})")
        for key in f.keys():  # noqa: SIM118 (safe_open handle, not a dict)
            if key.startswith("packed."):
                name = key[len("packed."):]
                out[name] = (f.get_tensor(key), f.get_tensor("scale." + name))
    return out, meta


def install(model: nn.Module, policy: str, dtype: torch.dtype, log=print) -> dict:
    """Replace every n-gram table of ``model`` (still on the host) per ``policy``; returns what was done.

    ``dense``: untouched. ``host``: :class:`FrozenRows` of the loaded values. ``tern``: :class:`TernaryRows`
    ternarized here. A file path: :class:`TernaryRows` from a ``build`` file (rows and width must match).
    """
    tables = table_modules(model)
    if not tables or policy == "dense":
        return {}
    q2 = policy not in POLICIES and str(policy).endswith(".raw")
    if q2:
        q2_raw, q2_meta, q2_kind = read_row_table(policy)
        from_file = None
    else:
        from_file = None if policy in POLICIES else read_table_file(policy)[0]
    done = {}
    for name, (parent, attr) in tables.items():
        emb = getattr(parent, attr)
        weight = emb.weight.detach()
        if policy == "host":
            new, info = FrozenRows(weight), {"policy": "host"}
        elif q2:
            if len(tables) != 1 or (q2_meta.get("table") and q2_meta["table"] != name):
                raise SystemExit(f"{policy}: holds table {q2_meta.get('table')!r}, the model has {sorted(tables)}")
            new = (IQ4NLRows if q2_kind == "iq4_nl" else Q2Rows)(q2_raw, weight.shape[1], dtype)
            if new.num_embeddings != weight.shape[0]:
                raise SystemExit(f"{policy}: {new.num_embeddings} rows, the model's table has {weight.shape[0]}")
            info = {"policy": q2_kind, "file": str(policy), "sha256": q2_meta.get("sha256")}
        elif from_file is None:
            new, rel = TernaryRows.from_dense(weight, dtype)
            info = {"policy": "tern", "rel_err": round(rel, 6)}
        else:
            if name not in from_file:
                raise SystemExit(f"{policy}: no table {name} (it has {sorted(from_file)})")
            packed, scale = from_file[name]
            if (packed.shape[0], packed.shape[1] * 4) != tuple(weight.shape):
                raise SystemExit(f"{policy}: {name} is {packed.shape[0]} x {packed.shape[1] * 4}, the model's table "
                                 f"is {tuple(weight.shape)}")
            new, info = TernaryRows(packed, scale, dtype), {"policy": "file", "file": str(policy)}
        setattr(parent, attr, new)
        del emb, weight
        done[name] = {"rows": new.num_embeddings, "dim": new.embedding_dim, **info}
        log(f"PLE_TABLE {name}: {done[name]}")
    return done


def to_device(model: nn.Module, device: str | torch.device) -> nn.Module:
    """``model.to(device)`` that leaves a frozen table (:class:`FrozenRows`, :class:`TernaryRows`) on the host.

    The table is system-RAM data: a lookup reads a few rows per token there and the model moves the result (the
    vendor's own ``ngram_embedding(ids.to(table device)).to(ids.device)``). On the GPU the packed ternary table of
    the pruned 27B would hold 5 GiB a 16,384-token training step needs (bm-926, owner 2026-12-16).
    """
    held = {n: (p, a, getattr(p, a)) for n, (p, a) in table_modules(model).items()
            if isinstance(getattr(p, a), (FrozenRows, TernaryRows, Q2Rows))}
    for parent, attr, _ in held.values():
        setattr(parent, attr, nn.Identity())
    model.to(device)
    for parent, attr, mod in held.values():
        setattr(parent, attr, mod)
    return model


def checkpoint_shards(model_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """{table module path (text-model name): [(checkpoint key, file)] in shard order} from the checkpoint index."""
    from .recovery import checkpoint_keys

    found: dict[str, dict[int, tuple[str, str]]] = {}
    for key, fname in checkpoint_keys(Path(model_dir)).items():
        m = _SHARD.match(key)
        if m:
            found.setdefault(m["base"].replace("model.language_model.", "model.", 1), {})[int(m["n"])] = (key, fname)
    out = {}
    for name, shards in found.items():
        if sorted(shards) != list(range(len(shards))):
            raise SystemExit(f"{model_dir}: {name} has shards {sorted(shards)[:5]}..., not 0..{len(shards) - 1}")
        out[name] = [shards[i] for i in range(len(shards))]
    return out


def build(model_dir: Path, out: Path, device: str = "cpu", log=print) -> dict:
    """Ternarize every table of the checkpoint shard by shard and write the table file."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors, meta = {}, {"format": FORMAT, "source": str(model_dir), "rule": "exact per-row ternary, fp16 scale"}
    tables = checkpoint_shards(model_dir)
    if not tables:
        raise SystemExit(f"{model_dir}: no ngram_embedding.shard_N tensors in the checkpoint")
    for name, shards in tables.items():
        packed, scale, err, ref = [], [], 0.0, 0.0
        for i, (key, fname) in enumerate(shards):
            with safe_open(str(Path(model_dir) / fname), "pt") as f:
                x = f.get_tensor(key).to(device, torch.float32)
            trits, s = ternary_rows(x)
            packed.append(pack(trits).cpu())
            scale.append(s.cpu())
            err += float(((trits.float() * s.float().unsqueeze(1) - x) ** 2).sum())
            ref += float((x ** 2).sum())
            if i % 16 == 0 or i == len(shards) - 1:
                log(f"PLE_BUILD {name} shard {i + 1}/{len(shards)} rows {sum(p.shape[0] for p in packed)}")
        tensors["packed." + name], tensors["scale." + name] = torch.cat(packed), torch.cat(scale)
        meta["tables"] = json.dumps({**json.loads(meta.get("tables", "{}")), name: {
            "rows": tensors["packed." + name].shape[0], "dim": tensors["packed." + name].shape[1] * 4,
            "shards": len(shards), "rel_err": round((err / ref) ** 0.5, 6) if ref else 0.0}})
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    save_file(tensors, str(part), metadata=meta)
    part.replace(out)
    return json.loads(meta["tables"])


def check(model_dir: Path, table: Path, rows: int = 200000, seed: int = 0) -> dict:
    """Random rows of every shard, ternarized afresh, against the file; returns mismatching rows per table."""
    from safetensors import safe_open

    stored, _ = read_table_file(table)
    gen, out = torch.Generator().manual_seed(seed), {}
    for name, shards in checkpoint_shards(model_dir).items():
        packed, scale = stored[name]
        base = bad = seen = 0
        for key, fname in shards:
            with safe_open(str(Path(model_dir) / fname), "pt") as f:
                x = f.get_tensor(key)
            pick = torch.randint(0, x.shape[0], (max(1, rows // len(shards)),), generator=gen)
            trits, s = ternary_rows(x[pick].float())
            same = (pack(trits) == packed[base + pick]).all(dim=1) & (s == scale[base + pick])
            bad, seen, base = bad + int((~same).sum()), seen + len(pick), base + x.shape[0]
        if base != packed.shape[0]:
            raise SystemExit(f"{table}: {name} has {packed.shape[0]} rows, the checkpoint {base}")
        out[name] = {"rows_checked": seen, "mismatch": bad}
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--device", default="cpu")
    c = sub.add_parser("check")
    c.add_argument("--model", type=Path, required=True)
    c.add_argument("--table", type=Path, required=True)
    c.add_argument("--rows", type=int, default=200000)
    a = ap.parse_args()
    if a.cmd == "build":
        print("PLE_BUILD_DONE", json.dumps(build(a.model, a.out, a.device)))
    else:
        res = check(a.model, a.table, a.rows)
        print("PLE_CHECK", json.dumps(res))
        if any(v["mismatch"] for v in res.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
