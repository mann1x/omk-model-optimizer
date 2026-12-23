# SPDX-License-Identifier: Apache-2.0
"""Trained latents -> GGUF at the layout's plan, encoded with the encoders training served.

llama.cpp's converter runs in-process on the model's CURRENT tensors (no checkpoint is written in between),
so its renames, splits and head permutations stay its own. Each GGUF tensor it emits is then:

  * float in the plan  -> written as the converter produced it (norms, router, conv, ...);
  * quantized, layout "direct" -> first PROVEN to be the latent rows/columns the trainer encoded
    (bitwise), then encoded with the same codec (ModelOpt for IQ1/IQ2/Q8_0, libggml otherwise);
  * quantized, layout unsupported -> encoded from the converter's values (export-only) and reported.

Finally the GGUF is re-read and every quantized tensor is decoded with gguf-py's reference decoders and
compared with the decode computed here, and every type is checked against the plan.
"""

import hashlib
import itertools
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from .fakequant import FLOAT_TYPES, TERNARY_TYPES, Codec
from .gguf_export import _import_llama_cpp, converter_model_dir, vendor_hparams
from .imatrix import mean_sq
from .ktq3_codec import FILE_TYPE_TBD as _KTQ3_FILE_TYPE

log = logging.getLogger("omk_qad.qad_export")


def _encode_rows(codec, qtype: str, x: torch.Tensor, eids: torch.Tensor, msq: torch.Tensor | None,
                 colperm: torch.Tensor | None, device):
    """Encode ``x`` [rows, cols] per run of equal expert id with that expert's importance (as training did)."""
    from .imatrix import importance_for

    cut = [0, *(torch.nonzero(eids[1:] != eids[:-1]).flatten() + 1).tolist(), len(eids)]
    raws, decs = [], []
    for a, b in itertools.pairwise(cut):
        imp = None
        if msq is not None:
            m = msq[int(eids[a]) if msq.shape[0] > 1 else 0]
            imp = importance_for(qtype, m[colperm] if colperm is not None else m)
        payload = codec.encode(qtype, x[a:b].to(device), imp)
        raws.append(codec.to_bytes(qtype, payload, b - a))
        decs.append(codec.decode(qtype, payload, b - a, x.shape[1], "cpu").numpy())
    return np.concatenate(raws), np.concatenate(decs)


def _ternary_tensor(name, t, x, how, folded, codec, layout, imatrix_folded):
    """GGUF bytes and folded-basis values of one ternary target.

    Trained (direct mapping onto a folded latent): the latent's own payloads, i.e. exactly what training served
    (re-folding the converter's values would round in fp32 and could flip a trit at the top-K threshold).
    Export-only: fold the converter's values with the model's basis and ternarize them here.
    """
    from .imatrix import importance_for, mean_sq
    from .ternary import HadamardBasis, gdn_src

    if t["mapping"] == "direct" and t["src"] in folded:
        lat = folded[t["src"]]
        # KTQ3_0 v2 (bm-934): the r15s16 grid serve's own codes, D and k (a grid latent keeps no payload cache)
        chunks = lat.grid_payloads()[name] if t["type"] == "KTQ3_0" else lat.payloads()[name]
        sizes = [rows.stop - rows.start if isinstance(rows, slice) else len(rows)
                 for seg in lat.segments if seg.gguf == name for rows, _, _ in seg.chunks]
        raw = np.concatenate([codec.to_bytes(t["type"], c, n) for c, n in zip(chunks, sizes, strict=True)])
        dec = np.concatenate([codec.decode(t["type"], c, n, lat.cols, "cpu").numpy()
                              for c, n in zip(chunks, sizes, strict=True)])
        return raw, dec
    cols = x.shape[-1]
    src = gdn_src(layout, name)  # a gdn_v_grouped ssm_out folds its input columns in the grouped order
    y = HadamardBasis(cols, block=layout["hadamard_block"]).fold(x if src is None else x[:, src])
    entries = (imatrix_folded or {}).get("entries", {})
    m = mean_sq(entries[t["src"]])[0] if t["src"] in entries and entries[t["src"]]["sums"].shape[0] == 1 else None
    payload = codec.encode(t["type"], y, importance_for(t["type"], m))
    return codec.to_bytes(t["type"], payload, y.shape[0]), codec.decode(t["type"], payload, y.shape[0], cols,
                                                                          "cpu").numpy()


SAMPLE_STRIDE = 64  # verify decodes every 64th row of a quantized tensor (its bytes are checked in full)


def _sample_rows(n: int) -> np.ndarray:
    return np.arange(0, n, SAMPLE_STRIDE)


def _quant_sha(raw: np.ndarray, decoded) -> tuple[str, str]:
    """(sha256 of the packed bytes, sha256 of the decoded float32 values of the sampled rows) of a quantized tensor."""
    r = np.asarray(raw)
    r = r.reshape(-1, r.shape[-1])
    d = np.asarray(decoded, dtype=np.float32)
    d = d.reshape(r.shape[0], -1)
    return (hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest(),
            hashlib.sha256(np.ascontiguousarray(d[_sample_rows(d.shape[0])]).tobytes()).hexdigest())


def _float_sha(data: np.ndarray, planned: str) -> str:
    """sha256 of a float tensor's values as the verify reads them back (gguf-py dequantizes to float32)."""
    if planned == "BF16" and data.dtype == np.uint16:  # raw bf16 bits
        data = (data.astype(np.uint32) << 16).view(np.float32)
    return hashlib.sha256(np.ascontiguousarray(np.asarray(data).astype(np.float32)).tobytes()).hexdigest()


def _exact_float(name: str, planned: str, conv: np.ndarray, src: dict) -> np.ndarray:
    """The seed file's values of ``name`` in the planned float type, exactly (refused when it cannot be exact).

    ``conv`` (what the converter rebuilt from the bit-identical parameter) must agree with the file to float
    round-off, else the seed mapping is wrong and the export stops.
    """
    from .delta_seed import gguf_float

    ref = gguf_float(src["path"], src["info"]).numpy()  # float32, exact for F32 / F16 / BF16 sources
    if list(ref.shape) != list(conv.shape):
        raise SystemExit(f"EXPORT_FP_EXACT_FAIL {name}: file shape {list(ref.shape)} != converter {list(conv.shape)}")
    c = np.asarray(conv, dtype=np.float32)
    if not np.allclose(c, ref, rtol=1e-6, atol=0):
        raise SystemExit(f"EXPORT_FP_EXACT_FAIL {name}: the converter's value is not the file's up to round-off "
                         f"(max |diff| {float(np.abs(c - ref).max()):.3g}): the seed mapping is wrong")
    if planned == "F32":
        return ref
    out = ref.astype(np.float16) if planned == "F16" else None
    if out is None or not np.array_equal(out.astype(np.float32), ref):
        raise SystemExit(f"EXPORT_FP_EXACT_FAIL {name}: the file's values are not exact in the planned {planned}")
    return out


def _prism_kv(writer, targets: dict, block: int, gdn_v_grouped: bool = False) -> dict:
    """``prism.hadamard.*`` metadata of the ternary targets, exactly as the runtime loader reads it (0588)."""
    from .ternary import seeded_signs

    tern = sorted(g for g, t in targets.items() if t["type"] in TERNARY_TYPES)
    tied = "token_embd.weight" in tern and "output.weight" not in targets
    weights = [g for g in tern if g != "token_embd.weight"]
    inverse = ["token_embd.weight"] if "token_embd.weight" in tern else []
    if not weights:  # the loader refuses an empty list, and token_embd is never a weight_names entry
        raise SystemExit("prism.hadamard needs at least one folded matmul weight besides token_embd")
    widths = sorted({targets[g]["shape"][-1] for g in tern})
    signs = [int(v) for w in widths for v in seeded_signs(w).tolist()]
    kv = {"version": 2 if tied else 1, "tied_output": tied, "block_size": block, "weight_names": weights,
          "inverse_weight_names": inverse, "sign_widths": widths}
    writer.add_uint32("prism.hadamard.version", kv["version"])
    writer.add_bool("prism.hadamard.tied_output", tied)
    writer.add_uint32("prism.hadamard.block_size", block)
    writer.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
    writer.add_string("prism.hadamard.axis", "input-last-dimension")
    writer.add_string("prism.hadamard.sign_mode", "explicit")
    writer.add_array("prism.hadamard.weight_names", weights)
    if inverse:
        writer.add_array("prism.hadamard.inverse_weight_names", inverse)
    writer.add_array("prism.hadamard.sign_widths", widths)
    writer.add_array("prism.hadamard.sign_values", signs)
    if gdn_v_grouped:  # ssm_out folded in the V-head-grouped column order (the runtime permutes the activation)
        writer.add_bool("prism.hadamard.gdn_v_grouped", True)
    kv["gdn_v_grouped"] = gdn_v_grouped
    return kv


# general.file_type of PrismML's ternary GGUFs = LlamaFileType.MOSTLY_* in opencoti's gguf-py (c14r28
# constants.py:5129-5131) and what Ternary-Bonsai-2-27B-{PQ2_0,PTQ1_0}.gguf carry (141 / 143; verified 2026-12-11).
# Used only when the converter's gguf-py lacks the member; a gguf-py that knows the types wins (bm-905).
TERNARY_FILE_TYPES = {"PQ2_0": 141, "PTQ1_0": 143}
# bm-934 KTQ3_0: PROVISIONAL id (opencoti op-476: "use 151 provisionally"), TBD until the opencoti integration
TERNARY_FILE_TYPES["KTQ3_0"] = _KTQ3_FILE_TYPE


def stamp_file_type(conv, gguf, ftype: str) -> int:
    """Make ``conv`` write ``general.file_type`` = the layout's ftype (e.g. IQ2_M), not ALL_F32 (0).

    The converter runs in ALL_F32 mode (omk_qad supplies every tensor's quantized bytes itself), so it labels
    the file F32; ollama/xollama show that label as the model's quantization (bm-892 IQ2: "F32"). Stamped when
    the header is written, after the converter set its own value. Returns the id written.
    """
    member = gguf.LlamaFileType.__members__.get(f"MOSTLY_{ftype.upper()}")
    if member is None and ftype.upper() in TERNARY_FILE_TYPES:  # b12386's gguf-py predates the Bonsai types
        member = TERNARY_FILE_TYPES[ftype.upper()]
    if member is None:
        raise SystemExit(f"layout ftype {ftype!r} has no llama.cpp LlamaFileType.MOSTLY_{ftype.upper()}")
    writer = conv.gguf_writer
    real = writer.write_header_to_file

    def write_header_to_file(*args, **kwargs):
        writer.kv_data[0][gguf.Keys.General.FILE_TYPE] = gguf.GGUFValue(int(member), gguf.GGUFValueType.UINT32)
        return real(*args, **kwargs)

    writer.write_header_to_file = write_header_to_file
    return int(member)


def stamp_imatrix_kv(writer, imatrix: dict | None, gguf) -> dict | None:
    """The ``quantize.imatrix.*`` KVs llama-quantize writes, from the imatrix this export encodes with (bm-903).

    file = the imatrix file's name, dataset = the name of its first dataset, entries_count = the entries in the file as
    llama-quantize counts them (a GGUF imatrix: distinct tensor names under the .in_sum2/.counts/.in_sum suffixes),
    chunks_count = its chunk count. Returns the values written (None without an imatrix).
    """
    if not imatrix:
        return None
    p = Path(str(imatrix.get("path", "")))
    datasets, chunks, entries = list(imatrix.get("datasets") or []), imatrix.get("chunk_count"), None
    if p.suffix == ".gguf" and p.is_file():
        r = gguf.GGUFReader(str(p))
        names = {t.name.rsplit(".", 1)[0] for t in r.tensors
                 if t.name.rsplit(".", 1)[-1] in ("in_sum2", "counts", "in_sum")}
        entries = len(names)
        f = r.fields.get("imatrix.datasets")
        if f is not None and not datasets:
            datasets = [bytes(f.parts[i]).decode() for i in f.data]
        f = r.fields.get("imatrix.chunk_count")
        if f is not None and chunks is None:
            chunks = int(f.parts[f.data[0]][0])
    if entries is None:
        entries = len(imatrix.get("entries") or {})
    kv = {"file": p.name, "dataset": Path(datasets[0]).name if datasets else "", "entries_count": int(entries),
          "chunks_count": int(chunks or 0)}
    writer.add_string("quantize.imatrix.file", kv["file"])
    if kv["dataset"]:
        writer.add_string("quantize.imatrix.dataset", kv["dataset"])
    writer.add_uint32("quantize.imatrix.entries_count", kv["entries_count"])
    if kv["chunks_count"]:
        writer.add_uint32("quantize.imatrix.chunks_count", kv["chunks_count"])
    return kv


PLE_GGUF_NAME = "per_layer_token_embd.weight"


def _add_ple_table(model, targets: dict, real_add, codec, gguf, report: dict) -> dict[str, tuple[str, str]]:
    """Write Qwen4's n-gram table (a :class:`omk_qad.ple_table.TernaryRows`) as one ternary tensor, unfolded.

    Its type is the layout's ternary type (PTQ1_0 when the layout has none or more than one). Returns
    ``{gguf name: (type, sha256 of the bytes)}`` for the read-back check; ``{}`` for a model without such a table.
    """
    from .ple_table import FrozenRows, IQ4NLRows, Q2Rows, TernaryRows, table_modules
    from .ternary import register_gguf_types

    tables = {n: getattr(p, a) for n, (p, a) in table_modules(model).items()}
    tables = {n: m for n, m in tables.items() if isinstance(m, (FrozenRows, TernaryRows, Q2Rows))}
    if not tables:
        return {}
    if len(tables) == 1 and isinstance(next(iter(tables.values())), Q2Rows):
        # bm-926: the Q2_0 (or IQ4_NL) table the student was trained with, written back byte for byte
        (src, table), = tables.items()
        qt = "IQ4_NL" if isinstance(table, IQ4NLRows) else "Q2_0"
        register_gguf_types(gguf)
        raw = table.raw.cpu().numpy()
        real_add(PLE_GGUF_NAME, raw, raw_dtype=codec.qtype(qt))
        report["tensors"][PLE_GGUF_NAME] = {"type": qt, "how": "ple-table", "src": src + ".weight",
                                            "folded": False}
        report["ple_table"] = {"type": qt, "rows": int(raw.shape[0]), "bytes": int(raw.nbytes)}
        return {PLE_GGUF_NAME: (qt, hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest())}
    if len(tables) > 1 or not all(isinstance(m, TernaryRows) for m in tables.values()):
        raise SystemExit(f"export: {sorted(tables)} must be one per-row ternary table (--ple-table tern or a file); "
                         "a dense host table or several tables have no GGUF form here")
    (src, table), = tables.items()
    kinds = {t["type"] for t in targets.values() if t["type"] in TERNARY_TYPES}
    fmt = kinds.pop() if len(kinds) == 1 else "PTQ1_0"
    register_gguf_types(gguf)
    raw = table.gguf_rows(fmt).numpy()
    real_add(PLE_GGUF_NAME, raw, raw_dtype=codec.qtype(fmt))
    report["tensors"][PLE_GGUF_NAME] = {"type": fmt, "how": "ple-table", "src": src + ".weight", "folded": False}
    report["ple_table"] = {"type": fmt, "rows": int(raw.shape[0]), "bytes": int(raw.nbytes)}
    return {PLE_GGUF_NAME: (fmt, hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest())}


def converter_names(base_cls, model_dir: Path, gguf, no_mtp: bool) -> set[str]:
    """GGUF tensor names llama.cpp's converter writes for the checkpoint on disk (lazy mode: names, no data)."""
    import os

    class NamesOnly(base_cls):  # type: ignore[misc, valid-type]
        # bm-903: keep llama.cpp >= b12386's qwen35 shared-input merges (attn_qkv_gate = attn_qkv|attn_gate,
        # ssm_beta_alpha = ssm_beta|ssm_alpha) SPLIT: a merged target has two source tensors, which the layout
        # cannot map (it left 4.05B linear-attention params untrained). Rows quantize independently, so split and
        # merged are the same bytes; the split names are what older loaders read and b12386 still loads.
        _SHARED_INPUT_MERGES = ()
        model_arch = base_cls.model_arch

    NamesOnly.no_mtp = no_mtp
    conv = NamesOnly(model_dir, gguf.LlamaFileType.ALL_F32, Path(os.devnull), eager=False)
    names: set[str] = set()
    conv.gguf_writer.add_tensor = lambda name, *args, **kwargs: names.add(name)
    conv.prepare_tensors()
    return names


def export_gguf(model: torch.nn.Module, layout: dict, out: Path, llama_cpp: Path | None = None,
                device: str | torch.device = "cpu", imatrix: dict | None = None, latents: dict | None = None,
                imatrix_folded: dict | None = None, file_type: str | None = None,
                exact_fp: dict | None = None) -> dict:
    """Write ``model``'s current weights as a GGUF at ``layout``'s plan; returns the export report.

    ``exact_fp`` ({GGUF name: {"path", "info"}}, omk_qad.train.exact_fp_sources): float tensors whose parameter is
    bit-identical to the value it was seeded with from a GGUF are written with that file's exact values, never
    rebuilt through the converter's transforms (``-exp(A_log)`` loses the last bit of ``ssm_a``; bm-905). Every float
    tensor is verified after writing, like the quantized ones.

    ``imatrix`` (omk_qad.imatrix.load record: entries by HF name + metadata) weights the encoders exactly as in
    training, and is saved next to the GGUF in llama.cpp's format (``<stem>.imatrix.gguf``). Built and verified
    under ``<stem>.partial.gguf``; ``out`` appears only when every tensor verified (``runctl.publish_verified``).
    """
    from .runctl import publish_verified

    return publish_verified(Path(out), lambda part: _export_gguf(model, layout, part, llama_cpp, device, imatrix,
                                                                 latents, imatrix_folded, file_type, exact_fp),
                            sidecars=(".imatrix.gguf", ".imatrix.pt"))


def _export_gguf(model: torch.nn.Module, layout: dict, out: Path, llama_cpp: Path | None = None,
                 device: str | torch.device = "cpu", imatrix: dict | None = None, latents: dict | None = None,
                 imatrix_folded: dict | None = None, file_type: str | None = None,
                 exact_fp: dict | None = None) -> dict:
    t0 = time.time()
    llama_cpp = Path(llama_cpp or layout["llama_cpp"])
    gguf, get_model_architecture, get_model_class, text_type = _import_llama_cpp(llama_cpp)
    from gguf.lazy import LazyBase

    codec = Codec(llama_cpp)
    ternary = any(t["type"] in TERNARY_TYPES for t in layout["targets"].values())
    if ternary:
        from .ternary import register_gguf_types

        register_gguf_types(gguf)
    folded = {n: lat for n, lat in (latents or {}).items() if lat.basis is not None}
    model_dir = Path(layout["model_dir"])
    # The family floor is enforced at export too, so a layout built before the rule (or by hand) cannot ship
    # Gemma-4 attention at 2-3 bits; a plan made with --allow-low-attention carries its permission.
    from .layout import low_bit_violations

    low_bit_violations(layout, allow=bool(layout.get("allow_low_bits")))
    hparams = json.loads((model_dir / "config.json").read_text())
    base_cls = get_model_class(get_model_architecture(hparams, text_type))
    from .ple_table import param_shapes

    named = dict(model.named_parameters())
    if param_shapes(model) != layout["params"]:
        raise SystemExit("model parameters do not match the layout's (names or shapes)")
    # Persistent buffers the checkpoint stores are model weights too (Gemma 4's per-layer ``layer_scalar`` ->
    # blk.<n>.layer_output_scale): the converter writes them from a checkpoint, so the export must as well.
    # named_parameters() alone dropped them, and llama.cpp loads that tensor as optional: the bm-892 IQ2 GGUF
    # ran every layer unscaled and generated garbage while every written tensor verified.
    from .recovery import checkpoint_keys

    ck_keys = checkpoint_keys(model_dir)

    def ck_of(name):
        for k in (name, name.replace("model.", "model.language_model.", 1)):
            if k in ck_keys:
                return k
        return None

    buffers = {n: b for n, b in model.named_buffers() if n not in named and ck_of(n)}
    names = list(named) + list(buffers)
    last_src = [None]  # the source tensor the converter read last (its add_tensor follows in the same step)

    # bm-926 (owner 2026-12-23 "proceed with the opts"): a trained ternary latent's converter values are only
    # compared with themselves (the GGUF gets the latent's own payloads), so they are unfolded once per source
    # (memo: the converter's read + every target's mapping check) and with the blocked GEMM (not bit-identical).
    check_only = {n for n in folded
                  if all(t["type"] in TERNARY_TYPES and t["mapping"] == "direct"
                         for t in layout["targets"].values() if t.get("src") == n)
                  and any(t.get("src") == n for t in layout["targets"].values())}
    memo: dict = {}

    def tensor_of(name):
        last_src[0] = name
        if name in buffers:  # integer buffers keep their type (Qwen4's int64 PLE hash constants are GGUF metadata)
            b = buffers[name].detach().to("cpu")
            return b if not b.is_floating_point() else b.to(torch.float32)
        lat = (latents or {}).get(name)
        if lat is not None and lat.protect is not None:  # --protect (mixed GGUF): the weight it is served with
            w = lat.model_weight() if lat.protect is True else lat.protect
            return w.detach().to("cpu", torch.float32).reshape(layout["params"][name])
        if name in folded:  # a ternary latent is stored folded: the converter must see the model's basis
            if memo.get("name") != name:
                memo.clear()
                memo.update(name=name, w=folded[name].model_weight(fast=name in check_only).to("cpu", torch.float32))
            return memo["w"]
        return named[name].detach().to("cpu", torch.float32)

    class LiveModel(base_cls):  # type: ignore[misc, valid-type]
        model_arch = base_cls.model_arch
        # bm-903: keep llama.cpp >= b12386's qwen35 shared-input merges (attn_qkv_gate = attn_qkv|attn_gate,
        # ssm_beta_alpha = ssm_beta|ssm_alpha) SPLIT: a merged target has two source tensors, which the layout
        # cannot map (it left 4.05B linear-attention params untrained). Rows quantize independently, so split and
        # merged are the same bytes; the split names are what older loaders read and b12386 still loads.
        _SHARED_INPUT_MERGES = ()
        no_mtp = not any(n.startswith("mtp.") for n in names)  # model.mtp (omk_qad.mtp) -> blk.<n>.nextn.*

        def index_tensors(self, remote_hf_model_id=None):
            from conversion.base import ModelBase

            def live(model_self, remote_hf_model_id=None):
                del remote_hf_model_id
                items = (model_self.filter_tensors((n, lambda n=n: tensor_of(n))) for n in names)
                return dict(item for item in items if item)

            real = ModelBase.index_tensors
            ModelBase.index_tensors = live
            try:
                return super().index_tensors(remote_hf_model_id=remote_hf_model_id)
            finally:
                ModelBase.index_tensors = real

    import tempfile

    stage = tempfile.TemporaryDirectory(prefix="omk_conv_")  # symlinks only (Qwen4: tokenizer-compat as the root)
    conv_dir = converter_model_dir(model_dir, Path(stage.name))
    conv = LiveModel(conv_dir, gguf.LlamaFileType.ALL_F32, out, eager=True)
    vendor_hparams(conv)
    from .ple_table import table_modules

    for parent, attr in table_modules(model).values():
        # Qwen4: the converter takes the table's row width (KV ``embedding_length_per_layer_input``, without which the
        # runtime refuses the file) from the shards, which it never sees here (opencoti mail 2901, 2026-12-16)
        conv._ple_row_dim = int(getattr(parent, attr).embedding_dim)
    from . import gguf_eog

    eog_stamped = gguf_eog.install(conv, gguf)  # Gemma 4: eos <turn|> / eot <eos>, not the converter's eos 1
    ftype_name = file_type or layout["ftype"]  # bm-903: --file-type overrides a preset-derived layout label
    file_type = stamp_file_type(conv, gguf, ftype_name)  # not the converter's ALL_F32 label
    writer = conv.gguf_writer
    imatrix_kv = stamp_imatrix_kv(writer, imatrix, gguf)
    real_add = writer.add_tensor
    targets = layout["targets"]
    report: dict = {"out": str(out), "ftype": ftype_name, "imatrix_kv": imatrix_kv, "tensors": {}}
    expected: dict[str, str | tuple[str, str]] = {}
    from_buffers: set[str] = set()

    def add_tensor(name, tensor, raw_shape=None, raw_dtype=None, tensor_endianess=None):
        data = LazyBase.to_eager(tensor) if isinstance(tensor, LazyBase) else np.asarray(tensor)
        t = targets.get(name)
        if t is None and last_src[0] in buffers:  # a checkpoint buffer: not trained, not in the plan, kept float
            real_add(name, data, raw_shape=raw_shape, raw_dtype=raw_dtype, tensor_endianess=tensor_endianess)
            report["tensors"][name] = {"type": "F32" if data.dtype == np.float32 else str(data.dtype),
                                       "how": "buffer", "src": last_src[0]}
            from_buffers.add(name)
            return
        if t is None:
            raise SystemExit(f"{name}: not in the layout (layout built from a different model/converter?)")
        if list(data.shape) != t["shape"]:
            raise SystemExit(f"{name}: converter shape {list(data.shape)} != layout {t['shape']}")
        if t["type"] in FLOAT_TYPES:
            how = "float"
            src = (exact_fp or {}).get(name)
            if src is not None:
                data, how = _exact_float(name, t["type"], data, src), "seed-exact"
            if t["type"] == "BF16" and data.dtype == np.float32:  # --small-float BF16: raw bf16 bits, round to nearest
                bf = torch.from_numpy(np.ascontiguousarray(data)).to(torch.bfloat16)
                data = bf.view(torch.int16).numpy().view(np.uint16)
                raw_dtype = gguf.GGMLQuantizationType.BF16
            elif t["type"] == "F32" and data.dtype != np.float32:
                data = data.astype(np.float32)
            elif t["type"] == "F16" and data.dtype == np.float32:
                # planned F16 from a float32 converter pass (llama-quantize's fallback for a row width no block
                # type takes, e.g. Qwen4's ple_conv1d [1024, 1, 4]): write what the plan says, raw_dtype with it
                data, raw_dtype = data.astype(np.float16), None
            real_add(name, data, raw_shape=raw_shape, raw_dtype=raw_dtype, tensor_endianess=tensor_endianess)
            expected[name] = _float_sha(data, t["type"])
            report["tensors"][name] = {"type": t["type"], "how": how}
            return
        rows_n, cols = int(np.prod(data.shape[:-1])), int(data.shape[-1])
        x = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32).reshape(rows_n, cols))
        how = "export-only"
        if t["mapping"] == "direct":
            src = tensor_of(t["src"]).reshape(-1, cols)[t["rows"].long()]
            if t["colperm"] is not None:
                src = src[:, t["colperm"].long()]
            if not torch.equal(src, x):
                raise SystemExit(f"{name}: converter values differ from the layout's latent rows/columns")
            how = "trained-blocks"
        if t["type"] in TERNARY_TYPES:
            raw, decoded = _ternary_tensor(name, t, x, how, folded, codec, layout, imatrix_folded)
            real_add(name, raw.reshape(*data.shape[:-1], -1), raw_dtype=codec.qtype(t["type"]))
            expected[name] = _quant_sha(raw, decoded)
            report["tensors"][name] = {"type": t["type"], "how": how, "imatrix": "folded" if
                                       (t["src"] in folded and folded[t["src"]].msq is not None) else False}
            return
        src_shape = layout["params"].get(t["src"]) if t["src"] else None
        if t["mapping"] == "direct" and len(src_shape) == 3:
            eids = t["rows"].long() // src_shape[1]
        else:
            eids = torch.zeros(rows_n, dtype=torch.long)
        entries = imatrix["entries"] if imatrix else {}
        msq = mean_sq(entries[t["src"]]) if t["src"] in entries else None
        perm = t["colperm"].long() if t["colperm"] is not None else None
        raw, decoded = _encode_rows(codec, t["type"], x, eids, msq, perm, device)
        raw = raw.reshape(*data.shape[:-1], -1)
        report["tensors"].setdefault(name, {})["imatrix"] = msq is not None
        real_add(name, raw, raw_dtype=codec.qtype(t["type"]))
        expected[name] = _quant_sha(raw, decoded)
        report["tensors"][name] = {"type": t["type"], "how": how, "imatrix": msq is not None}

    writer.add_tensor = add_tensor
    if ternary:
        report["prism_hadamard"] = _prism_kv(writer, targets, layout["hadamard_block"],
                                             bool((layout.get("hadamard_signs") or {}).get("gdn_v_grouped")))
    ple_raw_sha = _add_ple_table(model, targets, real_add, codec, gguf, report)
    conv.write()
    log.info("written %s in %.1fs", out, time.time() - t0)

    # the GGUF must hold exactly the tensors a plain conversion of the source checkpoint holds: a source weight
    # that never reaches the GGUF is invisible to the tensor verify below (it checks what was written)
    plain = converter_names(base_cls, conv_dir, gguf, LiveModel.no_mtp)
    written = set(report["tensors"])
    not_exported, not_in_source = sorted(plain - written), sorted(written - plain)
    eog = gguf_eog.check(out, gguf)
    if eog_stamped is not None:
        eog["converter"] = eog_stamped.get("converter")

    reader = gguf.GGUFReader(out)
    ft = reader.fields.get(gguf.Keys.General.FILE_TYPE)
    file_type_read = None if ft is None else int(ft.parts[ft.data[0]][0])
    if imatrix_kv is not None:  # bm-903: the quantize.imatrix KVs must read back as written
        for k, v in imatrix_kv.items():
            if (k == "dataset" and not v) or (k == "chunks_count" and not v):
                continue
            f = reader.fields.get(f"quantize.imatrix.{k}")
            got = None if f is None else (bytes(f.parts[f.data[0]]).decode() if isinstance(v, str)
                                          else int(f.parts[f.data[0]][0]))
            if got != v:
                raise SystemExit(f"EXPORT VERIFY FAILED: quantize.imatrix.{k} {got!r} != {v!r}")
    bad, wrong_type, checked = [], [], 0
    for t in reader.tensors:
        if t.name in from_buffers:
            continue
        if t.name in ple_raw_sha:  # the n-gram table: checked by its bytes (decoding 20B weights is not needed)
            fmt, sha = ple_raw_sha[t.name]
            if t.tensor_type.name != fmt:
                wrong_type.append(f"{t.name}: {t.tensor_type.name} != {fmt}")
            checked += 1
            if hashlib.sha256(np.ascontiguousarray(t.data).tobytes()).hexdigest() != sha:
                bad.append(t.name)
            continue
        planned = targets[t.name]["type"]
        if t.tensor_type.name != planned:
            wrong_type.append(f"{t.name}: {t.tensor_type.name} != plan {planned}")
        if t.name not in expected:
            continue
        checked += 1
        want = expected[t.name]
        if isinstance(want, str):  # float targets: values as gguf-py reads them
            values = gguf.quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32)
            if hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest() != want:
                bad.append(t.name)
            continue
        # quantized: the file's bytes are exactly the encoder's (sha of the packed bytes, not of 4 B/weight decoded
        # values), and an independent decode of every SAMPLE_STRIDE-th row of the FILE equals the encoder's decoded
        # values (keeps the packer/decoder cross-check at ~1.6 % of the cost)
        raw = np.asarray(t.data)
        raw = raw.reshape(-1, raw.shape[-1])
        if hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest() != want[0]:
            bad.append(t.name)
            continue
        sub = np.ascontiguousarray(raw[_sample_rows(raw.shape[0])])
        n = int(t.shape[0])
        if t.tensor_type.name == "KTQ3_0":  # bm-934: the numpy reference codec
            from .ktq3_codec import decode as ktq3_decode

            values = ktq3_decode(sub, n)
        elif t.tensor_type.name in TERNARY_TYPES:  # gguf-py has no decoder for these: ours (bit-exact, T1)
            from .ternary import decode, unpack

            values = decode(*unpack(t.tensor_type.name, sub, n)).numpy()
        else:
            values = gguf.quants.dequantize(sub, t.tensor_type).astype(np.float32).reshape(sub.shape[0], n)
        if hashlib.sha256(np.ascontiguousarray(values, dtype=np.float32).tobytes()).hexdigest() != want[1]:
            bad.append(t.name)
    counts: dict[str, int] = {}
    for v in report["tensors"].values():
        counts[v["type"]] = counts.get(v["type"], 0) + 1
    report.update(
        verified=checked,
        verify_failures=bad,
        type_mismatches=wrong_type,
        type_counts=counts,
        export_only=[n for n, v in report["tensors"].items() if v["how"] == "export-only"],
        seed_exact=sorted(n for n, v in report["tensors"].items() if v["how"] == "seed-exact"),
        size_bytes=out.stat().st_size,
        seconds=round(time.time() - t0, 1),
    )
    if imatrix:
        from .imatrix import save as save_imatrix

        side = out.with_suffix("")
        side.mkdir(exist_ok=True)
        save_imatrix(imatrix["entries"], layout, side, imatrix["datasets"], imatrix["chunk_size"],
                     imatrix["chunk_count"], llama_cpp)
        (side / "imatrix.gguf").replace(out.with_suffix(".imatrix.gguf"))
        (side / "imatrix.pt").replace(out.with_suffix(".imatrix.pt"))
        side.rmdir()
        report["imatrix"] = str(out.with_suffix(".imatrix.gguf"))
    report["with_imatrix"] = sum(1 for v in report["tensors"].values() if v.get("imatrix"))
    report.update(buffers=sorted(from_buffers), source_not_exported=not_exported, not_in_source=not_in_source,
                  eog=eog, file_type={"want": file_type, "read": file_type_read})
    out.with_suffix(".export.json").write_text(json.dumps(report, indent=1))
    if file_type_read != file_type:
        raise SystemExit(f"EXPORT VERIFY FAILED: general.file_type {file_type_read} != {ftype_name} "
                         f"({file_type})")
    if bad or wrong_type:
        raise SystemExit(f"EXPORT VERIFY FAILED: {len(bad)} decode mismatches, {len(wrong_type)} type mismatches")
    if not_exported or not_in_source:
        raise SystemExit(f"EXPORT VERIFY FAILED: tensor set differs from a plain conversion of the source: missing "
                         f"{len(not_exported)} {not_exported[:5]}, extra {len(not_in_source)} {not_in_source[:5]}")
    if not eog["ok"]:
        raise SystemExit(f"EXPORT VERIFY FAILED: end-of-generation metadata: {eog['problems']}")
    if counts.get("KTQ3_0"):
        # bm-926 (owner 2026-12-22 22:32 "Ok to ktq3 merged"): KTQ3_0 files ship the merged shared-input layout
        # (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject), a byte-for-byte rejoin of the tensors verified above
        # (merge_layout re-checks every tensor against this split file). PTQ1_0 and the rest stay split.
        from .gguf_merge import merge_layout

        report["merged_layout"] = merge_layout(out)
        report["size_bytes"] = out.stat().st_size
        log.info("merged layout %s", report["merged_layout"])
        out.with_suffix(".export.json").write_text(json.dumps(report, indent=1))
    return report
