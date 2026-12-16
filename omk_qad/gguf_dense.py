# SPDX-License-Identifier: Apache-2.0
"""Plain HF checkpoint -> GGUF (BF16 / F16 / F32) with a llama.cpp tree's own converter.

``convert_hf_to_gguf.py`` cannot be called on every model as it ships: Qwen4 keeps its standard tokenizer files in
``tokenizer-compat/``, its config names classes the converter registers under an earlier name, and with transformers
5.27 the converter reads layer types under a spelling it does not handle (``gguf_export.vendor_hparams``). This
module is that converter with the same staging the QAD exporter uses, and nothing else: no quantization, no
calibration. The result is the base file for ``llama-imatrix`` and ``llama-quantize``.

    python -m omk_qad.gguf_dense --model DIR --out FILE.gguf --llama-cpp TREE [--outtype bf16] [--no-ple | --ple-only]
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from .gguf_export import _import_llama_cpp, converter_model_dir, vendor_hparams


def convert(model_dir: Path, out: Path, llama_cpp: Path, outtype: str = "bf16", ple: str = "in") -> dict:
    """Write ``out``; ``ple``: ``in`` (one file), ``no`` (without the n-gram table) or ``only`` (the table alone)."""
    gguf, get_model_architecture, get_model_class, text_type = _import_llama_cpp(llama_cpp)
    from . import gguf_eog

    ftype = {"bf16": gguf.LlamaFileType.MOSTLY_BF16, "f16": gguf.LlamaFileType.MOSTLY_F16,
             "f32": gguf.LlamaFileType.ALL_F32}[outtype]
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="omk_conv_") as stage:  # symlinks only
        src = converter_model_dir(Path(model_dir), Path(stage))
        hparams = json.loads((src / "config.json").read_text())
        arch = get_model_architecture(hparams, text_type)
        cls = get_model_class(arch)
        kwargs = {"no_ple": True} if ple == "no" else {"ple_only": True} if ple == "only" else {}
        model = cls(src, ftype, Path(out), eager=False, **kwargs)
        renamed = vendor_hparams(model)
        eog = gguf_eog.install(model, gguf)
        model.write()
    report = {"model": str(model_dir), "out": str(out), "arch": arch, "class": cls.__name__, "outtype": outtype,
              "ple": ple, "layer_types_restored": renamed, "eog": eog, "bytes": Path(out).stat().st_size,
              "seconds": round(time.time() - t0, 1)}
    Path(str(out) + ".convert.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    """CLI: see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--llama-cpp", type=Path, default=Path("/opt/llama.cpp"))
    ap.add_argument("--outtype", default="bf16", choices=["bf16", "f16", "f32"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-ple", action="store_true", help="leave the n-gram table out (Qwen4)")
    g.add_argument("--ple-only", action="store_true", help="write only the n-gram table (Qwen4)")
    a = ap.parse_args()
    ple = "no" if a.no_ple else "only" if a.ple_only else "in"
    print(json.dumps(convert(a.model, a.out, a.llama_cpp, a.outtype, ple)))


if __name__ == "__main__":
    main()
