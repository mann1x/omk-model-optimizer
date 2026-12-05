# SPDX-License-Identifier: Apache-2.0
"""A lazy first import of ModelOpt must not pin its caller's frames (bm-903, 2026-11-30).

Importing ``modelopt.torch`` pulls in pulp, which keeps its optional-solver ``ModuleNotFoundError`` (cplex, copt) with
the traceback on a class for the life of the process; the traceback's frames hold their callers through ``f_back``.
The omk_qad encoders import ModelOpt lazily, so the first import used to run inside the first forward: on a resume
(no init eval) that was the first ``train_step``, whose served head and activations then stayed resident (+3.5 GiB at
seq 16384 on Qwen3.8-27B, OOM one step later; a fresh run's init eval pinned ~4.8 GiB the same way). ``_phase_train``
now calls ``fakequant.preload_modelopt()`` from its own frame before the init eval / resume. Not at module import:
ModelOpt imports the pip ``gguf``, which ``gguf_export`` refuses when llama.cpp's gguf-py must come first.

Each check runs in a fresh interpreter (the import state of this pytest process is unknown). The lazy imports
exercised are every function-local ``from modelopt... import`` / ``import modelopt...`` found in omk_qad's sources, so a
new lazy import of another ModelOpt module is covered without editing this file.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parent



def modelopt_imports() -> bool:
    """ModelOpt imports in a child (never here: it would bring the pip gguf into this pytest process)."""
    if importlib.util.find_spec("modelopt") is None:
        return False
    code = "import modelopt.torch.utils.cpp_extension, modelopt.torch.quantization.ggml"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=600, check=False).returncode == 0


pytestmark = pytest.mark.skipif(not modelopt_imports(), reason="ModelOpt does not import here (absent / broken dep)")


def lazy_modelopt_modules() -> list[str]:
    """Modules of every indented (function-local) ModelOpt import in omk_qad/*.py."""
    pat = re.compile(r"^\s+(?:from (modelopt[\w.]*) import|import (modelopt[\w.]*))", re.MULTILINE)
    mods = set()
    for f in PKG.glob("*.py"):
        for m in pat.finditer(f.read_text()):
            mods.add(m.group(1) or m.group(2))
    return sorted(mods)


def pinned(preload: bool) -> bool:
    """True when a local of the function doing the lazy imports is still alive after it returned."""
    mods = lazy_modelopt_modules()
    assert "modelopt.torch.utils.cpp_extension" in mods, mods  # the encoders' import (kquant / iq2 / ... ``_ext``)
    code = textwrap.dedent(f"""
        import gc, importlib, sys, weakref
        sys.path.insert(0, {str(ROOT)!r})
        if {preload!r}:
            from omk_qad.fakequant import preload_modelopt
            def shallow():  # stands in for _phase_train: no big locals
                preload_modelopt()
            shallow()
        class Held:  # stands in for the served head / activations of a train_step
            pass
        def step():
            held = Held()
            ref = weakref.ref(held)
            for m in {mods!r}:
                importlib.import_module(m)
            return ref
        ref = step()
        gc.collect()
        print("PINNED" if ref() is not None else "FREED")
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    assert out.returncode == 0, out.stderr[-3000:]
    last = out.stdout.strip().splitlines()[-1]
    assert last in ("PINNED", "FREED"), out.stdout[-2000:]
    return last == "PINNED"


def test_preload_modelopt_so_lazy_imports_pin_nothing():
    """After ``preload_modelopt()`` every lazy ModelOpt import of omk_qad leaves its caller collectable."""
    assert not pinned(preload=True), "a lazy ModelOpt import after preload_modelopt() kept its caller alive"


def test_fakequant_import_leaves_gguf_and_modelopt_unimported():
    """Importing fakequant must not import ModelOpt (it brings the pip gguf; gguf_export needs llama.cpp's first)."""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import omk_qad.fakequant, omk_qad.train; "
            "print(sorted(m for m in ('gguf', 'modelopt', 'pulp') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stdout[-2000:]


def test_phase_train_preloads_before_init_eval_and_resume():
    """The preload is wired where a fresh run would first import: before ``load_state`` (resume) and the init eval."""
    src = (PKG / "train.py").read_text()
    body = src[src.index("def _phase_train("):]
    at = body.index("preload_modelopt()")
    assert at < body.index("load_state(resume"), "preload_modelopt() must run before the resume load"
    assert at < body.index('run_eval("init")'), "preload_modelopt() must run before the init eval"


def test_control_lazy_first_import_pins_the_caller():
    """Negative control: without the preload the same probe must SEE the pin, else the test above proves nothing."""
    if not pinned(preload=False):
        pytest.skip("this env's ModelOpt import keeps no traceback (pulp optional solvers present?): nothing to pin")
