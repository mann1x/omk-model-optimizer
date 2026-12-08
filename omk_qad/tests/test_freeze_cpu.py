# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""--train-classes (bm-905): frozen latents / fp params stay bitwise at their seed.

They get no optimizer state and export as the seed exports; trainable ones move; unknown classes refuse. Uses the
tiny dense qwen35 model of test_qad_cpu.
"""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from omk_qad.tests.test_qad_cpu import (  # noqa: F401
    CPU_ENV,
    LLAMA_CPP,
    TRAIN,
    WORK,
    _args,
    _run,
    setup,
)

TRAINED = "attention,linear_attn"


def test_freeze_plan_classes_norms_mtp_and_refusals():
    from omk_qad.train import freeze_plan

    lay = {"classes": {"a.q_proj.weight": "attention", "a.mlp.weight": "dense_mlp",
                       "a.input_layernorm.weight": "vectors", "a.dt_bias": "vectors", "mtp.fc.weight": "mtp",
                       "lm_head.weight": "lm_head"}}
    params = dict.fromkeys(lay["classes"], (10, "fp"))
    tr, census = freeze_plan(lay, params, ["attention"], False, True)
    assert tr == {"a.q_proj.weight": True, "a.mlp.weight": False, "a.input_layernorm.weight": False,
                  "a.dt_bias": False, "mtp.fc.weight": True, "lm_head.weight": False}
    assert census["vectors"] == {"train": [0, 0], "frozen": [2, 20]}
    tr, _ = freeze_plan(lay, params, ["attention"], True, False)  # norms on, MTP frozen
    assert tr["a.input_layernorm.weight"] and not tr["a.dt_bias"] and not tr["mtp.fc.weight"]
    with pytest.raises(SystemExit, match="unknown class"):
        freeze_plan(lay, params, ["attn"], False, True)
    with pytest.raises(SystemExit, match="no layout class"):
        freeze_plan(lay, dict(params, **{"stray.weight": (1, "fp")}), ["attention"], False, True)


def test_frozen_latent_serves_without_autograd():
    from omk_qad.fakequant import Control, Latent, served_tensor

    lat = Latent("w", nn.Parameter(torch.randn(4, 256)), [], Control(), None, torch.float32)
    assert served_tensor(lat).requires_grad and lat.uses == 1  # trainable: inside the graph, one pending gradient
    lat = Latent("w", nn.Parameter(torch.randn(4, 256)), [], Control(), None, torch.float32)
    lat.freeze()
    with torch.enable_grad():
        w = served_tensor(lat)
    assert not w.requires_grad and lat.uses == 0


def _gguf_tensors(path):
    sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
    import gguf

    return {t.name: np.asarray(t.data).copy() for t in gguf.GGUFReader(path).tensors}


def test_train_classes_freeze_bitwise_no_state_and_export_identity(setup):  # noqa: F811
    from omk_qad import train as T

    model, lay = setup["dense"]
    run = WORK / "run_dense_freeze"
    if run.exists():
        shutil.rmtree(run)
    _run("omk_qad.train", *TRAIN, "--model", str(model), "--layout", str(lay), "--cache", str(setup["cache_dense"]),
         "--out", str(run), "--steps", "3", "--eval-every", "3", "--save-every", "3", "--train-classes", TRAINED)
    s1 = run / "stage1"
    log = (s1 / "log.txt").read_text()
    line = next(x for x in log.splitlines() if "TRAINABLE " in x)
    census = json.loads(line.split("TRAINABLE ", 1)[1])["by_class"]
    assert census["dense_mlp"]["train"] == [0, 0] and census["attention"]["frozen"] == [0, 0]
    ck = torch.load(s1 / "final.pt", weights_only=False)
    layout = torch.load(lay, weights_only=False)
    student, w0, fp0, _, _ = T.build_student(_args(model, latent_dtype="fp16", imatrix=ck["imatrix"]), layout)
    classes = layout["classes"]
    moved = frozen_same = 0
    for n, lat in w0.items():
        same = torch.equal(ck["latents"][n], lat.param.data.cpu())
        if classes[n] in TRAINED.split(","):
            moved += not same
        else:
            assert same, f"frozen latent {n} ({classes[n]}) changed"
            frozen_same += 1
    assert moved > 0 and frozen_same > 0
    named = dict(student.named_parameters())
    n_frozen_fp = n_trained_fp = 0
    for n in named:  # bm-905: frozen fp params ARE checkpointed (a seed may have set them), unchanged by training
        if n in w0:
            continue
        assert n in ck["fp"], n
        if classes[n] in TRAINED.split(","):
            n_trained_fp += 1
        else:
            assert torch.equal(ck["fp"][n], named[n].detach().cpu()), f"frozen fp {n} changed"
            n_frozen_fp += 1
    assert n_frozen_fp > 0
    n_state = len(ck["adamw"]["state"]) if ck["adamw"] else 0
    assert n_state == n_trained_fp  # the optimizer holds state for the trainable fp params only

    e0, e3 = WORK / "freeze_step0.gguf", WORK / "freeze_step3.gguf"
    for f in (e0, e3):
        f.unlink(missing_ok=True)
    imat = ck["imatrix"]  # the imatrix training encoded with: both exports use it (step 0 = the untrained seed)
    common = ("--phase", "export", "--model", str(model), "--layout", str(lay), "--device", "cpu", "--latent-dtype",
              "fp16", "--latent-min", "65536")
    _run("omk_qad.train", *common, "--imatrix", str(imat), "--gguf", str(e0))
    _run("omk_qad.train", *common, "--load", str(s1 / "final.pt"), "--gguf", str(e3))
    t0, t3 = _gguf_tensors(e0), _gguf_tensors(e3)
    same_f = diff_t = 0
    for g, t in layout["targets"].items():
        if t["src"] is None or t["type"] in ("F32", "F16", "BF16") or g not in t0:
            continue
        eq = np.array_equal(t0[g], t3[g])
        if classes[t["src"]] in TRAINED.split(","):
            diff_t += not eq
        else:
            assert eq, f"frozen {g} exports differently at step 3"
            same_f += 1
    assert same_f > 0 and diff_t > 0


def test_unknown_train_class_refuses(setup):  # noqa: F811
    model, lay = setup["dense"]
    proc = subprocess.run([sys.executable, "-m", "omk_qad.train", *TRAIN, "--model", str(model), "--layout", str(lay),
                           "--cache", str(setup["cache_dense"]), "--out", str(WORK / "run_dense_freeze_bad"),
                           "--steps", "1", "--train-classes", "attention,mlp"],
                          capture_output=True, text=True, env=CPU_ENV, check=False)
    assert proc.returncode != 0 and "unknown class" in proc.stdout + proc.stderr
