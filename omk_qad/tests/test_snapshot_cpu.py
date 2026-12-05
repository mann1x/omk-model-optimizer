# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""Snapshot-on-request: a running QAD pins a step and an export request, then keeps training.

bm-903, owner 2026-12-04: ``snapshot [label]`` in the control file (or SIGRTMIN) pins the step's state and writes an
export request; ``omk_qad.snapshot_worker`` exports it on a free GPU.

Control: the request is taken once, the file goes back to run, a pause / drain written meanwhile is never reset, the
signal works without the file. export_argv_of drops the train-run-only options. End to end on CPU: the request at a
numbered-snapshot step is a hardlink that survives the rotation, the run finishes normally, the worker exports a GGUF
(+ sha256, score, post hook), and a second worker pass finds nothing to do (never rebuilds).
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys

from omk_qad.runctl import Control
from omk_qad.tests.test_qad_cpu import CPU_ENV, WORK, _train, setup  # noqa: F401
from omk_qad.train import export_argv_of


def test_control_take_file_signal_and_no_clobber(tmp_path):
    logs = []
    c = Control(tmp_path / "control", name="t", log=logs.append)
    try:
        (tmp_path / "control").write_text("snapshot probe A\n")
        assert c.mode() == "run"  # a request is not a mode: the run keeps going
        assert c.take("snapshot") == "probe A"
        assert (tmp_path / "control").read_text().strip() == "run"
        assert c.take("snapshot") is None  # once
        (tmp_path / "control").write_text("pause\n")
        assert c.take("snapshot") is None and (tmp_path / "control").read_text().strip() == "pause"
        (tmp_path / "control").write_text("run\n")
        os.kill(os.getpid(), signal.SIGRTMIN)
        assert c.take("snapshot") == ""
        assert c.take("snapshot") is None
        assert any("SIGRTMIN" in m for m in logs)
    finally:
        c.restore()


def test_export_argv_drops_train_only_options():
    ap = argparse.ArgumentParser()
    for o in ("--phase", "--out", "--load", "--device", "--model", "--mtp", "--gguf"):
        ap.add_argument(o)
    ap.add_argument("--allow-change", nargs="*", default=[])
    ap.add_argument("--no-wandb", action="store_true")
    argv = ["--phase", "train", "--model", "m", "--out", "o", "--allow-change", "a", "b=1", "--no-wandb",
            "--mtp", "train", "--device=cuda:0", "--load", "x.pt"]
    assert export_argv_of(argv, ap) == ["--phase", "export", "--model", "m", "--mtp", "train"]


def test_snapshot_request_then_worker_export(setup):  # noqa: F811
    model, lay = setup["moe"]
    out = WORK / "run_snapshot"
    if out.exists():
        shutil.rmtree(out)  # test scratch of this test only
    p = _train(model, lay, setup["cache"], out, "--steps", "4", "--eval-every", "4", "--snapshot-every", "2",
               "--snapshot-keep", "1", env={**CPU_ENV, "OMK_QAD_SNAPSHOT_AT": "step2:probe A"})
    s1 = out / "stage1"
    snap = s1 / "snapshots" / "snap_step0000002_probe-A.pt"
    assert "SNAPSHOT_REQUEST step 2" in p.stdout and "QAD_DONE at step 4" in p.stdout, p.stdout[-2000:]
    assert snap.exists() and snap.with_suffix(".json").exists()
    assert not (s1 / "ckpt_step0000002.pt").exists()  # rotated away (keep 1) -- the pinned link survives
    req_p = s1 / "snapshots" / "snap_step0000002_probe-A.request.json"
    req = json.loads(req_p.read_text())
    assert req["status"] == "pending" and req["step"] == 2 and req["label"] == "probe A"
    assert req["how"] == "hardlink of ckpt_step0000002.pt"
    assert req["export_argv"][:2] == ["--phase", "export"]
    assert "--out" not in req["export_argv"] and "--load" not in req["export_argv"]
    assert req["eval"].endswith("eval.pt") and req["trainer_eval"]["klk"] > 0
    assert (s1 / "control").read_text().strip() == "run"

    # literal braces in the command (a dict) must survive: only {score_json} is a placeholder
    fake_score = (sys.executable + " -c \"import json,sys; json.dump({'klk': 0.5, 'top1': 0.9}, "
                  "open(sys.argv[1], 'w'))\" {score_json}")
    post = out / "post.txt"
    cmd = [sys.executable, "-m", "omk_qad.snapshot_worker", "--runs", str(s1), "--gpus", "cpu", "--poll", "1",
           "--score-cmd", fake_score, "--post-cmd", f'echo "$SNAP_STEP $SNAP_LABEL" > {post}']
    w = subprocess.run(cmd, capture_output=True, text=True, env=CPU_ENV, check=False)
    assert w.returncode == 0, (w.stdout + w.stderr)[-3000:]
    req = json.loads(req_p.read_text())
    gguf = s1 / "snapshots" / "snap_step0000002_probe-A" / "run_snapshot-snap_step0000002_probe-A.gguf"
    assert req["status"] == "done" and req["gguf"] == str(gguf) and gguf.exists(), req
    assert gguf.with_name(gguf.name + ".sha256").read_text().split()[0] == req["sha256"]
    assert req["verify_failures"] == [] and req["score"]["klk"] == 0.5 and "klk_vs_trainer_pct" in req["score"]
    assert post.read_text().strip() == "2 probe A"
    assert "SNAPW_DONE" in w.stdout
    mtime = gguf.stat().st_mtime
    w2 = subprocess.run(cmd, capture_output=True, text=True, env=CPU_ENV, check=False)
    assert w2.returncode == 0 and "SNAPW_IDLE" in w2.stdout and gguf.stat().st_mtime == mtime
