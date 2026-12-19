# SPDX-License-Identifier: Apache-2.0
"""bm-926 v3 launcher (runhost/bs2_v3_stageB.sh): trigger, seed gate, stage B, drain and resume, on CPU with stubs.

The trainer and the run control are small stubs that keep the contracts the runner relies on: a fresh trainer logs
``EVAL {"tag": "init", ...}`` (klk taken from FAKE_KLK_<basename of --init-latents>), checkpoints every 100 steps and at
a drain, logs ``PAUSED at step N`` and exits 0 when its control file says drain or OMK_DRAIN_FILE exists, resumes from
its last checkpoint without a new init eval, and logs ``QAD_DONE`` at its last step. Exercised: the skip paths of the
trigger, a delayed SQF_DONE, both gate outcomes (sequential seeds win: stage B keeps training; they lose: the run is
moved aside and stage B restarts from the current seeds), the gate run's checkpoint removal (logged), a drain and a
SIGTERM in stage B with resumes, and a rerun after the end. Not exercised: the real trainer, nvidia-smi, df floors.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "recipes/qwen4_27b_ternary_qad/runhost/bs2_v3_stageB.sh"

FAKE_TRAIN = r'''
import json, os, signal, sys, time
from pathlib import Path
out, log = Path(os.environ["OUT"]), Path(os.environ["LOG"])
extra = os.environ["TRAIN_EXTRA"].split()
seeds = extra[extra.index("--init-latents") + 1]
st = out / "stage1"; st.mkdir(parents=True, exist_ok=True)
with (out.parent / "argv.log").open("a") as f:
    f.write(f"{out.name} {' '.join(extra)} TABLE={os.environ.get('TABLE')} EPOCHS={os.environ.get('CACHE_EPOCHS')}\n")
ck, ctl, lock = st / "last.pt", st / "control", st / "run.lock"
term = []
signal.signal(signal.SIGTERM, lambda *_: term.append(1))
time.sleep(float(os.environ.get("FAKE_LOAD_S", "0")))  # the model load: no run lock yet
ctl.write_text("run\n")
lock.write_text(str(os.getpid()))
start = json.loads(ck.read_text())["step"] + 1 if ck.exists() else 1
steps = int(os.environ.get("FAKE_STEPS", "300"))
ext = os.environ.get("OMK_DRAIN_FILE", "")
with log.open("a") as f:
    if ck.exists():
        f.write(f"RESUME from step {start - 1}\n")
    else:
        k = float(os.environ["FAKE_KLK_" + Path(seeds).name])
        f.write("EVAL " + json.dumps({"tag": "init", "klk": k, "top1": 0.8}) + "\n")
    f.flush()
    for s in range(start, steps + 1):
        time.sleep(float(os.environ.get("FAKE_STEP_S", "0.01")))
        if s % 100 == 0:
            ck.write_text(json.dumps({"step": s}))
        if term or (ext and os.path.exists(ext)) or ctl.read_text().strip() == "drain":
            ck.write_text(json.dumps({"step": s}))
            f.write(f"PAUSED at step {s} (drain)\n"); lock.unlink(); sys.exit(0)
    ck.write_text(json.dumps({"step": steps}))
    f.write(f"QAD_DONE at step {steps}\n")
lock.unlink()
'''

FAKE_CTL = r'''
import sys
from pathlib import Path
st = Path(sys.argv[2]) / "stage1"
if sys.argv[1] == "status":
    print("status", (st / "control").read_text() if (st / "control").exists() else "-"); sys.exit(0)
assert sys.argv[1] == "drain"
if not (st / "run.lock").exists():
    print("RUNCTL_REFUSED drain: no process holds the run lock"); sys.exit(1)
(st / "control").write_text("drain")
'''


def _setup(tmp_path, seq_klk="0.40", cur_klk="0.42"):
    v = tmp_path / "v"
    (v / "windows_27b_razor_16384").mkdir(parents=True)
    (v / "windows_27b_razor_16384/train.roles.jsonl").write_text("{}\n" * 10)
    (v / "windows_27b_razor_16384/eval.roles.jsonl").write_text("{}\n" * 3)
    for d in ("seeds", "seeds_seqa_full"):
        (v / d).mkdir()
        for j in range(40):
            (v / d / f"layer_{j:02d}.pt").write_text("x")
    stubs = {}
    for name, src in (("train", FAKE_TRAIN), ("ctl", FAKE_CTL)):
        p = tmp_path / f"fake_{name}.py"
        p.write_text(src)
        stubs[name] = f"{sys.executable} {p}"
    env = {**os.environ, "V3_V": str(v), "V3_PY": sys.executable, "V3_TRAIN_CMD": stubs["train"],
           "V3_CTL_CMD": stubs["ctl"], "V3_NO_GPU_CHECK": "1", "V3_DISK_FLOOR_GATE_G": "0",
           "V3_DISK_FLOOR_STAGEB_G": "0", "V3_POLL_S": "0.05", "V3_DELETED_LOG": str(tmp_path / "DELETED.log"),
           "OMK": str(RUNNER.parents[4]), "FAKE_KLK_seeds": cur_klk, "FAKE_KLK_seeds_seqa_full": seq_klk}
    return v, env


def _seqa(v, *lines, dropin=True):
    with (v / "seqa_full.log").open("a") as f:
        for ln in lines:
            f.write(f"[t] {ln}\n")
    if dropin:
        (v / "seqa_full.dropin.json").write_text("{}")


def _run(env, *args, timeout=60, **kw):
    return subprocess.run(["bash", str(RUNNER), *args], env={**env, **kw}, capture_output=True, text=True,
                          timeout=timeout)


def _start(env, *args, **kw):
    return subprocess.Popen(["bash", str(RUNNER), *args], env={**env, **kw}, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def _until(pred, what, timeout=60):
    t = time.time()
    while not pred():
        assert time.time() - t < timeout, f"timed out waiting for {what}"
        time.sleep(0.05)


def _log(v):
    return (v / "v3_stageB.log").read_text() if (v / "v3_stageB.log").exists() else ""


def test_skip_paths(tmp_path):
    """SQF_FAIL / SQF_DRAINED after the latest SQF_START: nothing launched; an older failure does not count."""
    v, env = _setup(tmp_path)
    _seqa(v, "SQF_START a", "SQF_FAIL collect")
    r = _run(env)
    assert r.returncode == 0 and "V3_SKIP" in _log(v) and not (v / "gate_v3_cur").exists()
    _seqa(v, "SQF_START b", "SQF_DRAINED stage collect")
    _run(env)
    assert _log(v).count("V3_SKIP") == 2 and not (v / "argv.log").exists()


def test_seqa_wins_then_drain_sigterm_resume(tmp_path):
    """Delayed SQF_DONE; gate (a) drained + its ckpt removed; seqa wins; drain and SIGTERM in stage B, resumes, done."""
    v, env = _setup(tmp_path, seq_klk="0.40", cur_klk="0.42")
    _seqa(v, "SQF_DRAINED stage collect", "SQF_START x", dropin=False)
    env2 = {**env, "FAKE_STEPS": "600", "FAKE_STEP_S": "0.01"}
    p = _start(env2)
    time.sleep(1.0)
    assert "V3_TRIGGER" not in _log(v)
    _seqa(v, "SQF_DONE seeds")
    _until(lambda: "V3_GATE winner seqa" in _log(v), "the gate")
    g = json.loads((v / "v3_gate.json").read_text())
    assert g["winner"] == "seqa" and g["cur"]["klk"] == 0.42 and g["seqa"]["klk"] == 0.40
    assert not list((v / "gate_v3_cur").glob("stage*/last.pt")), "gate (a) drain ckpt must be removed"
    assert "gate_v3_cur" in (tmp_path / "DELETED.log").read_text()
    _until(lambda: (v / "run3/stage1/last.pt").exists(), "a stage-B checkpoint")
    r = _run(env, "drain")
    assert r.returncode == 0
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    assert "V3_DRAINED stage B" in _log(v)
    # resume, then SIGTERM to the runner, then resume to the end
    p = _start(env2)
    _until(lambda: (v / "run3.train.log").read_text().count("RESUME from step") >= 1, "the resume")
    time.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=60)
    assert _log(v).count("V3_DRAINED stage B") == 2
    r = _run(env2, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "V3_DONE stage B" in _log(v)
    bl = (v / "run3.train.log").read_text()
    assert bl.count('EVAL {"tag": "init"') == 1 and "QAD_DONE at step 600" in bl
    argv = (v / "argv.log").read_text().splitlines()
    assert all("TABLE=host EPOCHS=2" in a for a in argv)
    assert all("--init-latents " + str(v / "seeds_seqa_full") in a for a in argv if a.startswith("run3 "))
    assert all("--no-wandb" in a for a in argv if a.startswith("gate_v3_cur "))
    assert sum(a.startswith("gate_v3_cur ") for a in argv) == 1, "gate (a) runs once"
    r = _run(env2)  # after the end: nothing relaunched
    assert "V3_SKIP stage B already finished" in _log(v)


def test_cur_wins_moves_the_seqa_run_aside(tmp_path):
    """Sequential seeds not strictly lower: run3 drained, moved to gate_v3_seqa (ckpt removed), restarted from seeds."""
    v, env = _setup(tmp_path, seq_klk="0.42", cur_klk="0.42")
    _seqa(v, "SQF_START x", "SQF_DONE seeds")
    r = _run(env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    log = _log(v)
    assert "V3_GATE winner cur" in log and "V3_GATE_B_MOVED" in log and "V3_DONE stage B" in log
    assert json.loads((v / "v3_gate.json").read_text())["seeds"] == str(v / "seeds")
    assert (v / "gate_v3_seqa.log").exists() and not list((v / "gate_v3_seqa").glob("stage*/last.pt"))
    argv = [a for a in (v / "argv.log").read_text().splitlines() if a.startswith("run3 ")]
    assert "--init-latents " + str(v / "seeds_seqa_full") in argv[0]
    assert "--init-latents " + str(v / "seeds") + " " in argv[-1] + " "
    assert (v / "run3.seeds").read_text().strip() == str(v / "seeds")


def test_drain_while_waiting_for_the_trigger(tmp_path):
    """A drain before SQF_DONE ends the wait with V3_DRAINED; a later rerun picks up the finished seeds."""
    v, env = _setup(tmp_path)
    _seqa(v, "SQF_START x", dropin=False)
    p = _start(env)
    _until(lambda: "V3_START" in _log(v), "the start")
    _run(env, "drain")
    p.communicate(timeout=30)
    assert "V3_DRAINED waiting for SQF_DONE" in _log(v)
    _seqa(v, "SQF_DONE seeds")
    r = _run(env, timeout=120)
    assert r.returncode == 0 and "V3_DONE stage B" in _log(v)


def test_drain_during_the_gate_load(tmp_path):
    """A drain while gate (a) is still loading (no run lock): OMK_DRAIN_FILE stops it after its eval; rerun resumes."""
    v, env = _setup(tmp_path)
    _seqa(v, "SQF_START x", "SQF_DONE seeds")
    p = _start(env, FAKE_LOAD_S="1.5")
    _until(lambda: "V3_GATE_A_START" in _log(v), "gate (a) start")
    _run(env, "drain")
    p.communicate(timeout=60)
    assert "V3_DRAINED after gate (a)" in _log(v) and not (v / "run3").exists()
    r = _run(env, timeout=120)
    assert r.returncode == 0 and "V3_DONE stage B" in _log(v)
    assert sum(a.startswith("gate_v3_cur ") for a in (v / "argv.log").read_text().splitlines()) == 1
