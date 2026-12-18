# SPDX-License-Identifier: Apache-2.0
"""bm-926 test 3 runner (runhost/bs2_prog_test.sh): drain and resume at will, on CPU with stub commands.

The trainer, the re-round and the run control are replaced by small stubs that keep the real contracts the runner
relies on: a trainer logs ``EVAL {"tag": "stepN", ...}`` lines, checkpoints every 100 steps and at a drain, logs
``PAUSED at step N`` and exits 0 when its control file says drain (or on SIGTERM), and resumes from its last
checkpoint; the re-round writes one done marker per layer, skips marked layers and exits 75 at a drained layer
boundary. Exercised: drain mid-arm, SIGTERM to the runner, a crashed phase, a drain inside the re-round, the final
table, and a rerun that skips everything. Not exercised here: the real trainer / kfac_round on GPUs (their own drain
and resume are covered by their own tests), ``nvidia-smi`` and the disk floor (disabled through the env hooks).
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "recipes/qwen4_27b_ternary_qad/runhost/bs2_prog_test.sh"

FAKE_TRAIN = r'''
import json, os, signal, sys, time
from pathlib import Path
out, log = Path(os.environ["OUT"]), Path(os.environ["LOG"])
extra = os.environ["TRAIN_EXTRA"].split()
stop = int(extra[extra.index("--stop-at") + 1])
st = out / "stage1"; st.mkdir(parents=True, exist_ok=True)
(out / "argv.log").open("a").write(" ".join(extra) + f" TABLE={os.environ.get('TABLE')}\n")
ck, ctl, lock = st / "last.pt", st / "control", st / "run.lock"
term = []
signal.signal(signal.SIGTERM, lambda *_: term.append(1))
time.sleep(float(os.environ.get("FAKE_LOAD_S", "0")))  # the model load: no run lock yet, a drain is refused
ctl.write_text("run\n")  # as omk_qad.runctl.Control: a restart resets the control file
lock.write_text(str(os.getpid()))
start = json.loads(ck.read_text())["step"] + 1 if ck.exists() else 1
with log.open("a") as f:
    def ev(tag, s):
        f.write("EVAL " + json.dumps({"tag": tag, "klk": round(1.0 / (s + 2), 6), "top1": 0.5}) + "\n"); f.flush()
    if ck.exists():
        f.write(f"RESUME from step {start - 1}\n")
    else:
        ev("init", 0)
    crash = os.environ.get("FAKE_CRASH", "")
    for s in range(start, stop + 1):
        time.sleep(float(os.environ.get("FAKE_STEP_S", "0.01")))
        if s % 100 == 0:
            ev(f"step{s}", s)
            ck.write_text(json.dumps({"step": s}))
        if crash == f"{out.name}:{s}" and not (out / "crashed").exists():
            (out / "crashed").touch(); f.write("Traceback: fake crash\n"); sys.exit(1)
        if term or (ctl.exists() and ctl.read_text().strip() == "drain"):
            ck.write_text(json.dumps({"step": s}))
            f.write(f"PAUSED at step {s} (drain)\n"); lock.unlink(); sys.exit(0)
    ck.write_text(json.dumps({"step": stop}))
    f.write("QAD_DONE\n")
lock.unlink()
'''

FAKE_KR = r'''
import json, sys, time
from pathlib import Path
a = sys.argv[1:]
get = lambda k: a[a.index(k) + 1]
lo, hi = map(int, get("--layers").split("-"))
sb, ctl = Path(get("--save-latents")), Path(get("--control"))
sb.mkdir(parents=True, exist_ok=True)
assert Path(get("--base-ckpt")).exists()
for j in range(lo, hi + 1):
    if (sb / f"layer_{j:02d}.done.json").exists():
        print(f"KFACR_LAYER_RESUMED {j}", flush=True); continue
    if ctl.exists() and ctl.read_text().strip() == "drain":
        print("KFACR_DRAINED", flush=True); sys.exit(75)
    time.sleep(0.15)
    (sb / f"layer_{j:02d}.pt").write_text("x")
    (sb / f"layer_{j:02d}.done.json").write_text("{}")
Path(get("--report")).write_text(json.dumps({"total": {}}))
print("KFACR_DONE", flush=True)
'''

FAKE_CTL = r'''
import sys
from pathlib import Path
assert sys.argv[1] == "drain"
st = Path(sys.argv[2]) / "stage1"
if not (st / "run.lock").exists():  # as omk_qad.runctl: no process holds the run lock -> refused
    print("RUNCTL_REFUSED drain: no process holds the run lock"); sys.exit(1)
(st / "control").write_text("drain")
'''


def _setup(tmp_path):
    v = tmp_path / "v"
    for d in ("cache_27b_razor", "layout", "kfac/factors", "seeds", "windows_27b_razor_16384"):
        (v / d).mkdir(parents=True)
    (v / "cache_27b_razor/cache.json").write_text("{}")
    (v / "layout/layout_v2_experts_ptq1_mtp.pt").write_text("x")
    (v / "kfac/factors/meta.json").write_text("{}")
    for j in range(40):
        (v / f"seeds/layer_{j:02d}.pt").write_text("x")
    (v / "windows_27b_razor_16384/train.roles.jsonl").write_text("{}\n" * 10)
    (v / "windows_27b_razor_16384/eval.roles.jsonl").write_text("{}\n" * 3)
    stubs = {}
    for name, src in (("train", FAKE_TRAIN), ("kr", FAKE_KR), ("ctl", FAKE_CTL)):
        p = tmp_path / f"fake_{name}.py"
        p.write_text(src)
        stubs[name] = f"{sys.executable} {p}"
    env = {**os.environ, "PROG_V": str(v), "PROG_PY": sys.executable, "PROG_TRAIN_CMD": stubs["train"],
           "PROG_KR_CMD": stubs["kr"], "PROG_CTL_CMD": stubs["ctl"], "PROG_PIN0": "nice -n 0",
           "PROG_PIN1": "nice -n 0", "PROG_NO_GPU_CHECK": "1", "PROG_DISK_FLOOR_G": "0", "PROG_RM_CKPT": "1",
           "PROG_DELETED_LOG": str(tmp_path / "DELETED.log"), "OMK": str(RUNNER.parents[4])}
    return v, env


def _start(env, *args, **kw):
    return subprocess.Popen(["bash", str(RUNNER), *args], env={**env, **kw}, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def _until(pred, what, timeout=60):
    t = time.time()
    while not pred():
        assert time.time() - t < timeout, f"timed out waiting for {what}"
        time.sleep(0.05)


def _log(v):
    return (v / "prog_test.log").read_text() if (v / "prog_test.log").exists() else ""


def _evals(path):
    return [json.loads(ln[5:])["tag"] for ln in path.read_text().splitlines() if ln.startswith("EVAL ")]


def test_runner_drains_and_resumes_every_stage(tmp_path):
    """Drain in A, SIGTERM in C, a crash in B1, a drain in the re-round; each rerun picks up where it stopped."""
    v, env = _setup(tmp_path)
    p = v / "prog_test"

    # 1. drain arm A while its trainer is still loading: the trainer refuses (no run lock) and then resets its control
    #    file; the runner's drain guard tells it again until it stops, so the drain is not lost
    r = _start(env, FAKE_LOAD_S="2", FAKE_STEP_S="0.06")
    _until(lambda: (p / "A/argv.log").exists(), "A launched")
    d = subprocess.run(["bash", str(RUNNER), "drain"], env=env, capture_output=True, text=True)
    assert d.returncode == 0 and (p / "control").read_text().strip() == "drain"
    assert r.wait(90) == 0
    assert "PROG_DRAINED arm A phase tern at step" in _log(v) and not (p / "A.done").exists()
    drained_at = json.loads((p / "A/stage1/last.pt").read_text())["step"]
    assert 1 <= drained_at < 400

    # 2. rerun: A resumes from its checkpoint and finishes; SIGTERM to the runner while C trains
    r = _start(env, FAKE_STEP_S="0.02")
    _until(lambda: (p / "C.train.log").exists() and "step100" in _evals(p / "C.train.log"), "C step100")
    assert not (p / "control").exists()  # cleared at start
    r.send_signal(signal.SIGTERM)
    assert r.wait(60) == 0
    log = _log(v)
    assert "RESUME from step" in (p / "A.train.log").read_text() and (p / "A.done").exists()
    assert "PROG_DRAIN_REQUESTED by signal" in log and "PROG_DRAINED arm C phase tern" in log
    assert "A/stage1/last.pt" in (tmp_path / "DELETED.log").read_text()  # PROG_RM_CKPT=1: A's checkpoint freed

    # 3. rerun: A skipped, C resumes and finishes; B1 crashes at step 150 (after its step-100 checkpoint)
    r = _start(env, FAKE_CRASH="B1:150")
    out, _ = r.communicate(timeout=120)
    assert r.returncode == 1 and "PROG_SKIP A done" in out and "PROG_FAIL B1 (arm B phase grid3) rc 1" in out
    assert json.loads((p / "B1/stage1/last.pt").read_text())["step"] == 100

    # 4. rerun: B1 resumes from step 100 and finishes; drain inside the re-round after a few layers
    r = _start(env, FAKE_CRASH="B1:150")
    _until(lambda: len(list((p / "seeds_B").glob("layer_*.done.json"))) >= 6 if (p / "seeds_B").exists() else False,
           "6 re-rounded layers")
    subprocess.run(["bash", str(RUNNER), "drain"], env=env, check=True, capture_output=True)
    assert r.wait(60) == 0
    assert "RESUME from step 100" in (p / "B1.train.log").read_text()
    assert "PROG_DRAINED arm B phase reround" in _log(v) and not (p / "B2.done").exists()
    n_done = len(list((p / "seeds_B").glob("layer_*.done.json")))
    assert 6 <= n_done < 40

    # 5. rerun: the re-round continues from its finished layers, B3 runs after B1's rows, the table is written
    r = _start(env)
    out, _ = r.communicate(timeout=180)
    assert r.returncode == 0, out
    kr = (p / "kfac_round_B.a.log").read_text() + (p / "kfac_round_B.b.log").read_text()
    assert kr.count("KFACR_LAYER_RESUMED") == n_done and (p / "B2.done").exists()
    argv = (p / "B3/argv.log").read_text()
    assert "--data-skip 400" in argv and "--init-latents " + str(p / "seeds_B") in argv and "TABLE=host" in argv
    assert "--grid-levels 3 --warmup 20" in (p / "B1/argv.log").read_text()
    assert "--init-latents" not in (p / "C/argv.log").read_text()
    log = _log(v)
    table = [ln for ln in log.splitlines() if "PROG_TABLE" in ln]
    assert len(table) == 3 and "PROG_DONE" in log
    t200 = next(ln for ln in table if "total_step 200 " in ln)
    assert "A klk" in t200 and "C klk" in t200 and "B klk 0.5000" in t200  # B at 200 = B3's step-0 (ternary) eval
    t400 = next(ln for ln in table if "total_step 400 " in ln)
    assert "B klk 0.0050" in t400  # B3's step-200 eval at total step 400

    # 6. rerun: every stage skipped by its verified done marker
    r = _start(env)
    out, _ = r.communicate(timeout=60)
    assert r.returncode == 0 and out.count("PROG_SKIP") == 4 and "PROG_DONE" in out
