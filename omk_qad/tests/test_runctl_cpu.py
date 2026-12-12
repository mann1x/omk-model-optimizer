# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""CPU tests of omk_qad.runctl: atomic writes, the run lock, identity refusal, control modes and signals."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from omk_qad.runctl import (
    Control,
    RunLock,
    State,
    atomic_json,
    atomic_write,
    check_identity,
    file_id,
    parse_allow,
    publish_verified,
)


def test_atomic_write_leaves_no_temp(tmp_path):
    p = tmp_path / "a.json"
    atomic_json(p, {"x": 1})
    atomic_write(p, b"raw")
    assert p.read_bytes() == b"raw"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["a.json"]


def test_lock_refuses_second_holder_and_names_it(tmp_path):
    held = RunLock(tmp_path / "run.lock", "train")
    with pytest.raises(SystemExit, match=rf"RUN_REFUSED train: .*pid {os.getpid()}"):
        RunLock(tmp_path / "run.lock", "train")
    held.release()
    RunLock(tmp_path / "run.lock").release()          # free again after the with block


def test_identity_first_write_then_refuse_then_allow(tmp_path):
    m = tmp_path / "identity.json"
    check_identity(m, {"bs": 8, "teacher": "a"})
    check_identity(m, {"bs": 8, "teacher": "a"})       # same settings: fine
    with pytest.raises(SystemExit, match=r"RUN_REFUSED .*bs: 8 -> 16"):
        check_identity(m, {"bs": 16, "teacher": "a"})
    with pytest.raises(SystemExit, match="teacher"):    # allowing bs does not allow teacher
        check_identity(m, {"bs": 16, "teacher": "b"}, parse_allow(["bs"]))
    with pytest.raises(SystemExit, match="bs"):         # k=v allows only that value
        check_identity(m, {"bs": 32, "teacher": "a"}, parse_allow(["bs=16"]))
    check_identity(m, {"bs": 16, "teacher": "a"}, parse_allow(["bs=16"]), log=lambda *_: None)
    man = json.loads(m.read_text())
    assert man["identity"]["bs"] == 16 and man["history"][0]["changed"] == {"bs": [8, 16]}


def test_file_id_uses_sidecar_and_hashes_small_files(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"abc")
    assert file_id(f)["sha256"].startswith("ba7816bf")
    (tmp_path / "w.bin.sha256").write_text("deadbeef  w.bin\n")
    assert file_id(f)["sha256"] == "deadbeef"


def test_control_boundary_pause_resume_and_drain(tmp_path):
    before = signal.getsignal(signal.SIGTERM)
    ctl = Control(tmp_path / "c", log=lambda *_: None)
    try:
        assert ctl.boundary() == "run"
        (tmp_path / "c").write_text("pause\n")
        hits = []

        def resume():
            time.sleep(0.3)
            (tmp_path / "c").write_text("run\n")

        threading.Thread(target=resume, daemon=True).start()
        t0 = time.time()
        assert ctl.boundary(on_pause=lambda: hits.append(1), poll=0.05) == "run"
        assert hits == [1] and time.time() - t0 >= 0.25
        (tmp_path / "c").write_text("drain\n")
        assert ctl.boundary() == "drain"
    finally:
        ctl.restore()
    assert signal.getsignal(signal.SIGTERM) is before   # handlers restored


def test_control_resets_a_stale_mode_at_start(tmp_path):
    (tmp_path / "c").write_text("drain\n")
    ctl = Control(tmp_path / "c", log=lambda *_: None)
    try:
        assert ctl.mode() == "run"
    finally:
        ctl.restore()


def test_state_is_merged_and_atomic(tmp_path):
    st = State(tmp_path / "s.json", run="r1")
    st.update(status="running", step=1)
    st.update(step=2)
    d = json.loads((tmp_path / "s.json").read_text())
    assert d["run"] == "r1" and d["status"] == "running" and d["step"] == 2 and d["pid"] == os.getpid()


def test_first_sigterm_drains_second_stops_at_once(tmp_path):
    code = textwrap.dedent(f"""
        import os, signal, sys, time
        from omk_qad.runctl import Control
        c = Control({str(tmp_path / 'c')!r}, log=lambda *a: print(*a, flush=True))
        os.kill(os.getpid(), signal.SIGTERM)
        print("MODE", c.mode(), flush=True)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        print("NOT REACHED", flush=True)
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                       env={**os.environ, "PYTHONPATH": os.getcwd()})
    assert "MODE drain" in r.stdout and "NOT REACHED" not in r.stdout and r.returncode == 130


def test_publish_verified_renames_only_a_verified_build(tmp_path):
    out = tmp_path / "m.gguf"

    def good(part):
        part.write_bytes(b"gguf")
        part.with_suffix(".export.json").write_text(json.dumps({"out": str(part)}))
        part.with_suffix(".imatrix.gguf").write_bytes(b"im")
        return {"out": str(part)}

    (tmp_path / "m.partial.gguf").write_bytes(b"left by a kill")
    rep = publish_verified(out, good, sidecars=(".imatrix.gguf",))
    assert rep == {"out": str(out), "ok": True} and out.read_bytes() == b"gguf"
    assert json.loads((tmp_path / "m.export.json").read_text()) == {"out": str(out), "ok": True}
    assert (tmp_path / "m.imatrix.gguf").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.export.json", "m.gguf", "m.gguf.lock", "m.imatrix.gguf"]

    def bad(part):
        part.write_bytes(b"wrong")
        part.with_suffix(".export.json").write_text(json.dumps({"out": str(part)}))
        raise SystemExit("VERIFY FAILED")

    out2 = tmp_path / "n.gguf"
    with pytest.raises(SystemExit, match="VERIFY FAILED"):
        publish_verified(out2, bad)
    assert not out2.exists() and (tmp_path / "n.verify-failed.gguf").read_bytes() == b"wrong"
    assert json.loads((tmp_path / "n.verify-failed.export.json").read_text())["ok"] is False
    assert out.read_bytes() == b"gguf"  # an earlier good export is never touched by a failed one


def test_multi_forwards_signals_to_every_child(tmp_path):
    from omk_qad.multi import _launch

    child = textwrap.dedent("""
        import pathlib, signal, sys, time
        out = pathlib.Path(sys.argv[1])
        signal.signal(signal.SIGTERM, lambda *a: (out.write_text("drained"), sys.exit(0)))
        out.write_text("up")
        time.sleep(60)
    """)
    jobs = [(n, [sys.executable, "-c", child, str(tmp_path / f"{n}.st")], dict(os.environ), tmp_path / f"{n}.log")
            for n in ("a", "b")]
    before = signal.getsignal(signal.SIGTERM)

    def kick():
        for _ in range(200):
            if all((tmp_path / f"{n}.st").exists() for n in ("a", "b")):
                break
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)  # to the driver only: it must reach both children

    threading.Thread(target=kick, daemon=True).start()
    t0 = time.time()
    res = _launch(jobs)
    assert time.time() - t0 < 30 and {n: r["rc"] for n, r in res.items()} == {"a": 0, "b": 0}
    assert all((tmp_path / f"{n}.st").read_text() == "drained" for n in ("a", "b"))
    assert signal.getsignal(signal.SIGTERM) is before


def test_runctl_cli_controls_a_live_run_and_refuses_a_dead_one(tmp_path):
    """bm-905 (owner 2026-12-12): a recipe's run.sh drains / pauses / snapshots through ``python -m omk_qad.runctl``.

    A stage dir whose run.lock no process holds: every action but status is refused. A live holder: drain writes the
    control file, ``--wait`` returns once the holder has exited; RUN = the --out dir resolves to its stage dir.
    """
    st = tmp_path / "stage1"
    st.mkdir()
    (st / "control").write_text("run\n")
    atomic_json(st / "state.json", {"status": "running", "step": 7})
    cli = [sys.executable, "-m", "omk_qad.runctl"]
    p = subprocess.run([*cli, "drain", str(tmp_path)], capture_output=True, text=True, check=False)
    assert p.returncode != 0 and "RUNCTL_REFUSED drain" in p.stderr
    p = subprocess.run([*cli, "status", str(tmp_path)], capture_output=True, text=True, check=True)
    assert "process none" in p.stdout and '"step": 7' in p.stdout
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import time
        from pathlib import Path
        from omk_qad.runctl import RunLock
        lock = RunLock({str(st / "run.lock")!r}, "test")  # flock taken here, held until exit
        ctl = Path({str(st / "control")!r})
        while ctl.read_text().strip() != "drain":
            time.sleep(0.2)
        """)])
    try:
        t0 = time.time()
        while not (st / "run.lock").exists() and time.time() - t0 < 20:
            time.sleep(0.1)
        time.sleep(1.0)
        p = subprocess.run([*cli, "snapshot", str(st), "--label", "probe"], capture_output=True, text=True, check=True)
        assert (st / "control").read_text().strip() == "snapshot probe"
        p = subprocess.run([*cli, "drain", str(tmp_path), "--wait", "--poll", "0.2"], capture_output=True, text=True,
                           check=True, timeout=60)
        assert "RUNCTL drain" in p.stdout and "process none" in p.stdout and holder.poll() is not None
    finally:
        holder.kill()


def test_runctl_resolves_run_dirs_stage_dirs_and_sidecars(tmp_path):
    """bm-921: one runctl CLI for every long omk_qad tool.

    open_run's run dir (kfac, loop.train, grpo_train), a train --out dir (its newest stage), and OUT sidecars
    (kfac_round, replay); open_run refuses a second process on the same run dir.
    """
    from omk_qad.runctl import open_run, run_files

    lock, ctl, st = open_run(tmp_path / "kfac", "omk_qad.kfac")
    assert json.loads((tmp_path / "kfac" / "state.json").read_text())["status"] == "running"
    assert run_files(tmp_path / "kfac") == (tmp_path / "kfac" / "control", tmp_path / "kfac" / "run.lock",
                                            tmp_path / "kfac" / "state.json")
    p = subprocess.run([sys.executable, "-c", "from omk_qad.runctl import open_run; "
                        f"open_run({str(tmp_path / 'kfac')!r}, 'second')"], capture_output=True, text=True, check=False)
    assert p.returncode != 0 and "RUN_REFUSED" in p.stdout + p.stderr
    lock.release()
    for s in ("stage1", "stage2"):
        (tmp_path / "train" / s).mkdir(parents=True)
        atomic_json(tmp_path / "train" / s / "state.json", {"status": "done"})
        time.sleep(0.05)
    assert run_files(tmp_path / "train")[0] == tmp_path / "train" / "stage2" / "control"
    out = tmp_path / "tier-IQ2_XXS.gguf"
    (tmp_path / "tier-IQ2_XXS.gguf.control").write_text("run\n")
    assert run_files(out) == (Path(f"{out}.control"), Path(f"{out}.lock"), Path(f"{out}.state.json"))
    with pytest.raises(SystemExit, match="no omk_qad run here"):
        run_files(tmp_path / "nothing")


def test_runctl_controls_a_cache_build_through_its_cache_lock(tmp_path):
    """bm-921: ``train --phase cache`` holds ``<cache>/cache.lock`` (not run.lock): runctl must see it live."""
    from omk_qad.runctl import run_files

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "control").write_text("run\n")
    atomic_json(cache / "state.json", {"status": "running", "step": "cache"})
    (cache / "cache.lock").write_text("")
    assert run_files(cache)[1] == cache / "cache.lock"
    cli = [sys.executable, "-m", "omk_qad.runctl"]
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import time
        from pathlib import Path
        from omk_qad.runctl import RunLock
        lock = RunLock({str(cache / "cache.lock")!r}, "cache test")
        ctl = Path({str(cache / "control")!r})
        while ctl.read_text().strip() != "drain":
            time.sleep(0.2)
        """)])
    try:
        time.sleep(1.5)
        subprocess.run([*cli, "drain", str(cache), "--wait"], capture_output=True, text=True, check=True, timeout=60)
        assert holder.wait(timeout=30) == 0
    finally:
        holder.kill()
    (cache / "run.lock").write_text("")  # a dir with both: run.lock wins (train / kfac runs)
    assert run_files(cache)[1] == cache / "run.lock"
