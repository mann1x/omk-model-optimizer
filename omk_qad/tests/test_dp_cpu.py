# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103, F811
"""CPU tests of data-parallel QAD training (omk_qad.dp): ``--dp 2`` = two gloo processes, one replica each.

The contract: W ranks at ``--accum A`` compute what one process computes at ``--accum A*W`` (micro-batch k*W + r on
rank r). With fp32 latents (no stochastic rounding) and W=2 the result is bit-identical; with fp16 latents the ranks
stay in lockstep (same bits on every rank, DP_CHECK), pause/resume and kill/resume are bitwise, rank 0 is the only
writer, a dead rank fails the run naming it, and a one-ulp divergence stops the run (DP_DIVERGED).

Artifacts go to $OMK_QAD_WORK (persistent disk; /tmp is tmpfs on solidpc). No GPU: gloo on CPU only.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from omk_qad.tests.test_qad_cpu import CPU_ENV, TRAIN, WORK, setup  # noqa: F401

# Both ranks re-encode the whole student every step: half the cores each, and the one-process references get the same
# thread count (CPU reductions may depend on it, and the bit-identity test compares the two).
THREADS = str(max(1, len(os.sched_getaffinity(0)) // 2))
DP_ENV = {**CPU_ENV, "OMK_QAD_DP_SELFTEST_MB": "4", "OMK_QAD_DP_GRACE": "10", "OMP_NUM_THREADS": THREADS}
LOCKSTEP = ("--bs", "1", "--dp", "2", "--refresh", "2", "--ggml-refresh", "2", "--eval-every", "2")  # fp16 latents
STEP_LINE = re.compile(r"^step (\d+) loss=(\S+) .* rows (\[[^\]]*\])", re.MULTILINE)


def _fresh(name: str) -> Path:
    d = WORK / name
    if d.exists():
        shutil.rmtree(d)  # test scratch of this test only
    return d


def _train(setup_, kind: str, out: Path, *extra: str, env: dict | None = None, check: bool = True):
    model, lay = setup_[kind]
    cache = {"moe": setup_["cache"], "dense_tied": setup_["cache_tied"]}[kind]
    cmd = [sys.executable, "-m", "omk_qad.train", *TRAIN, "--model", str(model), "--layout", str(lay), "--cache",
           str(cache), "--out", str(out), "--steps", "3", "--eval-every", "3", "--save-every", "1", *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env or DP_ENV, check=False, timeout=3600)
    if check:
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]
    return proc


def _final(out: Path) -> dict:
    return torch.load(out / "stage1" / "final.pt", weights_only=False)


def _same(x, y, where: str = "") -> None:
    """Exact equality of nested checkpoint values (tensors: torch.equal, same dtype)."""
    if isinstance(x, torch.Tensor):
        assert isinstance(y, torch.Tensor) and x.dtype == y.dtype and torch.equal(x, y), where
    elif isinstance(x, dict):
        assert isinstance(y, dict) and x.keys() == y.keys(), (where, set(x) ^ set(y))
        for k in x:
            _same(x[k], y[k], f"{where}.{k}")
    elif isinstance(x, list | tuple):
        assert len(x) == len(y), where
        for i, (u, v) in enumerate(zip(x, y, strict=True)):
            _same(u, v, f"{where}[{i}]")
    else:
        assert x == y, (where, x, y)


def _close(x, y, where: str = "", rtol: float = 1e-12) -> None:
    """Eval records: numbers to ``rtol``, everything else exactly."""
    if isinstance(x, dict):
        assert x.keys() == y.keys(), (where, set(x) ^ set(y))
        for k in x:
            _close(x[k], y[k], f"{where}.{k}", rtol)
    elif isinstance(x, list | tuple):
        assert len(x) == len(y), where
        for i, (u, v) in enumerate(zip(x, y, strict=True)):
            _close(u, v, f"{where}[{i}]", rtol)
    elif isinstance(x, float):
        assert math.isclose(x, y, rel_tol=rtol, abs_tol=0.0), (where, x, y)
    else:
        assert x == y, (where, x, y)


def _steps(out: Path) -> dict:
    """{step: (loss as logged, rows)} from the run log (rank 0's)."""
    return {int(m[1]): (m[2], json.loads(m[3])) for m in STEP_LINE.finditer((out / "stage1" / "log.txt").read_text())}


@pytest.mark.parametrize("kind", ["moe", "dense_tied"])  # dense_tied: tied head (2 uses), MTP head
def test_dp2_is_bit_identical_to_accum2_on_one_process(setup, kind):
    """fp32 latents, 3 steps: every latent, Adafactor / AdamW state, fp param, stat and row equal; evals to 1e-12."""
    one, dp = _fresh(f"run_dp_ref_{kind}"), _fresh(f"run_dp_{kind}")
    _train(setup, kind, one, "--bs", "1", "--accum", "2", "--latent-dtype", "fp32")
    p = _train(setup, kind, dp, "--bs", "1", "--dp", "2", "--latent-dtype", "fp32")
    assert "DP_INIT rank 1/2 backend gloo" in p.stdout and "DP_CHECK ok start" in p.stdout
    a, b = _final(one), _final(dp)
    assert a["step"] == b["step"] == 3
    for key in ("latents", "adafactor", "fp", "adamw", "stats"):
        _same(a[key], b[key], key)
    assert any(t.sum() > 0 for _, _, t, *_ in a["adafactor"].values())  # the latents did update
    assert a["rows_done"] == b["rows_done"] == 6 and b["dp"] == {"world": 2, "rows_done": 6} and "dp" not in a
    _close(a["results"], b["results"], "results")
    sa, sb = _steps(one), _steps(dp)
    assert sorted(sa) == [1, 2, 3] and sa == sb  # the same rows per step (micro-batch k*W + r), the same loss



def test_one_process_accum2_checkpoint_resumes_under_dp2(setup):
    """bm-905: a one-process --accum 2 checkpoint (no rows_done, as before --dp) resumes under --dp 2 --accum 1.

    The cursor continues at step x 2 rows and the final state equals the straight one-process run.
    """
    ref, out = _fresh("run_dp_switch_ref"), _fresh("run_dp_switch")
    one = ("--bs", "1", "--accum", "2", "--latent-dtype", "fp32")
    _train(setup, "moe", ref, *one)
    (out / "stage1").mkdir(parents=True)
    (out / "stage1" / "PAUSE").touch()
    p = _train(setup, "moe", out, *one)
    assert "PAUSED at step 1" in p.stdout
    ck_path = out / "stage1" / "last.pt"
    ck = torch.load(ck_path, weights_only=False)
    assert ck.pop("rows_done") == 2 and "dp" not in ck  # make it a pre-cursor checkpoint
    torch.save(ck, ck_path)
    p = _train(setup, "moe", out, "--bs", "1", "--dp", "2", "--latent-dtype", "fp32", "--allow-change", "accum", "dp")
    assert "RESUME from step 1" in p.stdout and "rows done 2" in p.stdout, p.stdout[-3000:]
    a, b = _final(ref), _final(out)
    for key in ("latents", "adafactor", "fp", "adamw"):
        _same(a[key], b[key], key)
    assert b["rows_done"] == 6
    assert _steps(ref) == _steps(out)  # steps 2-3 read rows [2, 3] and [4, 5] in both

@pytest.fixture(scope="module")
def straight(setup):
    """A straight --dp 2 fp16 run (refresh windows, an eval every 2 steps); rank 1 dumps its final latents."""
    out = _fresh("run_dp_straight")
    p = _train(setup, "moe", out, *LOCKSTEP, env={**DP_ENV, "OMK_QAD_DP_DUMP": str(out / "rank_dump")})
    return out, p


def test_dp_ranks_stay_in_lockstep_with_fp16_latents(straight):
    """Stochastic rounding on both ranks from one RNG stream: rank 1's latents == rank 0's final.pt, bit for bit."""
    out, p = straight
    fin = _final(out)
    dump = torch.load(f"{out / 'rank_dump'}.rank1.pt", weights_only=False)
    assert {t.dtype for t in fin["latents"].values()} == {torch.float16}
    _same(fin["latents"], dump, "latents")
    log0 = (out / "stage1" / "log.txt").read_text()
    log1 = (out / "stage1" / "log.rank1.txt").read_text()
    for s in (1, 2, 3):
        assert f"DP_CHECK ok step {s} (step)" in log0 and f"[r1] DP_CHECK ok step {s} (step)" in log1
    assert "DP_CHECK ok start" in p.stdout


def test_dp_pause_resume_is_bitwise(setup, straight):
    """PAUSE file -> drained after step 1 -> relaunch: the final state equals the straight run's."""
    out = _fresh("run_dp_paused")
    (out / "stage1").mkdir(parents=True)
    (out / "stage1" / "PAUSE").touch()
    p = _train(setup, "moe", out, *LOCKSTEP)
    assert "PAUSED at step 1" in p.stdout and not (out / "stage1" / "final.pt").exists()
    assert json.loads((out / "stage1" / "state.json").read_text())["status"] == "drained"
    assert not (out / "stage1" / "PAUSE").exists()
    p = _train(setup, "moe", out, *LOCKSTEP)
    assert "RESUME from step 1" in p.stdout and "rows done 2" in p.stdout
    a, b = _final(straight[0]), _final(out)
    for key in ("latents", "adafactor", "fp", "adamw", "stats"):
        _same(a[key], b[key], key)
    assert _steps(straight[0]) == {**_steps(out)}


def test_dp_drain_and_snapshot_have_one_writer(setup):
    """A snapshot request at step 1 and a drain at step 2: both ranks exit 0, rank 0 alone wrote the run dir."""
    hooks = {**DP_ENV, "OMK_QAD_SNAPSHOT_AT": "step1:probe", "OMK_QAD_DRAIN_AT": "step2"}
    one, dp = _fresh("run_dp_ctl_ref"), _fresh("run_dp_ctl")
    _train(setup, "moe", one, "--bs", "1", "--accum", "2", env=hooks)
    t0 = time.time()
    p = _train(setup, "moe", dp, "--bs", "1", "--dp", "2", env=hooks)
    assert "PAUSED at step 2 (drain)" in p.stdout, p.stdout[-3000:]
    st = json.loads((dp / "stage1" / "state.json").read_text())
    assert st["status"] == "drained" and st["step"] == 2
    snaps = dp / "stage1" / "snapshots"
    assert [f.name for f in snaps.glob("*.pt")] == ["snap_step0000001_probe.pt"]
    assert [f.name for f in snaps.glob("*.request.json")] == ["snap_step0000001_probe.request.json"]
    assert torch.load(snaps / "snap_step0000001_probe.pt", weights_only=False)["step"] == 1

    def files(d: Path) -> set:
        return {str(f.relative_to(d)) for f in d.rglob("*") if f.is_file() and "wandb" not in f.parts}

    assert files(dp / "stage1") - {"log.rank1.txt"} == files(one / "stage1"), "rank 1 wrote into the run dir"
    assert time.time() - t0 < 1800


def test_dp_background_save_is_bitwise_and_links_the_scheduled_snapshot(setup, straight):
    """bm-905 (owner 2026-12-12): --background-save writes checkpoints from rank 0's writer thread.

    Drained at step 2 then resumed, both segments in the background mode: the final state equals the straight run's
    bit for bit. The numbered snapshot of step 2 (= the pre-eval save of that step) is a hardlink of last.pt, never a
    second write; every queued write is on disk before the drained run exits.
    """
    out = _fresh("run_dp_bgsave")
    bg = (*LOCKSTEP, "--background-save", "--snapshot-every", "2", "--snapshot-keep", "4")
    p = _train(setup, "moe", out, *bg, env={**DP_ENV, "OMK_QAD_DRAIN_AT": "step2"})
    s1 = out / "stage1"
    assert "PAUSED at step 2 (drain)" in p.stdout, p.stdout[-3000:]
    assert "CKPT_HOST_COPY step 2 -> last.pt" in p.stdout and "CKPT_WRITTEN step 2 last.pt" in p.stdout
    assert "ckpt_step0000002.pt (hardlink of last.pt)" in p.stdout and "CKPT_WRITTEN hardlink ckpt_step0000002.pt" \
        in p.stdout
    num, last = s1 / "ckpt_step0000002.pt", s1 / "last.pt"
    assert os.path.samefile(num, last) and os.path.samefile(num.with_suffix(".json"), last.with_suffix(".json"))
    assert torch.load(num, weights_only=False)["step"] == 2
    p = _train(setup, "moe", out, *bg)
    assert "RESUME from step 2" in p.stdout, p.stdout[-3000:]
    a, b = _final(straight[0]), _final(out)
    for key in ("latents", "adafactor", "fp", "adamw", "stats"):
        _same(a[key], b[key], key)
    assert torch.load(num, weights_only=False)["step"] == 2  # last.pt was replaced by rename: the link kept step 2
    assert not last.exists() and "CKPT_WRITE_FAIL" not in p.stdout


def test_a_dead_rank_fails_the_run_naming_it_and_a_relaunch_resumes(setup, straight):
    """Rank 1 SIGKILLed at step 2: the run fails naming rank 1, last.pt intact, the relaunch resumes bitwise.

    The supervisor exits non-zero within its grace period; the resumed run ends at the straight run's exact state.
    """
    out = _fresh("run_dp_kill")
    t0 = time.time()
    p = _train(setup, "moe", out, *LOCKSTEP, env={**DP_ENV, "OMK_QAD_DP_KILL": "1@step2"}, check=False)
    assert p.returncode != 0
    assert "DP_FAILED rank 1 exited signal SIGKILL" in p.stderr, p.stderr[-3000:]
    assert time.time() - t0 < 900
    st = json.loads((out / "stage1" / "state.json").read_text())
    assert st["status"] == "failed" and st["dp_failed_rank"] == 1 and "rank 1 exited signal SIGKILL" in st["error"]
    assert torch.load(out / "stage1" / "last.pt", weights_only=False)["step"] == 1
    p = _train(setup, "moe", out, *LOCKSTEP)
    assert "RESUME from step 1" in p.stdout
    a, b = _final(straight[0]), _final(out)
    for key in ("latents", "adafactor", "fp", "adamw"):
        _same(a[key], b[key], key)


def test_a_one_ulp_divergence_stops_the_run(setup):
    """One latent element of rank 1 moved by one ulp after step 1: DP_DIVERGED at that step's check, run failed."""
    out = _fresh("run_dp_diverge")
    p = _train(setup, "moe", out, "--bs", "1", "--dp", "2", env={**DP_ENV, "OMK_QAD_DP_PERTURB": "1@step1"},
               check=False)
    assert p.returncode != 0
    assert "DP_PERTURB rank 1 step 1" in p.stdout + p.stderr
    assert "DP_DIVERGED" in p.stdout + p.stderr
    st = json.loads((out / "stage1" / "state.json").read_text())
    assert st["status"] == "failed" and "DP_DIVERGED" in st["error"]
    assert not (out / "stage1" / "last.pt").exists()  # never saved past the divergence (the check runs first)


def test_dp_refuses_what_v1_does_not_support(setup):
    out = _fresh("run_dp_refuse")
    for extra, msg in ((("--phase", "export", "--gguf", str(out / "x.gguf")), "train-phase option"),
                       (("--device", "cuda:1"), "rank r uses cuda:r")):
        p = _train(setup, "moe", out, "--dp", "2", *extra, check=False)
        assert p.returncode != 0 and msg in p.stdout + p.stderr, (p.stdout + p.stderr)[-2000:]


# --------------------------------------------------------------------------------------------- GradReducer unit test
class _Lat:
    """The part of fakequant.Latent the reducer touches; ``update`` records what it was given."""

    def __init__(self, name: str, shape: tuple, ctl, log: list):
        self.name, self.shape, self.ctl, self.log, self.frozen = name, shape, ctl, log, False
        self.param = torch.zeros(shape)
        self.got = None

    def update(self, g: torch.Tensor) -> None:
        self.log.append(self.name)
        self.got = g.clone()


def _reducer_rank(rank: int, out: str) -> None:
    """One rank of the unit test (run as a subprocess): out-of-order and missing submits, then the fp bucket."""
    from types import SimpleNamespace

    from omk_qad import dp

    ctx = dp.DP(rank, 2, rank, "cpu")
    red = dp.GradReducer(ctx, max_inflight=1)  # back-pressure on every issue
    ctl, log = SimpleNamespace(accum=1), []
    lats = {n: _Lat(n, (3, 4), ctl, log) for n in "ABCDE"}
    for n in "ABCDE":  # forward order; the reduce order is E D C B A
        red.record(lats[n])

    def grad(n: str) -> torch.Tensor:
        return torch.full((3, 4), float((rank + 1) * ("ABCDE".index(n) + 1)))

    for n in ("DCBA" if rank == 0 else "AC"):  # rank 1: A before its turn, never B / D; nobody delivers E
        red.submit(lats[n], grad(n))
    red.finish()
    ps = [torch.nn.Parameter(torch.zeros(5)) for _ in range(3)]
    ps[0].grad = torch.full((5,), rank + 1.0)
    if rank == 0:
        ps[1].grad = torch.full((5,), 7.0)
    red.reduce_fp(ps)
    torch.save({"log": log, "got": {n: lt.got for n, lt in lats.items()}, "fp": [p.grad for p in ps],
                "stats": red.stats, "order_after": len(red.order)}, f"{out}.rank{rank}.pt")
    ctx.shutdown()


def test_grad_reducer_orders_zero_fills_and_skips():
    out = _fresh("dp_reducer") / "res"
    out.parent.mkdir(parents=True)
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**CPU_ENV, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "GLOO_SOCKET_IFNAME": "lo"}
    code = ("import sys; from omk_qad.tests.test_dp_cpu import _reducer_rank; "
            "_reducer_rank(int(sys.argv[1]), sys.argv[2])")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(r), str(out)], env=env, cwd=os.getcwd(),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in (0, 1)]
    for p in procs:
        txt, _ = p.communicate(timeout=300)  # no hang
        assert p.returncode == 0, txt[-3000:]
    r0, r1 = (torch.load(f"{out}.rank{r}.pt", weights_only=False) for r in (0, 1))
    assert r0["log"] == r1["log"] == ["D", "C", "B", "A"]  # reverse forward order; E (no rank delivered) skipped
    for n, (g0, g1) in {"A": (1, 2), "B": (2, 0), "C": (3, 6), "D": (4, 0)}.items():
        want = torch.full((3, 4), (g0 + g1) / 2)  # sum over ranks / W; a missing rank counts zero
        assert torch.equal(r0["got"][n], want) and torch.equal(r1["got"][n], want), n
    assert r0["got"]["E"] is None and r1["got"]["E"] is None
    assert r0["stats"] == {"reduced": 5, "zero_filled": 1, "skipped": 1}  # rank 0 never delivered E
    assert r1["stats"] == {"reduced": 5, "zero_filled": 3, "skipped": 1}  # rank 1: B, D, E
    for r in (r0, r1):
        assert torch.equal(r["fp"][0], torch.full((5,), 3.0)) and torch.equal(r["fp"][1], torch.full((5,), 7.0))
        assert r["fp"][2] is None and r["order_after"] == 0


def test_fingerprint_names_do_not_depend_on_the_rank_device(monkeypatch):
    """Fingerprint names are equal across ranks; only the values may differ.

    bm-905 GPU smoke: the RNG entry was named after the device (rng:cuda:0 / rng:cuda:1), so two GPU ranks always
    'fingerprinted other tensors' at the start-up check.
    """
    from types import SimpleNamespace

    from omk_qad.dp import fingerprint

    student = torch.nn.Linear(2, 2).requires_grad_(False)  # nothing trainable: only the RNG entry is device-specific
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device=None: torch.zeros(16, dtype=torch.uint8))
    ctl = SimpleNamespace(stats={})
    n0, v0 = fingerprint({}, student, None, ctl, "cuda:0")
    n1, v1 = fingerprint({}, student, None, ctl, "cuda:1")
    assert n0 == n1 == ["rng:cuda"] and v0 == v1
