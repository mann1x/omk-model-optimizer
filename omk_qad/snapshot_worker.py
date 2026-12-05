# SPDX-License-Identifier: Apache-2.0
r"""Export the snapshots a running QAD asked for, on a GPU that is free, while the training keeps going.

A trainer takes a snapshot on request (``echo "snapshot [label]" > <run>/control`` or ``kill -s RTMIN <pid>``): it
pins the step's full state at ``<run>/snapshots/snap_stepN[_label].pt`` and writes ``snap_stepN[_label].request.json``
(the run's own export command, its python + code path, the eval set, the trainer's eval at that step). This worker
turns each pending request into a verified GGUF::

    python -m omk_qad.snapshot_worker --runs RUN [RUN ...] --gpus 1 [--watch] \\
        [--score-cmd "PY SCORER --gguf {gguf} --eval {eval} ... --out {score_json}"] \\
        [--post-cmd "bash push.sh"]

Per request (state in the request json, ``status`` pending -> exporting -> scoring -> post -> done | failed):

  1. wait for a GPU of ``--gpus`` whose memory in use is below ``--free-mib`` (physical ids as nvidia-smi shows them;
     CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA agree). The worker never claims a GPU: pass only GPUs you hold.
  2. export: the request's ``export_argv`` + ``--load <snapshot> --gguf <out> --device cuda:0`` with the request's
     python and PYTHONPATH, PYTORCH_ALLOC_CONF=expandable_segments:True. The GGUF name is the completion marker
     (omk_qad's export renames it into place only after its verify); a GGUF that already exists is never overwritten
     and is reused only if its ``.export.json`` says ``ok``.
  3. sha256 sidecar.
  4. ``--score-cmd`` (optional): a template with {gguf} {eval} {score_json} {python} {pythonpath} {step}; it must exit 0
     and write {score_json}; ``klk`` / ``top1`` are recorded next to the trainer's eval of that step.
  5. ``--post-cmd`` (optional): run with SNAP_GGUF, SNAP_STEP, SNAP_LABEL, SNAP_SHA256, SNAP_KLK in the env.

One worker per run (``snapshots/worker.lock``). ``snapshots/worker.control``: drain (or SIGUSR1 / SIGTERM) = finish
the request in progress, then exit; ``--watch`` polls for new requests every ``--poll`` s; a restart picks up a request
left in an intermediate status where it stopped (a finished GGUF is reused, never rebuilt). Sentinels SNAPW_START /
SNAPW_DONE / SNAPW_FAIL / SNAPW_IDLE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

from .runctl import Control, RunLock, atomic_json, now

ACTIVE = ("pending", "exporting", "scoring", "post")


def say(msg: str) -> None:
    """Log line with a UTC timestamp."""
    print(f"[snapw {now()}] {msg}", flush=True)


def requests_of(run: Path) -> list[Path]:
    """Request files of ``run`` still to finish, oldest step first."""
    out = []
    for f in sorted((run / "snapshots").glob("snap_step*.request.json")):
        try:
            if json.loads(f.read_text()).get("status") in ACTIVE:
                out.append(f)
        except ValueError:  # noqa: PERF203 - one bad file must not hide the others
            say(f"unreadable request {f} (left alone)")
    return out


def gpu_used_mib(gpu: str) -> int | None:
    """Memory in use on physical GPU ``gpu`` (nvidia-smi id), None when it cannot be read."""
    try:
        r = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30, check=False)
        return int(r.stdout.strip().splitlines()[0]) if r.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def free_gpu(gpus: list[str], free_mib: int) -> str | None:
    """First GPU of ``gpus`` with less than ``free_mib`` MiB in use ("cpu" passes through)."""
    for g in gpus:
        if g == "cpu":
            return g
        used = gpu_used_mib(g)
        if used is not None and used < free_mib:
            return g
    return None


def fill(template: str, **vals: str) -> str:
    """Replace only the known ``{name}`` placeholders: other braces (JSON, a dict) stay as written."""
    for k, v in vals.items():
        template = template.replace("{" + k + "}", v)
    return template


def sha256(path: Path) -> str:
    """sha256 of a (large) file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class Job:
    """One request: its json is rewritten (atomically) at every status change."""

    def __init__(self, path: Path, out_root: Path | None):
        """Load the request; outputs go to ``<out_root or snapshots>/<name>/``."""
        self.path = path
        self.req = json.loads(path.read_text())
        self.name = path.name.removesuffix(".request.json")
        self.dir = (out_root or path.parent) / self.name
        stem = Path(self.req["run"]).parent.name or "qad"
        self.gguf = self.dir / f"{stem}-{self.name}.gguf"

    def update(self, **kw) -> None:
        """Merge ``kw`` into the request json."""
        self.req.update(kw, updated_at=now())
        atomic_json(self.path, self.req)

    def env(self, gpu: str) -> dict:
        """Environment of the export / score subprocesses."""
        env = {**os.environ, "PYTHONPATH": self.req["pythonpath"], "PYTORCH_ALLOC_CONF": "expandable_segments:True",
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WANDB_MODE": "disabled"}
        env["CUDA_VISIBLE_DEVICES"] = "" if gpu == "cpu" else gpu
        return env


def _run(cmd: list[str] | str, log: Path, env: dict, shell: bool = False) -> int:
    with open(log, "a") as fh:
        fh.write(f"\n# {now()} {cmd if shell else shlex.join(cmd)}\n")
        fh.flush()
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                              shell=shell, check=False).returncode


def _tail(log: Path, n: int = 6) -> str:
    try:
        return " | ".join(log.read_text(errors="replace").splitlines()[-n:])[-800:]
    except OSError:
        return ""


def process(job: Job, gpu: str, a) -> bool:
    """Export (+ score, + post) one request on ``gpu``; True when it reached done."""
    job.dir.mkdir(parents=True, exist_ok=True)
    env, dev = job.env(gpu), ("cpu" if gpu == "cpu" else "cuda:0")
    say(f"SNAPW_START {job.name} step {job.req['step']} on {'cpu' if gpu == 'cpu' else 'GPU ' + gpu} -> {job.gguf}")
    rep = job.gguf.with_suffix(".export.json")
    if job.gguf.exists():
        ok = rep.exists() and json.loads(rep.read_text()).get("ok") is True
        if not ok:
            job.update(status="failed", stage="export", error=f"{job.gguf} exists without an ok export report")
            say(f"SNAPW_FAIL {job.name}: {job.gguf} exists without an ok .export.json (never overwritten)")
            return False
        say(f"{job.name}: GGUF already exported, reused")
    else:
        job.update(status="exporting", gpu=gpu, worker_pid=os.getpid(), gguf=str(job.gguf))
        cmd = [job.req["python"], "-m", "omk_qad.train", *job.req["export_argv"], "--load", job.req["ckpt"],
               "--gguf", str(job.gguf), "--device", dev]
        t0 = time.time()
        rc = _run(cmd, job.dir / "export.log", env)
        if rc != 0 or not job.gguf.exists():
            job.update(status="failed", stage="export", rc=rc, error=_tail(job.dir / "export.log"))
            say(f"SNAPW_FAIL {job.name}: export rc {rc}: {_tail(job.dir / 'export.log', 3)}")
            return False
        job.update(export_s=round(time.time() - t0))
    vf = json.loads(rep.read_text()).get("verify_failures") if rep.exists() else None
    side = job.gguf.with_name(job.gguf.name + ".sha256")
    digest = side.read_text().split()[0] if side.exists() else sha256(job.gguf)
    if not side.exists():
        side.write_text(f"{digest}  {job.gguf.name}\n")
    job.update(sha256=digest, size=job.gguf.stat().st_size, verify_failures=vf)
    score = {}
    if a.score_cmd:
        if not job.req.get("eval"):
            job.update(status="failed", stage="score", error="request has no eval set (trainer had no cache/eval.pt)")
            say(f"SNAPW_FAIL {job.name}: --score-cmd given but the request has no eval set")
            return False
        job.update(status="scoring")
        sj = job.dir / "score.json"
        cmd = fill(a.score_cmd, gguf=shlex.quote(str(job.gguf)), eval=shlex.quote(job.req["eval"]),
                   score_json=shlex.quote(str(sj)), python=shlex.quote(job.req["python"]),
                   pythonpath=shlex.quote(job.req["pythonpath"]), step=str(job.req["step"]), device=dev)
        rc = _run(cmd, job.dir / "score.log", env, shell=True)
        if rc != 0 or not sj.exists():
            job.update(status="failed", stage="score", rc=rc, error=_tail(job.dir / "score.log"))
            say(f"SNAPW_FAIL {job.name}: score rc {rc}: {_tail(job.dir / 'score.log', 3)}")
            return False
        q = json.loads(sj.read_text())
        score = {k: q[k] for k in ("klk", "top1", "jaccard", "scored") if k in q}
        te = job.req.get("trainer_eval") or {}
        if "klk" in score and te.get("klk"):
            score["klk_vs_trainer_pct"] = round(100 * (score["klk"] / te["klk"] - 1), 2)
        job.update(score=score)
    if a.post_cmd:
        job.update(status="post")
        penv = {**os.environ, "SNAP_GGUF": str(job.gguf), "SNAP_STEP": str(job.req["step"]),
                "SNAP_LABEL": job.req.get("label", ""), "SNAP_SHA256": digest,
                "SNAP_KLK": str(score.get("klk", "")), "SNAP_REQUEST": str(job.path)}
        rc = _run(a.post_cmd, job.dir / "post.log", penv, shell=True)
        if rc != 0:
            job.update(status="failed", stage="post", rc=rc, error=_tail(job.dir / "post.log"))
            say(f"SNAPW_FAIL {job.name}: post-cmd rc {rc}: {_tail(job.dir / 'post.log', 3)}")
            return False
    job.update(status="done", done_at=now())
    extra = (f" GGUF klk {score['klk']:.5f} ({score.get('klk_vs_trainer_pct', 0):+.2f} % vs trainer)"
             if "klk" in score else "")
    say(f"SNAPW_DONE {job.name} {job.gguf} sha {digest[:12]}{extra}")
    return True


def main(argv=None) -> int:
    """CLI entry point; exit 0 = every request seen is done, 1 = one failed, 3 = drained."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="QAD run dirs (the stage dir holding snapshots/)")
    ap.add_argument("--gpus", default="0", help="physical GPU ids to use, comma separated, or 'cpu' (tests)")
    ap.add_argument("--free-mib", type=int, default=2000, help="a GPU is free below this many MiB in use")
    ap.add_argument("--out-root", default="", help="outputs under <out-root>/<snapshot> (default snapshots/<snap>/)")
    ap.add_argument("--score-cmd", default="", help="score template: {gguf} {eval} {score_json} {python} "
                    "{pythonpath} {step} {device}; must write {score_json}")
    ap.add_argument("--post-cmd", default="", help="run after a GGUF is done (SNAP_* env vars)")
    ap.add_argument("--watch", action="store_true", help="keep polling for new requests (else exit when none left)")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between polls (requests, free GPU)")
    ap.add_argument("--gpu-wait", type=float, default=0.0, help="give up after this many s without a free GPU "
                    "(0 = wait forever)")
    a = ap.parse_args(argv)
    runs = [Path(r) for r in a.runs]
    for r in runs:
        if not (r / "snapshots").is_dir():
            (r / "snapshots").mkdir(parents=True)
    locks = [RunLock(r / "snapshots" / "worker.lock", f"snapshot worker {r}") for r in runs]
    ctl = Control(runs[0] / "snapshots" / "worker.control", name="snapshot worker", log=say)
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    out_root = Path(a.out_root) if a.out_root else None
    failed = False
    try:
        while True:
            pending = [p for r in runs for p in requests_of(r)]
            if not pending:
                if not a.watch:
                    say("SNAPW_IDLE no pending request")
                    return 1 if failed else 0
                if ctl.boundary(poll=a.poll) == "drain":
                    say("drained (idle)")
                    return 3
                time.sleep(a.poll)
                continue
            t_wait = time.time()
            while (gpu := free_gpu(gpus, a.free_mib)) is None:
                if ctl.boundary() == "drain":
                    say("drained while waiting for a GPU")
                    return 3
                if a.gpu_wait and time.time() - t_wait > a.gpu_wait:
                    say(f"SNAPW_FAIL no free GPU among {gpus} for {a.gpu_wait:.0f}s ({len(pending)} pending)")
                    return 1
                time.sleep(a.poll)
            ok = process(Job(pending[0], out_root), gpu, a)
            failed |= not ok
            if ctl.boundary() == "drain":
                say("drained after a request")
                return 3
    finally:
        ctl.restore()
        for lk in locks:
            lk.release()


if __name__ == "__main__":
    raise SystemExit(main())
