# SPDX-License-Identifier: Apache-2.0
"""Data-parallel QAD training: one full replica per device, gradients all-reduced inside backward (bm-905).

The trainer applies every latent's update inside backward (``fakequant.Latent.on_grad``), so there is never a
``.grad`` for torch DDP to bucket. Here the all-reduce sits in that per-tensor delivery path instead:

``GradReducer``   held as ``fakequant.Control.dp``. Every forward use of a non-frozen latent is recorded (first use
                  wins), and a delivered gradient is all-reduced (fp32 SUM, async) strictly in the REVERSE of that
                  order -- identical on every rank, and the order the deliveries actually come in (MTP -> head ->
                  trunk L..0). A gradient that arrives early waits its turn; completions are applied in issue order
                  (FIFO, host-polled, back-pressure past ``max_inflight`` bytes) as ``update(sum / (accum * W))``.
                  ``finish()`` (after the flush loop) reduces zeros for any recorded latent this rank never delivered,
                  so the collective sequence matches on every rank; a sum that is all zero (no rank delivered) is not
                  applied, as no update happens on one process. Frozen latents are never recorded.
                  With W ranks at --accum A this computes what one process computes at --accum A*W, micro-batch
                  k*W+r on rank r; at A=1, W=2 and fp32 latents the result is bit-identical (``a+b`` is commutative).
``reduce_fp``     the fp (AdamW) params' .grad as one flat bucket after the flush; a param without a gradient on every
                  rank keeps none (AdamW then skips it, as on one process).
``fingerprint`` / ``DP.check``
                  per-tensor int64 sums of the raw bits of every latent, its Adafactor state, the fp params, the AdamW
                  state, the step stats and the RNG the stochastic rounding draws from, compared across ranks
                  (``DP_CHECK ok`` / ``DP_DIVERGED``). Lockstep rests on the fixed update order and on ``sr_cast``
                  being the only RNG consumer; the check turns any break of that into a loud stop.
``supervise``     ``--dp N``: holds ``run.lock``, spawns N workers (torch.multiprocessing, spawn), forwards SIGUSR1 /
                  SIGUSR2 / SIGRTMIN / SIGTERM / SIGINT to rank 0 only (ranks >= 1 ignore them; workers run in their
                  own process group so a terminal Ctrl-C reaches rank 0 once), and when a rank fails writes
                  ``state.json`` status failed naming it, after the others exit (or are killed past a grace period).
                  torchrun's environment (RANK / WORLD_SIZE / LOCAL_RANK) is accepted too (no supervisor then).

Process groups: the gradient group is NCCL on CUDA (gloo on CPU) with ``--dp-timeout-min``; control, objects and
barriers use a separate gloo group (6 h: rank-0 IO such as a 54 GB checkpoint runs while the others wait there).
"""

from __future__ import annotations

import collections
import contextlib
import datetime
import hashlib
import multiprocessing.connection
import os
import signal
import socket
import sys
import time
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from pathlib import Path

ENV_SUPERVISED = "OMK_QAD_DP_SUPERVISED"
CTL_TIMEOUT = datetime.timedelta(hours=6)
MAX_INFLIGHT = 2 << 30  # bytes of gradients in flight before submit waits on the oldest reduction
FORWARDED = tuple(s for s in (signal.SIGUSR1, signal.SIGUSR2, signal.SIGTERM, signal.SIGINT,
                              getattr(signal, "SIGRTMIN", None)) if s is not None)
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo", "NCCL_NVLS_ENABLE": "0", "NCCL_MAX_NCHANNELS": "4",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
REDUCE_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}

_CTX: list = [None]


class DPDivergedError(RuntimeError):
    """Ranks no longer hold the same training state (or no longer agree on the collective order)."""


def current() -> DP | None:
    """The data-parallel context of this process (None: a single-process run)."""
    return _CTX[0]


def torchrun_env() -> tuple[int, int, int] | None:
    """(rank, world, local_rank) when launched by torchrun / the supervisor with WORLD_SIZE > 1, else None."""
    env = os.environ
    if not all(k in env for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")):
        return None
    world = int(env["WORLD_SIZE"])
    return (int(env["RANK"]), world, int(env["LOCAL_RANK"])) if world > 1 else None


def _log(msg: str) -> None:
    print(msg, flush=True)


# ===================================================================================================== context
class DP:
    """Process groups and collective helpers of one rank."""

    def __init__(self, rank: int, world: int, local_rank: int, device: str, timeout_min: float = 30.0):
        """Join the run's process groups (env:// rendezvous): gradients on NCCL (CUDA) / gloo (CPU), control on gloo."""
        self.rank, self.world, self.local_rank, self.device = rank, world, local_rank, device
        self.cuda = device != "cpu"
        self.latents: dict | None = None  # set by the trainer: the eval pre-serve walks them (prewarm)
        kw = {}
        if self.cuda:
            torch.cuda.set_device(torch.device(device))
            kw["device_id"] = torch.device(device)
        dist.init_process_group("nccl" if self.cuda else "gloo", rank=rank, world_size=world,
                                timeout=datetime.timedelta(minutes=timeout_min), **kw)
        self.grad_pg = dist.group.WORLD
        self.ctl_pg = dist.new_group(backend="gloo", timeout=CTL_TIMEOUT)
        _CTX[0] = self

    # ---------------------------------------------------------------- gloo object helpers
    def bcast(self, obj=None, src: int = 0):
        """``obj`` of rank ``src`` on every rank (gloo, pickled)."""
        box = [obj if self.rank == src else None]
        dist.broadcast_object_list(box, src=src, group=self.ctl_pg)
        return box[0]

    def gather(self, obj) -> list:
        """Every rank's ``obj``, in rank order (gloo, pickled)."""
        out = [None] * self.world
        dist.all_gather_object(out, obj, group=self.ctl_pg)
        return out

    def barrier(self) -> None:
        """Wait for every rank (gloo: no NCCL collective ever waits across rank-0 IO)."""
        dist.barrier(group=self.ctl_pg)

    def on_main(self, fn):
        """``fn()`` on rank 0 only; every rank returns its result, or raises its SystemExit / error."""
        res, err, exc = None, None, None
        if self.rank == 0:
            try:
                res = fn()
            except SystemExit as e:
                err, exc = ("exit", e.code), e
            except Exception as e:
                err, exc = ("error", f"{type(e).__name__}: {e}"), e
        res, err = self.bcast((res, err))
        if exc is not None:
            raise exc
        if err is not None:
            raise SystemExit(err[1]) if err[0] == "exit" else RuntimeError(f"rank 0 failed: {err[1]}")
        return res

    # ---------------------------------------------------------------- start-up self-test
    def self_test(self, mb: int) -> str:
        """Rank-tagged all-reduce of ``mb`` MiB on the gradient group, checked exactly; returns the DP_INIT line."""
        n = max(1024, (mb << 20) // 4)
        base = torch.arange(n, dtype=torch.float32, device=self.device).remainder_(1021).add_(1)
        warm = torch.ones(1024, device=self.device)
        dist.all_reduce(warm, group=self.grad_pg)
        x = base * (self.rank + 1)
        self._sync()
        t0 = time.time()
        dist.all_reduce(x, group=self.grad_pg)
        self._sync()
        dt = time.time() - t0
        ok = bool(torch.equal(x, base * (self.world * (self.world + 1) // 2))) and float(warm[0]) == self.world
        if not ok:
            raise SystemExit(f"DP_INIT_FAILED rank {self.rank}: the self-test all-reduce returned wrong values "
                             "(P2P under IOMMU/ACS? try NCCL_P2P_DISABLE=1)")
        bus = 2 * (self.world - 1) / self.world * n * 4 / max(dt, 1e-9) / 1e9
        backend = dist.get_backend(self.grad_pg)
        return (f"DP_INIT rank {self.rank}/{self.world} backend {backend} device {self.device} self-test "
                f"{n * 4 >> 20} MiB ok {dt * 1e3:.0f} ms busbw {bus:.2f} GB/s")

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)

    # ---------------------------------------------------------------- cross-rank fingerprint
    def check(self, latents: dict, student, opt, ctl, full: bool = False) -> tuple[int, float]:
        """Compare :func:`fingerprint` across ranks; raises DPDivergedError naming the first difference.

        Returns (entries compared, seconds).
        """
        t0 = time.time()
        names, vals = fingerprint(latents, student, opt, ctl, self.device, full)
        allv = self.gather((names, vals))
        for r, (nr, vr) in enumerate(allv):
            if nr != names:
                raise DPDivergedError(f"DP_DIVERGED rank {r} fingerprints other tensors ({len(nr)} vs {len(names)})")
            bad = [i for i, (x, y) in enumerate(zip(vals, vr, strict=True)) if x != y]
            if bad:
                i = bad[0]
                raise DPDivergedError(f"DP_DIVERGED {len(bad)}/{len(vals)} fingerprints differ between rank "
                                      f"{self.rank} and rank {r}, first {names[i]} ({vals[i]} vs {vr[i]})")
        return len(vals), time.time() - t0

    def shutdown(self) -> None:
        """Leave the process groups."""
        if dist.is_initialized():
            dist.destroy_process_group()
        _CTX[0] = None


def _bits_sum(t: torch.Tensor) -> torch.Tensor:
    """int64 sum of a tensor's raw bits (any change of any element changes it, but for collisions)."""
    t = t.detach().contiguous().reshape(-1)
    size = t.element_size()
    if t.is_floating_point() or t.dtype in (torch.int16, torch.int32, torch.int64, torch.uint8, torch.int8):
        v = t.view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size])
    else:
        v = t.to(torch.int64)
    return v.sum(dtype=torch.int64)


def _hash64(b: bytes) -> int:
    return int.from_bytes(hashlib.sha256(b).digest()[:7], "little")


def fingerprint(latents: dict, student, opt, ctl, device: str, full: bool = False) -> tuple[list[str], list[int]]:
    """Names and int64 values that must be equal on every rank (``full``: frozen latents and frozen fp params too)."""
    names: list[str] = []
    sums: list[torch.Tensor] = []

    def add(name: str, t: torch.Tensor) -> None:
        names.append(name)
        sums.append(_bits_sum(t).to("cpu" if device == "cpu" else device))

    for n, lat in latents.items():
        if lat.frozen and not full:
            continue
        add(n, lat.param.data)
        for k in ("r", "c", "t", "m"):
            v = getattr(lat, k, None)
            if v is not None:
                add(f"{n}.{k}", v)
    for n, p in student.named_parameters():
        if n not in latents and (p.requires_grad or full):
            add(f"fp:{n}", p.data)
    if opt is not None:
        i = 0
        for group in opt.param_groups:
            for p in group["params"]:
                for k, v in sorted(opt.state.get(p, {}).items()):
                    if isinstance(v, torch.Tensor):
                        add(f"adamw:{i}.{k}", v)
                i += 1
    vals = [int(v) for v in torch.stack(sums).cpu().tolist()] if sums else []
    for k, v in sorted(ctl.stats.items()):
        names.append(f"stats:{k}")
        vals.append(int(v))
    if device == "cpu":  # the generator sr_cast draws from on CPU latents
        names.append("rng:cpu")
        vals.append(_hash64(torch.get_rng_state().numpy().tobytes()))
    else:  # rank-independent name: each rank's own device (cuda:0 / cuda:1) must hold the same generator state
        names.append("rng:cuda")
        vals.append(_hash64(torch.cuda.get_rng_state(device).numpy().tobytes()))
    return names, vals


# ===================================================================================================== gradients
class GradReducer:
    """Per-latent async all-reduce of the delivered gradients in the fixed reverse-forward order (module doc)."""

    def __init__(self, ctx: DP, reduce_dtype: torch.dtype = torch.float32, max_inflight: int = MAX_INFLIGHT):
        """``reduce_dtype`` bf16 halves the traffic (rank-identical, but no longer bit-equal to one process)."""
        self.ctx, self.world, self.group = ctx, ctx.world, ctx.grad_pg
        self.reduce_dtype, self.max_inflight = reduce_dtype, max_inflight
        self.order: list = []  # latents in the order of their first forward use since the last finish()
        self._seen: set[int] = set()
        self._ready: dict[int, torch.Tensor] = {}  # delivered, waiting for their turn
        self._rev: list | None = None
        self._pos = 0
        self._fifo: collections.deque = collections.deque()
        self._inflight = 0
        self.stats = {"reduced": 0, "zero_filled": 0, "skipped": 0}

    def record(self, lat) -> None:
        """A forward use of ``lat`` (non-frozen): its place in the collective order is its first use."""
        if id(lat) not in self._seen:
            self._seen.add(id(lat))
            self.order.append(lat)

    def _start(self) -> None:
        """Freeze the order of this update and check every rank recorded the same one (gloo, before any reduce)."""
        names = "\0".join(lat.name for lat in self.order).encode()
        mine = (len(self.order), _hash64(names))
        allv = self.ctx.gather(mine)
        if any(v != mine for v in allv):
            raise DPDivergedError(f"DP_DIVERGED forward order of the latents differs across ranks: {allv}")
        self._rev = self.order[::-1]
        self._pos = 0

    def submit(self, lat, g: torch.Tensor) -> None:
        """The finished fp32 gradient of ``lat`` on this rank (from ``Latent._deliver`` / ``flush``)."""
        if self._rev is None:
            self._start()
        k = id(lat)
        if k not in self._seen:
            raise RuntimeError(f"DP: {lat.name} delivered a gradient without a recorded forward use")
        if k in self._ready:
            raise RuntimeError(f"DP: {lat.name} delivered twice in one update")
        self._ready[k] = g
        self._pump()

    def _pump(self) -> None:
        while self._pos < len(self._rev) and id(self._rev[self._pos]) in self._ready:
            lat = self._rev[self._pos]
            self._pos += 1
            self._issue(lat, self._ready.pop(id(lat)))
        self._poll()

    def _issue(self, lat, g: torch.Tensor, filled: bool = False) -> None:
        if not g.is_contiguous():
            g = g.contiguous()
        buf = g if self.reduce_dtype == g.dtype else g.to(self.reduce_dtype)
        work = dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=self.group, async_op=True)
        nbytes = g.numel() * g.element_size() + (0 if buf is g else buf.numel() * buf.element_size())
        self._fifo.append((lat, g, buf, work, nbytes))
        self._inflight += nbytes
        self.stats["zero_filled"] += int(filled)
        while self._inflight > self.max_inflight and len(self._fifo) > 1:  # bound the gradients kept alive
            self._complete()

    def _poll(self) -> None:
        while self._fifo and self._fifo[0][3].is_completed():
            self._complete()

    def _complete(self) -> None:
        """Apply the oldest reduction (issue order: the same update order, hence RNG order, on every rank)."""
        lat, g, buf, work, nbytes = self._fifo.popleft()
        work.wait()
        self._inflight -= nbytes
        if buf is not g:
            g.copy_(buf)
        self.stats["reduced"] += 1
        if not bool(g.any()):  # no rank delivered (or all-zero): the same decision on every rank, the sum is shared
            self.stats["skipped"] += 1
            return
        g.div_(max(1, lat.ctl.accum) * self.world)
        lat.update(g)

    def finish(self) -> None:
        """End of an update: reduce what is left in order (zeros for an undelivered latent), apply everything, reset."""
        if self._rev is None:
            self._start()
        for lat in self._rev[self._pos :]:
            g = self._ready.pop(id(lat), None)
            filled = g is None
            if filled:
                g = torch.zeros(lat.shape, dtype=torch.float32, device=lat.param.device)
            self._issue(lat, g, filled)
        self._pos = len(self._rev)
        while self._fifo:
            self._complete()
        if self._ready:
            raise RuntimeError(f"DP: {len(self._ready)} gradients delivered after their latent was reduced")
        self.order, self._seen, self._rev, self._pos = [], set(), None, 0

    def reduce_fp(self, params: list) -> None:
        """Sum every rank's ``.grad`` of ``params`` (one flat fp32 bucket; the caller divides by accum * W)."""
        if not params:
            return
        dev = params[0].device
        parts = [p.grad.detach().reshape(-1).float() if p.grad is not None
                 else torch.zeros(p.numel(), dtype=torch.float32, device=dev) for p in params]
        parts.append(torch.tensor([float(p.grad is not None) for p in params], dtype=torch.float32, device=dev))
        flat = torch.cat(parts)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=self.group)
        has = flat[-len(params) :].tolist()
        o = 0
        for p, h in zip(params, has, strict=True):
            n = p.numel()
            seg = flat[o : o + n].view_as(p)
            o += n
            if h == 0:  # no rank has a gradient: AdamW skips it, as on one process
                p.grad = None
            elif p.grad is None:
                p.grad = seg.to(p.dtype).clone()
            else:
                p.grad.copy_(seg)


# ===================================================================================================== worker init
def init_worker(a, env: tuple[int, int, int]) -> DP:
    """Join the run as rank ``env[0]``: device, process groups, start-up self-test (DP_INIT line)."""
    rank, world, local = env
    if rank > 0:  # torchrun signals every rank: only rank 0 acts on them (as the --dp supervisor's workers)
        for s in FORWARDED:
            signal.signal(s, signal.SIG_IGN)
        os.environ["WANDB_MODE"] = "disabled"
    if a.device != "cpu":
        a.device = f"cuda:{local}"
    ctx = DP(rank, world, local, a.device, timeout_min=getattr(a, "dp_timeout_min", 30.0))
    mb = int(os.environ.get("OMK_QAD_DP_SELFTEST_MB", "256" if ctx.cuda else "16"))
    line = ctx.self_test(mb)
    if rank == 0:
        _log(line)
    lines = ctx.gather(line)
    if rank == 0:
        for ln in lines[1:]:
            _log(ln)
    return ctx


# ===================================================================================================== supervisor
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pdeathsig(sig: int) -> None:
    """Get ``sig`` when the supervisor dies (Linux prctl PR_SET_PDEATHSIG)."""
    fn = getattr(torch.multiprocessing, "_prctl_pr_set_pdeathsig", None)
    if fn is not None:
        fn(sig)
        return
    import ctypes

    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").prctl(1, int(sig))


def _cpu_split(world: int, rank: int) -> list[int]:
    cpus = sorted(os.sched_getaffinity(0))
    per = max(1, len(cpus) // world)
    return cpus[rank * per : (rank + 1) * per] or cpus


def _worker(rank: int, world: int, argv: list[str], q, split_cpus: bool) -> None:
    """One rank: own process group (signals come from the supervisor), env rendezvous, then ``train.main``."""
    _pdeathsig(signal.SIGINT)  # a dead supervisor: rank 0 drains at the next boundary (the others ignore SIGINT)
    with contextlib.suppress(OSError):
        os.setpgid(0, 0)
    if rank > 0:
        for s in FORWARDED:
            signal.signal(s, signal.SIG_IGN)
        os.environ["WANDB_MODE"] = "disabled"
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    if split_cpus and hasattr(os, "sched_setaffinity"):  # both ranks run libggml CPU encodes
        cpus = _cpu_split(world, rank)
        os.sched_setaffinity(0, cpus)
        torch.set_num_threads(len(cpus))
    try:
        from . import train

        train.main(argv)
    except SystemExit as e:
        if e.code not in (0, None):
            q.put((rank, "exit", str(e.code)[:800]))
        raise
    except BaseException as e:
        q.put((rank, "error", f"{type(e).__name__}: {e}"[:800]))
        raise


def _describe(code: int | None) -> str:
    if code is None:
        return "still running"
    if code < 0:
        try:
            return f"signal {signal.Signals(-code).name}"
        except ValueError:
            return f"signal {-code}"
    return f"code {code}"


def supervise(a, argv: list[str], run: Path) -> int:
    """``--dp N``: run N worker ranks of this train command; returns the exit code (0: every rank exited 0)."""
    from .runctl import RunLock, State

    world = a.dp
    cuda = a.device != "cpu"
    if cuda:
        n = torch.cuda.device_count()
        if n < world:
            raise SystemExit(f"QAD_REFUSED --dp {world}: only {n} CUDA device(s) visible (CUDA_VISIBLE_DEVICES)")
    run.mkdir(parents=True, exist_ok=True)
    lock = RunLock(run / "run.lock", f"train {run} (dp {world})")  # refused before any worker touches a GPU
    os.environ[ENV_SUPERVISED] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    if cuda:
        for k, v in NCCL_ENV.items():
            os.environ.setdefault(k, v)
    split = cuda and os.environ.get("OMK_QAD_DP_AFFINITY", "1") != "0"
    grace = float(os.environ.get("OMK_QAD_DP_GRACE", "30"))
    ctx = torch.multiprocessing.get_context("spawn")
    q = ctx.SimpleQueue()
    procs = []
    prev: dict = {}
    try:
        for r in range(world):
            p = ctx.Process(target=_worker, args=(r, world, argv, q, split), name=f"omk_qad.train dp rank {r}")
            p.start()
            procs.append(p)

        def forward(signum, _frame):
            if procs and procs[0].is_alive():
                os.kill(procs[0].pid, signum)

        prev = {s: signal.signal(s, forward) for s in FORWARDED}
        _log(f"DP_SUPERVISOR world {world} pids {[p.pid for p in procs]} port {os.environ['MASTER_PORT']} "
             f"device {'cuda:0..' + str(world - 1) if cuda else 'cpu'} run {run}")
        exits: list[tuple[int, int]] = []  # (rank, exitcode) in the order they were seen
        while len(exits) < world:
            live = {p.sentinel: r for r, p in enumerate(procs) if r not in {e[0] for e in exits}}
            ready = multiprocessing.connection.wait(list(live), timeout=1.0)
            batch = []
            for s in ready:
                r = live[s]
                procs[r].join()
                batch.append((r, procs[r].exitcode))
            batch.sort(key=lambda e: (e[1] >= 0, e[0]))  # a rank killed by a signal is the cause, not its peers
            exits += batch
            if any(code != 0 for _, code in exits):
                break
        failed = [(r, c) for r, c in exits if c != 0]
        if not failed:
            return 0
        first_rank, first_code = failed[0]
        deadline = time.time() + grace
        for p in procs:  # a peer of a dead rank blocks in a collective: let it fail on its own, then kill it
            p.join(max(0.0, deadline - time.time()))
        for p in procs:
            if p.is_alive():
                p.kill()
            p.join()
        msgs: dict[int, tuple[str, str]] = {}
        while not q.empty():
            r, kind, msg = q.get()
            msgs.setdefault(r, (kind, msg))
        refusal = next((m for _, m in msgs.values() if m.startswith("RUN_REFUSED")), None)
        detail = msgs.get(first_rank, ("", ""))[1]
        err = (f"rank {first_rank} exited {_describe(first_code)}" + (f": {detail}" if detail else "")
               + "".join(f"; rank {r}: {m}" for r, (_, m) in sorted(msgs.items()) if r != first_rank))
        st = State(run / "state.json", run=str(run))
        if refusal is not None:  # a refused relaunch leaves the earlier run's status alone
            st.update(last_refusal=refusal)
        else:
            st.update(status="failed", error=err[:800], dp_failed_rank=first_rank)
        sys.stderr.write(f"DP_FAILED {err}\n")
        sys.stderr.flush()
        return 1
    finally:
        for s, h in prev.items():
            signal.signal(s, h)
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join()
        lock.release()
