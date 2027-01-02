# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic 2-bit QAD (Bolt recipe) on ONE GPU, with the ternary bonsai27 memory recipe.

--phase cache   run the frozen teacher once over the training stream and the eval rows; store tokens +
top-K teacher log-probs (the teacher is never on the GPU during training);
--phase evalset teacher top-K of a held-out role eval set (.roles.jsonl) beside a finished cache (--eval-set N).
--phase train   student latents (fp16) fake-quantized per the layout (omk_qad.layout: llama.cpp's plan,
e.g. IQ2_M with experts fixed at IQ2_XXS), loss = Jaccard over top-K + rest (Bolt), updates
applied inside backward (omk_qad.fakequant), small fp tensors on AdamW;
--phase export  latents -> GGUF at the plan with the encoders training served (omk_qad.qad_export).
Without --load this exports the untrained base: the PTQ floor at the same plan.

--mode bf16 (omk_qad.recovery): no quantizer and no layout. The student's own bf16 weights in
--train-scope (e.g. gemma4) train against the cache's teacher, which may be another model of the same
tokenizer; export writes the source HF checkpoint back with only the trained tensors replaced (--out-hf).

python -m omk_qad.train --phase cache  --model M --cache C --data a.jsonl=3,b.parquet=1 --eval-data e.txt
python -m omk_qad.train --phase train  --model M --layout L.pt --cache C --out O [--load O/state.pt]
python -m omk_qad.train --phase export --model M --layout L.pt [--load O/state.pt] --gguf X.gguf
"""

import argparse
import collections
import copy
import fcntl
import gc
import hashlib
import json
import math
import netrc
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import dp as _dp
from .fakequant import (
    Control,
    Latent,
    adafactor_state,
    build_segments,
    cosine_lr,
    install,
    load_adafactor_state,
    move_metrics,
    opt_metrics,
    set_scale_only,
)
from .losses import jaccard_topk_rest, kl_topk_rest, rkl_topk_rest
from .ptq import load_text_causal_lm
from .recovery import softcap, softcap_of
from .runctl import Control as RunControl
from .runctl import (
    RunLock,
    State,
    SyncedControl,
    atomic_json,
    atomic_torch_save,
    check_identity,
    file_id,
    parse_allow,
)

LOG = [None]


def say(*x) -> None:
    """Print and append to the run log.

    Data parallel: a rank >= 1 writes its own ``log.rank<r>.txt`` with an ``[r<r>]`` prefix and prints only its DP_* and
    refusal lines (rank 0 prints the run).
    """
    s = " ".join(str(v) for v in x)
    ctx = _dp.current()
    if ctx is not None and ctx.rank:
        loud = s.startswith("DP_") or "REFUSED" in s
        s = f"[r{ctx.rank}] {s}"
        if loud:
            print(s, flush=True)
    else:
        print(s, flush=True)
    if LOG[0]:
        LOG[0].write(s + "\n")
        LOG[0].flush()


class _Inert:
    """State / Telemetry of a data-parallel rank >= 1: rank 0 alone writes the run's files."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _prewarm() -> None:
    """Data parallel, before a sharded eval: serve every latent, so each rank encodes what the full eval would.

    A rank whose shard is empty would otherwise skip encodes the others make: different ``encodes`` stats and, with a
    refresh window (--refresh N > 1), different payload ages, i.e. different served weights later.
    """
    ctx = _dp.current()
    if ctx is None or not ctx.latents:
        return
    with torch.no_grad():
        for lat in ctx.latents.values():
            lat.served()


# ===================================================================================================== data
def _texts(path: str, tok):
    """Documents of one source: (token ids, add_eos). .txt = one document, .jsonl/.parquet rows = documents."""
    p = Path(path)
    if p.suffix == ".txt":
        yield tok(p.read_text()).input_ids, True
        return
    pad = tok.pad_token_id

    def one(row):
        if row.get("ids") is not None:  # pre-tokenized windows (rollouts --pack output): rendered exactly as trained
            ids = [int(t) for t in row["ids"]]
            while ids and ids[-1] == pad:  # a --pack window's tail padding is never served: not distilled either
                ids.pop()
            return ids, False
        if row.get("messages"):
            text = tok.apply_chat_template(row["messages"], tokenize=False)
            return tok(text, add_special_tokens=False).input_ids, False
        return tok(row["text"]).input_ids, True

    if p.suffix == ".jsonl":
        with p.open() as f:
            for line in f:
                if line.strip():
                    yield one(json.loads(line))
    elif p.suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(p)
        cols = [c for c in ("ids", "text", "messages") if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=256, columns=cols):
            yield from (one(r) for r in b.to_pylist())
    else:
        raise SystemExit(f"unsupported data file {p} (.txt | .jsonl | .parquet)")


def _packed(path: str, tok, seq: int, eos: int, passes: list):
    """Endless stream of ``seq``-token windows from one source (restarts at the end; ``passes`` counts)."""
    buf: list[int] = []
    while True:
        n_docs = 0
        for ids, add_eos in _texts(path, tok):
            n_docs += 1
            buf.extend(ids + ([eos] if add_eos and eos is not None else []))
            while len(buf) >= seq:
                yield torch.tensor(buf[:seq])
                buf = buf[seq:]
        passes.append(path)
        if n_docs == 0:
            raise SystemExit(f"{path}: no documents")


def _sft_window(path: str) -> int:
    """Token length of the first window of a ``.roles.jsonl`` source (``_role_rows`` then holds every row to it)."""
    with open(path) as f:
        for line in f:
            if line.strip():
                return len(json.loads(line)["ids"])
    raise SystemExit(f"{path}: no rows")


def _role_rows(path: str, seq: int, passes: list, weights: list | None = None):
    """Endless stream of (ids, role) rows of a ``.roles.jsonl`` source (omk_qad.rollouts windows, ``seq`` long).

    The first pass is checked against the builder's ``.stats.json`` window count: a short (torn) file is refused.
    ``weights`` (bm-898 a2h): when given, each yielded row's optional ``"w"`` field (its loss weight, default 1.0)
    is appended to it first; a weight that is not > 0 is refused.
    """
    side = Path(path).with_suffix(".stats.json")
    want = json.loads(side.read_text()).get("windows") if side.exists() else None
    first = True
    while True:
        n = 0
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if len(row["ids"]) != seq or len(row["role"]) != seq:
                    raise SystemExit(f"{path}: a row of {len(row['ids'])} tokens, the cache runs --seq {seq}")
                n += 1
                if weights is not None:
                    w = float(row.get("w", 1.0))
                    if not w > 0:
                        raise SystemExit(f"{path}: row {n} has w={row.get('w')!r}, a row weight must be > 0")
                    weights.append(w)
                yield torch.tensor(row["ids"]), torch.tensor(row["role"], dtype=torch.int8)
        passes.append(path)
        if n == 0:
            raise SystemExit(f"{path}: no rows")
        if first and want is not None and n != want:
            raise SystemExit(f"{path}: {n} rows, its {side.name} says {want} (a torn or replaced file)")
        first = False


def _stream(path: str, tok, seq: int, eos: int, passes: list, roles: bool = True):
    """(ids, role or None) rows of one training source: role windows, or packed text (no role).

    ``roles=False`` (``--roles-as-text``) reads a ``.roles.jsonl`` source as pre-tokenized text instead: its windows'
    ``ids`` (trailing <pad> stripped) packed to ``seq``, every position distilled (QAD), the role masks unused.
    """
    if roles and path.endswith(".roles.jsonl"):
        return _role_rows(path, seq, passes)
    return ((x, None) for x in _packed(path, tok, seq, eos, passes))


def source_names(paths: list[str]) -> list[str]:
    """Short distinct names of training source files (the W&B ``train/src/<name>`` keys): file name less its suffix."""
    names = []
    for p in paths:
        n = Path(p).name
        for suf in (".roles.jsonl", ".jsonl", ".txt"):
            n = n.removesuffix(suf)
        names.append(n if n not in names else f"{n}#{len(names)}")
    return names


def cache_row_sources(meta: dict) -> list[str] | None:
    """The source of every cached row, redrawn from the cache's own seeded picks (``_phase_cache``), or None.

    The cache interleaves its sources (``rng.choices`` by weight, per shard) and records only their totals, so the
    row -> source map is the same seeded draw. None when the redraw does not reproduce ``rows_per_source``.
    """
    args = meta.get("args", {})
    srcs = [(q.split("=")[0], float(q.split("=")[1]) if "=" in q else 1.0)
            for q in args.get("data", "").split(",") if q]
    if not srcs or "rows_per_source" not in meta:
        return None
    rng, picks = random.Random(args.get("seed", 0)), []
    for s0 in range(0, meta["n_seq"], meta["shard"]):
        picks += rng.choices(range(len(srcs)), [w for _, w in srcs], k=min(meta["shard"], meta["n_seq"] - s0))
    paths = [p for p, _ in srcs]
    redrawn: dict = {}
    for k in picks:
        redrawn[paths[k]] = redrawn.get(paths[k], 0) + 1
    if redrawn != meta["rows_per_source"]:
        return None
    names = source_names(paths)
    return [names[k] for k in picks]


def cache_row_families(meta: dict, cache, say=None) -> list[str] | None:
    """Per-row families of a cache made from ONE ``.roles.jsonl``, or None.

    bm-926 run 9, owner 2026-12-26: "make sure the families for training are aligned to the new corpus so it reports
    all the metrics".

    ``cache_row_sources`` names a row by its data file, so a cache of one windows file (every source packed into
    ``train.roles.jsonl``) has a single training source and ``SRCLOSS`` showed only ``train``. Row i of such a cache is
    row i of the file (one source, drawn in order): each cached row's tokens are checked against the file's row, then
    the row is named by its id's source (``family_of_row_id``, the eval families' rule). Anything that does not match
    (several files, rows without ids, a cache longer than the file, a token mismatch) returns None and says why.
    """
    import numpy as np

    args = meta.get("args", {})
    srcs = [q.split("=")[0] for q in args.get("data", "").split(",") if q]
    if len(srcs) != 1 or not srcs[0].endswith(".roles.jsonl"):
        return None
    path, n, shard = Path(srcs[0]), int(meta["n_seq"]), int(meta["shard"])
    if not path.exists():
        say and say(f"SRCFAM off: {path} not found")
        return None
    ids, digests = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "id" not in row:
                say and say(f"SRCFAM off: {path.name} rows carry no id")
                return None
            ids.append(row["id"])
            digests.append(hashlib.sha256(np.asarray(row["ids"], dtype=np.int32).tobytes()).digest())
            if len(ids) == n:
                break
    if len(ids) != n:
        say and say(f"SRCFAM off: {path.name} has {len(ids)} rows, the cache {n}")
        return None
    for s0 in range(0, n, shard):
        x = torch.load(Path(cache) / f"train_{s0 // shard:04d}.pt", mmap=True, weights_only=True)["x"]
        for j in range(len(x)):
            if hashlib.sha256(x[j].to(torch.int32).numpy().tobytes()).digest() != digests[s0 + j]:
                say and say(f"SRCFAM off: cache row {s0 + j} is not row {s0 + j} of {path.name}")
                return None
    fams = [family_of_row_id(i) for i in ids]
    say and say("SRCFAM " + json.dumps(dict(collections.Counter(fams).most_common())))
    return fams


# ===================================================================================================== telemetry
# The API key IS the switch (omnimergekit's gepo_brevity / train_grpo_efficiency pattern): WANDB_API_KEY, else the
# api.wandb.ai entry of ~/.netrc. A key anywhere on the host means the run logs to W&B with nothing to remember on
# the command line. A key with no wandb package is an incomplete omk-modelopt env (wandb is pinned there): refused.
# Asking for W&B explicitly (any --wandb-* value) without a key or a reachable W&B refuses too; on the automatic
# path a W&B outage only warns, so it can never kill a training run.
WANDB_HOST = "api.wandb.ai"


def _wandb_key() -> tuple[str, str]:
    """(key, source), or ("", "") when no credential exists."""
    key = os.environ.get("WANDB_API_KEY", "").strip()
    if key:
        return key, "env:WANDB_API_KEY"
    try:
        auth = netrc.netrc().authenticators(WANDB_HOST)
        if auth and auth[2]:
            return auth[2].strip(), f"netrc:{WANDB_HOST}"
    except (OSError, netrc.NetrcParseError):
        pass
    return "", ""


class Telemetry:
    """One W&B run per training run dir; its id comes from the dir, so a relaunch (resume) reattaches to it."""

    def __init__(self, a, run: Path, config: dict, resume_step: int | None = None):
        """Start (or reattach to) the run, or stay off, per the rules above.

        ``resume_step``: the checkpoint's step. The W&B run is REWOUND to it (``resume_from``), so the rows a killed
        run logged after its last checkpoint are replaced by the resumed trajectory, not kept beside it; where rewind
        is unavailable (offline, older server) it reattaches and skips the steps it already holds (said once).
        """
        self.wb, self.skip_to, self.said_skip = None, -1, False
        explicit = bool(a.wandb_project or a.wandb_name or a.wandb_entity)
        if a.no_wandb or os.environ.get("WANDB_MODE") == "disabled":
            say(f"WANDB off ({'--no-wandb' if a.no_wandb else 'WANDB_MODE=disabled'})")
            return
        key, source = _wandb_key()
        if not key:
            msg = f"WANDB_API_KEY unset and no {WANDB_HOST} entry in ~/.netrc"
            if explicit:
                raise SystemExit(f"--wandb-* asks for W&B, but {msg}")
            say(f"WANDB off ({msg})")
            return
        try:
            import wandb
        except ImportError:
            raise SystemExit("a W&B key is present but the wandb package is not: the omk-modelopt env is incomplete "
                             "(omk_qad/conda_env/setup_conda_env.sh --update)") from None
        os.environ["WANDB_API_KEY"] = key
        project = a.wandb_project or os.environ.get("WANDB_PROJECT") or "omk-qad"
        stage = "stage1" if a.stage == 1 else f"stage2-{a.branch}"
        name = a.wandb_name or f"{Path(a.out).parent.name}-{Path(a.out).name}-{stage}"
        rid = hashlib.sha1(str(run.resolve()).encode()).hexdigest()[:16]
        entity = a.wandb_entity or os.environ.get("WANDB_ENTITY") or None
        if resume_step is not None:
            try:
                self.wb = wandb.init(project=project, entity=entity, name=name, config=config, dir=str(run),
                                     resume_from=f"{rid}?_step={resume_step}")
                say(f"WANDB rewound {rid} to step {resume_step} (later rows of the killed run are archived by W&B)")
            except Exception as e:
                say(f"WANDB rewind unavailable ({type(e).__name__}: {e}); reattaching instead")
                self.wb = None
                # the failed init leaves its stream registered under the run id: without a teardown the reattach
                # below is refused with "run ID ... is in use" (wandb 0.26.1, rewind in private preview; bm-889)
                wandb.teardown()
        try:
            if self.wb is None:
                self.wb = wandb.init(project=project, entity=entity, name=name, id=rid, resume="allow", config=config,
                                     dir=str(run))
                if resume_step is not None:
                    self.skip_to = int(getattr(self.wb, "step", 0) or 0) - 1  # rows W&B already holds
        except Exception as e:  # any W&B failure: refuse when asked for, else train without it
            if explicit:
                raise SystemExit(f"wandb.init failed: {type(e).__name__}: {e}") from None
            say(f"WANDB off -- wandb.init failed: {type(e).__name__}: {e}")
            return
        say(f"WANDB on key={source} project={project} name={name} id={rid} url={self.wb.url}")

    def log(self, data: dict, step: int) -> None:
        """Log numeric values at a training step (a failed upload is reported, never fatal)."""
        if self.wb is None:
            return
        if step <= self.skip_to:  # logged before the kill; W&B would drop it anyway
            if not self.said_skip:
                say(f"WANDB holds steps up to {self.skip_to} from before the restart (no rewind): those rows are "
                    f"the killed run's, the resumed run logs from step {self.skip_to + 1}")
                self.said_skip = True
            return
        try:
            self.wb.log({k: v for k, v in data.items() if isinstance(v, int | float)}, step=step)
        except Exception as e:  # telemetry must not stop training
            say(f"WANDB log failed at step {step}: {type(e).__name__}: {e}")

    def eval(self, r: dict, step: int) -> None:
        """One evaluate() result: overall metrics plus every eval family."""
        flat = {f"eval/{k}": v for k, v in r.items() if k not in ("families", "sets", "tag", "router", "loop")}
        flat.update({f"eval/loop/{k}": v for k, v in (r.get("loop") or {}).items()})  # --loss ce: loop positions
        for fam, m in (r.get("families") or {}).items():
            flat.update({f"eval/{fam}/{k}": v for k, v in m.items()})
        if r.get("router"):  # router_telemetry: aggregates + per layer (eval/router/L<i>/<metric>)
            flat.update({f"eval/router/{k}": v for k, v in r["router"].items() if k != "layers"})
            for i, m in r["router"]["layers"].items():
                flat.update({f"eval/router/L{i}/{k}": v for k, v in m.items()})
        for nm, s in (r.get("sets") or {}).items():  # --eval-set: eval/<set>/<metric>, eval/<set>/<family>/<metric>
            flat.update({f"eval/{nm}/{k}": v for k, v in s.items() if k != "families"})
            for fam, m in (s.get("families") or {}).items():
                flat.update({f"eval/{nm}/{fam}/{k}": v for k, v in m.items()})
        self.log(flat, step)

    def finish(self) -> None:
        """Close the run (a paused run is finished too; its relaunch resumes the same id)."""
        if self.wb is not None:
            self.wb.finish()
            self.wb = None


# Cache settings that decide what the cached targets ARE (n_seq is not one: raising it extends the cache).
CACHE_IDENTITY = ("topk", "seq", "shard", "seed", "n_eval", "mode")


def cache_identity(a) -> dict:
    """Identity of a teacher cache: the teacher (GGUF or HF weights), tokenizer, data and the target settings."""
    ident = {k: getattr(a, k, None) for k in CACHE_IDENTITY}
    ident["teacher"] = {"gguf": file_id(a.teacher_gguf)} if a.teacher_gguf else _model_id(a.model)
    ident["tokenizer"] = _model_id(a.model) if a.teacher_gguf else "teacher"
    ident["data"] = [[q.split("=")[0], q.split("=")[1] if "=" in q else "1", file_id(q.split("=")[0])]
                     for q in a.data.split(",") if q]
    ident["eval_data"] = [[q, file_id(q)] for q in a.eval_data.split(",") if q]
    if getattr(a, "roles_as_text", False):  # only when set: every earlier cache keeps its identity
        ident["roles_as_text"] = True
    if getattr(a, "eval_roles", False):  # likewise: eval rows with role masks are a different eval.pt
        ident["eval_roles"] = True
    return ident


def _ident_sha(ident: dict) -> str:
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _x_sha(x: torch.Tensor) -> str:
    return hashlib.sha256(x.to(torch.int32).contiguous().numpy().tobytes()).hexdigest()[:16]


@torch.no_grad()
def head_topk(model, h, x, cap, k: int, chunk: int):
    """Top-``k`` soft-capped log-probs of next tokens over ``h`` [B, T, D], ``chunk`` positions at a time.

    The whole head at once is B x T x vocab in fp32 (4 x 16384 x 262144 = 68 GB for Gemma-4 at --seq 16384,
    bm-889); per chunk it is chunk x vocab. Returns int32 / fp16 [B, T-1, k] on the CPU and the summed NLL of ``x``.
    """
    head, ii, vv, nll = model.get_output_embeddings(), [], [], 0.0
    for c0 in range(0, h.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, h.shape[1] - 1)
        lp = F.log_softmax(softcap(head(h[:, c0:c1]).float(), cap), -1)
        v, i = lp.topk(k, -1)
        nll -= lp.gather(-1, x[:, c0 + 1 : c1 + 1, None]).sum().item()
        ii.append(i.to(torch.int32).cpu())
        vv.append(v.to(torch.float16).cpu())
    return torch.cat(ii, 1), torch.cat(vv, 1), nll


def _probe_free(path: Path, what: str) -> None:
    """Refuse when another process holds ``path`` (a flock); a free or missing lock passes."""
    if not path.exists():
        return
    with path.open("a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
        except BlockingIOError:
            fh.seek(0)
            raise SystemExit(f"RUN_REFUSED {what} holds {path} ({fh.read().strip() or 'unknown holder'})") from None


def _lock_held(path: Path) -> bool:
    """True while some process holds the flock on ``path``."""
    if not path.exists():
        return False
    with path.open("a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def phase_cache(a) -> None:
    """Teacher top-K cache over the mixed training stream and the eval rows.

    One process per cache dir (``cache.lock``); ``identity.json`` (teacher, tokenizer, data, topk, seq, shard, seed)
    refuses a restart with other settings unless ``--allow-change``; every shard has a ``train_NNNN.json`` sidecar
    (identity hash, rows, sha of its token rows) checked before reuse; drain / pause between shards via
    ``<cache>/control`` or signals; ``state.json``; ``cache.json`` (atomic) only when complete.
    """
    os.makedirs(a.cache, exist_ok=True)
    nw, wk = getattr(a, "cache_workers", 1), getattr(a, "cache_worker", 0)
    if not 0 <= wk < nw:
        raise SystemExit(f"--cache-worker {wk} outside 0..{nw - 1}")
    if nw > 1 and getattr(a, "anchor", False):
        raise SystemExit("--cache-workers > 1 is for the teacher cache, not the anchor pass")
    tag = "" if wk == 0 else f".w{wk}"  # worker 0 keeps the single-process names (log, state)
    LOG[0] = open(os.path.join(a.cache, f"cache{tag}.log"), "a")
    say("args", json.dumps(vars(a)))
    if nw > 1:  # one lock per worker; a single-process run (cache.lock) and workers never mix
        _probe_free(Path(a.cache) / "cache.lock", f"cache {a.cache}: a single-process cache run")
        lock = RunLock(Path(a.cache) / f"cache.lock.w{wk}", f"cache {a.cache} worker {wk}")
    else:
        for q in sorted(Path(a.cache).glob("cache.lock.w*")):
            _probe_free(q, f"cache {a.cache}: worker {q.name}")
        lock = RunLock(Path(a.cache) / "cache.lock", f"cache {a.cache}")
    st = State(Path(a.cache) / f"state{tag}.json", cache=a.cache,
               step="anchor" if getattr(a, "anchor", False) else "cache")
    ctl_run = RunControl(Path(a.cache) / "control", name=f"cache {Path(a.cache).name}", log=say)
    try:
        dtype = torch.float32 if a.device == "cpu" else torch.bfloat16
        if getattr(a, "anchor", False):
            anchor_pass(a, dtype, st, ctl_run)
        else:
            _phase_cache(a, dtype, st, ctl_run)
    except BaseException as e:
        st.refused_or_failed(e)
        raise
    finally:
        ctl_run.restore()
        lock.release()


def _phase_cache(a, dtype, st: State, control: RunControl) -> None:
    cache = Path(a.cache)
    ident = cache_identity(a)
    if (cache / "cache.json").exists() and not (cache / "identity.json").exists():  # a cache from before identity
        old = json.loads((cache / "cache.json").read_text()).get("args", {})
        bad = {k: (old.get(k), getattr(a, k, None)) for k in (*CACHE_IDENTITY, "model", "teacher_gguf", "data")
               if k in old and old.get(k) != getattr(a, k, None)}
        if bad:
            raise SystemExit(f"RUN_REFUSED cache {cache}: cache.json was made with {bad}")
        say("identity.json created for an existing cache (its args matched)")
    check_identity(cache / "identity.json", ident, parse_allow(getattr(a, "allow_change", [])),
                   what=f"cache {cache}", log=say)
    isha = _ident_sha(ident)
    st.update(status="running", identity=isha, n_seq=a.n_seq)
    imat = {"collector": None, "seqs": 0}
    if a.teacher_gguf:  # libllama teacher (omk_qad.gguf_teacher); --model gives the tokenizer only
        from transformers import AutoTokenizer

        from .gguf_teacher import GGUFTeacher

        if a.imatrix_seqs:
            say("--teacher-gguf: no imatrix (it needs the torch teacher's activations); --imatrix-seqs set to 0")
            a.imatrix_seqs = 0
        tok = AutoTokenizer.from_pretrained(a.model)
        gguf = GGUFTeacher(a.teacher_gguf, a.seq, a.topk, len(tok), a.teacher_gguf_bin, a.teacher_ngl,
                           a.teacher_ubatch, log=say, device=a.device)
        import atexit

        atexit.register(gguf.close)  # the llama_topk child never outlives a failed or drained cache pass

        def topk_of(x, want=None):
            return gguf(x, want)
    else:
        teacher, tok = load_text_causal_lm(a.model, a.device, dtype, ple_policy(a, "teacher"))
        teacher.requires_grad_(False)
        cap = softcap_of(teacher)  # Gemma-4: the teacher's distribution is the soft-capped one
        from .mtp import attach, checkpoint_mtp_keys, load_weights, mtp_layers

        if a.imatrix_seqs and mtp_layers(teacher.config) and checkpoint_mtp_keys(Path(a.model)):
            attach(teacher)  # the MTP head's inputs go into the imatrix too (no MTP-head imatrix gap)
            load_weights(teacher, Path(a.model))

    @torch.no_grad()
    def topk_of_torch(x, want=None):
        x = x.to(a.device)
        h = teacher.get_decoder()(input_ids=x).last_hidden_state
        if imat["collector"] is not None and getattr(teacher, "mtp", None) is not None:
            teacher.mtp(teacher.get_input_embeddings()(x[:, 1:]), h[:, :-1], teacher.get_decoder().rotary_emb)
        i, v, nll = head_topk(teacher, h, x, cap, a.topk, a.loss_chunk)
        if imat["collector"] is not None:
            imat["seqs"] += x.shape[0]
            if imat["seqs"] >= a.imatrix_seqs:
                save_imatrix()
        return i, v, nll

    if not a.teacher_gguf:
        topk_of = topk_of_torch

    def save_imatrix():
        from .imatrix import save, save_folded

        col, imat["collector"] = imat["collector"], None
        col.close()
        if not imat["seqs"]:
            raise SystemExit("imatrix: no sequence reached the collector; refusing to save an empty imatrix")
        layout = torch.load(a.layout, weights_only=False) if a.layout else None
        datasets = [p for p, _ in srcs]
        paths = []
        if not (Path(a.cache) / "imatrix.pt").exists():  # never overwrite an imatrix (it is part of provenance)
            paths += save(col.state(), layout, Path(a.cache), datasets, a.seq, imat["seqs"], Path(a.llama_cpp))
        if col.fsums:
            paths.append(save_folded(col.folded_state(), Path(a.cache), datasets, a.seq, imat["seqs"]))
        say(f"IMATRIX from {imat['seqs']} x {a.seq} tokens ({len(col.sums)} weights) -> {[str(q) for q in paths]}")

    nw, wk = getattr(a, "cache_workers", 1), getattr(a, "cache_worker", 0)
    if wk:  # --cache-workers: worker 0 owns the eval set, the imatrix and cache.json; the others only train shards
        a.imatrix_seqs = 0
    passes: list = []
    fams = [q for q in a.eval_data.split(",") if q and not wk]  # one eval family per file (name = file stem)
    names = [Path(q).stem for q in fams]
    if len(set(names)) != len(names):
        raise SystemExit(f"eval families need distinct file stems: {names}")
    ex, er, fam = [], [], []
    # --eval-roles: .roles.jsonl eval files give role windows, as training does, and eval.pt keeps their role masks,
    # so every eval metric and the lossless gate score only teacher-distilled positions (bm-892: Gemma-4 A4B context
    # positions move by KL 0.26 under bf16 rounding alone, assistant positions by 0.0008). Off: packed text, as before.
    eval_roles = getattr(a, "eval_roles", False) and not getattr(a, "roles_as_text", False)
    for k, q in enumerate(fams):
        stream = _stream(q, tok, a.seq, tok.eos_token_id, passes, eval_roles)
        rows = [next(stream) for _ in range(a.n_eval)]
        ex += [r[0] for r in rows]
        er += [r[1] for r in rows]
        fam += [k] * a.n_eval
    if wk:
        ex = None
    ex = torch.stack(ex) if ex is not None else None
    ev_role = None
    if any(r is not None for r in er):  # text rows inside a role eval: every position scored, as in training
        ev_role = torch.stack([r if r is not None else torch.ones(a.seq, dtype=torch.int8) for r in er])
    ev_p = cache / "eval.pt"
    old_ev = torch.load(ev_p) if ev_p.exists() and not wk else None
    same_rows = old_ev is not None and torch.equal(old_ev["x"], ex.to(torch.int32))
    if wk:
        say(f"worker {wk}/{nw}: shards with index % {nw} == {wk}; eval set, imatrix and cache.json are worker 0's")
    elif same_rows and old_ev.get("identity") in (None, isha):
        if old_ev.get("identity") is None:  # an eval.pt from before identity: same rows, so tag it
            atomic_torch_save({**old_ev, "identity": isha}, ev_p)
        say(f"eval.pt kept: same identity and the same {len(ex)} rows (finished runs keep their reference)")
    else:
        if old_ev is not None:  # never silently replace the reference of runs that already used it
            raise SystemExit(f"RUN_REFUSED cache {cache}: eval.pt holds other rows or another identity; move it "
                             "aside (or use a new cache dir) to rebuild it")
        want = None if ev_role is None else ev_role[:, 1:] > 0
        parts = [topk_of(ex[i : i + 4], None if want is None else want[i : i + 4]) for i in range(0, len(ex), 4)]
        ev = {"x": ex.to(torch.int32), "idx": torch.cat([q[0] for q in parts]),
              "val": torch.cat([q[1] for q in parts]),
              "teacher_ppl": math.exp(sum(q[2] for q in parts) / (len(ex) * (a.seq - 1))),
              "family": torch.tensor(fam, dtype=torch.int32), "families": names, "identity": isha,
              **({"role": ev_role} if ev_role is not None else {})}
        ev = families_from_row_ids(ev, fams, say)  # one roles file: families = the row ids' sources
        atomic_torch_save(ev, ev_p)
        say(f"eval: {len(ex)} x {a.seq} tokens ({a.n_eval} per family {names}); teacher ppl "
            f"{ev['teacher_ppl']:.3f}; top-{a.topk} mass {ev['val'].float().exp().sum(-1).mean().item():.4f}")

    srcs = [(q.split("=")[0], float(q.split("=")[1]) if "=" in q else 1.0) for q in a.data.split(",") if q]
    folded, block = (None, None)
    fpath = Path(a.cache) / "imatrix.folded.pt"
    if a.layout:
        from .imatrix import folded_candidates
        from .ternary import install_layout_signs

        _lay = torch.load(a.layout, weights_only=False)
        install_layout_signs(_lay, say)  # the folded statistic is computed in the layout's basis (bm-905)
        folded, block = folded_candidates(_lay)
        if fpath.exists():  # computed under another Hadamard block (e.g. before the model-wide block): set aside
            old = {e.get("block") for e in torch.load(fpath, weights_only=False)["entries"].values()}
            if old != {block}:
                stale = fpath.with_name(f"imatrix.folded.block{'-'.join(map(str, sorted(old)))}.stale.pt")
                fpath.replace(stale)
                say(f"imatrix.folded.pt had blocks {sorted(old)}, this layout folds with {block}: kept as {stale.name}")
    want_folded = bool(folded) and not fpath.exists()
    if a.imatrix_seqs and (not (Path(a.cache) / "imatrix.pt").exists() or want_folded):
        from .imatrix import Collector

        imat["collector"] = Collector(teacher, folded=folded if want_folded else None, block=block)
        if not a.layout:
            say("WARNING: no --layout: imatrix.pt only (no imatrix.gguf, no folded statistic for ternary students)")
    roles = not getattr(a, "roles_as_text", False)
    streams = [_stream(p, tok, a.seq, tok.eos_token_id, passes, roles) for p, _ in srcs]
    rng, n_src = random.Random(a.seed), [0] * len(srcs)
    t0 = time.time()
    mine = [s0 for s0 in range(0, a.n_seq, a.shard) if (s0 // a.shard) % nw == wk]
    for s0 in range(0, a.n_seq, a.shard):
        fn = os.path.join(a.cache, f"train_{s0 // a.shard:04d}.pt")
        picks = rng.choices(range(len(srcs)), [w for _, w in srcs], k=min(a.shard, a.n_seq - s0))
        rows = [next(streams[k]) for k in picks]  # always drawn, so a resume stays aligned
        x = torch.stack([q[0] for q in rows])
        role = None
        if any(q[1] is not None for q in rows):  # role data: text rows are teacher-trained everywhere
            role = torch.stack([q[1] if q[1] is not None else torch.ones(a.seq, dtype=torch.int8) for q in rows])
        for k in picks:
            n_src[k] += 1
        if s0 not in mine:  # another worker's shard: its rows are drawn above so this stream stays aligned
            continue
        side = Path(fn).with_suffix(".json")
        want_side = {"identity": isha, "rows": len(x), "x_sha": _x_sha(x), "s0": s0}
        if os.path.exists(fn) and not side.exists():  # a shard from before sidecars: verify its rows once
            old_x = torch.load(fn)["x"]
            if old_x.shape[0] == len(x) and torch.equal(old_x, x.to(torch.int32)):
                atomic_json(side, want_side)
            else:
                raise SystemExit(f"RUN_REFUSED cache {cache}: {fn} holds other rows than this stream draws")
        if os.path.exists(fn):
            have = json.loads(side.read_text())
            if have.get("identity") != isha or have.get("x_sha") != want_side["x_sha"]:
                raise SystemExit(f"RUN_REFUSED cache {cache}: {fn} was made with another identity or other rows "
                                 f"({have} vs {want_side})")
            if have.get("rows") == len(x):
                # a resumed cache still owes its imatrix: run the teacher on the cached rows for the imatrix only
                for i in range(0, len(x), a.cache_bs):
                    if imat["collector"] is None:
                        break
                    topk_of(x[i : i + a.cache_bs])
                continue
        if os.path.exists(fn):  # a short last shard from a smaller --n-seq: recompute it, keep the old one
            os.replace(fn, f"{fn}.rows{have.get('rows')}.old")
            say(f"{fn}: had {have.get('rows')} rows, this run needs {len(x)}: recomputed (old kept as .old)")
        want = None if role is None else role[:, 1:] > 0  # a GGUF teacher skips unscored positions
        parts = [topk_of(x[i : i + a.cache_bs], None if want is None else want[i : i + a.cache_bs])
                 for i in range(0, len(x), a.cache_bs)]
        atomic_torch_save({"x": x.to(torch.int32), "idx": torch.cat([q[0] for q in parts]),
                           "val": torch.cat([q[1] for q in parts]), **({"role": role} if role is not None else {})},
                          fn)
        atomic_json(side, want_side)  # written after the shard: a shard without its sidecar is re-verified
        say(f"cached {s0 + len(x)}/{a.n_seq} sequences [{time.time() - t0:.0f}s] rows per source {n_src}")
        st.update(cached=s0 + len(x))
        last = s0 == mine[-1]  # a drain on this worker's last shard still finishes (imatrix + cache.json)
        if not last and control.boundary(on_pause=lambda: st.update(status="paused")) == "drain":
            st.update(status="drained")
            say(f"CACHE_DRAINED after {s0 + len(x)}/{a.n_seq} sequences; relaunch the same command to continue")
            if a.teacher_gguf:
                gguf.close()
            return
        st.update(status="running")
    if imat["collector"] is not None:  # fewer sequences than --imatrix-seqs
        save_imatrix()
    if wk:
        st.update(status="done", cached=len(mine))
        say(f"CACHE_WORKER_DONE worker {wk}/{nw}: {len(mine)} shards")
        return
    if nw > 1:  # worker 0 writes cache.json only when every worker's shard is there with this identity
        want_shards = {s0 // a.shard: min(a.shard, a.n_seq - s0) for s0 in range(0, a.n_seq, a.shard)}

        def missing() -> list[int]:
            out = []
            for i, n in want_shards.items():
                side = cache / f"train_{i:04d}.json"
                try:
                    have = json.loads(side.read_text())
                except (OSError, ValueError):
                    out.append(i)
                    continue
                if have.get("identity") != isha or have.get("rows") != n:
                    out.append(i)
            return out

        said = None
        while miss := missing():
            if not any(_lock_held(cache / f"cache.lock.w{k}") for k in range(1, nw)):
                time.sleep(5)  # a worker that just wrote its last shard and exited
                if miss := missing():
                    st.update(status="incomplete")
                    raise SystemExit(f"CACHE_INCOMPLETE {len(miss)} shards missing ({miss[:8]}...) and no worker "
                                     "is running: relaunch the workers to finish them")
                break
            if said != len(miss):
                say(f"worker 0 done; waiting for {len(miss)} shards of the other workers")
                said = len(miss)
            st.update(status="waiting_workers", missing=len(miss))
            time.sleep(30)
    meta = {"args": vars(a), "n_seq": a.n_seq, "shard": a.shard, "topk": a.topk, "seq": a.seq, "identity": isha,
            "rows_per_source": dict(zip([p for p, _ in srcs], n_src)), "source_passes": passes}
    if a.teacher_gguf:
        gguf.close()
        side = Path(a.teacher_gguf + ".sha256")  # the download's verified digest (hashing 60 GB here is not)
        meta["teacher"] = {"gguf": a.teacher_gguf, "sha256": side.read_text().split()[0] if side.exists() else None}
    old = json.loads((cache / "cache.json").read_text()) if (cache / "cache.json").exists() else {}
    for k in ("anchor_model",):  # an anchor pass of the same cache survives an extension of it
        if k in old:
            meta[k] = old[k]
    atomic_json(cache / "cache.json", meta)
    st.update(status="done", cached=a.n_seq)
    say("CACHE_DONE")


def cache_ref(cache) -> str | dict:
    """What identifies a finished cache to its eval sets: its identity hash, or (before identity) its cache.json."""
    meta = json.loads((Path(cache) / "cache.json").read_text())
    return meta["identity"] if "identity" in meta else file_id(Path(cache) / "cache.json")


SESSION_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]+")


def family_of_row_id(rid: str) -> str:
    """Eval family of a ``.roles.jsonl`` row id ``<source>/<hash>``: its source.

    Capture-session ids (``20261218-035434-e1db19/...``) are one family, ``sessions``.
    """
    src = str(rid).split("/", 1)[0]
    return "sessions" if SESSION_ID.fullmatch(src) else src


def families_from_row_ids(ev: dict, eval_files: list, say=None) -> dict:
    """Per-source eval families for an eval set built from ONE ``.roles.jsonl`` file (bm-926, owner 2026-12-22).

    A cache names one family per --eval-data file, so the 27B caches (all sources windowed into one
    ``eval.roles.jsonl``) reported a single family and no per-source KL since the recipe began. The source of every
    row is in its ``id``: rows are matched to the file by their tokens (all of them must match, in order), then
    ``family`` / ``families`` are replaced by the sources. Anything else (several files, rows without ids, a row
    that does not match) leaves ``ev`` as it is and says why.
    """
    names = ev.get("families") or []
    if len(names) != 1 or len(eval_files) != 1 or not str(eval_files[0]).endswith(".roles.jsonl"):
        return ev
    path, n = Path(eval_files[0]), len(ev["x"])
    if not path.exists():
        say and say(f"EVAL_FAMILIES kept 1 family: {path} not found")
        return ev
    ids = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "id" not in row:
                say and say(f"EVAL_FAMILIES kept 1 family: {path.name} rows carry no id")
                return ev
            if not torch.equal(torch.tensor(row["ids"], dtype=torch.int32), ev["x"][len(ids)].to(torch.int32)):
                say and say(f"EVAL_FAMILIES kept 1 family: eval row {len(ids)} is not row {len(ids)} of {path.name}")
                return ev
            ids.append(row["id"])
            if len(ids) == n:
                break
    if len(ids) != n:
        say and say(f"EVAL_FAMILIES kept 1 family: {path.name} has {len(ids)} rows, the eval set {n}")
        return ev
    fams = [family_of_row_id(i) for i in ids]
    order = sorted(set(fams), key=lambda q: (-fams.count(q), q))
    ev = {**ev, "family": torch.tensor([order.index(q) for q in fams], dtype=torch.int32), "families": order}
    say and say("EVAL_FAMILIES " + json.dumps({q: fams.count(q) for q in order}))
    return ev


def evalset_path(cache, name: str) -> Path:
    """Where ``--phase evalset`` keeps the named eval set of a cache."""
    return Path(cache) / f"evalset_{name}.pt"


def phase_evalset(a) -> None:
    """Teacher top-K of a held-out role eval set, kept beside a finished cache as ``evalset_<name>.pt``.

    The cache itself is not touched (its identity names its own --eval-data; a new family there would refuse every
    shard). The set comes from the cache's teacher, tokenizer, seq and topk (checked against its identity.json);
    of each ``.roles.jsonl`` file ``--n-eval`` rows spread evenly over it are kept (none twice), and only
    teacher-scored positions are computed and scored.
    Use rollouts the cache never trained on.
    """
    cache = Path(a.cache)
    fams = [q for q in a.eval_data.split(",") if q]
    if not a.eval_set or not fams or not all(q.endswith(".roles.jsonl") for q in fams):
        raise SystemExit("--phase evalset needs --eval-set NAME and --eval-data f.roles.jsonl[,g.roles.jsonl]")
    names = [Path(q).name.removesuffix(".roles.jsonl") for q in fams]
    if len(set(names)) != len(names):
        raise SystemExit(f"eval families need distinct names: {names}")
    if not (cache / "cache.json").exists():
        raise SystemExit(f"{cache}: no finished cache (cache.json) to put an eval set beside")
    if (cache / "identity.json").exists():
        have = json.loads((cache / "identity.json").read_text())["identity"]
        mine = json.loads(json.dumps(cache_identity(a), default=str))
        keys = ("teacher", "tokenizer", "seq", "topk")
    else:  # a cache from before identity.json: its recorded args
        have, mine = json.loads((cache / "cache.json").read_text())["args"], vars(a)
        keys = ("model", "teacher_gguf", "seq", "topk")
    bad = {k: (have.get(k), mine.get(k)) for k in keys if (have.get(k) or "") != (mine.get(k) or "")}  # unset = ""
    if bad:
        raise SystemExit(f"RUN_REFUSED evalset: cache {cache} was made with other settings {bad}")
    ex, rs, fam = [], [], []
    for k, q in enumerate(fams):
        passes: list = []
        stream, rows = _role_rows(q, a.seq, passes), []
        while True:  # one whole pass (its window count is checked against the .stats.json); no row is used twice
            row = next(stream)
            if passes:
                break
            rows.append(row)
        # --n-eval rows spread evenly over the file (rows come grouped by rollout: the first n would be one or two)
        pick = range(len(rows)) if len(rows) <= a.n_eval else [i * len(rows) // a.n_eval for i in range(a.n_eval)]
        for i in pick:
            ex.append(rows[i][0])
            rs.append(rows[i][1])
        fam += [k] * len(pick)
        say(f"evalset {a.eval_set}: {names[k]} {len(pick)} of {len(rows)} rows")
    x, role = torch.stack(ex).to(torch.int32), torch.stack(rs)
    want = teacher_scored(role[:, 1:])
    ident = {"cache": cache_ref(cache), "seq": a.seq, "topk": a.topk,
             "eval_data": [[q, file_id(q)] for q in fams]}
    out = evalset_path(cache, a.eval_set)
    if out.exists():
        old = torch.load(out)
        if old.get("identity") == ident and torch.equal(old["x"], x):
            say(f"{out} kept: same rows and identity")
            return
        raise SystemExit(f"RUN_REFUSED evalset: {out} holds other rows or another identity; use another --eval-set")
    topk_of, close, gguf = _eval_teacher(a)
    try:
        parts = [topk_of(x[i : i + 4], want[i : i + 4]) for i in range(0, len(x), 4)]
    finally:
        close()
    n = int(want.sum())
    ev = {"x": x, "idx": torch.cat([q[0] for q in parts]), "val": torch.cat([q[1] for q in parts]), "role": role,
          # a GGUF teacher sums its NLL over the wanted positions only; the torch head sums all of them
          "teacher_ppl": math.exp(sum(q[2] for q in parts) / n) if gguf else None,
          "family": torch.tensor(fam, dtype=torch.int32), "families": names, "identity": ident}
    atomic_torch_save(ev, out)
    say(f"EVALSET_DONE {out}: {len(x)} x {a.seq} tokens, {n} teacher-scored ({n / want.numel():.1%}); teacher ppl "
        f"{ev['teacher_ppl'] if ev['teacher_ppl'] is None else round(ev['teacher_ppl'], 3)}")


def _eval_teacher(a):
    """``(topk(x, want) -> (idx, val, nll), close, is_gguf)``: the cache's teacher without the cache pass's hooks."""
    if a.teacher_gguf:
        from transformers import AutoTokenizer

        from .gguf_teacher import GGUFTeacher

        tok = AutoTokenizer.from_pretrained(a.model)
        g = GGUFTeacher(a.teacher_gguf, a.seq, a.topk, len(tok), a.teacher_gguf_bin, a.teacher_ngl, a.teacher_ubatch,
                        log=say, device=a.device)
        return g, g.close, True
    teacher, _ = load_text_causal_lm(a.model, a.device, torch.float32 if a.device == "cpu" else torch.bfloat16,
                                     ple_policy(a, "teacher"))
    teacher.requires_grad_(False)
    cap = softcap_of(teacher)

    @torch.no_grad()
    def topk(x, want=None):
        x = x.to(a.device)
        return head_topk(teacher, teacher.get_decoder()(input_ids=x).last_hidden_state, x, cap, a.topk, a.loss_chunk)

    return topk, lambda: None, False


def anchor_pass(a, dtype, st: State, control: RunControl) -> None:
    """Add the ANCHOR model's top-K (``aidx``/``aval``) to every cached shard holding anchor-role positions.

    Runs over the very rows the teacher pass cached (read back from the shards), so the two targets can never
    misalign. ``--model`` is the anchor (bf16 recovery: the original student, whose coding is kept).
    """
    from .rollouts import ANCHOR

    meta_p = Path(a.cache) / "cache.json"
    if not meta_p.exists():
        raise SystemExit(f"--anchor needs a finished teacher cache in {a.cache}")
    meta = json.loads(meta_p.read_text())
    if meta.get("anchor_model") not in (None, a.model):
        raise SystemExit(f"{a.cache} already holds anchor targets of {meta['anchor_model']}")
    # the anchor model is recorded BEFORE the first shard, so an interrupted pass cannot be finished by another
    check_identity(Path(a.cache) / "anchor_identity.json", {"anchor_model": a.model, "id": _model_id(a.model)},
                   parse_allow(getattr(a, "allow_change", [])), what=f"anchor {a.cache}", log=say)
    st.update(status="running")
    model, _ = load_text_causal_lm(a.model, a.device, dtype, ple_policy(a, "teacher"))
    model.requires_grad_(False)
    cap = softcap_of(model)
    n_sh, done = math.ceil(meta["n_seq"] / meta["shard"]), 0
    for s in range(n_sh):
        fn = Path(a.cache) / f"train_{s:04d}.pt"
        sh = torch.load(fn)
        if "role" not in sh:
            raise SystemExit(f"{fn}: no role data (the anchor targets only positions of role {ANCHOR})")
        if "aidx" in sh and sh.get("anchor_model", a.model) != a.model:
            raise SystemExit(f"{fn}: holds anchor targets of {sh['anchor_model']}, not {a.model}")
        if "aidx" in sh or not (sh["role"] == ANCHOR).any():
            continue
        ai, av = [], []
        with torch.no_grad():
            for i in range(0, len(sh["x"]), a.cache_bs):
                x = sh["x"][i : i + a.cache_bs].long().to(a.device)
                h = model.get_decoder()(input_ids=x).last_hidden_state
                k, v, _ = head_topk(model, h, x, cap, meta["topk"], a.loss_chunk)
                ai.append(k)
                av.append(v)
        sh.update(aidx=torch.cat(ai), aval=torch.cat(av), anchor_model=a.model)
        atomic_torch_save(sh, fn)
        done += 1
        say(f"anchor {fn.name}: {int((sh['role'] == ANCHOR).sum())} anchor positions")
        st.update(anchor_shard=s + 1, of=n_sh)
        if s + 1 < n_sh and control.boundary(on_pause=lambda: st.update(status="paused")) == "drain":
            st.update(status="drained")
            say(f"ANCHOR_DRAINED after shard {s + 1}/{n_sh}; relaunch the same command to continue")
            return
        st.update(status="running")
    meta = json.loads(meta_p.read_text())  # re-read: never write back a stale copy of the master metadata
    meta["anchor_model"] = a.model
    atomic_json(meta_p, meta)
    st.update(status="done")
    say(f"ANCHOR_DONE {done} shards from {a.model}")


def ple_policy(a, role: str) -> str:
    """``--ple-table`` for ``role`` (Qwen4's n-gram table; ignored by a model without one).

    ``auto``: the teacher reads the checkpoint's table from the host, the student a per-row ternary one (ternarized at
    load). A table file path applies to the student only; ``dense`` / ``host`` / ``tern`` apply to both.
    """
    policy = getattr(a, "ple_table", "auto") or "auto"
    if policy == "auto":
        return "host" if role == "teacher" else "tern"
    if policy in ("dense", "host", "tern"):
        return policy
    return "host" if role == "teacher" else policy


# ===================================================================================================== student
def build_student(a, layout: dict):
    """Student model with latents installed; returns (model, latents, fp_params, ctl, head_name)."""
    cuda = a.device != "cpu"
    # --export-device (bm-905 2026-12-12, partial GPU offload): the student waits in RAM as bf16 (the checkpoint's own
    # precision; latents and fp params are re-typed below) instead of fp32, so a 27B export fits a 128 GB host
    held = torch.bfloat16 if cuda or getattr(a, "export_device", "") else torch.float32
    student, _ = load_text_causal_lm(a.model, a.device, held, ple_policy(a, "student"))
    if layout.get("mtp"):  # the layout carries the MTP head: rebuild it and load the checkpoint's mtp.* tensors
        from .mtp import attach, load_weights

        attach(student)
        say(f"MTP head: {load_weights(student, Path(a.model))} tensors loaded from {a.model} (mode {a.mtp})")
    from .ple_table import param_shapes, trainable_tables

    if trainable_tables(student):
        raise SystemExit(f"RUN_REFUSED the student holds {trainable_tables(student)} as a dense parameter; "
                         "--ple-table must be auto, tern, host or a table file")
    named = dict(student.named_parameters())
    if param_shapes(student) != layout["params"]:
        raise SystemExit("student parameters do not match the layout (names or shapes); an MTP-less layout needs "
                         "a checkpoint without MTP or a layout built with --no-mtp")
    from .fakequant import Codec

    ctl = Control(compute_dtype=torch.bfloat16 if cuda else torch.float32, beta2=a.beta2, clip=a.clip,
                  ggml_refresh=a.ggml_refresh, refresh=getattr(a, "refresh", 1),
                  track_move=not getattr(a, "no_track_move", False),
                  dummy=torch.zeros((), requires_grad=True, device=a.device),
                  hadamard_block=layout.get("hadamard_block"), grid_levels=getattr(a, "grid_levels", 1))
    from .ternary import GRID_TABLES

    if getattr(a, "grid_table", ""):  # bm-934: a fixed level table (r15 = {0,+-1,+-2,+-3,+-5} x d)
        if ctl.grid_levels > 1:
            raise SystemExit("--grid-table and --grid-levels are exclusive")
        ctl.grid_table = a.grid_table
        ctl.grid_levels = max(GRID_TABLES[a.grid_table])  # > 1: the grid serve path
    if any(t["type"] == "KTQ3_0" for t in layout["targets"].values()) and ctl.grid_table != "r15s16":
        if ctl.grid_table == "r15":
            raise SystemExit("KTQ3_0 is the r15s16 block (v2, 2026-12-22); the r15 54 B KTQ3_0 v1 block is retired and "
                             "an r15 student has no GGUF type: export it as served weights (--phase export --mode qad "
                             "--out-hf), or train on --grid-table r15s16")
        raise SystemExit("KTQ3_0 targets hold the r15s16 grid: pass --grid-table r15s16 (the student trained on it)")
    if ctl.grid_levels > 1:
        # bm-934 (owner 2026-12-19): an export of the SERVED weights in the model basis (--phase export --mode qad
        # --out-hf, recovery.export_dense -> Latent.served) is exact for a grid; a GGUF codec export is not (no codec).
        grid_export = a.phase == "export" and getattr(a, "mode", "") == "qad" and bool(getattr(a, "out_hf", ""))
        # bm-934: the r15s16 grid HAS a codec, KTQ3_0 v2 (omk_qad.ktq3_codec): a GGUF export of it is exact. The
        # r15 grid's 54 B block (v1) is retired (owner 2026-12-22 07:03 CET): refused above, never written.
        grid_export |= (a.phase == "export" and getattr(a, "ternary_type", "") == "KTQ3_0"
                        and ctl.grid_table == "r15s16")
        if a.phase != "train" and not grid_export:
            raise SystemExit("--grid-levels / --grid-table is a training-only grid (no codec): --phase train, or "
                             "--phase export --mode qad --out-hf (served weights, model basis) only")
        say("GRID_LEVELS ternary latents served on "
            + (f"the fixed table {a.grid_table} = +-{GRID_TABLES[a.grid_table]}" if ctl.grid_table else
               f"the symmetric grid {{-{ctl.grid_levels}..{ctl.grid_levels}}}")
            + " x d per 128-group (folded basis, importance-weighted least-squares d, fp16), not the ternary codec")
    lc = Path(getattr(a, "llama_cpp", None) or layout["llama_cpp"])  # the CLI wins over the layout's record
    if str(lc) != str(layout["llama_cpp"]):
        print(f"codec llama.cpp: {lc} (layout recorded {layout['llama_cpp']})", flush=True)
    codec = Codec(lc, ternary_method=getattr(a, "ternary_method", "top:86"))
    latent_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.latent_dtype]
    export_only = set(a.export_only.split(",")) if a.export_only else set()
    head_param = student.get_output_embeddings().weight
    head_name = next(n for n, p in named.items() if p is head_param)
    latents, fp_params = {}, []
    for n, p in named.items():
        segs = build_segments(layout, n, train_types=layout["classes"].get(n) not in export_only)
        if segs or (p.ndim >= 2 and p.numel() >= a.latent_min):
            latents[n] = Latent(n, p, segs, ctl, codec, latent_dtype)
        else:
            p.data = p.data.float()
            p.requires_grad_(True)
            fp_params.append(p)
    # bm-903, owner 2026-11-30 "make sure the full QAD trains the attention layer": every quantized GGUF target must
    # be trained. A target the layout cannot map (e.g. a merged tensor with two sources) would be export-only: trained
    # in full precision, quantized only at export. Refused unless its class is --export-only on purpose (embedding).
    untrained = sorted(g for g, t in layout["targets"].items()
                       if t["type"] not in ("F32", "F16", "BF16") and t["mapping"] != "direct"
                       and t.get("cls") not in export_only)
    if untrained:
        raise SystemExit(f"QAD_REFUSED {len(untrained)} quantized targets would NOT be trained (not direct-mapped), "
                         f"e.g. {untrained[:4]}; rebuild the layout (omk_qad.layout keeps qwen35 merges split)")
    census = collections.Counter()
    for n, lat in latents.items():
        if lat.segments:
            census[layout["classes"].get(n, "?")] += lat.param.numel()
    say("QAD_TRAINED " + ", ".join(f"{c} {v / 1e9:.3f}B" for c, v in sorted(census.items()))
        + (f" | export-only classes: {sorted(export_only)}" if export_only else ""))
    if getattr(a, "imatrix", "") and a.imatrix != "none":
        from .imatrix import load as load_imatrix
        from .imatrix import load_any, mean_sq

        # a GGUF imatrix (llama-imatrix / AtomicChat / --imatrix-combine's .gguf) maps through the layout; bm-903
        # 2026-11-30: a bare .gguf --imatrix reached torch.load and the v6 QAD crashed at startup
        rec = load_any(Path(a.imatrix), layout, Path(getattr(a, "llama_cpp", None) or layout["llama_cpp"]))
        missing = [n for n, lat in latents.items() if lat.segments and n not in rec["entries"]]
        for n, lat in latents.items():
            if lat.segments and n in rec["entries"]:
                lat.set_imatrix(mean_sq(rec["entries"][n]).to(a.device))
        folded = [n for n, lat in latents.items() if lat.basis is not None]
        fpath = Path(a.imatrix).with_name("imatrix.folded.pt")
        weighted_f = 0
        if folded and fpath.exists():
            rec_f = load_imatrix(fpath)
            check_folded_basis(rec_f, fpath)
            for n in folded:
                e = rec_f["entries"].get(n)
                if e is None:
                    continue
                if e["block"] != latents[n].basis.block:
                    raise SystemExit(f"{fpath}: {n} block {e['block']} != the student's {latents[n].basis.block}")
                latents[n].set_imatrix(mean_sq(e).to(a.device), folded=True)
                weighted_f += 1
        say(f"imatrix {a.imatrix}: {len(latents) - len(missing) - len(folded)} model-basis latents weighted; "
            f"without data: {missing[:6]}; ternary: {weighted_f}/{len(folded)} weighted from "
            f"{fpath.name if weighted_f else '- (no folded statistic)'}")
    tied = head_param is student.get_input_embeddings().weight
    install(student, latents, skip=set() if tied else {head_name})
    a.softcap = softcap_of(student)
    student.config.use_cache = False
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Qwen4's sparse-attention indexer only SELECTS keys (a top-k): no gradient reaches its weights, so a latent of it
    # would wait for one at every step ("undelivered": 11 per step on the pruned 27B). Fixed at the teacher's values.
    selectors = {f"{mn}.{pn}" for mn, m in student.named_modules() if type(m).__name__ == "Qwen4MoeTextQSAIndexer"
                 for pn, _ in m.named_parameters()}
    # --indexer-loss (bm-935, owner 2026-12-29 "train indexer"): the indexer gets its own loss (omk_qad.indexer_loss)
    held_sel = [] if getattr(a, "indexer_loss", 0.0) > 0 else [n for n in sorted(selectors & set(latents))
                                                                 if not latents[n].frozen]
    for n in held_sel:
        latents[n].freeze()
    if held_sel:
        say(f"INDEXER {len(held_sel)} latents fixed (selection only: no gradient reaches them), e.g. {held_sel[0]}")
    from .mtp import has_streams

    if cuda and has_streams(student.config):
        # Qwen4 carries hc_count residual streams between layers; with float32 norm / mixer parameters they come out
        # of every layer as float32, and gradient checkpointing keeps each layer's input: 0.5 GiB per layer at 16,384
        # tokens, 20 GiB for the pruned 27B, which did not leave room for the step on a 95 GiB card. Handed on in
        # the compute dtype (what the bf16 teacher's streams are) they are half that.
        def half(_module, _args, out):
            return out.to(ctl.compute_dtype) if torch.is_tensor(out) else out

        for layer in student.get_decoder().layers:
            layer.register_forward_hook(half)
        say(f"STREAMS between layers handed on as {ctl.compute_dtype} ({student.config.hc_count} per token)")
    n_q = sum(lat.param.numel() for lat in latents.values() if lat.segments)
    n_t = sum(lat.param.numel() for lat in latents.values() if lat.basis is not None)
    say(f"student: {len(latents)} latents ({sum(lat.param.numel() for lat in latents.values()) / 1e9:.3f}B as "
        f"{a.latent_dtype}; {n_q / 1e9:.3f}B fake-quantized), fp params {sum(p.numel() for p in fp_params) / 1e6:.2f}M,"
        f" head {head_name} ({'tied' if tied else 'untied'}); ternary {n_t / 1e9:.3f}B"
        f" ({getattr(a, 'ternary_method', 'top:86') if n_t else '-'})"
        + (f"; on {a.device}: {torch.cuda.memory_allocated(a.device) / 2**30:.2f} GiB" if cuda else ""))
    return student, latents, fp_params, ctl, head_name


def hidden_of(student, x, cuda: bool, **kwargs):
    """Final hidden states of the decoder body (the head is applied per chunk by the caller)."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        return student.get_decoder()(input_ids=x, **kwargs).last_hidden_state


def isolated_hidden(student, x, cuda: bool):
    """``--loss ce``: hidden states of a packed batch with each conversation isolated (bug-864).

    A ``--pack`` window holds unrelated conversations back to back, each with its own <bos>; forwarded as one sequence,
    each would attend to the ones before it and sit at a position it never has when served. Here attention stops at
    <bos> and positions restart there, so every example computes what it computes alone. It stays ONE forward: a latent
    used twice keeps a float32 gradient buffer until its last use (``Latent.on_grad``), and 24.5B of them do not fit
    next to the model (bug-867). Padding follows its last example, never reaches one, and is never scored.
    """
    cfg = student.config.get_text_config()
    if not set(cfg.layer_types) <= {"full_attention", "sliding_attention"}:
        raise ValueError(f"isolated_hidden: no mask for layer types {set(cfg.layer_types)}")
    n = x.shape[1]
    idx = torch.arange(n, device=x.device)
    bos = x == cfg.bos_token_id
    example = bos.cumsum(1)  # a window of a long segment starts mid-conversation, with no <bos>: example 0
    full = (example[:, None] == example[:, :, None]) & (idx[:, None] >= idx)
    near = full & (idx[:, None] - idx < cfg.sliding_window)
    masks = {"full_attention": full[:, None], "sliding_attention": near[:, None]}
    position_ids = idx - torch.where(bos, idx, 0).cummax(1).values
    return hidden_of(student, x, cuda, attention_mask=masks, position_ids=position_ids)


def has_mtp(student) -> bool:
    """Whether the student carries an MTP head (omk_qad.mtp)."""
    return getattr(student, "mtp", None) is not None


def mtp_hidden(student, x, h, cuda: bool):
    """MTP output z [B, T-1, H] from trunk h (detached: MTP never pushes the trunk) and x_{t+1} embeddings."""
    with torch.no_grad():  # the embedding is not trained through the MTP loss either (no hook use counted)
        e = student.get_input_embeddings()(x[:, 1:])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        return student.mtp(e, h[:, :-1].detach(), student.get_decoder().rotary_emb)


def token_terms(logits, idx, val, x_next):
    """Per-token Jaccard, KL (top-K + rest), CE and top-1 agreement."""
    logits = logits.float()
    return (jaccard_topk_rest(logits, idx.long(), val.float()), kl_topk_rest(logits, idx.long(), val.float()),
            F.cross_entropy(logits, x_next, reduction="none"), (logits.argmax(-1) == idx[:, 0].long()).float())


DISTILL = {"jaccard": jaccard_topk_rest, "kl": kl_topk_rest, "rkl": rkl_topk_rest}  # --loss: per-token top-K + rest


def distill_loss(logits, idx, val, a) -> torch.Tensor:
    """The per-token distillation loss ``--loss`` names (jaccard | kl = KL(t||s) | rkl = KL(s||t))."""
    return DISTILL[a.loss](logits.float(), idx.long(), val.float())


def anchor_as_teacher(role: torch.Tensor) -> torch.Tensor:
    """``--anchor-as-teacher``: anchor-role positions (2) become teacher positions (1).

    A role corpus written for a recovery SFT (bm-889: 2 = the original student's behaviour to keep) quantized against
    the model that SFT produced: that model is the teacher of every assistant position, anchor ones included. The cache
    already holds teacher targets there (it caches every role > 0 position).
    """
    return role.masked_fill(role == 2, 1)


def teacher_scored(role: torch.Tensor) -> torch.Tensor:
    """Positions whose loss is distillation from the teacher (roles 1, 3, 4; 2 = anchor, 0 = not trained)."""
    return (role == 1) | (role >= 3)


def role_weight(role: torch.Tensor, a) -> torch.Tensor:
    """Per-position loss weight: 0 unscored, ``--loop-weight`` on loop (3) and lead-in (4) positions, else 1."""
    w = (role > 0).float()
    return torch.where(role >= 3, w * getattr(a, "loop_weight", 1.0), w)


def sft_role_weight(role: torch.Tensor, a) -> torch.Tensor:
    """``--loss ce`` position weight: 1 on targets (1, 2), ``--loop-weight`` on loop (3) positions, 0 elsewhere.

    Lead-in (4) is 0: SFT has no teacher, so the text that walked into a loop has no target, and it is not one itself.
    """
    w = ((role > 0) & (role != 4)).float()
    return torch.where(role == 3, w * getattr(a, "loop_weight", 1.0), w)


def repeat_prob(lg, x_next) -> torch.Tensor:
    """p(x_next) per position: on a loop-role position, the probability of the repeated token the rollout produced."""
    return F.log_softmax(lg.float(), -1).gather(-1, x_next[:, None]).squeeze(-1).exp()


def unlikelihood(lg, x_next) -> torch.Tensor:
    """-log(1 - p(x_next)) per position, exact at p -> 1: logsumexp(all logits) - logsumexp(all but x_next).

    The naive ``-log((1 - p).clamp_min(1e-6))`` (``role_loss``, the distillation path) saturates at 13.8 with a zero
    gradient once p > 1 - 1e-6, which is where a loop sits (bm-898: the pruned 20B gives the repeated token p 0.997 on
    average, top-1 on 99.8 % of 132k loop positions, mean clamped loss 12.7). Here the loss is the logit margin of the
    repeated token over the rest and its gradient on that logit is p: it never vanishes on a certain repeat.
    """
    lg = lg.float()
    rest = lg.scatter(-1, x_next[:, None], float("-inf"))
    return torch.logsumexp(lg, -1) - torch.logsumexp(rest, -1)


def parse_token_set(spec: str, vocab: dict | None) -> list[int]:
    """Token ids of one ``--token-penalty`` set.

    ``1,2,3`` | ``@FILE`` (ids, comma/newline separated) | ``prefix:STR`` / ``contains:STR`` / ``text:STR`` (tokenizer
    vocabulary pieces starting with / containing / equal to STR; needs ``vocab``).
    """
    if spec.startswith("@"):
        spec = Path(spec[1:]).read_text().replace("\n", ",")
    for kind in ("prefix:", "contains:", "text:"):
        if spec.startswith(kind):
            if vocab is None:
                raise SystemExit(f"--token-penalty {spec!r}: a vocabulary match needs the model's tokenizer")
            v = spec[len(kind):]
            f = {"prefix:": str.startswith, "contains:": str.__contains__, "text:": str.__eq__}[kind]
            return sorted({i for t, i in vocab.items() if f(t, v)})
    return sorted({int(t) for t in spec.split(",") if t.strip()})


def parse_token_penalty(spec: str, vocab: dict | None) -> dict:
    """One ``--token-penalty`` rule: ``name=N;tokens=SET;at=SET|any;roles=1,2;weight=W`` (see the option's help)."""
    kv = dict(part.split("=", 1) for part in spec.split(";") if part.strip())
    bad = set(kv) - {"name", "tokens", "at", "roles", "weight"}
    if bad or "tokens" not in kv:
        raise SystemExit(f"--token-penalty {spec!r}: keys name, tokens (required), at, roles, weight; got {sorted(kv)}")
    neg = parse_token_set(kv["tokens"], vocab)
    at = kv.get("at", "any")
    at_ids = None if at == "any" else parse_token_set(at, vocab)
    if not neg or (at_ids is not None and not at_ids):
        raise SystemExit(f"--token-penalty {spec!r}: the token set or the 'at' set is empty")
    return {"name": kv.get("name", f"rule{len(neg)}"), "neg": torch.tensor(neg, dtype=torch.long),
            "at": None if at_ids is None else torch.tensor(at_ids, dtype=torch.long),
            "roles": tuple(int(x) for x in kv.get("roles", "1,2").split(",")), "weight": float(kv.get("weight", "1"))}


# --token-penalty: the parsed rules and per-rule telemetry, kept OFF the args namespace
_TP = {"rules": [], "acc": {}}
# (vars(a) is logged as JSON, hashed into the run identity and saved in every checkpoint: tensors or per-step
# counters there crash the log and would make a resume see a changed identity).


def set_token_penalties(rules: list) -> None:
    """Install the parsed ``--token-penalty`` rules (``parse_token_penalty``) for this process; [] turns them off."""
    _TP["rules"], _TP["acc"] = list(rules), {}


def pop_token_penalty_acc() -> dict:
    """Per-rule telemetry accumulated since the last call: {name: [positions, sum p(set), sum penalty]}."""
    acc, _TP["acc"] = _TP["acc"], {}
    return acc


def token_penalties(lg, x_next, r, a) -> torch.Tensor | None:
    """Sum of the ``--token-penalty`` rules per position, or None when no rule applies in this chunk.

    A rule applies where the target's role is in its ``roles`` and (unless ``at=any``) the target token is in its ``at``
    set, and adds ``weight`` * -log(1 - p(its tokens)) to that position's loss; the position's own target is never
    penalised (removed from the set there). Per-rule telemetry (positions, sum p(set), sum penalty):
    ``pop_token_penalty_acc``.
    """
    rules = _TP["rules"]
    if not rules:
        return None
    out = None
    for rule in rules:
        m = torch.zeros_like(x_next, dtype=torch.bool)
        for ro in rule["roles"]:
            m |= r == ro
        if rule["at"] is not None:
            m &= torch.isin(x_next, rule["at"].to(x_next.device))
        if not m.any():
            continue
        lg_m, tgt = lg[m].float(), x_next[m]
        neg = rule["neg"].to(lg.device)
        rest = lg_m.index_fill(-1, neg, float("-inf"))
        hit = torch.isin(tgt, neg)
        if hit.any():  # keep the target itself out of the penalised mass
            rest[hit] = rest[hit].scatter(-1, tgt[hit][:, None], lg_m[hit].gather(-1, tgt[hit][:, None]))
        pen = torch.logsumexp(lg_m, -1) - torch.logsumexp(rest, -1)
        acc = _TP["acc"].setdefault(rule["name"], [0, 0.0, 0.0])
        with torch.no_grad():
            acc[0] += int(m.sum())
            acc[1] += float((1 - torch.exp(-pen)).sum())
            acc[2] += float(pen.sum())
        add = torch.zeros(x_next.shape, dtype=pen.dtype, device=pen.device)
        add[m] = rule["weight"] * pen
        out = add if out is None else out + add
    return out


def sft_token_loss(lg, x_next, r, a) -> torch.Tensor:
    """``--loss ce`` per-token loss: next-token CE, or on a loop-role (3) position the repeated token's unlikelihood.

    A loop position is never a CE target; its loss is ``--ul-weight`` * -log(1 - p(x_next)) (``unlikelihood``).
    """
    ce = F.cross_entropy(lg.float(), x_next, reduction="none")
    if (r == 3).any():
        ce = torch.where(r == 3, getattr(a, "ul_weight", 1.0) * unlikelihood(lg, x_next), ce)
    tp = token_penalties(lg, x_next, r, a)
    return ce if tp is None else ce + tp


@torch.no_grad()
def evaluate(student, head, ev, a, tag, extra=None, sets=None) -> dict:
    """Jaccard / KL(top-K) / top-1 / ppl of the student against the cached teacher on the eval rows.

    With an MTP head also ``*_mtp``: its prediction of x_{t+2} vs the teacher's distribution at t+1
    (``top1_mtp`` is the draft-acceptance proxy). ``sets`` (--eval-set): named role eval sets, scored only where
    training distils from the teacher, reported under ``sets`` beside the cache's own eval.

    Data parallel: every rank scores its own groups of rows and the sums are combined (``_score``).
    """
    student.eval()
    _prewarm()
    res = {"tag": tag, **_score(student, head, ev, a)}
    if sets:
        res["sets"] = {nm: _score(student, head, s, a) for nm, s in sets.items()}
    student.train()
    res.update(extra or {})
    say("EVAL", json.dumps(res))
    return res


@torch.no_grad()
def sft_evaluate(student, head, ev: "SftRows", a, tag, extra=None, sets=None) -> dict:
    """``--loss ce``: next-token CE on the corpus's held-out rows (``--sft-eval``) where training scores (role > 0).

    ``nll`` / ``ppl`` pool every scored token; ``nll_mean`` weighs each source equally (the held-out mix differs from
    the trained one); ``families`` has each source's own. ``sets`` (``--eval-set``): teacher-KL role sets, a
    stage-2 distillation diagnostic reported beside it, only when named.

    Loop-role (3) positions are not CE targets (as in training): a source that has them also reports ``loop`` (their
    count), ``ul`` (mean -log(1 - p) of the repeated token, unweighted), ``p_rep`` (its mean probability) and
    ``rep_top1`` (share of loop positions where it is the argmax); the record carries the pooled ``loop`` block.
    ``ent`` / ``ent_loop``: mean predictive entropy (nats) over a source's scored / loop positions.
    Lead-in (4) positions are not scored. A source with loop positions only has no ``nll``.
    Data parallel: rank r scores the row groups r, r+W, ...; the per-source sums are combined in rank order.
    """
    student.eval()
    _prewarm()
    ctx = _dp.current()
    cuda = a.device != "cpu"
    wh = head.served()
    acc: dict = {}  # source -> [nll sum, scored tokens]
    lacc: dict = {}  # source -> [unlikelihood sum, p(repeat) sum, repeat-is-top1 count, loop tokens]
    eacc: dict = {}  # source -> [entropy sum over scored (1/2) positions, entropy sum over loop (3) positions]
    # bm-889 sft4: rows per forward keep sft3's eval attention load (4 x 16k^2): 4 at 16k, 1 at 32k (4 at 32k ran OOM)
    nb = max(1, int(4 * (16384 / ev.x.shape[1]) ** 2))
    for gi, i0 in enumerate(range(0, len(ev), nb)):
        if ctx is not None and gi % ctx.world != ctx.rank:
            continue
        sel = list(range(i0, min(i0 + nb, len(ev))))
        x = ev.x[sel].long().to(a.device)
        h = isolated_hidden(student, x, cuda)
        for i, r in enumerate(sel):
            for c0 in range(0, x.shape[1] - 1, a.loss_chunk):
                c1 = min(c0 + a.loss_chunk, x.shape[1] - 1)
                rr = ev.role[r, c0 + 1 : c1 + 1].to(a.device)  # the predicted token's role, as in training
                m, ml = (rr == 1) | (rr == 2), rr == 3
                if not (m.any() or ml.any()):
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                    lg = softcap(F.linear(h[i, c0:c1], wh), getattr(a, "softcap", None))
                xn = x[i, c0 + 1 : c1 + 1]
                ent = torch.zeros(lg.shape[0], device=lg.device)  # predictive entropy at scored + loop positions only
                lsm = F.log_softmax(lg[m | ml].float(), -1)  # council f851 probe: falls if the head sharpens
                ent[m | ml] = -(lsm.exp() * lsm).sum(-1)
                del lsm
                if m.any():
                    ce = F.cross_entropy(lg.float(), xn, reduction="none")[m]
                    s = acc.setdefault(ev.source[r], [0.0, 0])
                    s[0] += ce.sum().item()
                    s[1] += int(m.sum())
                    e = eacc.setdefault(ev.source[r], [0.0, 0.0])
                    e[0] += ent[m].sum().item()
                if ml.any():
                    eacc.setdefault(ev.source[r], [0.0, 0.0])[1] += ent[ml].sum().item()
                    pr = repeat_prob(lg, xn)[ml]
                    s = lacc.setdefault(ev.source[r], [0.0, 0.0, 0, 0])
                    s[0] += unlikelihood(lg, xn)[ml].sum().item()
                    s[1] += pr.sum().item()
                    s[2] += int((lg.float().argmax(-1) == xn)[ml].sum())
                    s[3] += int(ml.sum())
    if ctx is not None:  # rank order: a fixed summation order on every rank
        acc, lacc, eacc = _merge_sums(ctx.gather((acc, lacc, eacc)))
    n = sum(c for _, c in acc.values())
    nll = sum(v for v, _ in acc.values()) / max(1, n)
    fam = {k: {"nll": v / c, "ppl": math.exp(v / c), "scored": c} for k, (v, c) in acc.items()}
    mean = sum(f["nll"] for f in fam.values()) / max(1, len(fam))
    for k, (u, pq, t1, c) in lacc.items():
        fam.setdefault(k, {}).update(ul=u / c, p_rep=pq / c, rep_top1=t1 / c, loop=c)
    for k, (es, el) in eacc.items():
        if k in acc:
            fam[k]["ent"] = es / acc[k][1]
        if k in lacc:
            fam[k]["ent_loop"] = el / lacc[k][3]
    res = {"tag": tag, "nll": nll, "ppl": math.exp(nll), "nll_mean": mean, "scored": n, "families": fam}
    if lacc:
        nl = sum(v[3] for v in lacc.values())
        res["loop"] = {"ul": sum(v[0] for v in lacc.values()) / nl, "p_rep": sum(v[1] for v in lacc.values()) / nl,
                       "rep_top1": sum(v[2] for v in lacc.values()) / nl, "tokens": nl}
    if sets:
        res["sets"] = {nm: _score(student, head, s, a) for nm, s in sets.items()}
    student.train()
    res.update(extra or {})
    say("EVAL", json.dumps(res))
    return res


def _merge_sums(parts: list) -> tuple:
    """Data-parallel eval: per-rank tuples of {key: [sums]} dicts -> one tuple, summed key by key in rank order."""
    out = tuple({} for _ in parts[0])
    for part in parts:
        for dst, src in zip(out, part, strict=True):
            for k, v in src.items():
                cur = dst.setdefault(k, [0] * len(v))
                for j, x in enumerate(v):
                    cur[j] += x
    return out


def _score(student, head, ev, a) -> dict:
    """The metrics of one eval set: every position, or with a ``role`` only the teacher-scored ones (+ ``scored``).

    Data parallel: rank r scores the row groups r, r+W, ... and the sums are combined in rank order (only the
    summation order differs from one process: ~1e-15 relative).
    """
    ctx = _dp.current()
    cuda = a.device != "cpu"
    wh = head.served()
    mtp = has_mtp(student)
    tot = dict.fromkeys(("jac", "klk", "rkl", "nll", "top1", "jac_m", "klk_m", "top1_m"), 0.0)
    n = n_m = 0
    names = ev.get("families") or []
    fam = ev["family"].tolist() if "family" in ev else [0] * len(ev["x"])
    per = [dict.fromkeys(("jac", "klk", "rkl", "nll", "top1", "n"), 0.0) for _ in names]
    role = ev.get("role")

    def mask(i, t0, t1):  # None: every position counts
        return None if role is None else teacher_scored(role[i, t0:t1]).to(a.device)

    for gi, i0 in enumerate(range(0, len(ev["x"]), 4)):
        if ctx is not None and gi % ctx.world != ctx.rank:
            continue
        x = ev["x"][i0 : i0 + 4].long().to(a.device)
        h = hidden_of(student, x, cuda)
        z = mtp_hidden(student, x, h, cuda) if mtp else None
        for i in range(len(x)):
            for c0 in range(0, x.shape[1] - 1, a.loss_chunk):
                c1 = min(c0 + a.loss_chunk, x.shape[1] - 1)
                m = mask(i0 + i, c0 + 1, c1 + 1)  # the role of the predicted token, as in training
                if m is not None and not m.any():
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                    lg = softcap(F.linear(h[i, c0:c1], wh), getattr(a, "softcap", None))
                ei, ev_ = ev["idx"][i0 + i, c0:c1].to(a.device), ev["val"][i0 + i, c0:c1].to(a.device)
                j, k, ce, t1 = token_terms(lg, ei, ev_, x[i, c0 + 1 : c1 + 1])
                rk = rkl_topk_rest(lg.float(), ei.long(), ev_.float())
                if m is not None:
                    j, k, ce, t1, rk = j[m], k[m], ce[m], t1[m], rk[m]
                terms = {"jac": j.sum().item(), "klk": k.sum().item(), "rkl": rk.sum().item(), "nll": ce.sum().item(),
                         "top1": t1.sum().item()}
                cnt = c1 - c0 if m is None else int(m.sum())
                for key, v in terms.items():
                    tot[key] += v
                    if per:
                        per[fam[i0 + i]][key] += v
                if per:
                    per[fam[i0 + i]]["n"] += cnt
                n += cnt
            if mtp:  # z_t (t <= T-3) predicts x_{t+2}; teacher distribution at t+1
                for c0 in range(0, x.shape[1] - 2, a.loss_chunk):
                    c1 = min(c0 + a.loss_chunk, x.shape[1] - 2)
                    m = mask(i0 + i, c0 + 2, c1 + 2)
                    if m is not None and not m.any():
                        continue
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                        lg = softcap(F.linear(z[i, c0:c1], wh), getattr(a, "softcap", None))
                    j, k, _, t1 = token_terms(lg, ev["idx"][i0 + i, c0 + 1 : c1 + 1].to(a.device),
                                              ev["val"][i0 + i, c0 + 1 : c1 + 1].to(a.device), x[i, c0 + 2 : c1 + 2])
                    if m is not None:
                        j, k, t1 = j[m], k[m], t1[m]
                    tot["jac_m"] += j.sum().item()
                    tot["klk_m"] += k.sum().item()
                    tot["top1_m"] += t1.sum().item()
                    n_m += c1 - c0 if m is None else int(m.sum())
    if ctx is not None:
        keys = list(tot)
        sums = {"tot": [tot[k] for k in keys], "n": [n, n_m]}
        sums.update({f"per{j}": [f[k] for k in ("jac", "klk", "rkl", "nll", "top1", "n")] for j, f in enumerate(per)})
        (merged,) = _merge_sums(ctx.gather((sums,)))
        tot = dict(zip(keys, merged["tot"], strict=True))
        n, n_m = merged["n"]
        for j, f in enumerate(per):
            f.update(zip(("jac", "klk", "rkl", "nll", "top1", "n"), merged[f"per{j}"], strict=True))
    if not n:
        raise SystemExit("eval set without a teacher-scored position (roles 1 / 3)")
    res = {"jaccard": tot["jac"] / n, "klk": tot["klk"] / n, "rkl": tot["rkl"] / n,
           "top1": tot["top1"] / n, "nll": tot["nll"] / n, "ppl": math.exp(tot["nll"] / n),
           "teacher_ppl": ev.get("teacher_ppl")}
    if role is not None:
        res["scored"] = n
    if mtp:
        res.update(jaccard_mtp=tot["jac_m"] / n_m, klk_mtp=tot["klk_m"] / n_m, top1_mtp=tot["top1_m"] / n_m)
    if len(per) > 1:  # the same metrics per eval family (rows of each family are disjoint)
        res["families"] = {nm: {"jaccard": f["jac"] / f["n"], "klk": f["klk"] / f["n"], "rkl": f["rkl"] / f["n"],
                                "top1": f["top1"] / f["n"], "nll": f["nll"] / f["n"],
                                "ppl": math.exp(f["nll"] / f["n"]), "scored": int(f["n"])}
                           for nm, f in zip(names, per, strict=True)}
    return res


def role_loss(lg, x_next, r, idx, val, aidx, aval, a) -> torch.Tensor:
    """Per-token loss of one chunk under roles (omk_qad.rollouts): 1/4 teacher, 2 anchor, 3 teacher + unlikelihood."""
    per = distill_loss(lg, idx, val, a) * teacher_scored(r)
    if (r == 2).any():
        if aidx is None:
            raise SystemExit("anchor-role positions without anchor targets (run --phase cache --anchor)")
        per = per + a.anchor_weight * distill_loss(lg, aidx, aval, a) * (r == 2)
    if (r == 3).any():  # push down the repeated token the student produced: -log(1 - p_s(x_next))
        p = F.log_softmax(lg.float(), -1).gather(-1, x_next[:, None]).squeeze(-1).exp()
        per = per + a.ul_weight * -torch.log((1 - p).clamp_min(1e-6)) * (r == 3)
    return per


def pref_pair_step(hd, wh, x, role, a, cuda: bool) -> dict:
    """``--pref-beta`` (bm-898 sft13s, council csl-2026-11-27-1207-f851): a SimPO-style pair loss on one micro-batch.

    The micro-batch must be exactly one loop row (role-3 span, the repeated tokens the rollout produced) and one
    positive row (roles 1/2, the same-prefix continuation). With per-token mean log-probs lp_pos / lp_neg over
    those spans the loss is ``softplus(-z)``, ``z = beta * (lp_pos - lp_neg - gamma)``: no UL, no CE beside it.
    Once the margin is met the gradient goes to 0 (sigmoid), where CE / unlikelihood never stop pulling.

    Two passes over the head: the means without a graph, then each span's per-token surrogate
    ``-+ beta * sigmoid(-z) / n * sum(log p)`` backward, whose gradient equals the exact one of the loss. Returns the
    loss and its parts (telemetry); the gradient lands in ``hd.grad`` / ``wh.grad`` like the CE path.
    """
    if getattr(a, "token_penalty", None):
        raise ValueError("--pref-beta does not combine with --token-penalty (the pair loss is the only loss)")
    if any(v != 1.0 for v in (getattr(a, "_row_scale", None) or [])):
        raise ValueError("--pref-beta does not combine with --sft-weights / per-row weights")
    rt = role[:, 1:]
    has3 = (rt == 3).any(1).tolist()
    has12 = ((rt == 1) | (rt == 2)).any(1).tolist()
    neg = [i for i in range(x.shape[0]) if has3[i]]
    pos = [i for i in range(x.shape[0]) if not has3[i] and has12[i]]
    if x.shape[0] != 2 or len(neg) != 1 or len(pos) != 1:
        raise ValueError(f"--pref-beta: a micro-batch must be one loop row + one positive row (--bs 2, pair-ordered "
                         f"data), got {x.shape[0]} rows, loop rows {neg}, positive rows {pos}")
    spans = ((pos[0], lambda r: (r == 1) | (r == 2)), (neg[0], lambda r: r == 3))

    def chunks(i, sel):
        for c0 in range(0, x.shape[1] - 1, a.loss_chunk):
            c1 = min(c0 + a.loss_chunk, x.shape[1] - 1)
            m = sel(role[i, c0 + 1 : c1 + 1].long())
            if m.any():
                yield c0, c1, m

    def logp(i, c0, c1, m):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            lg = softcap(F.linear(hd[i, c0:c1], wh), getattr(a, "softcap", None))
        return -F.cross_entropy(lg.float(), x[i, c0 + 1 : c1 + 1], reduction="none")[m]

    means = []
    with torch.no_grad():
        for i, sel in spans:
            s, n = 0.0, 0
            for c0, c1, m in chunks(i, sel):
                s += float(logp(i, c0, c1, m).sum())
                n += int(m.sum())
            means.append((s / n, n))
    (lpp, npos), (lpn, nneg) = means
    z = a.pref_beta * (lpp - lpn - a.pref_gamma)
    coef = a.pref_beta * float(torch.sigmoid(torch.tensor(-z, dtype=torch.float64)))
    for (i, sel), sign, n in zip(spans, (-1.0, 1.0), (npos, nneg), strict=True):
        for c0, c1, m in chunks(i, sel):
            (sign * coef / n * logp(i, c0, c1, m).sum()).backward()
    loss = float(F.softplus(torch.tensor(-z, dtype=torch.float64)))
    return {"loss": loss, "lp_pos": lpp, "lp_neg": lpn, "z": z, "coef": coef, "pos": pos[0], "neg": neg[0],
            "pos_tokens": npos, "neg_tokens": nneg}


INDEXER_LOSS = None  # --indexer-loss: the omk_qad.indexer_loss.IndexerLoss of this process (set by _phase_train)


def train_step(student, latents, head, fp_params, opt, x, idx, val, a, role=None, aidx=None, aval=None,
               apply: bool = True, info: dict | None = None, probe=None) -> float:
    """One micro-batch (an update when ``apply``): body forward, head + loss per chunk, head gradient, backward.

    The latents update inside backward (accumulating instead while ``apply`` is False).

    With ``role`` (role data, omk_qad.rollouts) only scored positions count: teacher / anchor / loop losses per
    the target token's role, a weighted mean with ``--loop-weight`` on loop and lead-in positions (1 elsewhere).

    ``info`` (telemetry): gets ``tokens`` += scored positions, ``row_loss`` += each row's own mean loss over its
    scored positions (trunk loss, MTP excluded), ``fp_grad_norm`` (pre-clip) on an applied fp-param step, and with
    role data ``role_loss`` / ``loop_loss`` (the trunk loss and its loop + lead-in part), ``loop_tokens`` /
    ``lead_tokens``.
    """
    cuda = a.device != "cpu"
    ixl = INDEXER_LOSS  # --indexer-loss: records the attention inputs of this forward
    if ixl is not None:
        ixl.clear()

    def indexer_step() -> None:
        """--indexer-loss on this forward's recorded blocks (its own graph: only the indexers' weights learn).

        Called after the last forward (trunk, MTP) and BEFORE any backward that reaches a body latent: data
        parallel fixes the reduce order at the first delivered gradient (omk_qad.dp), so the indexer latents must
        be used (recorded) and delivered first.
        """
        if ixl is None:
            return
        ixv = ixl.backward()
        if info is not None and ixl.last:
            for k, v in ixl.last.items():
                info[k] = info.get(k, 0.0) + v if k == "indexer/terms" else v
            info["indexer_loss"] = info.get("indexer_loss", 0.0) + ixv
    h = isolated_hidden(student, x, cuda) if a.loss == "ce" else hidden_of(student, x, cuda)
    hd = h.detach().requires_grad_()
    frozen = getattr(head, "frozen", False)  # bf16 mode: a head outside the scope gets no weight gradient
    head.add_use()
    wh = head.served() if frozen else head.served().requires_grad_()
    wt = None if role is None else (sft_role_weight if a.loss == "ce" else role_weight)(role[:, 1:], a)
    n_tok = x.shape[0] * (x.shape[1] - 1) if role is None else max(1e-6, float(wt.sum()))
    tot, lsum = 0.0, 0.0
    rsum = [0.0] * x.shape[0]  # per row: its loss summed over scored positions (telemetry)
    pref = a.loss == "ce" and role is not None and getattr(a, "pref_beta", 0.0) > 0
    if pref:  # --pref-beta: the pair loss replaces the per-token loop below
        pr = pref_pair_step(hd, wh, x, role, a, cuda)
        tot = pr["loss"]
        for i, lp in ((pr["pos"], pr["lp_pos"]), (pr["neg"], pr["lp_neg"])):
            rsum[i] = -lp * float(wt[i].sum())  # row_loss = the row's mean NLL over its span
        say(f"PREF loss {pr['loss']:.5f} lp_pos {pr['lp_pos']:.4f} lp_neg {pr['lp_neg']:.4f} z {pr['z']:.4f} "
            f"coef {pr['coef']:.4f} pos_tokens {pr['pos_tokens']} neg_tokens {pr['neg_tokens']}")
        if info is not None:
            info["pref"] = pr
    for i in range(0 if pref else x.shape[0]):
        for c0 in range(0, x.shape[1] - 1, a.loss_chunk):
            c1 = min(c0 + a.loss_chunk, x.shape[1] - 1)
            if role is not None and not (role[i, c0 + 1 : c1 + 1] > 0).any():
                continue  # nothing scored in this chunk (prompt / tool output / padding)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                lg = softcap(F.linear(hd[i, c0:c1], wh), getattr(a, "softcap", None))
            if role is not None:
                r, w = role[i, c0 + 1 : c1 + 1].long(), wt[i, c0:c1]
                if a.loss == "ce":  # SFT (no teacher targets): next-token CE, unlikelihood on loop positions
                    per = sft_token_loss(lg, x[i, c0 + 1 : c1 + 1], r, a) * w
                    loss = per.sum() / n_tok
                    if info is not None and (r == 3).any():
                        lsum += float(per[r == 3].sum()) / n_tok
                    sc = (getattr(a, "_row_scale", None) or [1.0] * x.shape[0])[i]  # --sft-weights (sft7)
                    (loss * sc).backward() if sc != 1.0 else loss.backward()
                    tot += loss.item()  # the logged loss and the guard stay unweighted
                    rsum[i] += loss.item() * n_tok
                    continue
                ce = F.cross_entropy(lg.float(), x[i, c0 + 1 : c1 + 1], reduction="none") * w
                per = role_loss(lg, x[i, c0 + 1 : c1 + 1], r, idx[i, c0:c1], val[i, c0:c1],
                                None if aidx is None else aidx[i, c0:c1], None if aval is None else aval[i, c0:c1], a)
                per = per * w + a.ce_weight * ce
                loss = per.sum() / n_tok
                if info is not None and (r >= 3).any():
                    lsum += float(per[r >= 3].sum()) / n_tok
                loss.backward()
                tot += loss.item()
                rsum[i] += loss.item() * n_tok
                continue
            d = distill_loss(lg, idx[i, c0:c1], val[i, c0:c1], a)
            ce = F.cross_entropy(lg.float(), x[i, c0 + 1 : c1 + 1], reduction="none")
            loss = (d.sum() + a.ce_weight * ce.sum()) / n_tok
            loss.backward()
            tot += loss.item()
            rsum[i] += loss.item() * n_tok
    mtp_on = a.mtp == "train" and has_mtp(student)
    if not mtp_on:
        indexer_step()
    if mtp_on:  # MTP distillation: only mtp.* learns (trunk/embed/head detached)
        z = mtp_hidden(student, x, h, cuda)
        indexer_step()  # the MTP block's indexer is recorded now; nothing has reached a latent yet
        zd = z.detach().requires_grad_()
        n_m = x.shape[0] * (x.shape[1] - 2)
        whd = wh.detach()
        for i in range(x.shape[0]):
            for c0 in range(0, x.shape[1] - 2, a.loss_chunk):
                c1 = min(c0 + a.loss_chunk, x.shape[1] - 2)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                    lg = softcap(F.linear(zd[i, c0:c1], whd), getattr(a, "softcap", None))
                d = distill_loss(lg, idx[i, c0 + 1 : c1 + 1], val[i, c0 + 1 : c1 + 1], a)
                ce = F.cross_entropy(lg.float(), x[i, c0 + 2 : c1 + 2], reduction="none")
                loss = a.mtp_weight * (d.sum() + a.ce_weight * ce.sum()) / n_m
                loss.backward()
                tot += loss.item()
        z.backward(zd.grad)
    if not frozen:
        if wh.grad is None:  # role data: every chunk was skipped (omk_qad.ids_windows drops such windows)
            raise RuntimeError("train_step: no scored position in this batch (every row is context only)")
        head.on_grad(wh.grad)
    lb = probe.pop_lb() if probe is not None else None  # router load-balance term of this forward (router_telemetry)
    if lb is not None and info is not None:
        info["lb_loss"] = info.get("lb_loss", 0.0) + float(lb)
    if lb is not None and a.lb_weight > 0:  # one backward over both roots: the body loss and the balance term
        torch.autograd.backward([h, a.lb_weight * lb], [hd.grad, None])
    else:
        h.backward(hd.grad)
    for lat in latents.values():
        lat.flush()
    reducer = getattr(getattr(head, "ctl", None), "dp", None)  # data parallel (omk_qad.dp.GradReducer), else None
    if reducer is not None and apply:  # the rest in the fixed order (zeros for what never came), every update applied
        reducer.finish()
    if fp_params and opt is not None and apply:  # opt None: gradients are left in .grad (gradient checks)
        world = reducer.world if reducer is not None else 1
        if reducer is not None:  # one flat bucket: every rank's .grad summed
            reducer.reduce_fp(fp_params)
        if getattr(a, "accum", 1) * world > 1:  # .grad summed over the micro-batches: their mean, as the latents get
            for p in fp_params:
                if p.grad is not None:
                    p.grad.div_(getattr(a, "accum", 1) * world)
        gn = torch.nn.utils.clip_grad_norm_(fp_params, 1.0)
        if info is not None:
            info["fp_grad_norm"] = float(gn)
        opt.step()
        opt.zero_grad(set_to_none=True)
    if info is not None:
        if role is None:
            info["tokens"] = info.get("tokens", 0) + n_tok
            per_row = [x.shape[1] - 1] * x.shape[0]
        else:
            rt = role[:, 1:]
            info["tokens"] = info.get("tokens", 0) + int((rt > 0).sum())
            per_row = wt.sum(1).tolist()  # rsum is weighted: its weighted mean
            for k, q in (("role_loss", sum(rsum) / n_tok), ("loop_loss", lsum),
                         ("loop_tokens", int((rt == 3).sum())), ("lead_tokens", int((rt == 4).sum()))):
                info[k] = info.get(k, 0) + q
            for nm, acc in pop_token_penalty_acc().items():  # --token-penalty telemetry
                t = info.setdefault("token_penalty", {}).setdefault(nm, [0, 0.0, 0.0])
                for j in range(3):
                    t[j] += acc[j]
        info.setdefault("row_loss", []).extend(r / max(1e-6, n) for r, n in zip(rsum, per_row, strict=True))
    return tot


def _rng_state(device: str | None = None) -> dict:
    """RNG of this process. ``cuda_dev``: the generator of the training device (what ``sr_cast`` draws from).

    One process also keeps every device's state (``cuda``, the format before data parallel). A data-parallel rank
    keeps only its own device's (``get_rng_state_all`` would open a CUDA context on every visible GPU); every rank's
    is the same (DP_CHECK), so rank 0's checkpoint restores all of them.
    """
    st = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        if _dp.current() is None:
            st["cuda"] = torch.cuda.get_rng_state_all()
        if device and device != "cpu":
            st["cuda_dev"] = torch.cuda.get_rng_state(device)
    return st


def _set_rng_state(st: dict, device: str | None = None, saved_device: str | None = None) -> None:
    """Inverse of :func:`_rng_state` onto ``device`` (a data-parallel rank's own; one process: every device as saved).

    A checkpoint without ``cuda_dev`` (one process, before data parallel) gives a rank the state of the device it
    trained on (``saved_device``, its args' --device).
    """
    torch.set_rng_state(st["torch"])
    random.setstate(st["python"])
    if not torch.cuda.is_available():
        return
    if _dp.current() is None and "cuda" in st:
        torch.cuda.set_rng_state_all(st["cuda"])
        return
    if not device or device == "cpu":
        return
    dev_state = st.get("cuda_dev")
    if dev_state is None and "cuda" in st:
        idx = int(str(saved_device or "cuda:0").partition(":")[2] or 0)
        dev_state = st["cuda"][min(idx, len(st["cuda"]) - 1)]
    if dev_state is not None:
        torch.cuda.set_rng_state(dev_state, device)


def _host_copy(obj):
    """Every tensor of ``obj`` as a private host copy; containers rebuilt (a background write must own its state)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _host_copy(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(_host_copy(v) for v in obj)
    return copy.deepcopy(obj)


def save_state(path: Path, step: int, latents, student, opt, a, ctl=None, results=None, extra=None,
               writer=None) -> None:
    """Atomic full checkpoint: latents, Adafactor + AdamW state, fp params, step, RNG, stats, eval history.

    ``writer`` (:class:`omk_qad.runctl.BackgroundWriter`): the state is copied to host RAM here (the GPUs wait only
    for that copy) and written to disk by the writer's thread while training goes on.
    """
    named = dict(student.named_parameters())
    host = (lambda t: t) if writer is not None else (lambda t: t.cpu())  # background: ONE copy, by _host_copy
    sd = {"step": step, "args": vars(a), "latents": {n: host(lat.param.data) for n, lat in latents.items()},
          "adafactor": adafactor_state(latents), "adamw": opt.state_dict() if opt else None,
          # trainable non-latents only (bf16 mode freezes everything outside its scope: never written here)
          "fp": {n: host(p.detach()) for n, p in named.items()
                 if n not in latents and (p.requires_grad or getattr(a, "train_classes", ""))},
          # bm-905: a --train-classes run also writes its FROZEN fp params (2.7M here): they may come from a seed
          # (--init-fp-from-gguf) that the model dir does not hold, and a checkpoint must be self-contained
          "rng": _rng_state(getattr(a, "device", None)), "stats": dict(ctl.stats) if ctl else {},
          "results": results or [],
          "folded": {n: lat.basis.block for n, lat in latents.items() if lat.basis is not None},
          # a refresh window serves payloads older than the latent: a resume must serve the same ones
          "payloads": {n: lat.cache_state() for n, lat in latents.items()}
          if max(getattr(a, "refresh", 1), getattr(a, "ggml_refresh", 1)) > 1 else {},
          "saved_at": time.time(), **(extra or {})}
    path = Path(path)
    side = {"step": step, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": getattr(a, "stage", 1),
            "branch": getattr(a, "branch", ""), **{k: v for k, v in (extra or {}).items() if isinstance(v, str | int)}}

    def write(sd=sd):
        atomic_torch_save(sd, path)  # per-process temp name: two writers can never rename each other's file
        atomic_json(path.with_suffix(".json"), side)  # the sidecar lands after the file it describes

    if writer is None:
        write()
        return
    t = time.time()
    sd = _host_copy(sd)  # the training goes on mutating the live tensors: the write owns this copy
    say(f"CKPT_HOST_COPY step {step} -> {path.name} in {time.time() - t:.1f}s; disk write in the background")
    writer.save(lambda: write(sd), f"step {step} {path.name}")


def seed_latents(src: str, latents, say, layout: dict | None = None) -> str:
    """Start latents from a K-FAC rounding instead of W0 (bm-892; dense / attention stems bm-903).

    ``src`` holds ``omk_qad.kfac_round --save-latents`` files: ``layer_NN.pt`` (routed gate_up, ``latent`` = W_adj
    [E, R, C] fp16 in GGUF order, which for Gemma-4 experts is the HF order) and ``layer_NN.<stem>.pt`` for every other
    rounded stem ([1, R, C], GGUF order), mapped back through the layout target ``blk.NN.<stem>.weight`` (rows /
    colperm of a ``direct`` mapping; a merged or unsupported target is refused). Every layer of a seeded stem must have
    a file and a seeded parameter must be covered entirely -- a partial seed would be a silent mix of two roundings.
    """
    import re

    files = sorted(Path(src).glob("layer_*.pt"))
    by_layer = {}
    for n in latents:
        m = re.search(r"\.layers\.(\d+)\.[^.]*experts[^.]*\.gate_up_proj$", n)
        if m:
            by_layer[int(m.group(1))] = n
    if not files:
        raise SystemExit(f"SEED_FAIL {src}: no layer_NN.pt")
    seen, mx, qt = set(), 0.0, set()
    stems = collections.defaultdict(set)  # stem -> layers seeded
    cover = {}  # dense param -> rows written
    full_w = {}
    full_f = {}  # folded (ternary) seeds, written straight into the latent: no fp16 round trip through the model basis
    for f in files:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        j, w, stem = int(ck["layer"]), ck["latent"], ck.get("stem", "ffn_gate_up_exps")
        qt.add(f"{ck.get('qtype')}/{ck.get('method')}")
        if stem == "ffn_gate_up_exps":
            n = by_layer.get(j)
            if n is None:
                raise SystemExit(f"SEED_FAIL {f.name}: layer {j} stem {stem} has no gate_up latent here")
            lat = latents[n]
            if tuple(w.shape) != lat.shape or lat.basis is not None:
                raise SystemExit(f"SEED_FAIL {f.name}: {tuple(w.shape)} vs latent {lat.shape} "
                                 f"(folded: {lat.basis is not None})")
            mx = max(mx, (w.float() - lat.param.data.float().cpu()).abs().max().item())
            lat.set_model_weight(w)
            seen.add(j)
            del w, ck
            continue
        if layout is None:
            raise SystemExit(f"SEED_FAIL {f.name}: stem {stem} needs the layout to map GGUF -> HF")
        g = f"blk.{j}.{stem}.weight"
        t = layout["targets"].get(g)
        if t is None or t["mapping"] != "direct" or t["src"] not in latents:
            raise SystemExit(f"SEED_FAIL {f.name}: {g} is not a direct-mapped latent "
                             f"({None if t is None else t['mapping']})")
        p, lat = t["src"], latents[t["src"]]
        x = w.float().reshape(-1, w.shape[-1])
        if ck.get("basis") == "folded":  # bm-926 v2: a ternary K-FAC rounding, already in the latent's own basis
            from .ternary import sign_basis_tag

            if lat.basis is None or ck.get("block") != lat.basis.block or ck.get("sign_tag") != sign_basis_tag():
                raise SystemExit(f"SEED_FAIL {f.name}: folded seed (block {ck.get('block')}, signs "
                                 f"{ck.get('sign_tag')}) for {p} (block {getattr(lat.basis, 'block', None)}, signs "
                                 f"{sign_basis_tag()})")
            if p not in full_f:
                full_f[p] = lat.param.data.float().cpu().reshape(-1, x.shape[1]).clone()
                cover[p] = torch.zeros(full_f[p].shape[0], dtype=torch.bool)
            rows = t["rows"].long()
            if x.shape[0] != rows.numel():
                raise SystemExit(f"SEED_FAIL {f.name}: {x.shape[0]} rows vs layout {rows.numel()} ({g})")
            mx = max(mx, (x - full_f[p][rows]).abs().max().item())
            full_f[p][rows] = x  # GGUF column order = the folded latent's order (no permutation to undo)
            cover[p][rows] = True
            stems[stem].add(j)
            del w, ck
            continue
        if lat.basis is not None:
            raise SystemExit(f"SEED_FAIL {f.name}: a model-basis seed for the ternary latent {p} (re-round it with "
                             "--ternary-layout so it is saved folded)")
        if p not in full_w:
            full_w[p] = lat.model_weight().cpu().reshape(-1, x.shape[1]).clone()
            cover[p] = torch.zeros(full_w[p].shape[0], dtype=torch.bool)
        rows = t["rows"].long()
        if x.shape[0] != rows.numel():
            raise SystemExit(f"SEED_FAIL {f.name}: {x.shape[0]} rows vs layout {rows.numel()} ({g})")
        if t["colperm"] is not None:  # GGUF columns = HF columns[colperm] -> back to the HF order
            x = x[:, torch.argsort(t["colperm"].long())]
        mx = max(mx, (x - full_w[p][rows]).abs().max().item())
        full_w[p][rows] = x
        cover[p][rows] = True
        stems[stem].add(j)
        del w, ck
    for p, wf in full_w.items():
        if not bool(cover[p].all()):
            raise SystemExit(f"SEED_FAIL {p}: seed covers {int(cover[p].sum())}/{cover[p].numel()} rows")
        latents[p].set_model_weight(wf.reshape(latents[p].shape))
    for p, wf in full_f.items():
        if not bool(cover[p].all()):
            raise SystemExit(f"SEED_FAIL {p}: seed covers {int(cover[p].sum())}/{cover[p].numel()} rows")
        lat = latents[p]
        lat.param.data.copy_(wf.reshape(lat.shape).to(lat.param.device, lat.param.dtype))
        lat.touch()
    if seen:
        missing = sorted(set(by_layer) - seen)
        if missing:
            raise SystemExit(f"SEED_FAIL {src}: routed layers without a seed file: {missing}")
    # MTP layers the seed does not cover start from W0: K-FAC factors are trunk-only, so the shipped tier's MTP block
    # is the plain imatrix encode of W0 -- exactly what an unseeded latent encodes to (bm-903 2026-11-30)
    w0 = set()
    for stem, js in stems.items():
        pat = re.compile(rf"blk\.(\d+)\.{re.escape(stem)}\.weight$")
        want = {int(m.group(1)) for g in layout["targets"] if (m := pat.match(g))}
        mtp = {j for j in want - js
               if layout.get("classes", {}).get(layout["targets"][f"blk.{j}.{stem}.weight"]["src"]) == "mtp"}
        if js != want - mtp:
            raise SystemExit(f"SEED_FAIL {src}: {stem} seeded for {len(js)} layers, the layout has {len(want)}"
                             + (f" ({len(mtp)} MTP)" if mtp else ""))
        w0 |= mtp
    what = (f"{src}: {len(seen)} gate_up latents + {len(full_w)} dense/attention latents "
            f"({', '.join(f'{k} x{len(v)}' for k, v in sorted(stems.items()))}; {len(full_f)} folded) "
            f"<- K-FAC {','.join(sorted(qt))} W_adj "
            f"(max|W_adj-W0| {mx:.4g})" + (f"; MTP layers {sorted(w0)} start from W0 (not K-FAC rounded)" if w0 else "")
            )
    say(f"SEED_LATENTS {what}")
    return what


def check_folded_basis(rec: dict, path) -> None:
    """A folded imatrix statistic is E[(H s x)^2]: valid only in the basis (signs) it was computed in (bm-905)."""
    from .ternary import sign_basis_tag

    want = sign_basis_tag()
    if rec.get("basis") != want:
        raise SystemExit(f"{path}: folded statistic computed in basis {rec.get('basis')!r}, this run folds with {want} "
                         "(recompute it under this layout, or point --imatrix at a dir without imatrix.folded.pt)")


CENSUS_KEEP_NONTERNARY = ("token_embd.weight",  # export-only embedding: PrismML folds it (inverse lookup); v6 Q2_K
                          "per_layer_token_embd.weight")  # Qwen4 n-gram table: --ple-table supplies it, never seeded


def ternary_census(index: dict, layout: dict, keep_nonternary=CENSUS_KEEP_NONTERNARY) -> dict:
    """Compare a ternary GGUF's tensors with a layout; SystemExit (SEED_FAIL) on any difference that seeding touches.

    Fatal: a layout ternary target absent from the file or not ternary there, a file ternary tensor the layout does not
    make ternary, any shape difference on a common tensor. Reported only: non-ternary type differences and non-ternary
    targets the file lacks (they keep the model's weights; the layout decides their type), and the ``keep_nonternary``
    tensors the file has ternary but the layout does not (by name only: the embedding, which the trainer never
    seeds -- Bonsai-2 ships it ternary, the v6 layouts keep it a K-quant).
    """
    from .ternary import TYPES

    tcode = set(TYPES.values())
    tgt = layout["targets"]
    lay_t = {g for g, t in tgt.items() if t["type"] in TYPES}
    file_t = {g for g, i in index.items() if i["type"] in tcode}
    bad = []
    if lay_t - set(index):
        bad.append(f"layout ternary targets missing from the file: {sorted(lay_t - set(index))[:8]}")
    if (lay_t & set(index)) - file_t:
        bad.append(f"layout ternary targets not ternary in the file: {sorted((lay_t & set(index)) - file_t)[:8]}")
    kept = sorted((file_t - lay_t) & set(keep_nonternary))
    if file_t - lay_t - set(kept):
        bad.append(f"file ternary tensors the layout does not make ternary: {sorted(file_t - lay_t - set(kept))[:8]}")
    shapes = [g for g in set(tgt) & set(index) if list(reversed(index[g]["shape"])) != list(tgt[g]["shape"])]
    if shapes:
        bad.append(f"{len(shapes)} shape differences, e.g. "
                   + ", ".join(f"{g} file {list(reversed(index[g]['shape']))} layout {tgt[g]['shape']}"
                               for g in sorted(shapes)[:4]))
    if bad:
        raise SystemExit("SEED_FAIL census: " + "; ".join(bad))
    inv = {v: k for k, v in TYPES.items()}
    absent = sorted(set(tgt) - set(index))
    types = collections.Counter()
    for g in set(tgt) & set(index):
        if g not in lay_t and g not in kept and tgt[g]["type"] != "F32":  # kept: reported on its own line
            types[(tgt[g]["type"], inv.get(index[g]["type"], str(index[g]["type"])))] += 1
    ftypes = collections.Counter(inv[index[g]["type"]] for g in file_t - set(kept))
    return {"ternary": len(lay_t), "file_ternary_types": dict(ftypes),
            "file_ternary_kept_nonternary": {g: tgt[g]["type"] if g in tgt else "not in layout" for g in kept},
            "common": len(set(tgt) & set(index)), "layout_only": len(absent), "layout_only_eg": absent[:6],
            "file_only": len(set(index) - set(tgt)), "file_only_eg": sorted(set(index) - set(tgt))[:6],
            "nonternary_type_pairs": {f"{a}<-{b}": n for (a, b), n in sorted(types.items())}}


def hf_norm2(ck, name: str) -> float:
    """||W||^2 of a checkpoint parameter (the delta seed's relative size)."""
    return float(ck.get(name).double().square().sum())


PRISM_KV_HANDLED = {"version", "tied_output", "block_size", "transform", "axis", "sign_mode", "weight_names",
                    "inverse_weight_names", "sign_widths", "sign_values", "gdn_v_grouped"}


def prism_kv_census(kv: dict, layout: dict, keep_nonternary=CENSUS_KEEP_NONTERNARY) -> dict:
    """Every ``prism.hadamard.*`` key of a PrismML file against what our export writes for ``layout``.

    Fatal (SEED_FAIL): a key this exporter does not handle (a future runtime flag would be dropped silently -- the
    bm-905 ``gdn_v_grouped`` miss), another transform / axis / sign mode, a different block, a ``gdn_v_grouped`` the
    layout does not carry, weight_names != the layout's folded matmuls, tied_output / version / inverse names that
    differ (inverse names only for the ``keep_nonternary`` embedding: reported).
    """
    from .ternary import TYPES

    p = "prism.hadamard."
    k = {n[len(p):]: v for n, v in kv.items() if n.startswith(p)}
    bad = []
    unknown = sorted(set(k) - PRISM_KV_HANDLED)
    if unknown:
        bad.append(f"unhandled prism.hadamard keys {unknown}")
    for key, want in (("transform", "normalized-sylvester-walsh-hadamard"), ("axis", "input-last-dimension"),
                      ("sign_mode", "explicit")):
        if k.get(key, want) != want:
            bad.append(f"{key} {k.get(key)!r} != {want!r}")
    if int(k.get("block_size", -1)) != int(layout["hadamard_block"]):
        bad.append(f"block_size {k.get('block_size')} != {layout['hadamard_block']}")
    grouped = bool((layout.get("hadamard_signs") or {}).get("gdn_v_grouped"))
    if bool(k.get("gdn_v_grouped", False)) != grouped:
        bad.append(f"gdn_v_grouped file {bool(k.get('gdn_v_grouped', False))} != layout {grouped} "
                   "(rebuild the layout with this ternary attach-prism-signs)")
    tgt = layout["targets"]
    tern = {g for g, t in tgt.items() if t["type"] in TYPES}
    ours_w = sorted(g for g in tern if g != "token_embd.weight")
    ours_inv = ["token_embd.weight"] if "token_embd.weight" in tern else []
    tied = "token_embd.weight" in tern and "output.weight" not in tgt
    if sorted(k.get("weight_names", [])) != ours_w:
        bad.append(f"weight_names differ: file-only {sorted(set(k.get('weight_names', [])) - set(ours_w))[:4]}, "
                   f"layout-only {sorted(set(ours_w) - set(k.get('weight_names', [])))[:4]}")
    if bool(k.get("tied_output", False)) != tied or int(k.get("version", 1)) != (2 if tied else 1):
        bad.append(f"tied_output/version file {k.get('tied_output')}/{k.get('version')} != ours "
                   f"{tied}/{2 if tied else 1}")
    inv_f = sorted(k.get("inverse_weight_names", []))
    kept = sorted(set(inv_f) - set(ours_inv))
    if set(kept) - set(keep_nonternary) or set(ours_inv) - set(inv_f):
        bad.append(f"inverse_weight_names file {inv_f} != ours {ours_inv}")
    if bad:
        raise SystemExit("SEED_FAIL prism KV census: " + "; ".join(bad))
    return {"keys": sorted(k), "gdn_v_grouped": grouped, "inverse_kept_nonternary": kept}


@torch.no_grad()
def seed_from_ternary_gguf(src: str, latents, say, layout: dict, method: str = "top:86",
                           chunk_rows: int = 16384, delta_model: str | None = None, delta_base: str | None = None,
                           delta_alpha: float = 0.0) -> str:
    """Start every ternary latent at a PrismML file's encoding (bm-905: step-0 student = Ternary-Bonsai-2).

    The latent of a ternary weight lives in the folded basis, GGUF column order; the file stores exactly that basis
    (trits x d per 128-group), so the latent rows are written directly: latent[rows] = trits * d (no fold / unfold, so
    zeros stay exact zeros and the fp16 latent holds the encoding bit for bit). Requires the layout to carry the file's
    sign table (installed: the served weight is unfold(latent) with these signs), the same Hadamard block, a passing
    census and direct mappings covering every row. Non-ternary latents and fp parameters keep the model's weights.
    Also measures what the first re-ternarization (``method``, unweighted) changes: the fraction of 128-groups whose
    trits or scale differ from the file.

    Delta seed (``delta_base`` + ``delta_alpha`` != 0, bm-905): every ternary latent becomes trits x d + alpha *
    fold((W_model - W_base)[:, fold order]) (omk_qad.delta_seed), both checkpoints read by the same mapping; the
    re-ternarization measurement is then the share of groups the delta moves off the pure file encoding.
    """
    from .ternary import (
        TYPES,
        decode,
        fold_colperm,
        gguf_kv,
        gguf_raw_rows,
        gguf_tensor_index,
        read_prism_signs,
        sign_basis_tag,
        table_tag,
        ternarize,
        unpack,
    )

    hs = layout.get("hadamard_signs")
    if hs is None:
        raise SystemExit(f"SEED_FAIL {src}: the layout carries no hadamard_signs (attach the file's sign table first)")
    block, table = read_prism_signs(src)
    tag = table_tag(table)
    if tag != hs["tag"] or tag != sign_basis_tag():
        raise SystemExit(f"SEED_FAIL {src}: file signs {tag}, layout {hs['tag']}, installed {sign_basis_tag()}")
    if block != int(layout["hadamard_block"]):
        raise SystemExit(f"SEED_FAIL {src}: prism block {block} != layout hadamard_block {layout['hadamard_block']}")
    index, _ = gguf_tensor_index(Path(src))
    census = ternary_census(index, layout)
    census["prism_kv"] = prism_kv_census(gguf_kv(Path(src), prefix="prism.hadamard."), layout)
    say(f"SEED_CENSUS {src}: {json.dumps(census)}")
    inv = {v: k for k, v in TYPES.items()}
    by_src = collections.defaultdict(list)
    for g, t in layout["targets"].items():
        if t["type"] not in TYPES:
            continue
        if t["mapping"] != "direct" or t["src"] not in latents:
            raise SystemExit(f"SEED_FAIL {src}: {g} is not a direct-mapped latent ({t['mapping']})")
        by_src[t["src"]].append(g)
    groups = changed = over = d0 = 0
    mx = 0.0
    dmodel = dbase = None
    if delta_base and delta_alpha:
        from .delta_seed import HFCheckpoint, folded_delta

        dmodel, dbase = HFCheckpoint(delta_model), HFCheckpoint(delta_base)
        say(f"SEED_DELTA alpha {delta_alpha}: fold(W {delta_model} - W {delta_base}) added to every ternary latent")
    dn = dw = 0.0
    for p, gs in sorted(by_src.items()):
        lat = latents[p]
        if lat.basis is None:
            raise SystemExit(f"SEED_FAIL {src}: {p} is a ternary target but its latent is not folded")
        if lat.basis.block != block or not torch.equal(lat.basis.signs.cpu(), table[lat.cols]):
            raise SystemExit(f"SEED_FAIL {src}: {p} latent basis is not the file's (block {lat.basis.block})")
        view = lat.param.data.view(lat.rows, lat.cols)
        cover = torch.zeros(lat.rows, dtype=torch.bool)
        df = None
        if dmodel is not None:
            df = folded_delta(dmodel, dbase, p, layout["params"][p], lat.basis, lat.colperm)
            dn += float(df.double().square().sum())
            dw += float(hf_norm2(dmodel, p))
        for g in gs:
            t, info = layout["targets"][g], index[g]
            fmt, n = inv[info["type"]], info["shape"][0]
            want = fold_colperm(layout, g)  # the folded column order (GGUF colperm, grouped for a gdn ssm_out)
            have = lat.colperm
            same = (want is None and have is None) or (
                want is not None and have is not None and torch.equal(want.long().cpu(), have.long().cpu()))
            if n != lat.cols or not same:
                raise SystemExit(f"SEED_FAIL {src}: {g} columns ({n}, colperm) differ from latent {p}")
            rows = t["rows"].long()
            raw = gguf_raw_rows(Path(src), info, fmt)
            if raw.shape[0] != rows.numel():
                raise SystemExit(f"SEED_FAIL {src}: {g} {raw.shape[0]} rows vs layout {rows.numel()}")
            for i in range(0, rows.numel(), chunk_rows):
                tr, d = unpack(fmt, raw[i:i + chunk_rows], n)
                if bool((tr.abs() > 1).any()):
                    raise SystemExit(f"SEED_FAIL {src}: {g} holds PQ2_0 code 3 (+2), not ternary")
                y = decode(tr, d)
                r = rows[i:i + chunk_rows]
                if df is not None:
                    y = y + delta_alpha * df[r]
                view[r.to(view.device)] = y.to(view.device, view.dtype)
                back = view[r.to(view.device)].float().cpu()
                if df is None:
                    mx = max(mx, (back - y).abs().max().item())
                cover[r] = True
                t2, d2 = ternarize(back, method)
                nb = n // 128
                diff = (t2 != tr).reshape(-1, nb, 128).any(-1) | (d2 != d)
                groups += diff.numel()
                changed += int(diff.sum())
                over += int(((tr != 0).reshape(-1, nb, 128).sum(-1) > int(method.split(":")[1])).sum()) \
                    if method.startswith("top:") else 0
                d0 += int((d == 0).sum())
        if not bool(cover.all()):
            raise SystemExit(f"SEED_FAIL {src}: {p} covered {int(cover.sum())}/{lat.rows} rows")
        lat.touch()
    if mx > 0:
        raise SystemExit(f"SEED_FAIL {src}: the {lat.param.dtype} latent does not hold trits x d exactly "
                         f"(max err {mx:.3g}); use --latent-dtype fp16 or fp32")
    what = (f"{src}: {len(by_src)} ternary latents <- trits x d ({sum(len(v) for v in by_src.values())} tensors, "
            f"signs {tag}, block {block}); re-ternarize {method}: {changed}/{groups} groups change "
            f"({100 * changed / max(groups, 1):.4f} %), {over} groups ({100 * over / max(groups, 1):.3f} %) hold more "
            f"nonzeros than K (ties kept), {d0} zero-scale groups; non-ternary latents + fp params = model weights"
            + (f"; DELTA alpha {delta_alpha} (||delta||/||W|| {(dn / dw) ** 0.5:.4g}, base {delta_base}): "
               f"the changes above are vs the pure file encoding" if dmodel is not None else ""))
    say(f"SEED_TERNARY_GGUF {what}")
    return what


@torch.no_grad()

def _gguf_q4_0(path, info):
    """Dequantized Q4_0 tensor as float32, numpy order (reversed ne).

    18-byte blocks: fp16 d + 16 bytes of nibbles; low nibbles = elements 0-15, high = 16-31, value (q - 8) * d.
    """
    import numpy as np

    n = int(np.prod(info["shape"], dtype=np.int64))
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=info["offset"], shape=(n // 32 * 18,)).reshape(-1, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    q = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.float32) - 8.0
    return torch.from_numpy((q * d).reshape(list(reversed(info["shape"]))))


MTP_NORMS = {"attn_norm.weight": "mtp.layers.0.input_layernorm.weight",
             "post_attention_norm.weight": "mtp.layers.0.post_attention_layernorm.weight",
             "attn_q_norm.weight": "mtp.layers.0.self_attn.q_norm.weight",
             "attn_k_norm.weight": "mtp.layers.0.self_attn.k_norm.weight",
             "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
             "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
             "nextn.shared_head_norm.weight": "mtp.norm.weight"}


def seed_mtp_from_gguf(src: str, student, latents, layout: dict, say) -> str:
    """bm-905: the MTP (nextn) head of a PrismML ``-mtp`` file seeds the student's MTP head.

    Its Q4_0 matrices are dequantized into the MTP latents (the layout's direct mappings: rows / colperm), its F32
    norms (RMSNorm stored +1) into the fp params. PrismML's head is NOT Hadamard-rotated (absent from
    prism.hadamard.weight_names): a rotated one is refused.
    """
    from .delta_seed import fp_exact_seed, fp_to_hf, gguf_float
    from .ternary import gguf_kv, gguf_tensor_index

    index, _ = gguf_tensor_index(Path(src))
    rot = set(gguf_kv(Path(src), keys=("prism.hadamard.weight_names",)).get("prism.hadamard.weight_names", []))
    blk = sorted(g for g in index if g.startswith("blk.") and ".nextn." in g)
    if not blk:
        raise SystemExit(f"MTP_SEED_FAIL {src}: no nextn tensors")
    nb = blk[0].split(".")[1]
    names = sorted(g for g in index if g.startswith(f"blk.{nb}."))
    if rot & set(names):
        raise SystemExit(f"MTP_SEED_FAIL {src}: rotated MTP tensors {sorted(rot & set(names))[:4]}")
    params = dict(student.named_parameters())
    shift, n_lat, n_fp = {}, 0, 0
    for g in names:
        info, kind = index[g], ".".join(g.split(".")[2:])
        if info["type"] == 2:
            y = _gguf_q4_0(src, info)
        elif info["type"] in (0, 1, 30):
            y = gguf_float(src, info)
        else:
            raise SystemExit(f"MTP_SEED_FAIL {g}: type {info['type']} not handled")
        if kind in MTP_NORMS:
            e = {"gguf": g, "param": MTP_NORMS[kind], "fn": "+1", "rows": None, "colperm": None}
        else:
            t = layout["targets"].get(g)
            if t is None or t.get("cls") != "mtp" or t["mapping"] != "direct":
                raise SystemExit(f"MTP_SEED_FAIL {g}: layout target {t and t.get('mapping')}")
            e = {"gguf": g, "param": t["src"], "fn": "id", "rows": t["rows"], "colperm": t["colperm"]}
        lat, p = latents.get(e["param"]), params.get(e["param"])
        if lat is None and p is None:
            raise SystemExit(f"MTP_SEED_FAIL {g}: student has no parameter {e['param']}")
        cur = lat.model_weight() if lat is not None else p.data
        new = fp_to_hf(y, e, cur.cpu())
        if e["fn"] == "+1" and lat is None:  # bm-905: step 0 sees the file's norm exactly (1.0 + w on this device)
            dev = p.device if p.device.type == "cuda" else torch.device("cpu")
            new, _, _, still = fp_exact_seed("+1", new, fp_to_hf(y, {**e, "fn": "id"}, cur.cpu()), dev)
            if still and not p.requires_grad:
                raise SystemExit(f"SEED_EXACT_FAIL {g}: {still} frozen norm values: no float32 w with 1 + w == file")
            if still:  # a TRAINED MTP norm (--mtp train): step 0 starts at the nearest value, training moves it anyway
                say(f"SEED_MTP_NEAREST {g}: {still} values have no float32 w with 1 + w == file (trained param; "
                    "starts at the nearest)")
        shift[kind] = round(float((new - cur.float().cpu()).abs().max()), 5)
        if lat is not None:
            lat.set_model_weight(new)
            n_lat += 1
        else:
            p.data.copy_(new.to(p.device, p.dtype))
            n_fp += 1
    what = (f"{src}: MTP blk.{nb} {len(names)} tensors ({n_lat} latents, {n_fp} fp params) <- the file "
            f"(max |file - model| per kind: {json.dumps(shift, sort_keys=True)})")
    say(f"SEED_MTP_GGUF {what}")
    return what

def seed_fp_from_ternary_gguf(src: str, student, latents, layout: dict, say, exact: bool = True) -> str:
    """Seed every non-ternary tensor a PrismML file has (norms, ssm_a / dt / conv1d / norm, small_proj) from it.

    bm-905: the plain Bonsai seed put v6's (= stock Qwen3.8's) fp params next to Bonsai's trits, but PrismML retrained
    them. The converter's transforms are inverted exactly (omk_qad.delta_seed.fp_seed_plan / fp_to_hf: RMSNorm +1,
    ssm_a = -exp(A_log), layout rows / colperm), so a step-0 export writes Bonsai's F32 values back; a quantized
    small_proj (Q8_0 here, BF16 in the file) starts from the file's values. The embedding and MTP keep the model's.

    ``exact`` (training; owner 2026-12-12 "no byte off"): each fp param is nudged by ulps until the training
    forward's own value of it (``1 + w``, ``-exp(A_log)``, on the training GPU) equals the file's float32 bit for
    bit, then verified; any value still off refuses the run (SEED_EXACT_FAIL). The export path passes False: the
    checkpoint it loads next overwrites these values.
    """
    from .delta_seed import (
        FP_FORWARD,
        fp_exact_seed,
        fp_seed_plan,
        fp_to_hf,
        gguf_float,
        make_exp_exact,
    )
    from .ternary import gguf_tensor_index

    index, _ = gguf_tensor_index(Path(src))
    plan = fp_seed_plan(layout, index)
    params = dict(student.named_parameters())
    by_lat = {lat.param.data_ptr(): n for n, lat in latents.items()}
    shift = collections.defaultdict(float)
    n_lat = n_fp = 0
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    exact_rows, nudge = [], collections.defaultdict(lambda: [0, 0])
    for e in plan:
        p = params.get(e["param"])
        lat = latents.get(e["param"])
        if p is None and lat is None:
            raise SystemExit(f"FP_SEED_FAIL {e['gguf']}: student has no parameter {e['param']}")
        cur = lat.model_weight() if lat is not None else p.data
        fileval = gguf_float(src, index[e["gguf"]])
        new = fp_to_hf(fileval, e, cur.cpu())
        if exact and lat is None and e["fn"] != "-exp":  # -exp: the exact value is carried (make_exp_exact below)
            target = fp_to_hf(fileval, {**e, "fn": "id"}, cur.cpu())
            new, nudged, ulps, still = fp_exact_seed(e["fn"], new, target, dev)
            if still:
                raise SystemExit(f"SEED_EXACT_FAIL {e['gguf']}: {still} values have no float32 {e['param']} whose "
                                 f"training-forward value ({e['fn']}) equals the file's")
            exact_rows.append((e, target))
            k2 = ".".join(e["gguf"].split(".")[2:]) if e["gguf"].startswith("blk.") else e["gguf"]
            nudge[k2][0] += nudged
            nudge[k2][1] = max(nudge[k2][1], ulps)
        kind = ".".join(e["gguf"].split(".")[2:]) if e["gguf"].startswith("blk.") else e["gguf"]
        shift[kind] = max(shift[kind], float((new - cur.float().cpu()).abs().max()))
        if lat is not None:
            lat.set_model_weight(new)
            n_lat += 1
        else:
            if p.data_ptr() in by_lat:
                raise SystemExit(f"FP_SEED_FAIL {e['param']}: a latent parameter reached the fp path")
            p.data.copy_(new.to(p.device, p.dtype))
            n_fp += 1
            if exact and e["fn"] == "-exp":
                target = fp_to_hf(fileval, {**e, "fn": "id"}, cur.cpu())
                if p.requires_grad:
                    raise SystemExit(f"SEED_EXACT_FAIL {e['param']} trains: an exact decay needs it frozen")
                make_exp_exact(p, target)
                exact_rows.append((e, target))
                nudge["ssm_a(exact exp carried)"][0] += target.numel()
    if exact:
        with torch.no_grad():
            bad = [e["gguf"] for e, t in exact_rows
                   if not torch.equal(FP_FORWARD[e["fn"]](params[e["param"]]).cpu(), t.float().cpu())]
        if bad:  # e.g. a parameter stored below float32: the copy rounded the exact value away
            raise SystemExit(f"SEED_EXACT_FAIL {len(bad)} params do not reproduce the file after the copy: {bad[:6]}")
        say(f"SEED_EXACT {len(exact_rows)} fp params: the training forward's value == the file's float32 bit for bit "
            f"on {dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}); nudged elements / max "
            f"ulps per kind: {json.dumps(dict(sorted(nudge.items())))}")
    what = (f"{src}: {len(plan)} non-ternary tensors ({n_fp} fp params, {n_lat} quantized latents) <- the file "
            f"(max |file - model| per kind: {json.dumps({k: round(v, 5) for k, v in sorted(shift.items())})}); "
            "embedding + MTP keep the model's")
    say(f"SEED_FP_GGUF {what}")
    return what


def verify_fp_exact(src: str, student, latents, layout: dict, say) -> None:
    """Refuse unless every frozen fp param seeded from ``src`` gives the training forward the file's exact float32.

    bm-905: ``1 + w`` / ``-exp(A_log)`` on the training GPU must equal the file bit for bit, e.g. after a resume
    restored them from a checkpoint; a checkpoint made before the exact seed refuses (SEED_EXACT_FAIL).
    """
    from .delta_seed import FP_FORWARD, fp_seed_plan, fp_to_hf, gguf_float
    from .ternary import gguf_tensor_index

    index, _ = gguf_tensor_index(Path(src))
    params = dict(student.named_parameters())
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    bad, n = [], 0
    for e in fp_seed_plan(layout, index):
        p = params.get(e["param"])
        if p is None or e["param"] in latents or p.requires_grad:
            continue
        t = fp_to_hf(gguf_float(src, index[e["gguf"]]), {**e, "fn": "id"}, p.data.cpu())
        n += 1
        with torch.no_grad():
            if not torch.equal(FP_FORWARD[e["fn"]](p).cpu(), t.float().cpu()):
                bad.append(e["gguf"])
    if bad:
        raise SystemExit(f"SEED_EXACT_FAIL {len(bad)}/{n} frozen fp params give the forward values off the file's "
                         f"(a checkpoint from before the exact seed?): {bad[:6]}")
    say(f"SEED_EXACT_VERIFIED {n} frozen fp params == {src} bit for bit in the training forward on {dev}")


def exact_fp_sources(src: str, student, latents, layout: dict, say, frozen: set | None = None,
                     max_ulps: int = 64) -> dict:
    """The float tensors to write with the seed file's exact values: {GGUF name: {"path", "info"}} (bm-905).

    A float parameter seeded from a PrismML file (``seed_fp_from_ternary_gguf``) that is still bit-identical to its
    seeded value was not changed by training, so its GGUF tensor is the file's, bit for bit; rebuilding it through
    the converter's transforms (``-exp(A_log)``, ``+1``) can lose the last bit. Changed (trained) parameters are
    exported from their values as usual.
    """
    from .delta_seed import fp_seed_plan, fp_to_hf, gguf_float
    from .ternary import gguf_tensor_index

    index, _ = gguf_tensor_index(Path(src))
    params = dict(student.named_parameters())
    out, changed = {}, []
    for e in fp_seed_plan(layout, index):
        if e["param"] in latents:  # a quantized latent: encoded, not a float tensor
            continue
        p = params[e["param"]]
        cur = p.data.detach().cpu()
        seed = fp_to_hf(gguf_float(src, index[e["gguf"]]), e, cur).to(cur.dtype)
        near = False
        if frozen is not None and e["param"] in frozen and cur.dtype == torch.float32 and seed.shape == cur.shape:
            # a frozen param seeded forward-exact (seed_fp_from_ternary_gguf exact=True) sits a few ulps from the
            # plain inverse; it never trained, so the file's bytes are its value in the engine
            d = (cur.view(torch.int32).long() - seed.view(torch.int32).long()).abs()
            near = bool((torch.sign(cur) == torch.sign(seed)).all()) and int(d.max()) <= max_ulps
        if torch.equal(seed, cur) or near:
            out[e["gguf"]] = {"path": src, "info": index[e["gguf"]]}
        else:
            changed.append(e["gguf"])
    say(f"EXPORT_FP_EXACT {len(out)} float tensors unchanged since the seed -> written with {src}'s exact values; "
        f"{len(changed)} changed by training -> from their values{': ' + ', '.join(changed[:8]) if changed else ''}")
    return out


def is_norm_param(name: str) -> bool:
    """An RMSNorm weight (input / post-attention / q / k / linear-attention / final norm)."""
    return name.endswith("norm.weight")


def freeze_plan(layout: dict, params: dict, train_classes, train_norms: bool, mtp_train: bool) -> tuple[dict, dict]:
    """Which parameters train under ``--train-classes`` (bm-905): ``params`` = {name: (numel, "latent"|"fp")}.

    A parameter trains iff its layout class is listed, or it is an RMSNorm weight and ``train_norms``, or its class
    is ``mtp`` and the MTP head trains (``--mtp train``). Unknown class names and parameters without a class refuse.
    Returns ({name: trainable}, census {class: {"train": [n, numel], "frozen": [n, numel]}}).
    """
    classes = layout["classes"]
    want = {c for c in train_classes if c}
    unknown = sorted(want - set(classes.values()))
    if unknown:
        raise SystemExit(f"--train-classes: unknown class {unknown} (this layout has {sorted(set(classes.values()))})")
    missing = sorted(n for n in params if n not in classes)
    if missing:
        raise SystemExit(f"FREEZE_FAIL {len(missing)} student parameters have no layout class, e.g. {missing[:4]}")
    trainable, census = {}, {}
    for n, (numel, _) in sorted(params.items()):
        c = classes[n]
        t = c in want or (train_norms and is_norm_param(n)) or (mtp_train and c == "mtp")
        trainable[n] = t
        row = census.setdefault(c, {"train": [0, 0], "frozen": [0, 0]})
        row["train" if t else "frozen"][0] += 1
        row["train" if t else "frozen"][1] += numel
    return trainable, census


def apply_freeze(a, layout: dict, student, latents: dict, fp_params: list, say) -> dict:
    """--train-classes: freeze every latent / fp parameter outside the trained classes (in place; fp_params filtered).

    Frozen latents serve without autograd and never update (their payloads are encoded once, the ternary storage is
    then kept on the CPU); frozen fp params get requires_grad False and no optimizer / clip-norm share.
    """
    named = dict(student.named_parameters())
    params = {n: (p.numel(), "latent" if n in latents else "fp") for n, p in named.items()}
    train_norms = getattr(a, "train_norms", "no") == "yes"
    trainable, census = freeze_plan(layout, params, a.train_classes.split(","), train_norms, a.mtp == "train")
    for n, p in named.items():
        if n in latents:
            if not trainable[n]:
                latents[n].freeze()
        else:
            p.requires_grad_(trainable[n])
    fp_params[:] = [p for p in fp_params if p.requires_grad]
    tot = [sum(v["train"][1] for v in census.values()), sum(v["frozen"][1] for v in census.values())]
    say("TRAINABLE " + json.dumps({"train_classes": a.train_classes, "train_norms": train_norms,
                                   "mtp": a.mtp, "trainable_params": tot[0], "frozen_params": tot[1],
                                   "by_class": census}))
    return trainable


def gain_offsets(model, params: list) -> list[float]:
    """Per parameter: 1.0 when its module scales by ``1 + weight`` (Qwen4 / Gemma RMSNorm, weights init 0), else 0.

    For ``--fp-lr-scale rms``: such a norm's gain is 1 + w, its relative step must be taken against rms(1 + w).
    Decided from the module's own forward source, so a norm class with ``* self.weight`` keeps 0.
    """
    import inspect

    owner = {id(p): m for m in model.modules() for p in m.parameters(recurse=False)}
    memo: dict = {}
    out = []
    for p in params:
        m = owner.get(id(p))
        cls = type(m)
        if cls not in memo:
            try:
                src = inspect.getsource(cls.forward)
            except (OSError, TypeError):
                src = ""
            memo[cls] = 1.0 if ("1.0 + self.weight" in src or "1 + self.weight" in src) else 0.0
        out.append(memo[cls] if m is not None and getattr(m, "weight", None) is p else 0.0)
    return out


def parse_lr_by_type(spec: str) -> dict:
    """``--lr-by-type Q6_K=0.1,Q8_0=0.03,F32=0.1``: {GGUF type: multiplier of --lr} ({} = every latent at --lr)."""
    out = {}
    for part in (q.strip() for q in (spec or "").split(",")):
        if not part:
            continue
        ty, _, v = part.partition("=")
        if not v or float(v) <= 0:
            raise SystemExit(f"--lr-by-type {spec!r}: TYPE=MULT with MULT > 0 (bad part {part!r})")
        out[ty.strip()] = float(v)
    return out


def apply_lr_by_type(a, layout: dict, latents: dict, say) -> dict:
    """--lr-by-type (bm-935, owner 2026-12-29 "make a test for the learning rates, they can't be the same for all").

    Every latent steps at ``--lr`` x the multiplier of its GGUF export type (the format it trains in): a ternary
    expert needs a step of about its own scale to change a level, a Q6_K / Q8_0 weight 16-64x less (arms R and A of
    stage C: attention / router at the experts' rate made the model WORSE). A latent of several GGUF tensors takes the
    smallest multiplier of its types; a type not listed keeps 1. fp (1-D / small) parameters are not latents: they
    step at --fp-lr. Returns the census {type: [latents, numel, multiplier]} (trainable latents only).
    """
    mult = parse_lr_by_type(getattr(a, "lr_by_type", ""))
    by_param, targets = layout.get("by_param", {}), layout.get("targets", {})
    census, seen = {}, set()
    for n, lat in latents.items():
        types = {targets[g]["type"] for g in by_param.get(n, []) if g in targets}
        if not types:
            # not direct-mapped: the MTP head's fc_embedding / fc_hidden are halves of the F16 GGUF nextn.eh_proj (no
            # by_param entry). Served unquantized (no segments) = a float export: they take the F16 multiplier.
            if lat.segments:
                raise SystemExit(f"--lr-by-type: {n} has quantized segments but no GGUF type in the layout")
            types = {"F16"}
        seen |= types
        lat.lr_scale = min(mult.get(t, 1.0) for t in types)
        if not lat.frozen:
            key = "+".join(sorted(types))
            row = census.setdefault(key, [0, 0, lat.lr_scale])
            row[0] += 1
            row[1] += lat.param.numel()
            row[2] = min(row[2], lat.lr_scale)
    unused = sorted(set(mult) - seen)
    if unused:
        raise SystemExit(f"--lr-by-type names types no latent has: {unused} (this layout has {sorted(seen)})")
    if mult:
        say("LR_BY_TYPE " + json.dumps({k: {"latents": v[0], "params": v[1], "mult": v[2], "peak_lr": a.lr * v[2]}
                                         for k, v in sorted(census.items())}))
    return census


HEAVY_STATE = ("latents", "payloads", "fp", "adafactor", "adamw")  # checkpoint entries load_state restores in place


def _owned(x):
    """A copy of a (small) checkpoint entry that shares no memory with the file it was loaded from."""
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _owned(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_owned(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_owned(v) for v in x)
    return x


def keep_init_snapshot(a, layout: dict, latents: dict, student, say) -> dict:
    """--keep-init-classes: copy (CPU) this student's initial values of those classes before a stage-2 load.

    bm-926 (owner 2026-12-22 08:18 CET): score a trained checkpoint with some classes (attention, linear_attn) put
    back to their untrained start, to measure what training those classes did. Returns {name: (kind, tensor)}.
    """
    want = {c for c in (getattr(a, "keep_init_classes", "") or "").split(",") if c}
    if not want:
        return {}
    classes = layout["classes"]
    unknown = sorted(want - set(classes.values()))
    if unknown:
        raise SystemExit(f"--keep-init-classes: unknown class {unknown}")
    out = {}
    for n, p in student.named_parameters():
        if classes.get(n) in want:
            src = latents[n].param.data if n in latents else p.data
            out[n] = ("latent" if n in latents else "fp", src.detach().to("cpu", copy=True))
    say(f"KEEP_INIT snapshot {len(out)} tensors of {sorted(want)} "
        f"({sum(t.numel() for _, t in out.values()) / 1e9:.3f}B values) before the stage-2 load")
    return out


def keep_init_restore(keep: dict, latents: dict, student, say) -> None:
    """Put the :func:`keep_init_snapshot` values back after the load (latents re-encode on their next use)."""
    if not keep:
        return
    named = dict(student.named_parameters())
    for n, (kind, t) in keep.items():
        if kind == "latent":
            latents[n].param.data.copy_(t)
            latents[n].touch()
        else:
            named[n].data.copy_(t)
    say(f"KEEP_INIT restored {len(keep)} tensors to their untrained start")


def load_state(path: str, latents, student, opt, ctl=None, weights_only: bool = False, device: str | None = None,
               mmap: bool = False) -> dict:
    """Restore a checkpoint written by :func:`save_state`; ``weights_only`` keeps optimizer/RNG/step fresh.

    ``device``: where the CUDA RNG goes (a data-parallel rank's own device). ``mmap``: every rank of a data-parallel
    run reads the same file, the page cache holds it once.

    Returns the checkpoint's small entries (step, args, results, guard ...) as copies of their own, WITHOUT the
    ``HEAVY_STATE`` ones, so nothing the caller keeps references the file: a resume used to keep the whole loaded dict
    for the rest of the run, and with ``mmap`` every tensor in it pinned the mapping of ``last.pt``. The next save
    replaced that file, but its 63 GB stayed allocated until the workers exited (2026-12-16: /mnt/sdc one checkpoint
    short for hours; also the v6 ternary runs).
    """
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
    if set(ck["latents"]) != set(latents):
        raise SystemExit(f"{path}: latent set differs from this student's")
    changed = {n: ck["latents"][n].dtype for n, lat in latents.items() if ck["latents"][n].dtype != lat.param.dtype}
    if changed and not weights_only:  # the rounding of every later step would differ from the steps already taken
        n, was = next(iter(changed.items()))
        raise SystemExit(f"{path}: {len(changed)} latents stored as {was}, this run stores "
                         f"{latents[n].param.dtype} ({n})")
    was = ck.get("folded", {})  # latents stored in the ternary (Hadamard-folded) basis, with their block
    for n, lat in latents.items():
        now = lat.basis is not None
        if (n in was) == now and (not now or was[n] == lat.basis.block):
            lat.param.data.copy_(ck["latents"][n])
            lat.touch()
            if not weights_only and n in ck.get("payloads", {}):
                lat.load_cache(ck["payloads"][n])
        elif now and n not in was and weights_only:  # e.g. a stage-2 ternary branch from a model-basis stage 1
            lat.set_model_weight(ck["latents"][n])
        else:
            raise SystemExit(f"{path}: {n} is stored {'folded' if n in was else 'in the model basis'} but this "
                             f"student holds it {'folded' if now else 'in the model basis'}"
                             f"{'' if weights_only else ' (a resume must use the same layout)'}")
    named = dict(student.named_parameters())
    for n, v in ck["fp"].items():
        named[n].data.copy_(v)
    if not weights_only:
        load_adafactor_state(latents, ck["adafactor"])
        if opt is not None and ck.get("adamw"):
            # a copy: Optimizer.load_state_dict keeps every parameter's `step` tensor as given (and any tensor already
            # on the parameter's device), which would pin a mapped checkpoint for the rest of the run
            opt.load_state_dict(_owned(ck["adamw"]))
        if ck.get("rng"):
            _set_rng_state(ck["rng"], device, ck.get("args", {}).get("device"))
        if ctl is not None and ck.get("stats"):
            ctl.stats.update(ck["stats"])
    say(f"loaded {path} (step {ck['step']}{', weights only' if weights_only else ''})")
    light = {k: _owned(v) for k, v in ck.items() if k not in HEAVY_STATE}
    del ck
    gc.collect()  # the mapped storages die here, not at some later collection
    return light


def protect_plan(spec: str, latents, layout: dict) -> dict[str, str]:
    """``--protect CLS[=teacher],...`` -> {latent name: "latent" | "teacher"} for every latent of a named layout class.

    A weight whose targets span a named and an unnamed class is refused: it is served whole or not at all.
    """
    want = {}
    for item in filter(None, (x.strip() for x in spec.split(","))):
        cls, _, src = item.partition("=")
        if src not in ("", "latent", "teacher"):
            raise SystemExit(f"--protect {item}: the source is `latent` (default) or `teacher`")
        want[cls] = src or "latent"
    known = {t["cls"] for t in layout["targets"].values() if t["cls"]}
    if set(want) - known:
        raise SystemExit(f"--protect: no layout class {sorted(set(want) - known)} (classes: {sorted(known)})")
    plan = {}
    for n in latents:
        cs = {layout["targets"][g]["cls"] for g in layout["by_param"].get(n, [])}
        hit = cs & set(want)
        if hit and len(cs) != 1:
            raise SystemExit(f"--protect: {n} holds targets of {sorted(cs)}, protected only in part")
        if hit:
            plan[n] = want[hit.pop()]
    return plan


def protect_export_layout(a, plan: dict, teacher: dict, latents, layout: dict) -> dict:
    """``--phase export --protect``: a mixed GGUF, the protected classes written at ``--protect-types`` (bm-926).

    The trained student keeps its own types everywhere else (e.g. ternary routed experts); a protected latent is
    written from the weight it is served with (the teacher's, ``=teacher``, or its own unfolded latent) at a plain
    GGUF type, encoded with the run's imatrix like any non-ternary target, and leaves the ``prism.hadamard`` list.
    Owner 2026-12-17 "mixed ternary GGUF as in variant D": ternary experts, the always-on tensors from the BF16 model
    at Q6_K / Q8_0. Returns the retyped copy of ``layout``; the checkpoint was loaded with the original.
    """
    default, types = "Q6_K", {}
    for item in filter(None, (x.strip() for x in getattr(a, "protect_types", "").split(","))):
        cls, eq, ty = item.partition("=")
        if eq:
            types[cls] = ty.upper()
        else:
            default = cls.upper()
    from .layout import FLOAT_TYPES, TERNARY_TYPES

    out = copy.deepcopy(layout)
    by_cls: dict = collections.Counter()
    for n, src in plan.items():
        latents[n].protect = teacher[n] if src == "teacher" else True
        latents[n]._protected = None
        for g in layout["by_param"][n]:
            t = out["targets"][g]
            ty = types.get(t["cls"], default)
            if ty in TERNARY_TYPES or ty in FLOAT_TYPES:
                raise SystemExit(f"--protect-types {t['cls']}={ty}: a protected class takes a block type (Q6_K, ...)")
            by_cls[f"{t['cls']}={src}:{ty}"] += math.prod(t["shape"])
            t["type"] = ty
    say(f"EXPORT_PROTECT {dict(sorted(by_cls.items()))} (weights per class=source:type)")
    return out


def small_float_layout(ty: str, latents, layout: dict, keep: str = "") -> dict:
    """``--small-float BF16|F32``: the export's Q8_0 non-ternary tensors written as float (opencoti 57.127, #2977).

    Every latent whose targets are all Q8_0 (the hyper-connection mixers, linear-attention a / b, the n-gram key /
    value projections) is written from its served weight -- the Q8_0 value it was trained and is evaluated with --
    at ``ty`` instead of Q8_0 (F32: the same values exactly; BF16: rounded to bf16), and the n-gram conv1d (planned
    F16) at ``ty`` too. The ternary tensors are untouched, so a runtime run on this file differs from the plain export
    only in how those small matmuls execute. Returns the retyped copy of ``layout``.
    """
    from .layout import FLOAT_TYPES

    ty = ty.upper()
    if ty not in ("BF16", "F32"):
        raise SystemExit(f"--small-float {ty}: BF16 or F32")
    out = copy.deepcopy(layout)
    n_lat = n_par = n_keep = 0
    keep_re = re.compile(keep) if keep else None  # --small-float-keep: these stay Q8_0 (bm-926)
    for n, lat in latents.items():
        gs = layout["by_param"].get(n, [])
        if not gs or any(layout["targets"][g]["type"] != "Q8_0" for g in gs):
            continue
        if keep_re is not None and keep_re.search(n):
            n_keep += 1
            continue
        w = lat.served(torch.float32).detach().to("cpu").clone()
        lat.protect, lat._protected = w, None
        for g in gs:
            out["targets"][g]["type"] = ty
        n_lat += 1
        n_par += w.numel()
    conv = [g for g, t in out["targets"].items() if "ple_conv1d" in g and t["type"] in FLOAT_TYPES]
    for g in conv:
        out["targets"][g]["type"] = ty
    say(f"EXPORT_SMALL_FLOAT {n_lat} Q8_0 latents ({n_par} weights, served values) + {len(conv)} n-gram conv1d -> {ty}"
        + (f"; {n_keep} Q8_0 latents kept at Q8_0 (--small-float-keep {keep!r})" if keep else ""))
    if keep and not n_keep:
        raise SystemExit(f"--small-float-keep {keep!r}: matched no Q8_0 latent")
    if not n_lat:
        raise SystemExit("--small-float: no Q8_0 latent in this layout")
    return out


def eval_due(step: int, a) -> bool:
    """Is ``step`` an eval step: every ``--eval-every`` up to the STEP of ``--eval-every-after STEP:N``, then every N.

    bm-926 run 9 (owner 2026-12-27 "every 200 the first 800, then every 600 steps"): one eval of 442 + 91 windows takes
    ~25 min, 36 of them at a fixed 200 would add ~15 h. 800:600 -> 200, 400, 600, 800, 1400, 2000, ... (+ the last).
    """
    spec = getattr(a, "eval_every_after", "") or ""
    if spec:
        at, n = (int(q) for q in spec.split(":"))
        if step > at:
            return (step - at) % n == 0
    return step % a.eval_every == 0


def eval_checkpoint(a, run: Path, latents, student, layout: dict, run_eval) -> dict:
    """``--eval-ckpt``: one eval of a checkpoint's weights, no training; with ``--protect`` a mixed layout of it.

    The latents of the protected classes are served at full precision instead of through their quantizer: as trained
    (the checkpoint's latent, unfolded) or as the teacher holds them (the weight of ``--model``, read off the freshly
    built student before the checkpoint is loaded). That is the reading of "this class at 6-8 bits, the rest as
    trained" before such a file is exported or such a layout is trained (bm-926, owner 2026-12-17: the plain GGUF
    tiers gained most from keeping the always-on tensors high).
    """
    plan = protect_plan(getattr(a, "protect", ""), latents, layout)
    teacher = {n: latents[n].model_weight().to(torch.bfloat16).cpu() for n, src in plan.items() if src == "teacher"}
    ck = load_state(a.eval_ckpt, latents, student, None, weights_only=True, mmap=True)
    by_cls: dict = collections.Counter()
    for n, src in plan.items():
        latents[n].protect = teacher[n] if src == "teacher" else True
        cls = layout["targets"][layout["by_param"][n][0]]["cls"]
        by_cls[f"{cls}={src}"] += latents[n].param.numel()
    total = sum(lat.param.numel() for lat in latents.values())
    say(f"PROTECT {len(plan)} of {len(latents)} latents served unquantized, {sum(by_cls.values())} of {total} "
        f"parameters: {json.dumps(dict(sorted(by_cls.items())))}")
    r = run_eval("ckpt")
    out = {"ckpt": str(a.eval_ckpt), "step": int(ck["step"]), "protect": getattr(a, "protect", ""),
           "protected_params": dict(by_cls), "latent_params": total, "ple_table": getattr(a, "ple_table", ""),
           "result": r}
    atomic_json(run / "eval_ckpt.json", out)
    say(f"EVAL_CKPT step {out['step']} protect [{out['protect']}] klk {r['klk']:.4f} top1 {r['top1']:.4f} "
        f"-> {run / 'eval_ckpt.json'}")
    return out


def prune_snapshots(run: Path, keep: int) -> list[Path]:
    """Delete all but the ``keep`` newest numbered ``ckpt_stepN.pt`` of ``run`` (0 = keep all); returns the deleted."""
    snaps = sorted(run.glob("ckpt_step*.pt"), key=lambda p: int(p.stem.removeprefix("ckpt_step")))
    old = snaps[:-keep] if keep > 0 else []
    for p in old:
        p.unlink()
    return old


STATE_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


# Settings that do not change what a run computes: they may differ between the segments of one run.
RUNTIME_ARGS = {"phase", "device", "stop_at", "skip_init_eval", "log_every", "eval_every", "eval_every_after",
                "save_every", "save_minutes", "snapshot_every",
                "background_save", "ternary_type", "export_device",
                "snapshot_keep", "wandb_project", "wandb_name", "wandb_entity", "no_wandb", "load", "allow_change",
                "llama_cpp", "teacher_gguf_bin", "teacher_ngl", "teacher_ubatch", "cache_bs", "gguf", "out_hf",
                "out_hf_dtype",
                "loss_chunk", "eval_set",  # an eval set only measures: a run may gain one on resume
                "source_window", "sft_eval",  # telemetry / measurement only
                "dp_check_every", "dp_timeout_min",  # data parallel: how often ranks are compared, collective timeout
                "state_device"}  # where the momentum lives: the same numbers either way


def _model_id(model: str) -> dict:
    """Identity of an HF model dir: config + weight index (or the single weight file)."""
    d, out = Path(model), {}
    for f in ("config.json", "model.safetensors.index.json", "model.safetensors"):
        if (d / f).exists():
            out[f] = file_id(d / f)
    return out or {"path": model}


def sft_files(a) -> list[str]:
    """``--sft-data`` files of a ``--loss ce`` run (refused with any other loss, or a ``ce`` run without them)."""
    files = [f for f in getattr(a, "sft_data", "").split(",") if f]
    if (a.loss == "ce") != bool(files):
        raise SystemExit("--loss ce trains on --sft-data (and --sft-data needs --loss ce)")
    if files and not all(f.endswith(".roles.jsonl") for f in files):
        raise SystemExit("--sft-data takes .roles.jsonl files (omk_qad.rollouts)")
    if files and a.ce_weight:
        raise SystemExit("--loss ce is the CE: --ce-weight would count it twice")
    if files and a.mtp == "train":
        raise SystemExit("--loss ce has no teacher targets for an MTP head: pass --mtp freeze")
    return files


def sft_weights(a, files: list[str]) -> dict:
    """--sft-weights name=w,... (sft7, bm-889 2026-11-07): loss weight of each training source (default 1).

    Names are the W&B source names (source_names); an unknown name is refused. The weight scales that row's CE
    for the gradient only: train/loss, train/src* and the divergence guard see the unweighted loss.
    """
    spec = getattr(a, "sft_weights", "") or ""
    if not spec:
        return {}
    names, out = source_names(files), {}
    for item in spec.split(","):
        k, _, v = item.partition("=")
        if k not in names:
            raise SystemExit(f"--sft-weights: {k!r} is not a --sft-data source ({names})")
        out[k] = float(v)
        if not out[k] > 0:
            raise SystemExit(f"--sft-weights: {k}={v} must be > 0")
    say(f"SFT_WEIGHTS {json.dumps(out)} (others 1.0)")
    return out


def sft_eval_files(a, train: list[str]) -> list[str]:
    """``--sft-eval`` files: a ``--loss ce`` run is measured on its own corpus's held-out rows, never the cache's.

    The cache's eval rows (and ``--eval-set`` role sets) are a distillation eval against the cache's teacher; on an
    SFT run they say nothing about the SFT (bm-889 sft1 reported them as its held-out for five hours).
    """
    files = [f for f in getattr(a, "sft_eval", "").split(",") if f]
    if train and not files:
        raise SystemExit("RUN_REFUSED --loss ce needs --sft-eval: the held-out .roles.jsonl of its own corpus (the "
                         "cache's eval rows measure distillation against the cache's teacher, not this SFT)")
    if files and not train:
        raise SystemExit("--sft-eval measures a --loss ce run (--sft-data)")
    if not all(f.endswith(".roles.jsonl") for f in files):
        raise SystemExit("--sft-eval takes .roles.jsonl files (omk_qad.rollouts)")
    same = {str(Path(f).resolve()) for f in files} & {str(Path(f).resolve()) for f in train}
    if same:
        raise SystemExit(f"--sft-eval rows are trained on (also in --sft-data): {sorted(same)}")
    return files


def train_identity(a) -> dict:
    """What a training run's outputs depend on: every non-runtime arg plus the content of its inputs."""
    ident = {k: v for k, v in sorted(vars(a).items()) if k not in RUNTIME_ARGS}
    if ident.get("data_order") == "cache":  # the only order before --data-order: older identities stay valid
        del ident["data_order"]
    if not ident.get("sft_data"):  # likewise every run before --sft-data
        ident.pop("sft_data", None)
    # likewise every run before --accum/--beta1 -- one process only: --dp N sums N rows per update (= --accum N), so a
    # one-process --accum 2 run resumed under --dp 2 --accum 1 keeps beta1 / state_dtype in its identity (bm-905)
    if ident.get("accum") == 1 and not ident.get("beta1") and ident.get("dp", 1) <= 1:
        for k in ("accum", "beta1", "state_dtype"):
            ident.pop(k, None)
    if ident.get("loop_weight") == 1.0:  # likewise every run before --loop-weight
        ident.pop("loop_weight", None)
    for k in ("eval_ckpt", "protect"):  # likewise every run before --eval-ckpt (a training run never sets them)
        if not ident.get(k):
            ident.pop(k, None)
    if ident.get("cache_epochs") == 1:  # likewise every run before --cache-epochs
        ident.pop("cache_epochs", None)
    if not ident.get("ternary_scale_only"):  # likewise every run before --ternary-scale-only
        ident.pop("ternary_scale_only", None)
    if ident.get("dp", 1) <= 1:  # one process: what every run before --dp was (a change of world size is refused)
        ident.pop("dp", None)
        ident.pop("dp_reduce_dtype", None)
    elif ident.get("dp_reduce_dtype") == "fp32":  # the default reduce: a 1-GPU resume then differs only by dp
        ident.pop("dp_reduce_dtype", None)
    ident["id_model"] = _model_id(a.model)
    cmeta = json.loads((Path(a.cache) / "cache.json").read_text())
    ident["id_cache"] = ({k: cmeta.get(k) for k in ("identity", "n_seq", "anchor_model")} if "identity" in cmeta
                         else file_id(Path(a.cache) / "cache.json"))  # what the targets ARE, not how it was launched
    for k in ("layout", "imatrix", "init_from"):
        v = getattr(a, k, "")
        if v and v not in ("none", "auto") and Path(v).exists():
            ident[f"id_{k}"] = file_id(v)
    if sft_files(a):
        ident["id_sft_data"] = {f: file_id(f) for f in sft_files(a)}
    return ident


def combined_imatrix(a, say) -> str:
    """``--imatrix-combine``: --imatrix (after auto) summed with the given imatrices, once per run directory.

    Written to ``<out>/imatrix.combined/`` (imatrix.pt + imatrix.gguf, the latter for llama-quantize / K-FAC);
    a later stage or resume reuses it only when every input is still the same file, and never overwrites it.
    """
    from .imatrix import combine
    from .runctl import file_id

    if a.mode == "bf16":
        raise SystemExit("--imatrix-combine: bf16 mode encodes nothing (no imatrix)")
    if a.imatrix == "none":
        raise SystemExit("--imatrix-combine needs a base imatrix (--imatrix PATH, or auto with <cache>/imatrix.pt)")
    inputs = [a.imatrix, *a.imatrix_combine]
    out = Path(a.out) / "imatrix.combined"
    pt = out / "imatrix.pt"
    if pt.exists():
        have = [s["file"] for s in torch.load(pt, map_location="cpu", weights_only=False)["combined_from"]]
        want = [file_id(x) for x in inputs]
        if have != want:
            raise SystemExit(f"{pt} was combined from other imatrices than {inputs}; move it away to recombine")
        say(f"IMATRIX_COMBINE reusing {pt} ({len(inputs)} inputs, same files)")
    else:
        layout = torch.load(a.layout, weights_only=False)
        from .ternary import install_layout_signs

        install_layout_signs(layout, say)
        lc = Path(getattr(a, "llama_cpp", None) or layout["llama_cpp"])
        combine([Path(x) for x in inputs], layout, out, lc, log=say)
    fold = Path(a.imatrix).with_name("imatrix.folded.pt")
    if fold.exists() and not (out / "imatrix.folded.pt").exists():  # ternary students: the rotated-basis statistic
        import shutil  # exists only for the torch-collected imatrix; a GGUF imatrix cannot provide it

        shutil.copyfile(fold, out / "imatrix.folded.pt")
        say(f"IMATRIX_COMBINE folded statistic (ternary students) is {fold}'s alone, not combined")
    return str(pt)


def check_resume_args(saved: dict, a, allow: dict, src: str) -> None:
    """Refuse to resume a checkpoint written with different run-critical args (legacy runs have no identity.json)."""
    cur = vars(a)
    diff = {k: (saved.get(k), cur.get(k)) for k in sorted(set(saved) | set(cur))
            if k not in RUNTIME_ARGS and not k.startswith("_") and saved.get(k) != cur.get(k) and k in saved}
    # "_"-prefixed keys are per-step scratch the loop keeps on the namespace (a._row_scale, bug-995), not settings
    bad = {k: v for k, v in diff.items() if k not in allow or (allow[k] is not None and str(v[1]) != allow[k])}
    if bad:
        raise SystemExit(f"RUN_REFUSED resume from {src}: written with different settings ("
                         + "; ".join(f"{k}: {x!r} -> {y!r}" for k, (x, y) in bad.items())
                         + f"). Relaunch with the original values, or pass --allow-change {' '.join(bad)}.")
    for k, (x, y) in diff.items():
        say(f"ALLOWED CHANGE on resume {k}: {x!r} -> {y!r}")


class Guard:
    """Divergence guard (bug-825): roll back to the last healthy state and cut the LR when the loss blows up.

    A loss spike shows up AFTER the updates that caused it, so skipping a step cannot repair it. The guard
    keeps a CPU snapshot of the whole training state (latents, Adafactor and AdamW state, fp params), taken
    every ``every`` healthy steps; ``patience`` consecutive steps with a non-finite loss or a loss above
    ``ratio`` x the EMA of healthy losses restore it and multiply the LR scale by ``cut``. More than ``max``
    rollbacks end the run. ``ratio`` 0 turns it off (no snapshot, no cost).
    """

    def __init__(self, a, latents, student, opt):
        """Read the --guard-* options; nothing is snapshotted until :meth:`take`."""
        self.ratio, self.patience, self.every = a.guard_ratio, a.guard_patience, a.guard_every
        self.cut, self.max = a.guard_cut, a.guard_max
        self.latents, self.opt = latents, opt
        self.fp = {n: p for n, p in student.named_parameters() if n not in latents and p.requires_grad}
        self.scale, self.ema, self.bad, self.rollbacks, self.healthy = 1.0, None, 0, 0, 0
        self.snap: dict | None = None

    @property
    def on(self) -> bool:
        """Whether the guard is enabled."""
        return self.ratio > 0

    def state(self) -> dict:
        """What a checkpoint keeps (the snapshot itself is not persisted: a resume snapshots the resumed state)."""
        return {"scale": self.scale, "ema": self.ema, "rollbacks": self.rollbacks, "healthy": self.healthy}

    def load(self, st: dict | None) -> None:
        """Inverse of :meth:`state`."""
        if st:
            self.scale, self.ema = st["scale"], st["ema"]
            self.rollbacks, self.healthy = st["rollbacks"], st["healthy"]

    @torch.no_grad()
    def take(self, step: int) -> None:
        """Snapshot the training state to CPU."""
        if not self.on:
            return
        self.snap = {"step": step,
                     "latents": {n: lat.param.data.to("cpu", copy=True) for n, lat in self.latents.items()},
                     "adafactor": {n: tuple(t.to("cpu", copy=True) for t in st)
                                   for n, st in adafactor_state(self.latents).items()},
                     "fp": {n: p.detach().to("cpu", copy=True) for n, p in self.fp.items()},
                     "adamw": copy.deepcopy(self.opt.state_dict()) if self.opt is not None else None}

    @torch.no_grad()
    def _restore(self) -> None:
        s = self.snap
        assert s is not None
        for n, lat in self.latents.items():
            lat.param.data.copy_(s["latents"][n])
            lat.touch()
        load_adafactor_state(self.latents, s["adafactor"])
        for n, p in self.fp.items():
            p.data.copy_(s["fp"][n])
            p.grad = None
        if self.opt is not None:
            self.opt.load_state_dict(copy.deepcopy(s["adamw"]))

    def observe(self, step: int, loss: float) -> bool:
        """Account one step's loss; True when it rolled the state back (the caller then skips this step's saves)."""
        if not self.on:
            return False
        if not math.isfinite(loss) or (self.ema is not None and self.healthy >= self.every
                                       and loss > self.ratio * self.ema):
            self.bad += 1
            say(f"GUARD step {step}: loss {loss:.5f} > {self.ratio} x ema {self.ema:.5f} ({self.bad}/{self.patience})")
            if self.bad < self.patience:
                return False
            if self.snap is None or self.rollbacks >= self.max:
                raise SystemExit(f"GUARD_FAIL step {step}: diverged after {self.rollbacks} rollbacks "
                                 f"(LR scale {self.scale:g})")
            self._restore()
            self.rollbacks += 1
            self.scale *= self.cut
            self.bad = 0
            say(f"GUARD_ROLLBACK step {step} -> state of step {self.snap['step']}, LR scale {self.scale:g} "
                f"(rollback {self.rollbacks}/{self.max})")
            return True
        self.bad = 0
        self.ema = loss if self.ema is None else 0.9 * self.ema + 0.1 * loss
        self.healthy += 1
        if step % self.every == 0:
            self.take(step)
        return False


def same_model(p: str, q: str) -> bool:
    """Whether two model dirs are the same checkpoint (same path, or identical config + weight index)."""
    a, b = Path(p).resolve(), Path(q).resolve()
    if a == b:
        return True

    def sig(d: Path) -> tuple:
        files = [d / "config.json", d / "model.safetensors.index.json"]
        return tuple(f.read_bytes() if f.exists() else b"" for f in files)

    return sig(a) == sig(b) and (a / "model.safetensors.index.json").exists()


_CLI: dict = {}  # main() records argv + parser: a snapshot request carries the export command of THIS run
# train-only options a snapshot's export must not inherit (the worker adds --load / --gguf / --device itself)
SNAPSHOT_EXPORT_DROP = ("--phase", "--out", "--load", "--device", "--gguf", "--wandb-project", "--wandb-name",
                        "--wandb-entity", "--no-wandb", "--allow-change", "--stop-at", "--dp", "--dp-reduce-dtype",
                        "--dp-check-every", "--dp-timeout-min")


def export_argv_of(argv: list[str] | None = None, parser: argparse.ArgumentParser | None = None) -> list[str]:
    """The running trainer's command line as an ``--phase export`` command (train-run-only options removed).

    Every other option is kept verbatim, so the export sees the run's model, layout, cache, imatrix, latent dtype,
    MTP mode, top-k and export-only classes exactly as the trainer did.
    """
    argv = list(_CLI.get("argv", []) if argv is None else argv)
    parser = parser or _CLI.get("parser")
    if parser is None:
        raise RuntimeError("export_argv_of: no parser recorded (main() was not the entry point)")
    nargs = {o: act.nargs for act in parser._actions for o in act.option_strings}
    out, i = [], 0
    while i < len(argv):
        tok = argv[i]
        opt = tok.split("=", 1)[0]
        i += 1
        if opt not in SNAPSHOT_EXPORT_DROP:
            out.append(tok)
            continue
        if "=" in tok or nargs.get(opt) == 0:
            continue
        if nargs.get(opt) in ("*", "+"):
            while i < len(argv) and not argv[i].startswith("--"):
                i += 1
        else:
            i += 1  # exactly one value
    return ["--phase", "export", *out]


def run_dir_of(a) -> Path:
    """Stage 1: <out>/stage1 ; stage 2: <out>/stage2/<branch>."""
    if a.stage == 1:
        return Path(a.out) / "stage1"
    if not a.branch:
        raise SystemExit("--stage 2 needs --branch NAME (each stage-2 variant is its own branch)")
    return Path(a.out) / "stage2" / a.branch


def phase_train(a) -> None:
    """QAD training loop with rolling checkpoints, pause/resume and stage-1 / stage-2 runs.

    One process per run dir (``run.lock``); ``identity.json`` + the checkpoint's args refuse a resume with other
    run-critical settings unless ``--allow-change`` names them; ``state.json`` running / paused / drained / done /
    failed. Control: ``touch <run>/PAUSE`` or SIGTERM/SIGINT/SIGUSR1 = checkpoint at the step boundary and exit
    (PAUSED; a 2nd SIGTERM exits at once, last.pt intact); ``echo pause > <run>/control`` (or SIGUSR2) = checkpoint
    and wait in-process until ``run``.

    Data parallel (``--dp N``, omk_qad.dp): only rank 0 holds the state, the control file and the signal handlers (the
    ``--dp`` supervisor holds ``run.lock``; under torchrun rank 0 takes it); the other ranks write only their log.
    """
    run = run_dir_of(a)
    run.mkdir(parents=True, exist_ok=True)
    ctx = _dp.current()
    if ctx is not None and ctx.rank > 0:  # a follower: rank 0 decides, saves and reports
        _phase_train(a, run, _Inert(), None)
        return
    supervised = ctx is not None and os.environ.get(_dp.ENV_SUPERVISED) == "1"
    lock = None if supervised else RunLock(run / "run.lock", f"train {run}")
    st = State(run / "state.json", run=str(run))
    ctl_run = RunControl(run / "control", name=f"train {run.name}", log=say)
    try:
        _phase_train(a, run, st, ctl_run)
    except BaseException as e:
        st.refused_or_failed(e)
        raise
    finally:
        ctl_run.restore()
        if lock is not None:
            lock.release()


class CacheRows:
    """The cached training rows in the order a run consumes them, one batch at a time.

    ``shuffle`` (default): one permutation of every cached row, seeded by ``--seed`` alone, so a resume continues it
    and a batch mixes sources and documents. Cache rows interleave their sources (a seeded draw by weight, see
    ``cache_row_sources``) but follow each source file's own order, and a rollout source is sorted by run: in that
    order bm-889 trained one rollout at a time (steps 201-300 were a single run). Shards are
    memory-mapped, so a batch reads only its rows. ``cache``: the cache's own order, one shard in memory at a time
    (the order of runs made before --data-order).
    """

    KEYS = ("x", "idx", "val", "role", "aidx", "aval")

    def __init__(self, cache: str, n_seq: int, shard: int, order: str, seed: int, anchor_teacher: bool = False,
                 epochs: int = 1):
        """Fix the order of all ``n_seq`` cached rows (``shard`` rows per file).

        ``anchor_teacher`` (``--anchor-as-teacher``): anchor-role positions (2) are distilled from the teacher (1).
        ``epochs`` > 1 (``--cache-epochs``, bm-903 2026-11-30): passes over every cached row one after the other, each
        its own permutation (pass e seeded ``seed + e``; pass 0 is exactly the single-pass order), as --sft-epochs.
        """
        self.cache, self.shard, self.order, self.anchor_teacher = cache, shard, order, anchor_teacher
        self.rows = []
        for e in range(max(1, epochs)):
            p = list(range(n_seq))
            if order == "shuffle":
                random.Random(seed + e).shuffle(p)
            self.rows += p
        self.open: dict[int, dict] = {}

    def _shard(self, k: int) -> dict:
        if k not in self.open:
            if self.order == "cache":  # sequential: the previous shard is done
                self.open.clear()
            fn = os.path.join(self.cache, f"train_{k:04d}.pt")
            self.open[k] = torch.load(fn, mmap=self.order == "shuffle")
        return self.open[k]

    def batch(self, s0: int, bs: int) -> dict:
        """Rows ``s0 .. s0+bs`` of the order as batch tensors (``role``/``aidx``/``aval`` None when no row has them)."""
        got = [(self._shard(r // self.shard), r % self.shard) for r in self.rows[s0 : s0 + bs]]
        out = {}
        for key in self.KEYS:
            if not any(key in sh for sh, _ in got):
                out[key] = None
                continue
            vals = []
            for sh, j in got:
                if key in sh:
                    vals.append(sh[key][j])
                elif key == "role":  # a shard of text rows only: text rows are teacher-trained everywhere
                    vals.append(torch.ones(sh["x"].shape[1], dtype=torch.int8))
                else:  # a shard without anchor positions: its own teacher targets stand in, masked by role != 2
                    vals.append(sh["idx" if key == "aidx" else "val"][j])
            out[key] = torch.stack(vals)
        if self.anchor_teacher and out["role"] is not None:
            out["role"] = anchor_as_teacher(out["role"])
        return out


class SftRows:
    """``--loss ce`` training rows: the windows of ``--sft-data`` (.roles.jsonl), in memory, in the run's order.

    The same contract as ``CacheRows`` (``shuffle``: one permutation seeded by ``--seed``; ``cache``: file order),
    with no teacher targets: ``idx`` / ``val`` / ``aidx`` / ``aval`` are None. Each file is read once and checked
    against its ``.stats.json`` window count (``_role_rows``).
    """

    def __init__(self, files: list[str], seq: int, order: str, seed: int, epochs: int = 1):
        """Read every row of ``files`` (``seq`` tokens each) and fix their order.

        ``epochs`` > 1 (bm-889 sft10, --sft-epochs): the order is ``epochs`` passes over every row, one after the
        other, each its own permutation (pass e seeded ``seed + e``; pass 0 is exactly the single-pass order).
        """
        xs, rs, self.source, self.w = [], [], [], []
        for f, name in zip(files, source_names(files), strict=True):
            done: list = []
            wf: list = []
            for x, r in _role_rows(f, seq, done, wf):
                if done:
                    break
                xs.append(x.to(torch.int32))
                rs.append(r)
                self.source.append(name)
                self.w.append(wf[-1])  # the row's own "w" (default 1.0), bm-898 a2h
        if not xs:
            raise SystemExit("--sft-data: no rows")
        self.x, self.role = torch.stack(xs), torch.stack(rs)
        self.rows = []
        for e in range(max(1, epochs)):
            p = list(range(len(xs)))
            if order == "shuffle":
                random.Random(seed + e).shuffle(p)
            self.rows += p

    def __len__(self) -> int:
        """Number of rows."""
        return len(self.rows)

    def weighted(self) -> bool:
        """True when any row carries a ``"w"`` other than 1.0 (per-row loss weights, bm-898 a2h)."""
        return any(w != 1.0 for w in self.w)

    def batch(self, s0: int, bs: int) -> dict:
        """Rows ``s0 .. s0+bs`` of the order (as ``CacheRows.batch``, teacher keys None)."""
        sel = torch.tensor(self.rows[s0 : s0 + bs])
        return {"x": self.x[sel], "role": self.role[sel], "idx": None, "val": None, "aidx": None, "aval": None}


class SourceLoss:
    """Per-source training loss, so a trend is readable under a changing batch mix.

    A batch draws a few rows from sources whose losses differ ~10x (bm-889 sft1: FineWeb ~2.4, opencode ~0.3), so
    ``train/loss`` swings with the mix and hid a 0.68 -> 0.49 drop on the code sources. Each row's own loss goes to
    its source: ``train/src/<name>`` (this step's rows of it), ``train/src_avg/<name>`` (mean of its last ``window``
    rows) and ``train/loss_fixmix`` (the ``src_avg`` means weighted by each source's share of the rows the run
    trains on: the mix-free curve, logged once every source has rows). The window starts empty on a resume.
    """

    def __init__(self, source: list[str], trained: list[int], window: int):
        """``source``: name of every row; ``trained``: the rows the run consumes (its share weights)."""
        self.source = source
        n = collections.Counter(source[i] for i in trained)
        self.share = {k: v / len(trained) for k, v in n.items()}
        self.recent = {k: collections.deque(maxlen=window) for k in self.share}

    def row(self, ids: list[int], losses: list[float]) -> dict:
        """W&B keys of one step from its rows ``ids`` and their own losses (none when they do not pair up)."""
        if len(ids) != len(losses):
            return {}
        now: dict = collections.defaultdict(list)
        for i, q in zip(ids, losses, strict=True):
            now[self.source[i]].append(q)
        for k, v in now.items():
            self.recent[k].extend(v)
        out = {f"train/src/{k}": sum(v) / len(v) for k, v in now.items()}
        avg = self.averages()
        out.update({f"train/src_avg/{k}": v for k, v in avg.items()})
        if len(avg) == len(self.share):
            out["train/loss_fixmix"] = sum(self.share[k] * avg[k] for k in self.share)
        return out

    def averages(self) -> dict:
        """Mean of each source's recent rows (sources with none yet left out)."""
        return {k: sum(d) / len(d) for k, d in self.recent.items() if d}


def _dp_merge_step(ctx, loss: float, info: dict, mb_ids: list, ctl, und0: int) -> tuple[float, dict, list]:
    """Data parallel: this step's per-rank loss / telemetry -> what one process at ``--accum A*W`` would hold.

    ``loss`` becomes the mean over every micro-batch of every rank (so the guard decides the same on every rank); the
    rows and their own losses are ordered as micro-batches k*W + r; token counts and role sums add up. The stats'
    ``undelivered`` (a use whose gradient never came: the only per-rank counter) becomes the sum over the ranks; every
    other stat is already the same everywhere (the updates come from the reduced gradient).
    """
    parts = ctx.gather({"loss": loss, "info": info, "ids": mb_ids, "und": ctl.stats["undelivered"] - und0})
    world, accum = len(parts), len(mb_ids)
    ctl.stats["undelivered"] = und0 + sum(p["und"] for p in parts)
    out = dict(info)  # fp_grad_norm: the same on every rank (clipped after the reduce)
    for k in ("tokens", "role_loss", "loop_loss", "loop_tokens", "lead_tokens", "lb_loss"):
        if any(k in p["info"] for p in parts):
            out[k] = sum(p["info"].get(k, 0) for p in parts)
    if any("token_penalty" in p["info"] for p in parts):
        tp: dict = {}
        for p in parts:
            for nm, v in p["info"].get("token_penalty", {}).items():
                t = tp.setdefault(nm, [0, 0.0, 0.0])
                for j in range(3):
                    t[j] += v[j]
        out["token_penalty"] = tp
    if all("row_loss" in p["info"] for p in parts):
        rl, off = [], [0] * world
        for k in range(accum):
            for r, p in enumerate(parts):
                n = len(p["ids"][k])
                rl += p["info"]["row_loss"][off[r] : off[r] + n]
                off[r] += n
        out["row_loss"] = rl
    ids = [i for k in range(accum) for p in parts for i in p["ids"][k]]
    return sum(p["loss"] for p in parts) / world, out, ids


def legacy_data_order(run: Path, order: str, log=print) -> str:
    """A run started before --data-order (its identity has no data_order) continues in the cache order."""
    idp = run / "identity.json"
    ident = json.loads(idp.read_text()).get("identity", {}) if idp.exists() else {}
    if order != "cache" and ((run / "last.pt").exists() or idp.exists()) and "data_order" not in ident:
        log("DATA order cache: this run started before --data-order, it resumes in the order it was trained in")
        return "cache"
    return order


def _phase_train(a, run: Path, st: State, control: RunControl | None) -> None:
    ctx = _dp.current()  # data parallel (omk_qad.dp); None: one process
    world, rank = (ctx.world, ctx.rank) if ctx is not None else (1, 0)
    main = rank == 0  # rank 0 alone writes the run's files (checkpoints, state, summary, snapshots, identity)
    if getattr(a, "protect", "") and not getattr(a, "eval_ckpt", ""):
        raise SystemExit("--protect is read only with --eval-ckpt: a protected latent has no gradient path")

    def on_main(fn):  # rank 0 runs fn, every rank gets its result (or its refusal)
        return fn() if ctx is None else ctx.on_main(fn)

    def barrier():
        if ctx is not None:
            ctx.barrier()

    LOG[0] = open(run / ("log.txt" if main else f"log.rank{rank}.txt"), "a")
    say("args", json.dumps(vars(a)))
    a.data_order = on_main(lambda: legacy_data_order(run, a.data_order, say))
    torch.manual_seed(a.seed)
    meta = json.load(open(os.path.join(a.cache, "cache.json")))
    sh = meta["shard"]
    last = a.stop_at or a.steps
    if a.decay_start:  # bm-898 a2h: warmup-stable-decay
        if not a.warmup <= a.decay_start < a.steps:
            raise SystemExit(f"--decay-start {a.decay_start} must lie in [--warmup {a.warmup}, --steps {a.steps})")
        say(f"LR_SCHEDULE lr {a.lr} through step {a.decay_start}, cosine to {a.min_lr} at step {a.steps}")
    sft = sft_files(a)
    sft_ev, src_w, row_w = None, {}, False
    # bm-889 sft4: --loss ce takes no targets from the cache, so its windows are as long as the corpus made them (every
    # row is checked against it); the cache's own eval rows and eval sets keep their length. Distillation keeps the
    # cache's seq. (Sizing by --seq instead broke callers that render short windows without passing --seq.)
    sft_seq = _sft_window(sft[0]) if (sft and a.loss == "ce") else meta["seq"]
    if sft:
        say(f"SFT_SEQ {sft_seq} (from {sft[0]})" if a.loss == "ce" else f"SFT_SEQ {sft_seq} (the cache's)")
        rows = SftRows(sft, sft_seq, a.data_order, a.seed, a.sft_epochs)
        src_w = sft_weights(a, sft)
        row_w = rows.weighted()
        if row_w:  # bm-898 a2h: a row's "w" scales its gradient (times its --sft-weights source weight)
            if a.loss != "ce":
                raise SystemExit("--sft-data rows carry \"w\" loss weights: only --loss ce uses them")
            say(f"ROW_WEIGHTS {json.dumps(sorted(collections.Counter(rows.w).items()))} (weight, rows)")
        if len(rows) < last * a.bs * a.accum * world:
            raise SystemExit(f"--sft-data holds {len(rows)} rows, the run needs {last * a.bs * a.accum * world}")
        sft_ev = SftRows(sft_eval_files(a, sft), sft_seq, "cache", a.seed)
        say(f"SFT_EVAL {len(sft_ev)} held-out rows, {int((sft_ev.role[:, 1:] > 0).sum())} scored positions: "
            + json.dumps(collections.Counter(sft_ev.source)))
    elif meta["n_seq"] * max(1, getattr(a, "cache_epochs", 1)) < (need := getattr(a, "data_skip", 0)
                                                                   + last * a.bs * a.accum * world):
        raise SystemExit(f"cache holds {meta['n_seq']} sequences x {max(1, getattr(a, 'cache_epochs', 1))} epoch(s), "
                         f"the run needs {need} "
                         f"(--cache-epochs, --data-skip)")
    if not sft and sh % a.bs:
        raise SystemExit("--bs must divide the cache shard size")
    final = run / "final.pt"
    if final.exists():
        raise SystemExit(f"{final} exists: this stage/branch is finished and immutable (use a new --branch)")
    # an SFT run evaluates on its own --sft-eval rows (run_eval -> sft_evaluate) and never reads the cache's KD eval.pt:
    # it needs only the cache's metadata, so it can be reproduced without the teacher pass that made eval.pt
    ev_p = Path(a.cache) / "eval.pt"
    ev = torch.load(ev_p) if ev_p.exists() or not sft else None
    if ev is not None:  # per-source families of a one-file roles eval set (cache.json names the file)
        cj = Path(a.cache) / "cache.json"
        files = [q for q in json.loads(cj.read_text())["args"].get("eval_data", "").split(",") if q] if cj.exists() \
            else []
        ev = families_from_row_ids(ev, files, say)
    if ev is not None and getattr(a, "anchor_as_teacher", False) and ev.get("role") is not None:
        ev["role"] = anchor_as_teacher(ev["role"])
    sets = {}
    for nm in (q for q in a.eval_set.split(",") if q):  # role eval sets (--phase evalset) of this very cache
        sets[nm] = torch.load(evalset_path(a.cache, nm))
        if sets[nm]["identity"]["cache"] != cache_ref(a.cache):
            raise SystemExit(f"eval set {nm} was made beside another cache ({sets[nm]['identity']['cache']} vs "
                             f"{cache_ref(a.cache)})")
        say(f"eval set {nm}: {len(sets[nm]['x'])} rows, {int(teacher_scored(sets[nm]['role'][:, 1:]).sum())} "
            "teacher-scored positions")
    bf16 = a.mode == "bf16"
    if a.imatrix == "auto":  # bf16 mode encodes nothing: no imatrix
        a.imatrix = str(Path(a.cache) / "imatrix.pt") if (Path(a.cache) / "imatrix.pt").exists() and not bf16 \
            else "none"
    if getattr(a, "imatrix_combine", None):
        a.imatrix = on_main(lambda: combined_imatrix(a, say))
    if main and (run / "last.pt").exists() and not (run / "identity.json").exists():
        say("identity.json created for an existing run: earlier segments are checked by their saved args only")
    on_main(lambda: check_identity(run / "identity.json", train_identity(a), parse_allow(a.allow_change),
                                   what=f"train {run}", log=say))
    if bf16:
        from .recovery import build_student_bf16

        student, latents, fp_params, ctl, head = build_student_bf16(a, load_text_causal_lm, say)
    else:
        layout = torch.load(a.layout, weights_only=False)
        from .ternary import install_layout_signs

        install_layout_signs(layout, say)  # before build_student: the folded latents take the basis at construction
        student, latents, fp_params, ctl, head_name = build_student(a, layout)
        head = latents[head_name]
        if getattr(a, "train_classes", ""):  # before the optimizer: frozen fp params get no state (bm-905)
            apply_freeze(a, layout, student, latents, fp_params, say)
        apply_lr_by_type(a, layout, latents, say)
        if getattr(a, "indexer_loss", 0.0) > 0:
            from .indexer_loss import IndexerLoss

            if "indexer" not in (a.train_classes or "").split(","):
                raise SystemExit("--indexer-loss trains the indexer: add 'indexer' to --train-classes")
            global INDEXER_LOSS
            INDEXER_LOSS = IndexerLoss(student, a.indexer_loss, a.indexer_queries, seed=a.seed)
            say(f"INDEXER_LOSS weight {a.indexer_loss}, {a.indexer_queries} sampled queries per row and block, "
                f"{len(INDEXER_LOSS.blocks)} blocks: {[n for n, _ in INDEXER_LOSS.blocks][:3]}...")
    ctl.accum, ctl.beta1, ctl.state_dtype = a.accum, a.beta1, STATE_DTYPES[a.state_dtype]
    ctl.state_device = getattr(a, "state_device", "gpu")
    if a.accum > 1 or a.beta1:
        say(f"OPTIM accum {a.accum} x bs {a.bs} = {a.accum * a.bs} rows/update, beta1 {a.beta1}, "
            f"state {a.state_dtype} on {ctl.state_device}")
    if ctx is not None:  # gradients through the reducer; every latent is fingerprinted and pre-served for evals
        ctl.dp = _dp.GradReducer(ctx, _dp.REDUCE_DTYPES[a.dp_reduce_dtype])
        ctx.latents = latents
        say(f"DP_TRAIN world {world} rank {rank} device {a.device}: {a.accum} x {world} micro-batches of {a.bs} rows "
            f"= {a.accum * world * a.bs} rows/update (== --accum {a.accum * world} on one GPU), reduce "
            f"{a.dp_reduce_dtype}, check every {a.dp_check_every} steps")
    allow = parse_allow(a.allow_change)
    opt = None
    if fp_params:
        from .recovery import fp_param_groups

        fpg = fp_param_groups(fp_params, a.fp_lr, getattr(a, "fp_lr_scale", "none"), gain_offsets(student, fp_params))
        opt = torch.optim.AdamW(fpg, lr=a.fp_lr, betas=(0.9, 0.95), weight_decay=0.0)
        base = sorted(g["base"] for g in fpg)
        say(f"FP_LR scale {getattr(a, 'fp_lr_scale', 'none')}: {len(fpg)} groups, peak lr min {base[0]:.3g} "
            f"median {base[len(base) // 2]:.3g} max {base[-1]:.3g}")
    # router telemetry / load-balance / collapse gate (omk_qad.router_telemetry; bm-898 sft11r)
    probe, gate_spec, drift, rstate = None, None, None, {"init": None, "last": None}
    if bf16:
        from .router_telemetry import FpDrift, RouterProbe, fp_groups, parse_gate

        fp_named = [(n, p) for n, p in student.named_parameters() if any(p is q for q in fp_params)]
        trained_router = any(".router." in n for n in list(latents) + [n for n, _ in fp_named])
        gate_spec = parse_gate(a.router_gate)
        if a.router_telemetry == "on" or (a.router_telemetry == "auto" and trained_router) or a.lb_weight > 0:
            probe = RouterProbe(student)
            say(f"ROUTER_PROBE {len(probe.routers)} routers, lb_weight {a.lb_weight}, gate "
                f"{a.router_gate or 'off'}, telemetry {a.router_telemetry}")
        elif gate_spec:
            raise SystemExit("--router-gate needs the router telemetry (--router-telemetry on)")
        if probe is not None and ctx is not None:
            raise SystemExit("QAD_REFUSED --dp: the router telemetry / load balance need cross-rank reductions (not "
                             "in data parallel v1); pass --router-telemetry off and no --lb-weight / --router-gate")
        if fp_named:
            drift = FpDrift(fp_groups(fp_named))
            say("FP_GROUPS " + json.dumps({g: sum(p.numel() for p in ps) for g, ps in drift.groups.items()}))
    elif a.lb_weight > 0 or a.router_gate:
        raise SystemExit("--lb-weight / --router-gate are bf16-mode options")
    last_ck = run / "last.pt"
    origin = {"cache": a.cache, "layout": a.layout, "imatrix": a.imatrix}
    fpath = Path(a.imatrix).with_name("imatrix.folded.pt") if a.imatrix != "none" else None
    if fpath is not None and fpath.exists():
        origin["imatrix_folded"] = str(fpath)
    results: list = []
    start = 1
    rows0 = 0  # rows of the order consumed before step `start` (the data cursor; checkpoint field rows_done)
    guard = Guard(a, latents, student, opt)

    def run_eval(tag: str) -> dict:  # an SFT run on its own held-out rows; a distillation run on the cache's
        if probe is not None:
            probe.begin_eval()
        if sft_ev is not None:
            r = sft_evaluate(student, head, sft_ev, a, tag, dict(ctl.stats), sets)
        else:
            r = evaluate(student, head, ev, a, tag, dict(ctl.stats), sets)
        if probe is not None:
            rs = probe.end_eval(set_reference=(tag == "init"))
            if tag == "init":
                rstate["init"] = rs
                torch.save({"reference": probe.reference_state(), "stats": rs}, run / "router_init.pt")
            rstate["last"] = rs
            r["router"] = rs.summary()
            say("ROUTER", json.dumps(r["router"]))
        return r

    from .fakequant import preload_modelopt

    preload_modelopt()  # bm-903: never first inside a forward (its frames stay pinned): before init eval / resume
    if getattr(a, "eval_ckpt", ""):  # no training, nothing of a run written but eval_ckpt.json
        if bf16 or ctx is not None or last_ck.exists() or a.load:
            raise SystemExit("--eval-ckpt: a qad student, one process (no --dp), a new --out and no --load")
        eval_checkpoint(a, run, latents, student, layout, run_eval)
        return
    if a.load and last_ck.exists() and Path(a.load).resolve() != last_ck.resolve() and "load" not in allow:
        raise SystemExit(f"RUN_REFUSED --load {a.load}: {last_ck} exists and would be overwritten by a resume from "
                         "another checkpoint (use a new --branch, or --allow-change load)")
    resume = a.load or (str(last_ck) if last_ck.exists() else "")
    if resume:  # full state: continue exactly where it stopped
        if a.init_from_gguf and a.init_fp_from_gguf:  # bm-905: checkpoints before this fix lack the FROZEN fp params
            seed_fp_from_ternary_gguf(a.init_from_gguf, student, latents, layout, say)  # load overwrites the saved ones
        ck = load_state(resume, latents, student, opt, ctl, device=a.device, mmap=ctx is not None)
        if a.init_from_gguf and a.init_fp_from_gguf:
            verify_fp_exact(a.init_from_gguf, student, latents, layout, say)
        check_resume_args(ck.get("args", {}), a, allow, resume)
        start, results = int(ck["step"]) + 1, ck.get("results", [])
        # a checkpoint before the cursor came from one process: rows = step x bs x accum of THAT run (its saved args;
        # bm-905: a single-process --accum 2 run resumed under --dp 2 --accum 1 must continue at 2 x step, not 1 x step)
        sa = ck.get("args", {})
        rows0 = int(ck.get("rows_done", ck["step"] * int(sa.get("bs", a.bs)) * int(sa.get("accum", a.accum))))
        origin["init_from"] = ck.get("init_from", "")
        guard.load(ck.get("guard"))
        say(f"RESUME from step {ck['step']} ({resume})" + (f", rows done {rows0}" if ctx is not None else ""))
        if probe is not None:
            if (run / "router_init.pt").exists():
                ri = torch.load(run / "router_init.pt", weights_only=False)
                probe.load_reference(ri["reference"])
                rstate["init"] = ri["stats"]
                say(f"ROUTER_REF loaded from {run / 'router_init.pt'}")
            else:
                say("ROUTER_REF missing: this run started before the router telemetry; flip rate and gate are off "
                    "until a new run")
    else:
        if getattr(a, "data_skip", 0):  # a fresh run that starts later in the order (a resume reads rows_done)
            rows0 = a.data_skip
            say(f"DATA_SKIP the data cursor starts at row {rows0} of the order")
        if a.stage == 2:  # weights of the finished stage 1; optimizer, schedule and RNG start fresh
            src = a.init_from or str(Path(a.out) / "stage1" / "final.pt")
            if not Path(src).exists():
                raise SystemExit(f"stage 2 needs a finished stage 1: {src} not found")
            keep = keep_init_snapshot(a, layout, latents, student, say)
            load_state(src, latents, student, None, weights_only=True)
            keep_init_restore(keep, latents, student, say)
            origin["init_from"] = src
        elif a.init_latents:  # a QAD that starts at a K-FAC rounding, not at W0 (the export gate must reproduce it)
            origin["init_from"] = seed_latents(a.init_latents, latents, say, layout)
        elif a.init_from_gguf:  # a ternary QAD whose step-0 student is a PrismML file (bm-905)
            origin["init_from"] = seed_from_ternary_gguf(a.init_from_gguf, latents, say, layout, a.ternary_method,
                                                         delta_model=a.model, delta_base=a.init_delta_base or None,
                                                         delta_alpha=a.init_delta_alpha if a.init_delta_base else 0.0)
            if a.init_fp_from_gguf:
                origin["init_fp_from"] = seed_fp_from_ternary_gguf(a.init_from_gguf, student, latents, layout, say)
            if getattr(a, "init_mtp_from_gguf", ""):
                origin["init_mtp_from"] = seed_mtp_from_gguf(a.init_mtp_from_gguf, student, latents, layout, say)
        elif bf16 and (meta["args"].get("teacher_gguf") or not same_model(meta["args"]["model"], a.model)):
            # another teacher: KL is the gap, not ~0. With --teacher-gguf the cache's --model only gave the tokenizer
            # (bm-889: the 31B GGUF cache carries the 26B student's dir there and would have failed the gate)
            teacher = meta["args"].get("teacher_gguf") or meta["args"]["model"]
            say(f"LOSSLESS_GATE skipped: cache teacher {teacher} is not the student {a.model}")
        elif ev is None:  # an SFT run without the cache's eval.pt: there is no teacher reference to gate against
            say("LOSSLESS_GATE skipped: SFT run, the cache has no eval.pt")
        else:  # lossless gate: with the quantizer bypassed the student must BE the teacher
            ctl.bypass = True
            g = evaluate(student, head, ev, a, "lossless")
            ctl.bypass = False
            say(f"LOSSLESS_GATE klk={g['klk']:.6f} (max {a.gate})")
            if g["klk"] > a.gate:
                raise SystemExit("unquantized student does not reproduce the teacher cache")
        if getattr(a, "skip_init_eval", False):  # bm-935 short arms: the step-0 eval of these seeds is already known
            say("INIT_EVAL skipped (--skip-init-eval)")
        else:
            results.append(run_eval("init"))
    if getattr(a, "ternary_scale_only", ""):  # after seeding or the resume load: the exact trit x scale check
        set_scale_only(latents, a.ternary_scale_only, a.ternary_method, say=say)
    ck = None  # the loaded checkpoint (tens of GB, memory-mapped under --dp): only its small fields were kept
    if ctx is not None:  # every rank loaded or seeded the same student: compare all of it, frozen latents included
        n_fp, dt = ctx.check(latents, student, opt, ctl, full=True)
        say(f"DP_CHECK ok start step {start - 1}: {n_fp} fingerprints equal on {world} ranks ({dt * 1e3:.0f} ms)")
    tel = Telemetry(a, run, {**vars(a), "origin": origin, "cache_meta": {k: meta[k] for k in ("n_seq", "seq", "topk")
                                                                         if k in meta}},
                    resume_step=start - 1 if resume else None) if main else _Inert()
    if not resume and results:  # a resumed run's W&B run already holds its init eval
        tel.eval(results[-1], start - 1)
    pause_file = run / "PAUSE"
    st.update(status="running", step=start - 1, steps=a.steps, last=last)
    if not sft:
        rows = CacheRows(a.cache, meta["n_seq"], sh, a.data_order, a.seed,
                         anchor_teacher=getattr(a, "anchor_as_teacher", False), epochs=getattr(a, "cache_epochs", 1))
    src = f"sft {len(rows)} rows, " if sft else ""
    how = f" (seed {a.seed}): first rows {rows.rows[:8]}" if a.data_order == "shuffle" else ": cache rows in sequence"
    say(f"DATA {src}order {a.data_order}{how}")
    per_src = None
    if a.source_window and main:
        names = rows.source if sft else cache_row_sources(meta)
        if not sft and names is not None and len(set(names)) == 1:  # one windows file: name rows by their id's source
            names = cache_row_families(meta, a.cache, say) or names
        if names is None:
            say("SRCLOSS off: the cache's row sources cannot be redrawn (its rows_per_source does not match)")
        else:
            per_src = SourceLoss(names, rows.rows[: last * a.bs * a.accum * world], a.source_window)
            say(f"SRCLOSS window {a.source_window} rows, trained share "
                + json.dumps({k: round(v, 4) for k, v in per_src.share.items()}))
    t0, t_save = time.time(), time.time()
    checked = [None]  # step of the last DP_CHECK: a save right after this step's check is not compared again

    def dp_check(step, why):  # every rank: the training state must be the same bits everywhere
        if ctx is None or checked[0] == step:
            return
        n_fp, dt = ctx.check(latents, student, opt, ctl)
        checked[0] = step
        say(f"DP_CHECK ok step {step} ({why}): {n_fp} fingerprints equal on {world} ranks ({dt * 1e3:.0f} ms)")

    def rows_done(step):  # the data cursor after `step`: rows of the order consumed
        return rows0 + (step - start + 1) * a.bs * a.accum * world

    from .runctl import BackgroundWriter

    # bm-905 (owner 2026-12-12): rank 0 writes checkpoints in the background; the GPUs wait only for the host copy
    writer = BackgroundWriter(say) if main and getattr(a, "background_save", False) else None

    def flush():  # every pending checkpoint write is on disk (before a link, a prune, a pause, an exit)
        if writer is not None:
            writer.wait()

    def save(path, step, extra):  # every rank calls it: ranks compared, rank 0 writes, the others wait (gloo)
        dp_check(step, "save")
        if main:
            save_state(path, step, latents, student, opt, a, ctl, results,
                       {**extra, "rows_done": rows_done(step),
                        **({"dp": {"world": world, "rows_done": rows_done(step)}} if ctx is not None else {})},
                       writer=writer)
        barrier()

    def checkpoint(step, path=last_ck):
        save(path, step, {**origin, "guard": guard.state()} if guard.on else origin)
        say(f"CHECKPOINT step {step} -> {path}")

    def take_snapshot(step, label, saved_at, numbered_at):
        """``snapshot`` request (control file / SIGRTMIN): pin this step's full state + an export request; keep going.

        <run>/snapshots/snap_stepN[_label].pt is outside the numbered ckpt_step* rotation (never pruned). A checkpoint
        written at this very step (numbered snapshot or last.pt) is hardlinked instead of written again (last.pt is
        replaced by rename, so the link keeps this step's file). The .request.json is what omk_qad.snapshot_worker
        exports when a GPU is free.
        """
        sd = run / "snapshots"
        tag = re.sub(r"[^A-Za-z0-9._-]+", "-", label)[:40].strip("-.")
        name = f"snap_step{step:07d}" + (f"_{tag}" if tag else "")
        dst = sd / f"{name}.pt"

        def link() -> str:  # rank 0: "skip", "hardlink of <name>", or "saved" (a copy is needed: every rank saves)
            flush()  # the file to link may still be in the background writer
            sd.mkdir(exist_ok=True)
            if dst.exists():
                say(f"SNAPSHOT_SKIP step {step}: {dst} exists (never overwritten)")
                return "skip"
            src = run / f"ckpt_step{step:07d}.pt" if numbered_at == step else (last_ck if saved_at == step else None)
            if src is not None:
                try:
                    os.link(src, dst)
                    os.link(src.with_suffix(".json"), dst.with_suffix(".json"))
                    return f"hardlink of {src.name}"
                except OSError as e:
                    for f in (dst, dst.with_suffix(".json")):
                        f.unlink(missing_ok=True)
                    say(f"SNAPSHOT hardlink of {src} failed ({e}): writing a copy")
            return "saved"

        how = on_main(link)
        if how == "skip":
            return
        if how == "saved":
            checkpoint(step, dst)
        if not main:
            return
        ev = next((r for r in reversed(results) if r.get("tag") == f"step{step}"), results[-1] if results else None)
        eval_pt = Path(a.cache) / "eval.pt" if getattr(a, "cache", "") else None
        atomic_json(sd / f"{name}.request.json", {
            "step": step, "label": label, "ckpt": str(dst), "how": how, "status": "pending",
            "requested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": str(run),
            "python": sys.executable, "pythonpath": str(Path(__file__).resolve().parents[1]),
            "export_argv": export_argv_of(), "eval": str(eval_pt) if eval_pt and eval_pt.exists() else "",
            "trainer_eval": {k: ev[k] for k in ("tag", "klk", "top1", "jaccard", "scored") if k in ev} if ev else None})
        say(f"SNAPSHOT_REQUEST step {step} -> {dst} ({how}); {name}.request.json for omk_qad.snapshot_worker")

    def peak() -> str:  # read by omk_qad.multi preflight: what this student needs on its GPU
        if ctx is not None:  # every rank calls it: the largest rank, and each rank's
            mine = (0.0, 0.0) if a.device == "cpu" else (torch.cuda.max_memory_allocated(a.device) / 2**30,
                                                          torch.cuda.max_memory_reserved(a.device) / 2**30)
            allp = ctx.gather(mine)
            return (f"PEAK_MEM allocated={max(p[0] for p in allp):.2f}GiB reserved={max(p[1] for p in allp):.2f}GiB"
                    f" (dp {world}, per rank allocated {[round(p[0], 2) for p in allp]}"
                    f"{', cpu' if a.device == 'cpu' else ''})")
        if a.device == "cpu":
            return "PEAK_MEM allocated=0.0GiB reserved=0.0GiB (cpu)"
        return (f"PEAK_MEM allocated={torch.cuda.max_memory_allocated(a.device) / 2**30:.2f}GiB "
                f"reserved={torch.cuda.max_memory_reserved(a.device) / 2**30:.2f}GiB")

    step = start - 1
    if rows_done(last) > len(rows.rows):  # a resume after a change of world size / bs / accum consumes rows differently
        raise SystemExit(f"the run needs {rows_done(last)} rows of the order through step {last} (rows done {rows0} "
                         f"at step {start - 1}), the data holds {len(rows.rows)}")
    sync = SyncedControl(control, ctx.bcast, say) if ctx is not None else None

    def save_late() -> bool:  # the time-based save: rank 0's clock decides for every rank
        late = time.time() - t_save > a.save_minutes * 60
        return late if ctx is None else ctx.bcast(late)

    numbered_at = None  # step of the numbered ckpt_step* written last (a snapshot request at that step hardlinks it)
    recent = collections.deque(maxlen=50)  # last losses: the median a SPIKE line is judged against
    guard.take(step)
    # bm-888: from_pretrained returns an eval-mode model and HF gradient checkpointing only runs while training; the
    # init eval's trailing train() is skipped on resume, which left a resumed run without checkpointing (25 -> 80 GiB)
    student.train()
    for step in range(start, last + 1):
        ctl.step = step
        ctl.lr = cosine_lr(step - 1, a.steps, a.lr, a.min_lr, a.warmup, a.decay_start) * guard.scale
        if opt is not None:
            for gq in opt.param_groups:
                gq["lr"] = gq.get("base", a.fp_lr) * ctl.lr / a.lr
        loss, info, ids = 0.0, {}, []
        mb_ids, und0 = [], ctl.stats["undelivered"]
        if drift is not None:
            drift.before()
        if ctx is not None and os.environ.get("OMK_QAD_DP_KILL") == f"{rank}@step{step}":  # fault injection (tests)
            say(f"DP_KILL rank {rank} at step {step} (OMK_QAD_DP_KILL)")
            os.kill(os.getpid(), signal.SIGKILL)
        for k in range(a.accum):  # one update = accum micro-batches of bs rows; latents apply on the last
            ctl.apply = k == a.accum - 1
            if probe is not None:
                probe.begin_train()
            # micro-batch k of this update on rank r is the (k*W + r)-th of the update: --accum A*W on one process
            s0 = rows0 + ((step - start) * a.accum * world + k * world + rank) * a.bs
            mb_ids.append(rows.rows[s0 : s0 + a.bs])
            ids += mb_ids[-1]
            b = rows.batch(s0, a.bs)
            if src_w or row_w:
                a._row_scale = [src_w.get(rows.source[j], 1.0) * rows.w[j] for j in rows.rows[s0 : s0 + a.bs]]
            x = b["x"].long().to(a.device)
            idx, val = (None, None) if b["idx"] is None else (b["idx"].to(a.device), b["val"].to(a.device))
            roles = {r: None if b[r] is None else b[r].to(a.device) for r in ("role", "aidx", "aval")}
            loss += train_step(student, latents, head, fp_params, opt, x, idx, val, a, **roles,
                               apply=ctl.apply, info=info, probe=probe) / a.accum
        if probe is not None:
            probe.mode = "off"
        if ctx is not None:  # the step as one process would log it: global loss (guard), rows, tokens, stats
            loss, info, ids = _dp_merge_step(ctx, loss, info, mb_ids, ctl, und0)
            if os.environ.get("OMK_QAD_DP_PERTURB") == f"{rank}@step{step}":  # fault injection (tests): one ulp
                lat = next(lt for lt in latents.values() if not lt.frozen)
                bits = lat.param.data.view(-1).view({2: torch.int16, 4: torch.int32}[lat.param.element_size()])
                bits[0] += 1
                say(f"DP_PERTURB rank {rank} step {step}: {lat.name}[0] moved by one ulp")
        rolled = guard.observe(step, loss)
        if ctx is not None and (step - start < 20 or step % a.dp_check_every == 0):
            dp_check(step, "step")
        om = opt_metrics(ctl)
        mm = move_metrics(ctl)
        rl = info.get("row_loss") or [loss]
        row = {"train/loss": loss, "train/lr": ctl.lr, "train/tokens": info.get("tokens", 0),
               "train/row_loss_max": max(rl), "train/row_loss_min": min(rl), **om, **mm,
               **({"opt/fp_grad_norm": info["fp_grad_norm"]} if "fp_grad_norm" in info else {}),
               **({"train/loop_share": info["loop_loss"] / max(1e-12, info["role_loss"]),
                   "train/loop_tokens": info["loop_tokens"], "train/lead_tokens": info["lead_tokens"]}
                  if "role_loss" in info else {}),
               **{f"train/tp_{nm}_{k}": v for nm, (n, ps, ul) in (info.get("token_penalty") or {}).items()
                  for k, v in (("n", n), ("p", ps / max(1, n)), ("loss", ul / max(1, n)))},
               **({"train/guard_rollback": 1} if rolled else {}),
               **({"train/lb_loss": info["lb_loss"] / a.accum} if "lb_loss" in info else {}),
               **{k: v for k, v in info.items() if k.startswith("indexer/")}}
        if drift is not None:
            row.update(drift.after())
        if per_src is not None and "row_loss" in info:
            row.update(per_src.row(ids, rl))
        recent.append(loss)
        med = sorted(recent)[len(recent) // 2]
        if len(recent) >= 10 and loss > 3 * med:  # the rows behind a spike, to look them up in the cache
            say(f"SPIKE step {step} loss={loss:.4f} (median {med:.4f}) rows {ids} "
                f"row_loss {[round(v, 4) for v in rl]} grad_norm {om.get('opt/grad_norm', 0):.4g}")
        if step % a.log_every == 0 or step <= 3:
            mem = torch.cuda.max_memory_allocated(a.device) / 2**30 if a.device != "cpu" else 0.0
            sps = (time.time() - t0) / (step - start + 1)
            say(f"step {step} loss={loss:.5f} lr={ctl.lr:.2e} {sps:.2f}s/step "
                f"{mem:.1f}GiB {json.dumps(ctl.stats)} rows {ids} tokens {info.get('tokens', 0)} "
                f"grad_norm {om.get('opt/grad_norm', 0):.4g} update_ratio {om.get('opt/update_ratio', 0):.3g}"
                + (" ur_by_class " + json.dumps({k.split("/")[1]: float(f"{v:.3g}") for k, v in om.items()
                                                 if k.count("/") == 2 and k.endswith("/update_ratio")})
                   if getattr(a, "lr_by_type", "") else "")
                + (f" indexer_kl {info['indexer/kl']:.4f} in_budget {info['indexer/mass_in_budget']:.3f}"
                   if "indexer/kl" in info else "")
                + (f" served_changed {mm['move/changed_frac']:.3g} served_l2 {mm['move/rel_l2']:.3g}"
                   if "move/changed_frac" in mm else "")
                + (f" loop_share {row['train/loop_share']:.3f}" if "train/loop_share" in row else "")
                + "".join(f" tp_{nm} n {n} p {ps / max(1, n):.5f}"
                          for nm, (n, ps, _ul) in (info.get("token_penalty") or {}).items())
                + (f" lb {row['train/lb_loss']:.4f}" if "train/lb_loss" in row else "")
                + ("".join(f" {g} upd {row[f'fp/{g}/update_ratio']:.2e} drift {row[f'fp/{g}/drift']:.3g}"
                           for g in (drift.groups if drift is not None else ()) if f"fp/{g}/update_ratio" in row)))
            row.update({"train/s_per_step": sps, "train/peak_mem_gib": mem,
                        **{f"quant/{k}": v for k, v in ctl.stats.items()}})
            if per_src is not None and per_src.averages():
                fm = row.get("train/loss_fixmix")
                say(f"SRCLOSS step {step} fixmix {'-' if fm is None else f'{fm:.4f}'} "
                    + json.dumps({k: round(v, 4) for k, v in per_src.averages().items()}))
        tel.log(row, step)
        saved_at = None
        due = eval_due(step, a) or step == last
        if due and not guard.bad:
            # owner 2026-11-24 (bug-996): save BEFORE the eval. An eval that dies (OOM, a telemetry refusal, a bad eval
            # row) must not take the steps since the last periodic save with it; the save after the eval is skipped.
            checkpoint(step)
            t_save = time.time()
            saved_at = step
        if due:
            if os.environ.get("OMK_QAD_FAIL_EVAL_AT") == f"step{step}":  # fault injection for the tests only
                raise SystemExit(f"OMK_QAD_FAIL_EVAL_AT: injected eval failure at step{step}")
            results.append(run_eval(f"step{step}"))
            tel.eval(results[-1], step)
            if main:
                atomic_json(run / "summary.json", {"args": vars(a), "origin": origin, "results": results})
            if probe is not None and gate_spec and rstate["init"] is not None:
                from .router_telemetry import gate as router_gate

                tripped = router_gate(rstate["last"], rstate["init"], gate_spec)
                if tripped:  # routing collapse: checkpoint, record, stop (the launcher reads ROUTER_GATE.json)
                    say(f"ROUTER_GATE_STOP step {step}: " + "; ".join(tripped))
                    atomic_json(run / "ROUTER_GATE.json", {"step": step, "reasons": tripped, "gate": gate_spec,
                                                            "router": results[-1].get("router"),
                                                            "init": results[0].get("router")})
                    checkpoint(step)
                    flush()
                    st.update(status="gated", step=step)
                    say(peak())
                    tel.finish()
                    return
        if a.snapshot_every and step % a.snapshot_every == 0:
            numbered = run / f"ckpt_step{step:07d}.pt"
            if saved_at == step:  # last.pt of this very step: hardlink it, never write the same 62 GB twice (bm-905)
                if main:
                    def link_numbered(src=last_ck, dst=numbered):
                        for f, g in ((src, dst), (src.with_suffix(".json"), dst.with_suffix(".json"))):
                            g.unlink(missing_ok=True)
                            os.link(f, g)
                    (writer.run if writer is not None else (lambda fn, what: fn()))(link_numbered,
                                                                                    f"hardlink {numbered.name}")
                    say(f"CHECKPOINT step {step} -> {numbered} (hardlink of {last_ck.name})")
            else:
                checkpoint(step, numbered)
            numbered_at = step
            if main:
                def prune(keep=a.snapshot_keep):
                    for old in prune_snapshots(run, keep):
                        say(f"SNAPSHOT pruned {old.name} (keep {keep})")
                (writer.run if writer is not None else (lambda fn, what: fn()))(prune, "snapshot prune")
        if main:
            hook = os.environ.get("OMK_QAD_SNAPSHOT_AT", "")  # tests only: "stepN[:label]" writes a request at step N
            if hook.partition(":")[0] == f"step{step}":
                control.path.write_text(f"snapshot {hook.partition(':')[2]}".strip() + "\n")
            if os.environ.get("OMK_QAD_DRAIN_AT") == f"step{step}":  # tests only: a drain request at step N
                control.path.write_text("drain\n")
        if ctx is None:
            label = control.take("snapshot") if not guard.bad else None  # held while the guard suspects a step
        else:  # data parallel: rank 0 reads the run control once per step, every rank acts on the same plan
            plan = sync.plan({"label": control.take("snapshot") if not guard.bad else None, "mode": control.mode(),
                              "pause_file": pause_file.exists()} if main else None)
            label = plan["label"]
        if label is not None:
            take_snapshot(step, label, saved_at, numbered_at)
        st.update(step=step, loss=loss)
        mode, paused_file = (control.mode(), pause_file.exists()) if ctx is None else (plan["mode"], plan["pause_file"])
        why = f"pause file {pause_file}" if paused_file else ("drain" if mode == "drain" else "")
        if mode == "pause" and not why and not guard.bad:  # in-process pause: checkpoint first, keep the model loaded
            checkpoint(step)
            flush()
            t_save = time.time()
            st.update(status="paused", step=step)
            if (control.boundary() if ctx is None else sync.boundary()) == "drain":
                why = "drain while paused"
            st.update(status="running")
        if guard.bad and not why:  # never roll the saved state forward onto a step the guard suspects
            continue
        finishing = step == a.steps and not why  # final.pt is written right after the loop: no second copy
        if not finishing and saved_at != step and (why or rolled or step % a.save_every == 0 or step == last
                                                   or save_late()):
            checkpoint(step)
            t_save = time.time()
        if why:
            flush()  # a drained run's last.pt is complete before the process reports it
            if main:
                pause_file.unlink(missing_ok=True)
            st.update(status="drained", step=step)
            say(f"PAUSED at step {step} ({why}); relaunch the same command to resume from {last_ck}")
            say(peak())
            tel.finish()
            return
    resumed_at_end = start == a.steps + 1 and step == a.steps  # last.pt is the pre-eval save of the final step
    if resumed_at_end and not any(r.get("tag") == f"step{step}" for r in results):
        say(f"RESUME at the final step {step}: its eval did not finish before, running it now")
        results.append(run_eval(f"step{step}"))
        tel.eval(results[-1], step)
        if main:
            atomic_json(run / "summary.json", {"args": vars(a), "origin": origin, "results": results})
    if step == a.steps and (step >= start or resumed_at_end):
        save(final, step, origin)
        flush()  # final.pt on disk, and no queued last.pt write can land after the unlink below
        if main:
            for f in (last_ck, last_ck.with_suffix(".json")):  # a finished stage never resumes (final.pt is immutable)
                f.unlink(missing_ok=True)
        say(f"STAGE_DONE stage {a.stage}{' branch ' + a.branch if a.branch else ''}: {final}")
    dump = os.environ.get("OMK_QAD_DP_DUMP", "")  # tests only: a rank >= 1 writes its latents (lockstep check)
    if dump and not main:
        torch.save({n: lat.param.data.cpu() for n, lat in latents.items()}, f"{dump}.rank{rank}.pt")
    if writer is not None:
        writer.close()
    say(peak())
    st.update(status="done", step=step)
    say(f"QAD_DONE at step {step} in {time.time() - t0:.0f}s")
    tel.finish()


def ref_dump_hooks(student, out: Path) -> list:
    """``--ref-dump``: save what each block of the decoder computes for the reference sequence, as float32 .npy.

    Names follow the runtime's graph dumps so the two can be bisected (k = block index, batch dim dropped):
    ``tok_embd`` the token embeddings; ``l_last-k`` residual streams after block k;
    ``hc_attn_mix-k`` / ``hc_ffn_mix-k`` the mixed input of each half;
    ``linear_attn_out-k`` / ``attn_out-k`` / ``ffn_out-k`` each half's output; ``attn_pre_o-k`` the gated attention
    output before o_proj; ``indexer_topk-k`` what the indexer returns; ``ple_embd-k`` the gathered table rows,
    ``ple_gated_value-k`` and ``ple_out-k`` the per-layer-embedding block; ``result_norm`` the decoder's output.
    With a Qwen4 MTP head and ``--ref-mtp-logits``: ``mtp_enorm``, ``mtp_hnorm``, ``mtp_eh_proj`` (the block's
    input), ``mtp_hc_attn_mix``, ``mtp_attn_pre_o``, ``mtp_attn_out``, ``mtp_indexer_topk``, ``mtp_hc_ffn_mix``,
    ``mtp_ffn_out``, ``mtp_h_nextn`` (streams after the head's block) and ``mtp_result_norm``, one row per token.
    """
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)

    def save(name, value) -> None:
        value = value[0] if isinstance(value, (tuple, list)) else value
        if torch.is_tensor(value):
            value = value[0].detach()
            np.save(out / f"{name}.npy", (value.float() if value.is_floating_point() else value).cpu().numpy())

    def after(name):
        return lambda _m, _a, result: save(name, result)

    def before(name):
        return lambda _m, args: save(name, args[0])

    body = student.get_decoder()
    hooks = [student.get_input_embeddings().register_forward_hook(after("tok_embd"))]
    for k, layer in enumerate(body.layers):
        hooks.append(layer.register_forward_hook(after(f"l_last-{k}")))
        for attr, name in (("attn_hyper_connection", "hc_attn_mix"), ("mlp_hyper_connection", "hc_ffn_mix"),
                           ("linear_attn", "linear_attn_out"), ("self_attn", "attn_out"), ("mlp", "ffn_out"),
                           ("ple", "ple_out")):
            mod = getattr(layer, attr, None)
            if mod is not None:
                hooks.append(mod.register_forward_hook(after(f"{name}-{k}")))
        attn, ple = getattr(layer, "self_attn", None), getattr(layer, "ple", None)
        if attn is not None:
            hooks.append(attn.o_proj.register_forward_pre_hook(before(f"attn_pre_o-{k}")))
            if getattr(attn, "indexer", None) is not None:
                hooks.append(attn.indexer.register_forward_hook(after(f"indexer_topk-{k}")))
        if ple is not None:
            hooks.append(ple.ple_embedding.register_forward_hook(after(f"ple_embd-{k}")))
            hooks.append(ple.norm_conv.register_forward_pre_hook(before(f"ple_gated_value-{k}")))
    mixer = getattr(body, "hyper_connection_mixer", None) or getattr(body, "norm", None)
    if mixer is not None:
        hooks.append(mixer.register_forward_hook(after("result_norm")))
    head = getattr(student, "mtp", None)
    if head is not None and hasattr(head, "fc_hidden"):  # the Qwen4 head (--ref-mtp-logits runs it), graph_mtp names
        layer = head.layers[0]
        hooks += [head.pre_fc_norm_embedding.register_forward_hook(after("mtp_enorm")),
                  head.pre_fc_norm_hidden.register_forward_hook(after("mtp_hnorm")),
                  layer.register_forward_pre_hook(before("mtp_eh_proj")),
                  layer.attn_hyper_connection.register_forward_hook(after("mtp_hc_attn_mix")),
                  layer.self_attn.register_forward_hook(after("mtp_attn_out")),
                  layer.self_attn.o_proj.register_forward_pre_hook(before("mtp_attn_pre_o")),
                  layer.self_attn.indexer.register_forward_hook(after("mtp_indexer_topk")),
                  layer.mlp_hyper_connection.register_forward_hook(after("mtp_hc_ffn_mix")),
                  layer.mlp.register_forward_hook(after("mtp_ffn_out")),
                  layer.register_forward_hook(after("mtp_h_nextn")),
                  head.hyper_connection_mixer.register_forward_hook(after("mtp_result_norm"))]
    return hooks


def serve_export_only(latents: dict, layout: dict, a) -> list[str]:
    """Make an ``--export-only`` class compute with what the GGUF holds for it; returns the GGUF names changed.

    Training serves such a class in full precision and the exporter quantizes it on the way out, so the student as
    trained is not the file. Here each of its targets is encoded exactly as the exporter does (the same function) and
    the decoded values are written into the latent, in float32. Building the student with the class quantized instead
    is NOT the file: a folded latent is stored fp16, and re-folding then rounding moved the top-K threshold in 9 % of
    the rows of a tiny Qwen4 embedding, one trit each (found as a jump in opencoti's engine gate, 2026-12-16).
    Ternary targets only (the embedding of a full-ternary plan); anything else is refused.
    """
    from .fakequant import FLOAT_TYPES, TERNARY_TYPES, Codec
    from .imatrix import load as load_imatrix
    from .qad_export import _ternary_tensor
    from .ternary import HadamardBasis

    export_only = set(a.export_only.split(",")) if a.export_only else set()
    codec = Codec(Path(a.llama_cpp))  # as export_gguf builds it
    fpath = Path(a.imatrix).with_name("imatrix.folded.pt") if a.imatrix not in ("", "none", "auto") else None
    imatrix_folded = load_imatrix(fpath) if fpath is not None and fpath.exists() else None
    done = []
    for g, t in layout["targets"].items():
        if t.get("cls") not in export_only or t["type"] in FLOAT_TYPES:
            continue
        lat = latents.get(t["src"]) if t["mapping"] == "direct" else None
        if lat is None or lat.basis is not None or lat.segments or t["type"] not in TERNARY_TYPES:
            raise SystemExit(f"--ref-ids: export-only target {g} ({t['type']}, {t['mapping']}) is not a plain ternary "
                             "tensor of an unquantized latent: no reference for it yet")
        if t["colperm"] is not None:
            raise SystemExit(f"--ref-ids: export-only target {g} has a column permutation: not handled")
        cols = int(lat.param.shape[-1])
        w = lat.param.data.float().reshape(-1, cols).clone()
        rows = t["rows"].long()
        _, dec = _ternary_tensor(g, t, w[rows].cpu(), "export-only", {}, codec, layout, imatrix_folded)
        w[rows] = HadamardBasis(cols, block=layout["hadamard_block"]).unfold(torch.from_numpy(dec)).to(w)
        lat.param.data = w.reshape(lat.param.shape)  # float32: the unfolded values do not fit fp16 exactly
        lat.touch()
        done.append(g)
    return done


def q8_act_hooks(student, latents: dict, head_name: str, say) -> tuple[list, dict, object]:
    """--ref-q8-act: round the input of every ternary matmul the way a CPU runtime does (opencoti #2960).

    The runtime multiplies the folded weight W' = fold(W[:, colperm]) by fold(x[colperm]) quantised to q8_0 (blocks
    of 32 along K, d = max|x| / 127, q = round(x / d) in [-127, 127], dequantised with d rounded to fp16). Here each
    ternary weight's F.linear input becomes unfold(q8(fold(x[colperm])))[inv], which is that product in the model
    basis. The head (served as the reference's float32 matmul) is left alone. Returns (hooks, hit counts, restore).
    """
    import torch.nn.functional as tf

    owners: dict = {}
    for name, lat in latents.items():
        if lat.basis is None or name == head_name or name.startswith("mtp."):
            continue
        mod_name, attr = name.rsplit(".", 1)
        mod = student.get_submodule(mod_name)
        if isinstance(mod, torch.nn.Embedding):  # a row lookup, not a matmul: the runtime rounds no activation there
            continue
        owners.setdefault(mod, []).append((attr, lat))
    live: dict[int, object] = {}
    hits: dict[str, int] = {}

    current: dict[int, list[int]] = {}

    def pre(module, args, items):  # after install()'s own pre-hook: the served tensors are in place
        del args
        current[id(module)] = []
        for attr, lat in items:
            t = module._parameters[attr]
            live[id(t)] = (t, lat)
            current[id(module)].append(id(t))

    def post(module, args, output):  # a served tensor lives for its module's forward only: once freed its id is
        del args                     # reused by later tensors, so the entries go with the forward
        for k in current.pop(id(module), []):
            live.pop(k, None)
        return output

    hooks = [m.register_forward_pre_hook(lambda mod, args, items=items: pre(mod, args, items))
             for m, items in owners.items()]
    hooks += [m.register_forward_hook(post, prepend=True) for m in owners]  # before install() restores the latent

    def q8(x: torch.Tensor, lat) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).float()
        if lat.colperm is not None:
            x2 = x2[:, lat.colperm.to(x2.device)]
        f = lat.basis.fold(x2)
        b = f.reshape(f.shape[0], -1, 32)
        d = b.abs().amax(-1, keepdim=True) / 127
        q = torch.where(d > 0, torch.round(b / torch.where(d > 0, d, torch.ones_like(d))), torch.zeros_like(b))
        f = (q.clamp(-127, 127) * d.half().float()).reshape(f.shape)
        u = lat.basis.unfold(f)
        if lat.inv is not None:
            u = u[:, lat.inv.to(u.device)]
        return u.reshape(shape).to(x.dtype)

    orig = tf.linear

    def linear(x, w, bias=None):
        hit = live.get(id(w))
        if (hit is None or hit[0] is not w) and getattr(w, "_base", None) is not None:
            hit = live.get(id(w._base))
            hit = hit if hit is not None and hit[0] is w._base else None
        elif hit is not None and hit[0] is not w:
            hit = None
        lat = hit[1] if hit is not None else None
        if lat is not None:
            if x.shape[-1] != lat.cols:
                raise SystemExit(f"--ref-q8-act: {lat.name} matched an input of width {x.shape[-1]}, not {lat.cols}")
            hits[lat.name] = hits.get(lat.name, 0) + 1
            x = q8(x, lat)
        return orig(x, w, bias)

    tf.linear = linear

    # fused MoE experts: the loop indexes the 3D weights with a tensor (a copy, not a view of the served weight), so
    # F.linear cannot tell which latent it multiplies; their forward is replaced by the same loop with the rounding
    import types

    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        lat_gu, lat_dn = self._q8_lats
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            gate, up = orig(q8(hidden_states[tok], lat_gu), self.gate_up_proj[e]).chunk(2, dim=-1)
            h = orig(q8(self.act_fn(gate) * up, lat_dn), self.down_proj[e]) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, h.to(out.dtype))
        for lat in (lat_gu, lat_dn):
            hits[lat.name] = hits.get(lat.name, 0) + 1
        return out

    swapped = []
    for m, items in owners.items():
        by = dict(items)
        if "gate_up_proj" in by and "down_proj" in by and getattr(m, "gate_up_proj").dim() == 3:
            m._q8_lats = (by["gate_up_proj"], by["down_proj"])
            swapped.append((m, m.forward))
            m.forward = types.MethodType(experts_forward, m)
    for cfg in {id(c): c for c in (student.config, getattr(student.config, "text_config", None),
                                   student.get_decoder().config) if c is not None}.values():
        cfg._experts_implementation = "eager"  # the per-expert F.linear loop (the one this patch sees)
    say(f"REF_Q8_ACT q8_0 activations at {sum(len(v) for v in owners.values())} ternary weights (head and embedding "
        f"excluded; {len(swapped)} experts modules with their own loop)")

    def restore():
        tf.linear = orig
        for m, fwd in swapped:
            m.forward = fwd
            del m._q8_lats

    return hooks, hits, restore


def q8_small_hooks(student, export_json: str, say) -> tuple[dict, object]:
    """--ref-gguf-small: serve the small non-ternary tensors as the GGUF stores them (opencoti #2975).

    The all-ternary export keeps the hyper-connection mixers (hc_{attn,ffn}_{down,up,inject}, output_hc_down), the
    linear-attention a / b projections and the n-gram module's key / value projections as Q8_0 and its conv1d as F16;
    a runtime multiplies the Q8_0 ones with q8_0-rounded activations. Those weights are trained latents, already
    served at their Q8_0 value (#2978); here their F.linear input is q8_0-rounded (blocks of 32 along K,
    d = max|x| / 127, q = round(x / d), times d rounded to fp16), and the conv1d weight is rounded to fp16.
    The count of Q8_0 weights must equal the
    export manifest's (MTP block excluded), every one must be reached, else no reference. Returns (hits, restore).
    """
    import json

    import torch.nn.functional as tf

    def q8(t: torch.Tensor) -> torch.Tensor:
        shape = t.shape
        b = t.float().reshape(-1, shape[-1] // 32, 32)
        d = b.abs().amax(-1, keepdim=True) / 127
        q = torch.where(d > 0, torch.round(b / torch.where(d > 0, d, torch.ones_like(d))), torch.zeros_like(b))
        return (q.clamp(-127, 127) * d.half().float()).reshape(shape).to(t.dtype)

    types = json.loads(Path(export_json).read_text())["tensors"]
    n_layers = student.get_decoder().config.num_hidden_layers
    want = sum(1 for k, v in types.items() if (v.get("type") if isinstance(v, dict) else v) == "Q8_0"
               and "nextn" not in k and not k.startswith(f"blk.{n_layers}."))
    q8w, f16w = {}, {}
    for name, mod in student.named_modules():
        if "mtp" in name.split("."):
            continue
        leaf = name.rsplit(".", 1)[-1]
        parent = student.get_submodule(name.rsplit(".", 1)[0]) if "." in name else None
        ple = parent is not None and hasattr(parent, "norm_key") and hasattr(parent, "norm_conv")
        if isinstance(mod, torch.nn.Linear) and (
                leaf in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight", "in_proj_a",
                         "in_proj_b") or (ple and leaf in ("key_proj", "value_proj"))):
            q8w[name] = mod
        elif isinstance(mod, torch.nn.Conv1d) and ple:
            f16w[name] = mod
    say(f"REF_GGUF_SMALL {len(q8w)} Q8_0 weights in the model, {want} in the export manifest; {len(f16w)} F16 conv")
    if len(q8w) != want:
        raise SystemExit(f"--ref-gguf-small: {len(q8w)} Q8_0 weights matched, the export holds {want}")
    saved = {}
    with torch.no_grad():
        for name, mod in f16w.items():  # the Q8_0 ones are trained latents, served at their Q8_0 value already
            saved[name] = mod.weight.detach().clone()
            mod.weight.copy_(mod.weight.half().to(mod.weight.dtype))
    hits: dict[str, int] = {}
    live: dict[int, tuple] = {}  # these are latents too: the weight F.linear sees is the one served during the forward
    names = {id(m): n for n, m in q8w.items()}

    def pre(module, args):
        del args
        w = module._parameters["weight"]
        live[id(w)] = (w, names[id(module)])

    def post(module, args, output):
        del args
        live.pop(id(module._parameters["weight"]), None)
        return output

    hooks = [m.register_forward_pre_hook(pre) for m in q8w.values()]  # after install()'s own pre-hook
    hooks += [m.register_forward_hook(post, prepend=True) for m in q8w.values()]  # before install() restores it
    prev = tf.linear  # the --ref-q8-act patch when it is on (the two sets of weights are disjoint)

    def linear(x, w, bias=None):
        hit = live.get(id(w))
        n = hit[1] if hit is not None and hit[0] is w else None
        if n is not None:
            hits[n] = hits.get(n, 0) + 1
            x = q8(x)
        return prev(x, w, bias)

    tf.linear = linear

    def restore():
        tf.linear = prev
        for h in hooks:
            h.remove()
        with torch.no_grad():
            for name, w in saved.items():
                student.get_submodule(name).weight.copy_(w)
        missed = sorted(n for n in q8w if n not in hits)
        say(f"REF_GGUF_SMALL q8_0 inputs at {len(hits)} of {len(q8w)} Q8_0 weights ({sum(hits.values())} matmuls)")
        if missed:
            raise SystemExit(f"--ref-gguf-small: not reached {missed[:6]}; no reference written")

    return hits, restore


def write_ref_logits(student, head, a, latents: dict | None = None) -> None:
    """``--ref-ids``: float32 logits [T, V] of the student for one token id sequence (``--ref-logits`` .npy).

    The reference a runtime's logits for the exported GGUF are compared with: the student as export sees it, with
    each ``--export-only`` class replaced by the exporter's own encoding of it (serve_export_only), so it computes
    with the weights the GGUF holds; float error and the GGUF's F16 tensors are the only differences.
    ``--ref-dump DIR`` also saves what each block computes (ref_dump_hooks).
    """
    import numpy as np

    src = Path(a.ref_ids)
    ids = [int(t) for t in (src.read_text() if src.is_file() else a.ref_ids).replace(",", " ").split()]
    if not ids:  # an empty list becomes a float tensor and fails deep inside the embedding
        raise SystemExit(f"--ref-ids {a.ref_ids}: no token ids")
    cuda = a.device != "cpu"
    student.eval()
    hooks = ref_dump_hooks(student, Path(a.ref_dump)) if a.ref_dump else []
    # on CPU the same bf16 autocast the student trained under (CUDA: hidden_of's own); without it the bf16 rows of the
    # n-gram table meet float32 projections and the forward fails (Qwen4 PLE)
    f32 = getattr(a, "ref_float32", False) and not cuda
    if f32:  # a float32 body: on CPU only the n-gram table rows (Qwen4 PLE) are bf16, upcast where they leave
        tables = [m for n, m in student.named_modules() if n.endswith("ple_embedding")]
        hooks += [m.register_forward_hook(lambda _m, _i, out: out.float() if torch.is_tensor(out) else out)
                  for m in tables]
        say(f"REF_FLOAT32 body in float32, no autocast ({len(tables)} n-gram table outputs upcast)")
    q8_hits, q8_restore = None, None
    if getattr(a, "ref_q8_act", False):
        if not f32 or latents is None:
            raise SystemExit("--ref-q8-act needs --ref-float32 on CPU (and the latents)")
        q8_hooks, q8_hits, q8_restore = q8_act_hooks(student, latents, head.name, say)
        hooks += q8_hooks
    small_restore = None
    if getattr(a, "ref_gguf_small", ""):
        if not getattr(a, "ref_q8_act", False):
            raise SystemExit("--ref-gguf-small needs --ref-q8-act (the ternary matmuls rounded the same way)")
        _, small_restore = q8_small_hooks(student, a.ref_gguf_small, say)
    with torch.no_grad():
        # default on CPU: the bf16 autocast the student trained under (CUDA: hidden_of's own); the head stays float32
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=not cuda and not f32):
            h = hidden_of(student, torch.tensor([ids], device=a.device), cuda)
        logits = softcap(F.linear(h[0].float(), head.served().float()), getattr(a, "softcap", None))
        mtp_logits = None
        if a.ref_mtp_logits:  # the head's rows as a runtime's drafter computes them, teacher-forced
            if not has_mtp(student):
                raise SystemExit("--ref-mtp-logits: this student has no MTP head")
            x = torch.tensor([ids], device=a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                z = student.mtp(student.get_input_embeddings()(x), h, student.get_decoder().rotary_emb,
                                first_row=True)
            mtp_logits = softcap(F.linear(z[0].float(), head.served().float()), getattr(a, "softcap", None))
    for hook in hooks:
        hook.remove()
    if small_restore is not None:  # first: it wraps the --ref-q8-act patch
        small_restore()
    if q8_restore is not None:
        q8_restore()
        tern = [n for n, lat in latents.items()
                if lat.basis is not None and n != head.name and not n.startswith("mtp.")
                and not isinstance(student.get_submodule(n.rsplit(".", 1)[0]), torch.nn.Embedding)]
        n_t = len(tern)
        say(f"REF_Q8_ACT rounded inputs of {len(q8_hits)} of {n_t} ternary weights ({sum(q8_hits.values())} matmuls)")
        if len(q8_hits) < n_t:
            missed = sorted(n for n in tern if n not in q8_hits)
            say(f"REF_Q8_ACT not reached: {missed[:6]}{' ...' if len(missed) > 6 else ''}")
            raise SystemExit("--ref-q8-act: some ternary matmuls bypassed F.linear; no reference written")
    if a.ref_dump:
        say(f"REF_DUMP {a.ref_dump}: {len(list(Path(a.ref_dump).glob('*.npy')))} tensors")
    if mtp_logits is not None:
        Path(a.ref_mtp_logits).parent.mkdir(parents=True, exist_ok=True)
        np.save(a.ref_mtp_logits, mtp_logits.float().cpu().numpy())
        say(f"REF_MTP_LOGITS {a.ref_mtp_logits}: {tuple(mtp_logits.shape)} float32; row k = head fed (token k, "
            f"trunk streams of position k-1; zeros for k = 0) at position k, predicts token k+1")
    out = Path(a.ref_logits)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, logits.float().cpu().numpy())
    say(f"REF_LOGITS {out}: {tuple(logits.shape)} float32, argmax of the first 8 positions "
        f"{logits.argmax(-1)[:8].tolist()}")


def phase_export(a) -> None:
    """GGUF of the trained (or, without --load, the untrained = PTQ floor) student at the layout's plan.

    ``--mode bf16``: the source HF checkpoint with the trained tensors of ``--load`` written in (``--out-hf``).
    ``--mode qad --out-hf DIR``: the student as a plain HF checkpoint, every weight as it is served (export_dense).
    ``--ref-ids IDS --ref-logits F.npy``: no file exported; the student's logits for those ids (write_ref_logits).
    """
    if a.mode == "bf16":
        from .recovery import export_bf16

        if not (a.load and a.out_hf):
            raise SystemExit("--mode bf16 export needs --load CKPT and --out-hf DIR")
        export_bf16(Path(a.model), a.load, Path(a.out_hf), say)
        return
    from .qad_export import export_gguf

    if getattr(a, "imatrix_combine", None):
        raise SystemExit("--imatrix-combine is a train option: export uses the imatrix the run trained with "
                         "(--imatrix auto), or pass the combined imatrix.pt itself as --imatrix")
    layout = torch.load(a.layout, weights_only=False)
    if getattr(a, "ternary_type", ""):  # a PQ2_0-trained student exported as PTQ1_0 (same trits, same basis)
        from .layout import retype_ternary

        layout = retype_ternary(layout, a.ternary_type)
        say(f"TERNARY_TYPE every ternary target of {a.layout} exported as {a.ternary_type}")
    from .ternary import install_layout_signs

    install_layout_signs(layout, say)  # the prism.hadamard sign_values written are the installed table's
    if a.load:  # the imatrix training encoded with is part of the run: export must use the same one
        ck_meta = torch.load(a.load, map_location="cpu", weights_only=False, mmap=True)  # mapped: never 62 GB in RAM
        trained_with = ck_meta.get("imatrix", "none") or "none"
        del ck_meta
        if a.imatrix in ("", "auto"):
            a.imatrix = trained_with
        elif a.imatrix != trained_with:
            raise SystemExit(f"--imatrix {a.imatrix} differs from the one this run trained with ({trained_with})")
    elif a.imatrix in ("", "auto"):
        a.imatrix = "none"
    if a.ref_ids and not a.ref_logits:
        raise SystemExit("--ref-ids needs --ref-logits OUT.npy")
    student, latents, fp_params, _, head_name = build_student(a, layout)
    plan = protect_plan(a.protect, latents, layout) if getattr(a, "protect", "") else {}
    teacher = {n: latents[n].model_weight().to(torch.bfloat16).cpu() for n, src in plan.items() if src == "teacher"}
    if a.load:
        if a.init_from_gguf and a.init_fp_from_gguf:  # bm-905: a --train-classes checkpoint (before the save fix) lacks
            seed_fp_from_ternary_gguf(a.init_from_gguf, student, latents, layout, say, exact=False)  # its FROZEN fp
        load_state(a.load, latents, student, None, weights_only=True, mmap=True)  # 62 GB never held whole
    if getattr(a, "small_float", ""):
        if plan or a.ref_ids:
            raise SystemExit("--small-float is an export of its own (no --protect, no --ref-ids)")
        layout = small_float_layout(a.small_float, latents, layout, getattr(a, "small_float_keep", ""))
    if plan:
        layout = protect_export_layout(a, plan, teacher, latents, layout)
    elif a.init_latents:  # the untrained seed itself: the gate that a seeded run starts where the rounding ended
        seed_latents(a.init_latents, latents, say, layout)
    elif a.init_from_gguf:  # the untrained PrismML seed: step 0 of a --init-from-gguf run (bm-905)
        seed_from_ternary_gguf(a.init_from_gguf, latents, say, layout, a.ternary_method, delta_model=a.model,
                               delta_base=a.init_delta_base or None,
                               delta_alpha=a.init_delta_alpha if a.init_delta_base else 0.0)
        if a.init_fp_from_gguf:
            seed_fp_from_ternary_gguf(a.init_from_gguf, student, latents, layout, say, exact=False)
    if a.ref_ids:
        say(f"REF_EXPORT_ONLY served as exported: {serve_export_only(latents, layout, a)}")
        write_ref_logits(student, latents[head_name], a, latents)
        return
    if a.out_hf:  # bm-920: the student as a plain HF checkpoint (served weights), instead of a GGUF
        from .recovery import export_dense

        export_dense(student, latents, layout, Path(a.model), Path(a.out_hf), a.load or "", a.out_hf_dtype, say)
        return
    from .imatrix import load as load_imatrix
    from .imatrix import load_any

    imatrix = load_any(Path(a.imatrix), layout, Path(a.llama_cpp)) if a.imatrix != "none" else None
    fpath = Path(a.imatrix).with_name("imatrix.folded.pt") if imatrix else None
    imatrix_folded = load_imatrix(fpath) if fpath is not None and fpath.exists() else None
    if imatrix_folded is not None:
        check_folded_basis(imatrix_folded, fpath)
    frozen = None
    if a.init_from_gguf and a.init_fp_from_gguf and getattr(a, "train_classes", ""):
        named = {n: (p.numel(), "latent" if n in latents else "fp") for n, p in student.named_parameters()}
        tr, _ = freeze_plan(layout, named, a.train_classes.split(","), getattr(a, "train_norms", "no") == "yes",
                            a.mtp == "train")
        frozen = {n for n, t in tr.items() if not t}
    exact_fp = (exact_fp_sources(a.init_from_gguf, student, latents, layout, say, frozen=frozen)
                if a.init_from_gguf and a.init_fp_from_gguf else None)
    report = export_gguf(student, layout, Path(a.gguf), llama_cpp=Path(a.llama_cpp), device=a.export_device or a.device,
                         imatrix=imatrix, latents=latents, imatrix_folded=imatrix_folded,
                         file_type=a.file_type or None, exact_fp=exact_fp)
    if imatrix_folded is not None and report.get("prism_hadamard"):  # provenance of the ternary encodings
        import shutil

        shutil.copyfile(fpath, Path(a.gguf).with_suffix(".imatrix.folded.pt"))
    keys = ("type_counts", "verified", "verify_failures", "type_mismatches", "export_only", "seed_exact",
            "with_imatrix", "size_bytes", "seconds")
    print(json.dumps({k: report[k] for k in keys}, indent=1))


def build_parser() -> argparse.ArgumentParser:
    """The trainer's CLI parser (also used by tools that build the same student, e.g. omk_qad.kfac_seqa)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["cache", "evalset", "train", "export"], required=True)
    ap.add_argument("--ple-table", default="auto",
                    help="Qwen4 n-gram table (omk_qad.ple_table): auto = teacher from the host, student per-row "
                         "ternary; or dense | host | tern | a table file built by `omk_qad.ple_table build` (student)")
    ap.add_argument("--mode", choices=["qad", "bf16"], default="qad",
                    help="qad: fake-quantized latents per --layout; bf16: train the model's own bf16 weights in "
                    "--train-scope, no quantizer (omk_qad.recovery)")
    ap.add_argument("--bf16-latent", choices=["fp16", "bf16"], default="fp16",
                    help="bf16 mode: storage of the trained weights, between steps (--latent-dtype is QAD only)")
    ap.add_argument("--train-scope", default="gemma4", help="bf16 mode: gemma4 | classes:<a,b,...>")
    ap.add_argument("--train-router", action="store_true", help="bf16 mode, gemma4 scope: also train router.proj")
    ap.add_argument("--fp-lr-scale", choices=["none", "rms"], default="none",
                    help="bf16 mode: none = every fp (1-D) tensor at --fp-lr; rms = each tensor at --fp-lr x its rms, "
                         "so --fp-lr is the RELATIVE Adam step of every tensor (a gain of 32 moves like a gain of 1)")
    ap.add_argument("--lb-weight", type=float, default=0.0,
                    help="bf16 mode: Switch load-balance loss weight on the routers (0 = off; the second-run lever "
                         "when --router-gate stops a run)")
    ap.add_argument("--router-telemetry", default="auto", choices=("auto", "on", "off"),
                    help="per-eval routing load / entropy / top-1 flip per layer (auto: on when a router parameter "
                         "is trained)")
    ap.add_argument("--router-gate", default="",
                    help="top_ratio,entropy_ratio,top_abs (e.g. 1.5,0.85,0.25): checkpoint and stop the run when a "
                         "layer's routing concentrates vs the init eval; empty = off")
    ap.add_argument("--out-hf", default="", help="export: output HF checkpoint dir (must be new/empty). --mode bf16: "
                    "the trained tensors written into the source; --mode qad: the student's served weights (dense)")
    ap.add_argument("--out-hf-dtype", choices=["source", "bf16", "fp16", "fp32"], default="source",
                    help="--mode qad --out-hf: dtype of the 2-D weights (1-D params are always fp32)")
    ap.add_argument("--anchor", action="store_true", help="cache: add --model's top-K as the ANCHOR targets of the "
                    "anchor-role positions of an existing role cache (bf16 recovery: the original student)")
    ap.add_argument("--anchor-weight", type=float, default=1.0, help="train: weight of the anchor-role loss")
    ap.add_argument("--anchor-as-teacher", action="store_true",
                    help="train: distil anchor-role positions (2) from the teacher like role 1 (QAD of the model a "
                         "recovery SFT produced, on that SFT's role corpus); no --anchor cache pass needed")
    ap.add_argument("--ul-weight", type=float, default=1.0, help="train: unlikelihood weight on loop-role tokens "
                    "(--loss ce: the unlikelihood replaces the CE there; lead-in positions are not scored)")
    ap.add_argument("--pref-beta", type=float, default=0.0, help="train (--loss ce): > 0 = SimPO-style pair loss "
                    "softplus(-beta*(mean logp_pos - mean logp_loop - gamma)) on micro-batches of one loop row + one "
                    "positive row (--bs 2, pair-ordered data); replaces CE/unlikelihood (bm-898 sft13s)")
    ap.add_argument("--pref-gamma", type=float, default=0.5, help="train: --pref-beta margin, nats per token")
    ap.add_argument("--token-penalty", action="append", default=[], metavar="RULE",
                    help="train (--loss ce), repeatable: push a SET of tokens down where they should not come, on "
                    "top of the CE: weight * -log(1 - p(set)). "
                    "RULE = 'name=N;tokens=SET;at=SET|any;roles=1,2;weight=W'. "
                    "SET = ids '954,1454' | '@FILE' | 'prefix:STR' / 'contains:STR' / 'text:STR' (tokenizer pieces). "
                    "'at' = the TARGET tokens where the rule applies (default any scored position); roles default 1,2; "
                    "the target itself is never penalised. E.g. bm-898 `</` at reasoning ends: "
                    "'name=closer;at=101;tokens=contains:</;weight=1'; fences inside code arguments: "
                    "'name=argfence;roles=2;tokens=contains:```;weight=0.5'. "
                    "Logged per rule as train/tp_<name>_{n,p,loss}")
    ap.add_argument("--loop-weight", type=float, default=1.0, help="train: weight of loop (3) and lead-in (4) "
                    "positions in the weighted-mean loss (train/loop_share logs the realised share)")
    ap.add_argument("--model", required=True, help="HF model dir (weights) of the teacher / student base")
    ap.add_argument("--teacher-gguf", default="", help="cache: the teacher as a GGUF, run by libllama "
                    "(omk_qad.gguf_teacher); --model then gives the tokenizer only. No imatrix")
    ap.add_argument("--teacher-gguf-bin", default="", help="llama_topk binary (default omk_qad/llama_topk/llama_topk)")
    ap.add_argument("--teacher-ngl", type=int, default=999, help="--teacher-gguf: layers on the GPU")
    ap.add_argument("--teacher-ubatch", type=int, default=512, help="--teacher-gguf: tokens per decode")
    ap.add_argument("--layout", default="", help="omk_qad.layout output (.pt)")
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--gguf", default="")
    ap.add_argument("--ref-ids", default="", help="export: token ids (text, or a file of them) to write the student's "
                    "logits for, instead of a GGUF (the reference of a runtime gate)")
    ap.add_argument("--ref-logits", default="", help="export --ref-ids: output .npy, float32 [tokens, vocab]")
    ap.add_argument("--ref-float32", action="store_true", help="export --ref-ids on CPU: the decoder body in float32 "
                    "instead of the training's bf16 autocast (separates bf16 rounding from a runtime's own error)")
    ap.add_argument("--ref-q8-act", action="store_true", help="export --ref-ids --ref-float32: q8_0-round the input "
                    "of every ternary matmul in the folded basis, as a CPU runtime does (opencoti #2960)")
    ap.add_argument("--small-float", default="", help="export: write the Q8_0 non-ternary tensors (served values) "
                    "and the n-gram conv1d as BF16 or F32 instead (opencoti 57.127 #2977)")
    ap.add_argument("--small-float-keep", default="", help="export --small-float: regex of latent names whose Q8_0 "
                    "targets stay Q8_0 (e.g. '\\.shared_expert\\.': the shared experts exactly as trained)")
    ap.add_argument("--ref-gguf-small", default="", help="export --ref-ids --ref-q8-act: this export manifest's "
                    "Q8_0 / F16 non-ternary tensors served as the GGUF stores them, Q8_0 ones with q8_0 inputs (#2975)")
    ap.add_argument("--ref-mtp-logits", default="", help="export --ref-ids: also the MTP head's logits, one row per "
                    "token as a runtime's drafter pairs them (token k with the trunk hidden of k-1; zero for k = 0)")
    ap.add_argument("--ref-dump", default="", help="export --ref-ids: also save each block's outputs for those ids "
                    "into this directory (.npy, named like the runtime's graph dumps)")
    ap.add_argument("--file-type", default="",
                    help="export: general.file_type label (e.g. IQ2_XXS); default the layout's ftype")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ternary-type", default="", choices=("", "PQ2_0", "PTQ1_0", "KTQ3_0"),
                    help="export: every ternary target of the layout at this type (PQ2_0 <-> PTQ1_0, same trits; "
                    "KTQ3_0 = the bm-934 r15s16 GGUF type (v2, 112 B / 256) of a --grid-table r15s16 student, "
                    "provisional ggml id 151, omk_qad.ktq3_codec; an r15 student has no GGUF type: the 54 B v1 block "
                    "is retired)")
    ap.add_argument("--export-device", default="",
                    help="--phase export: device of the row encoder; the student stays on --device. --device cpu "
                         "--export-device cuda:0 = partial GPU offload: weights in RAM as bf16 + mmap'd checkpoint, "
                         "encodes in row chunks on a small GPU (bm-905: a 27B ternary export on a 24 GB card)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-order", choices=("shuffle", "cache"), default="shuffle",
                    help="order of the cached training rows: one seeded permutation (default), or the cache's own "
                    "order (the order of runs made before this flag; such runs resume in it)")
    # cache
    ap.add_argument("--data", default="",
                    help="comma list of path[=weight] (.txt | .jsonl/.parquet rows: ids | text | messages)")
    ap.add_argument("--roles-as-text", action="store_true",
                    help="cache: read .roles.jsonl --data windows as pre-tokenized text (pad stripped, packed to "
                         "--seq, every position distilled) instead of role-masked windows")
    ap.add_argument("--eval-roles", action="store_true",
                    help="cache: .roles.jsonl --eval-data as role windows; eval.pt keeps the masks and every eval "
                         "metric (and the lossless gate) scores only teacher-distilled positions")
    ap.add_argument("--eval-data", default="", help="comma list of eval files, one family each (name = file stem)")
    ap.add_argument("--n-seq", type=int, default=16000)
    ap.add_argument("--n-eval", type=int, default=32, help="eval rows per eval family")
    ap.add_argument("--eval-set", default="", help="evalset: the name of the role eval set to build beside --cache; "
                    "train: comma list of such sets, scored at their teacher-scored positions on every eval")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--shard", type=int, default=1000)
    ap.add_argument("--cache-bs", type=int, default=4)
    ap.add_argument("--cache-workers", type=int, default=1, help="cache: N processes (one per GPU) split the shards "
                    "(index %% N); worker 0 also builds the eval set + imatrix and writes cache.json when all are in")
    ap.add_argument("--cache-worker", type=int, default=0, help="cache: this process's worker index (0..N-1)")
    ap.add_argument("--imatrix-seqs", type=int, default=256, help="cache: training sequences the imatrix is "
                    "collected on (0 = none); saved as <cache>/imatrix.pt (+ imatrix.gguf with --layout)")
    ap.add_argument("--imatrix", default="auto", help="train: imatrix.pt weighting the encoders (auto = "
                    "<cache>/imatrix.pt if present; none = off); export: auto = the one the run trained with")
    ap.add_argument("--imatrix-combine", nargs="+", metavar="IMATRIX", default=None,
                    help="train: more imatrices (imatrix.pt or llama.cpp GGUF imatrix, e.g. the AtomicChat "
                         "imatrix.dat) summed with --imatrix -- sum(x^2) and counts add, as llama-imatrix --in-file "
                         "A --in-file B -- into <out>/imatrix.combined/{imatrix.pt,imatrix.gguf}, which training "
                         "and the export then use. Needs --layout (GGUF names map back through it)")
    ap.add_argument("--imatrix-convention", choices=["modelopt", "msq"], default="modelopt",
                    help="importance the ModelOpt IQ1/IQ2/Q8_0 encoders take from E[x^2]: modelopt = sqrt floored at "
                         "1e-4 of its mean (ModelOpt's choice); msq = E[x^2] itself, llama-quantize's convention "
                         "(bm-892: tested at model level on Gemma-4 26B-A4B)")
    ap.add_argument("--ggml-encode", default="",
                    help="comma list of ModelOpt types (e.g. IQ2_XXS,IQ2_S) to encode with libggml -- llama-quantize's "
                         "search, from --llama-cpp -- in training and export instead of ModelOpt (bm-892)")
    ap.add_argument("--iq2-llama-weights", action="store_true",
                    help="ModelOpt IQ2_XXS weights value i by imatrix[i] * sqrt(sigma2 + x_i^2), llama.cpp's weight, "
                         "instead of the imatrix alone (needs --imatrix-convention msq; bm-892)")
    ap.add_argument("--llama-cpp", default="/opt/llama.cpp",
                    help="llama.cpp checkout: libggml + gguf-py for the encoders and the export (overrides the "
                         "path the layout recorded)")
    # train
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--stop-at", type=int, default=0, help="end after this step, schedule unchanged")
    ap.add_argument("--skip-init-eval", action="store_true",
                    help="no step-0 eval (short test arms whose step-0 eval of the same seeds is already known)")
    ap.add_argument("--grid-levels", type=int, default=1, help="ternary latents trained on the symmetric integer "
                    "grid {-L..L} x d (same folded basis and 128-groups as PTQ1_0, so ternary is a nested subset; "
                    "training only, never exported). 1 = the ternary codec. bm-926 progressive test, phase 1")
    ap.add_argument("--grid-table", default="", choices=["", "r15", "r15s16"],
                    help="bm-934 KTQ3_0: ternary latents trained on a "
                    "fixed integer level table x d per 128-group (r15 = {0,+-1,+-2,+-3,+-5}, the 3*t1 + 2*t2 two-trit "
                    "code), same folded basis as PTQ1_0; r15s16 = the same levels, fp16 per 256 x 3-bit per 16. "
                    "Export: served weights (--phase export --out-hf) for both; GGUF (--ternary-type KTQ3_0) for "
                    "r15s16 only (KTQ3_0 v2)")
    ap.add_argument("--data-skip", type=int, default=0, help="fresh run: start the data cursor this many rows into the "
                    "order (a resume continues from the checkpoint's rows_done). bm-926 progressive test: phase 3 of "
                    "a two-phase arm trains on the rows after phase 1's, as one run of the summed steps would")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5, help="Bolt QAD peak LR")
    ap.add_argument("--min-lr", type=float, default=1e-7)
    ap.add_argument("--decay-start", type=int, default=0,
                    help="hold --lr through this step, then cosine to --min-lr at the last step "
                         "(warmup-stable-decay, bm-898 a2h); 0 = cosine from the end of warmup")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--fp-lr", type=float, default=1e-5)
    ap.add_argument("--indexer-loss", type=float, default=0.0,
                    help="train Qwen4's sparse-attention indexer: weight of its DSA loss (KL of its group scores to "
                         "the block's own dense attention mass; omk_qad.indexer_loss); needs 'indexer' trained")
    ap.add_argument("--indexer-queries", type=int, default=64, help="--indexer-loss: sampled queries per row and block")
    ap.add_argument("--lr-by-type", default="", metavar="TYPE=MULT,...",
                    help="latent lr = --lr x MULT of the latent's GGUF export type, e.g. Q6_K=0.1,Q8_0=0.03 "
                         "(bm-935; unlisted types x1; fp params keep --fp-lr)")
    ap.add_argument("--ternary-scale-only", default="", metavar="REGEX",
                    help="ternary latents whose name matches train ONLY their per-128-group scales: the trits stay "
                         "the seed's (the latent must be exactly trits x scale, e.g. kfac_round --polish seeds; "
                         "checked at start); bm-935. e.g. '^model\\.layers\\.\\d+\\.mlp\\.experts\\.'")
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--beta1", type=float, default=0.0,
                    help="momentum of the normalised Adafactor update (0 = momentum-free, as before; e.g. 0.9)")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches of --bs rows per update (gradient sum)")
    ap.add_argument("--state-dtype", default="fp32", choices=sorted(STATE_DTYPES),
                    help="storage of the --accum gradient sum and the --beta1 momentum")
    ap.add_argument("--state-device", default="gpu", choices=["gpu", "cpu"],
                    help="where the --beta1 momentum lives: cpu = pinned host RAM, each slice moved to the GPU for its "
                    "update and back (same arithmetic; for momentum that does not fit next to the model, bm-935)")
    ap.add_argument("--clip", type=float, default=1.0, help="max RMS of one tensor's (expert's) normalized update")
    ap.add_argument("--loss", choices=sorted([*DISTILL, "ce"]), default="jaccard",
                    help="distillation loss over the teacher top-K + rest: jaccard | kl = KL(t||s) | rkl = KL(s||t); "
                    "ce = SFT: cross-entropy on the scored positions of --sft-data, no teacher targets")
    ap.add_argument("--sft-data", default="", help="--loss ce: comma list of .roles.jsonl (omk_qad.rollouts) whose "
                    "rows are the training data (--cache then gives only seq and the optional --eval-set sets)")
    ap.add_argument("--sft-eval", default="", help="--loss ce (required): comma list of .roles.jsonl held-out rows of "
                    "the SFT corpus (not in --sft-data); every eval is CE on them per source. The cache's eval rows "
                    "are not used; --eval-set adds teacher-KL sets as a distillation diagnostic")
    ap.add_argument("--ce-weight", type=float, default=0.0, help="Bolt: no CE term")
    ap.add_argument("--loss-chunk", type=int, default=1024, help="tokens per head/loss chunk (bounds logits memory)")
    ap.add_argument("--mtp", choices=["train", "freeze"], default="train",
                    help="MTP head (when the layout carries one): distill it (trunk detached) or keep it frozen")
    ap.add_argument("--mtp-weight", type=float, default=0.3, help="weight of the MTP distillation loss")
    ap.add_argument("--latent-dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--latent-min", type=int, default=1 << 20, help="2-D+ tensors at least this big are latents")
    ap.add_argument("--ternary-method", default="top:86", help="ternarizer of PQ2_0 / PTQ1_0 tensors: top:K | opt")
    ap.add_argument("--export-only", default="embedding", help="classes quantized at export only, not in training")
    ap.add_argument("--ggml-refresh", type=int, default=1, help="re-encode libggml-typed segments every N steps")
    ap.add_argument("--no-track-move", action="store_true",
                    help="do not compare re-encoded payloads with the ones they replace (move/* served-weight "
                         "movement metrics, moved_weights / compared_weights stats; on by default, bm-903)")
    ap.add_argument("--refresh", type=int, default=1,
                    help="re-encode GPU-typed segments (ModelOpt IQ1_S/IQ1_M, native IQ2/IQ3/IQ4/Q8_0) every N steps "
                         "instead of every update")
    ap.add_argument("--gate", type=float, default=0.01, help="max top-K KL of the unquantized student (lossless gate)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-every-after", default="", metavar="STEP:N",
                    help="after STEP, eval every N steps counted from STEP (up to STEP: --eval-every); runtime arg")
    ap.add_argument("--save-every", type=int, default=100, help="rolling last.pt every N steps")
    ap.add_argument("--save-minutes", type=float, default=20.0, help="... and at least every M minutes")
    ap.add_argument("--background-save", action="store_true",
                    help="rank 0 copies the state to host RAM, a thread writes the checkpoint (GPUs keep training)")
    ap.add_argument("--snapshot-every", type=int, default=100,
                    help="also keep numbered ckpt_stepN.pt every N steps (0 = off); last.pt alone is overwritten")
    ap.add_argument("--snapshot-keep", type=int, default=4, help="newest numbered snapshots kept (0 = all)")
    ap.add_argument("--guard-ratio", type=float, default=0.0, help="divergence guard: loss above this x the EMA "
                    "of healthy losses counts as diverging (0 = off); see Guard")
    ap.add_argument("--guard-patience", type=int, default=3, help="consecutive diverging steps before a rollback")
    ap.add_argument("--guard-every", type=int, default=25, help="healthy steps between in-memory rollback snapshots")
    ap.add_argument("--guard-cut", type=float, default=0.5, help="LR scale factor applied at each rollback")
    ap.add_argument("--guard-max", type=int, default=4, help="rollbacks before the run fails (GUARD_FAIL)")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--branch", default="", help="stage-2 branch name (each variant of stage 2 is its own branch)")
    ap.add_argument("--init-from", default="", help="stage 2: stage-1 final.pt (default <out>/stage1/final.pt)")
    ap.add_argument("--keep-init-classes", default="",
                    help="stage 2: comma list of layout classes kept at their untrained start (not loaded from "
                         "--init-from): scores a checkpoint with those classes reset (bm-926 attention test)")
    ap.add_argument("--init-latents", default="", help="train (fresh run) / export (no --load): directory of "
                    "omk_qad.kfac_round --save-latents files; the routed gate_up latents start from that rounding's "
                    "W_adj instead of W0 (bm-892 seeded QAD)")
    ap.add_argument("--init-from-gguf", default="", help="train (fresh run) / export (no --load): a PrismML ternary "
                    "GGUF (PQ2_0 / PTQ1_0 + prism.hadamard); every ternary latent starts at that file's trits x d "
                    "(folded basis). Needs a layout carrying the file's sign table (hadamard_signs); census must match "
                    "(bm-905 Bonsai-2 init)")
    ap.add_argument("--init-delta-base", default="", help="with --init-from-gguf: stock base HF dir; every ternary "
                    "latent gets + alpha * fold(W_model - W_base) (delta seed, bm-905)")
    ap.add_argument("--init-delta-alpha", type=float, default=1.0, help="delta seed scale (with --init-delta-base)")
    ap.add_argument("--init-mtp-from-gguf", default="", help="with --init-from-gguf: a PrismML -mtp GGUF whose MTP "
                    "(nextn) head seeds the student's MTP head (Q4_0 dequantized, norms +1 inverted; bm-905)")
    ap.add_argument("--init-fp-from-gguf", action="store_true", help="with --init-from-gguf: every non-ternary tensor "
                    "the file has (norms, ssm_a/dt/conv1d/norm, small_proj) seeds the student too (embedding + MTP "
                    "stay the model's; bm-905)")
    ap.add_argument("--train-classes", default="", help="train only these layout classes (comma list, e.g. "
                    "attention,linear_attn); every other latent / fp param stays at its seed: no gradient, no "
                    "optimizer state, payloads encoded once (bm-905)")
    ap.add_argument("--train-norms", choices=["yes", "no"], default="no", help="with --train-classes: RMSNorm weights "
                    "train too (default no)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--sft-epochs", type=int, default=1,
                    help="--loss ce: passes over --sft-data in ONE run, one after the other, each its own seeded "
                    "permutation (pass 0 = the single-pass order); the run may then take up to epochs x rows steps "
                    "(bm-889 sft10)")
    ap.add_argument("--cache-epochs", type=int, default=1,
                    help="passes over the KD cache in ONE run, each its own seeded permutation (pass 0 = the "
                    "single-pass order); the run may then take up to epochs x n_seq / bs steps (bm-903)")
    ap.add_argument("--sft-weights", default="", help="--loss ce: name=weight,... per training source (names as "
                    "train/src/<name>); scales each row's CE for the gradient only (logged loss and guard unweighted)")
    ap.add_argument("--source-window", type=int, default=32,
                    help="per-source loss telemetry (train/src*, train/loss_fixmix): rows per source in the running "
                    "mean; 0 turns it off")
    ap.add_argument("--wandb-project", default="", help="W&B project (default $WANDB_PROJECT or omk-qad). W&B is on "
                    "by itself when a key exists (WANDB_API_KEY or ~/.netrc); naming any --wandb-* makes it required")
    ap.add_argument("--wandb-name", default="", help="W&B run name (default <run>-<student>-<stage>)")
    ap.add_argument("--wandb-entity", default="", help="W&B entity (default $WANDB_ENTITY)")
    ap.add_argument("--no-wandb", action="store_true", help="no W&B even when a key exists")
    ap.add_argument("--allow-change", nargs="*", default=[], metavar="KEY[=VALUE]",
                    help="train: run-critical settings allowed to differ from the run's identity.json / checkpoint")
    ap.add_argument("--load", default="", help="train: resume from this full checkpoint (default: <run>/last.pt "
                    "if present); export: checkpoint whose weights to export")
    ap.add_argument("--eval-ckpt", default="", help="train, a new --out, one process: no training. Load this "
                    "checkpoint's weights, run one eval of the cache's eval set (tag ckpt), write <out>/eval_ckpt.json")
    ap.add_argument("--protect", default="", help="layout classes served at full precision instead of "
                    "through their quantizer, CLS[=latent|teacher],...: latent = as trained (default), teacher = the "
                    "weight of --model. With --eval-ckpt: reads a mixed layout (e.g. ternary experts, attention at "
                    "6-8 bits) before it is exported or trained; with --phase export: writes that mixed GGUF "
                    "(--protect-types)")
    ap.add_argument("--protect-types", default="", help="with --phase export --protect: GGUF type of the protected "
                    "classes, a bare default plus CLS=TYPE overrides (default Q6_K), e.g. Q6_K,shared_experts=Q8_0")
    ap.add_argument("--dp", type=int, default=1,
                    help="train: data parallel over N GPUs (cuda:0..N-1; --device cpu: N gloo processes), one full "
                         "replica each, gradients all-reduced inside backward (omk_qad.dp). An update is N x --accum "
                         "micro-batches of --bs rows: the same as --accum N*A on one GPU (--steps still counts "
                         "updates). Also accepts torchrun's RANK / WORLD_SIZE / LOCAL_RANK")
    ap.add_argument("--dp-reduce-dtype", choices=sorted(_dp.REDUCE_DTYPES), default="fp32",
                    help="--dp: dtype of the gradient all-reduce (bf16 halves the traffic; fp32 = bit-equal to "
                         "--accum on one process with fp32 latents)")
    ap.add_argument("--dp-check-every", type=int, default=25,
                    help="--dp: compare the ranks' full training state (DP_CHECK) every N steps (always for the "
                         "first 20 steps of a segment and before every checkpoint)")
    ap.add_argument("--dp-timeout-min", type=float, default=30.0,
                    help="--dp: timeout of a gradient collective (a dead-man switch; control waits up to 6 h)")
    return ap


def main(argv=None) -> None:
    """CLI entry point."""
    ap = build_parser()
    a = ap.parse_args(argv)
    if getattr(a, "init_latents", "") and getattr(a, "init_from_gguf", ""):
        raise SystemExit("--init-latents and --init-from-gguf are two different step-0 students: pass one")
    if getattr(a, "init_fp_from_gguf", False) and not getattr(a, "init_from_gguf", ""):
        raise SystemExit("--init-fp-from-gguf seeds from the --init-from-gguf file: pass both")
    if getattr(a, "init_delta_base", "") and not getattr(a, "init_from_gguf", ""):
        raise SystemExit("--init-delta-base is a delta on top of --init-from-gguf: pass both")
    _CLI.update(argv=list(sys.argv[1:] if argv is None else argv), parser=ap)
    env = _dp.torchrun_env()
    if a.dp > 1 or env is not None:
        dp_refusals(a, env)
        if env is None:  # the --dp supervisor: one worker process per rank (omk_qad.dp.supervise)
            code = _dp.supervise(a, _CLI["argv"], run_dir_of(a))
            if code:
                raise SystemExit(code)
            return
        if a.dp == 1:  # torchrun without --dp: the world size is the launcher's
            a.dp = env[1]
        ctx = _dp.init_worker(a, env)
        _main_phase(a)
        ctx.shutdown()  # only after success: a failing rank leaves its groups to the process exit (a peer may block)
        return
    _main_phase(a)


def dp_refusals(a, env: tuple[int, int, int] | None) -> None:
    """What data parallel v1 does not support (refused before any process or GPU is touched)."""
    if a.phase != "train":
        raise SystemExit(f"QAD_REFUSED --dp: data parallel is a train-phase option (--phase {a.phase} runs on one "
                         "process)")
    if a.dp < 1:
        raise SystemExit(f"QAD_REFUSED --dp {a.dp}: must be >= 1")
    if env is not None and a.dp not in (1, env[1]):
        raise SystemExit(f"QAD_REFUSED --dp {a.dp} under a launcher with WORLD_SIZE {env[1]}")
    if a.device not in ("cpu", "cuda", "cuda:0"):
        raise SystemExit(f"QAD_REFUSED --dp with --device {a.device}: rank r uses cuda:r (choose GPUs with "
                         "CUDA_VISIBLE_DEVICES), or --device cpu")
    if a.mode == "bf16" and (a.lb_weight > 0 or a.router_gate or a.router_telemetry == "on"):
        raise SystemExit("QAD_REFUSED --dp: --lb-weight / --router-gate / --router-telemetry on need cross-rank "
                         "router reductions (not in data parallel v1)")
    if a.pref_beta > 0 and a.bs != 2:
        raise SystemExit("QAD_REFUSED --dp with --pref-beta: the pair loss needs its two rows in one micro-batch "
                         "(--bs 2 per rank)")


def _main_phase(a) -> None:
    """Process-wide encoder options, then the phase (every rank of a data-parallel run runs this)."""
    if a.token_penalty:
        if a.loss != "ce":
            raise SystemExit("--token-penalty needs --loss ce")
        vocab = None
        if any(k in r for r in a.token_penalty for k in ("prefix:", "contains:", "text:")):
            from transformers import AutoTokenizer
            vocab = AutoTokenizer.from_pretrained(getattr(a, "tokenizer", None) or a.model).get_vocab()
        set_token_penalties([parse_token_penalty(r, vocab) for r in a.token_penalty])
        for rule in _TP["rules"]:
            at = "any" if rule["at"] is None else rule["at"].tolist()[:8]
            print(f"token penalty {rule['name']}: weight {rule['weight']} roles {rule['roles']} at {at} on "
                  f"{len(rule['neg'])} tokens {rule['neg'].tolist()[:12]}{' ...' if len(rule['neg']) > 12 else ''}")
    from .imatrix import set_convention

    set_convention(a.imatrix_convention)
    if a.ggml_encode:
        from .fakequant import force_ggml

        print(f"encoders: libggml ({a.llama_cpp}) for {sorted(force_ggml(a.ggml_encode.split(',')))}", flush=True)
    if a.iq2_llama_weights:
        from .fakequant import MODELOPT_TYPES, NATIVE_TYPES, use_llama_weights

        if a.imatrix_convention != "msq":
            raise SystemExit("--iq2-llama-weights needs --imatrix-convention msq (llama.cpp's qw is E[x^2] itself)")
        if "IQ2_XXS" in NATIVE_TYPES:  # omk_qad.iq2 IS llama.cpp's encoder, weights included (bm-896)
            print("--iq2-llama-weights: no-op, IQ2_XXS is encoded by omk_qad's own llama.cpp-exact CUDA kernel",
                  flush=True)
        elif "IQ2_XXS" not in MODELOPT_TYPES:
            raise SystemExit("--iq2-llama-weights: IQ2_XXS is in --ggml-encode (libggml already weights it so)")
        else:
            print(f"encoders: ModelOpt with llama.cpp weights for {sorted(use_llama_weights(['IQ2_XXS']))}",
                  flush=True)
    {"cache": phase_cache, "evalset": phase_evalset, "train": phase_train, "export": phase_export}[a.phase](a)


if __name__ == "__main__":
    main()
