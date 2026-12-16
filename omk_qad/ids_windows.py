# SPDX-License-Identifier: Apache-2.0
"""Training windows (``.roles.jsonl``) straight from exact-token-id sequences (``ids_corpus`` / ``ids_trajectory``).

``rollouts`` builds windows by rendering chat text with a Jinja template. A corpus captured as token ids (a server
that renders with its own encoding, e.g. Qwen4 on vLLM) has no text to render: its ``seqs.<part>.jsonl`` rows already
are what the model saw and wrote. This turns them into the trainer's input:

  python -m omk_qad.ids_windows --seqs DIR/seqs.p1_train.jsonl [--seqs ...] --out DIR/train.roles.jsonl --seq 16384

Rows in: ``{id, part, category, prompt_ids, gen_ids}`` (one answered prompt) or ``{id, part, category, run, ids,
spans}`` (an agentic trajectory; ``spans`` = ``[start, end)`` of each generated turn). Roles: generated tokens are
scored (role 1, distilled against the teacher), everything else is context (role 0).

Windows: a sequence longer than ``--seq`` is cut by ``rollouts.windows`` (step ``--stride``, each window scores only
tokens no earlier window scored). Shorter ones are packed back to back, per group (part/category), with ``--sep``
(default: the pad / end-of-text token, which also resets Qwen4's n-gram context) between them, so a short answer
does not cost a ``--seq``-long forward of padding. A sequence that holds a ``--drop-tokens`` id is left out: image
and video placeholders stand for embeddings a text-only forward does not have. Window order is shuffled with
``--seed`` (the trainer reads a cache in file order).

``--cuts FILE`` (JSON ``{"part/id": generated tokens to keep}``, e.g. from the recipe's ``loop_cuts.py``): an answered
prompt whose turn ends in a degenerate loop keeps its generated tokens up to the cut, so the loop is neither scored
nor context. An id of the file that no row of its part carries is an error (a part that is not among ``--seqs``,
e.g. the eval split's ids while building the train windows, is ignored).

Writes ``OUT`` (``{id, ids, role}``, every row exactly ``--seq`` long) and ``OUT``'s ``.stats.json`` (windows, sha256,
windows per group, tokens by role, dropped sequences), data first, like ``rollouts``.
"""

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .rollouts import N_ROLES, TEACHER, windows

QWEN_PAD = 248044  # <|endoftext|>: pad, and the token Qwen4's PLE hash resets its n-grams on
QWEN_MEDIA = (248056, 248057)  # <|image_pad|>, <|video_pad|>


def seq_roles(row: dict) -> tuple[list[int], np.ndarray]:
    """Token ids and roles (1 on generated tokens) of one ``seqs`` row of either schema."""
    if "ids" in row:
        ids = list(row["ids"])
        roles = np.zeros(len(ids), np.int8)
        for start, end in row["spans"]:
            if not 0 <= start <= end <= len(ids):
                raise ValueError(f"{row.get('id')}: span [{start}, {end}) outside its {len(ids)} tokens")
            roles[start:end] = TEACHER
        return ids, roles
    ids = list(row["prompt_ids"]) + list(row["gen_ids"])
    roles = np.zeros(len(ids), np.int8)
    roles[len(row["prompt_ids"]) :] = TEACHER
    return ids, roles


def group_of(row: dict) -> str:
    """``part/category`` of an answered prompt; the part alone for a trajectory (its category is a task name)."""
    return str(row.get("part", "?")) if "ids" in row else f"{row.get('part', '?')}/{row.get('category', '?')}"


class GroupPacker:
    """Short sequences of one group share windows, ``sep`` between them."""

    def __init__(self, seq: int, pad: int, sep: int | None):
        """An empty window of ``seq`` tokens."""
        self.seq, self.pad, self.sep = seq, pad, sep
        self.ids: list[int] = []
        self.roles: list[np.ndarray] = []
        self.names: list[str] = []

    def add(self, name: str, ids: list[int], roles: np.ndarray) -> list[tuple[str, list[int], np.ndarray]]:
        """Add one sequence (``len(ids) <= seq``); returns the window it closed, if any."""
        gap = 1 if self.ids and self.sep is not None else 0
        out = self.flush() if len(self.ids) + gap + len(ids) > self.seq else []
        if self.ids and self.sep is not None:
            self.ids.append(self.sep)
            self.roles.append(np.zeros(1, np.int8))
        self.ids += ids
        self.roles.append(roles)
        self.names.append(name)
        return out

    def flush(self) -> list[tuple[str, list[int], np.ndarray]]:
        """The current window, padded (none when empty)."""
        if not self.ids:
            return []
        n = len(self.ids)
        roles = np.concatenate([*self.roles, np.zeros(self.seq - n, np.int8)])
        out = [("+".join(self.names), self.ids + [self.pad] * (self.seq - n), roles)]
        self.ids, self.roles, self.names = [], [], []
        return out


def build(paths: list[str], sink, seq: int, stride: int, pad: int, sep: int | None, drop: set[int],
          cuts: dict[str, int] | None = None) -> dict:
    """Stream every row of ``paths`` into windows; ``sink(group, name, ids, roles)`` takes each finished window."""
    stats = {"sequences": 0, "dropped": Counter(), "windowed": 0, "packed": 0, "tokens_by_role": [0] * N_ROLES,
             "groups": Counter(), "tokens": 0, "cut": 0, "cut_tokens": 0}
    cuts, seen, parts = dict(cuts or {}), set(), set()
    packers: dict[str, GroupPacker] = {}

    def emit(group, done):
        for name, ids, roles in done:
            if len(ids) != seq or len(roles) != seq:
                raise AssertionError(f"{name}: a window of {len(ids)} tokens")
            stats["groups"][group] += 1
            for q in range(N_ROLES):
                stats["tokens_by_role"][q] += int((roles == q).sum())
            sink(group, name, ids, roles)

    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                parts.add(str(row.get("part", "?")))
                key = f"{row.get('part', '?')}/{row.get('id')}"
                if key in cuts:
                    if "gen_ids" not in row or not 0 < cuts[key] <= len(row["gen_ids"]):
                        raise ValueError(f"--cuts {key}: not an answered prompt with more than {cuts[key]} tokens")
                    seen.add(key)
                    stats["cut"] += 1
                    stats["cut_tokens"] += len(row["gen_ids"]) - cuts[key]
                    row["gen_ids"] = row["gen_ids"][: cuts[key]]
                ids, roles = seq_roles(row)
                group, name = group_of(row), str(row.get("id", stats["sequences"]))
                if not (roles > 0).any():
                    stats["dropped"]["nothing_generated"] += 1
                    continue
                if drop and not drop.isdisjoint(ids):
                    stats["dropped"]["media_tokens"] += 1
                    continue
                stats["sequences"] += 1
                stats["tokens"] += len(ids)
                if len(ids) > seq:
                    stats["windowed"] += 1
                    done = [(f"{name}@{k}", x, r) for k, (x, r) in enumerate(windows(ids, roles, seq, stride, pad))]
                    emit(group, done)
                else:
                    stats["packed"] += 1
                    emit(group, packers.setdefault(group, GroupPacker(seq, pad, sep)).add(name, ids, roles))
    for group, packer in packers.items():
        emit(group, packer.flush())
    missing = sorted(k for k in set(cuts) - seen if k.split("/", 1)[0] in parts)
    if missing:
        raise ValueError(f"--cuts: no row for {missing[:5]} ({len(missing)} ids)")
    stats["dropped"], stats["groups"] = dict(stats["dropped"]), dict(sorted(stats["groups"].items()))
    return stats


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seqs", action="append", required=True, help="a seqs.<part>.jsonl file (repeatable)")
    ap.add_argument("--out", required=True, help="output .roles.jsonl")
    ap.add_argument("--seq", type=int, default=16384)
    ap.add_argument("--stride", type=int, default=0, help="window step of a long sequence (default seq // 2)")
    ap.add_argument("--pad", type=int, default=QWEN_PAD)
    ap.add_argument("--sep", type=int, default=None, help="token between packed sequences (default --pad; -1: none)")
    ap.add_argument("--drop-tokens", default=",".join(map(str, QWEN_MEDIA)),
                    help="leave out a sequence that holds one of these ids (default: image / video placeholders)")
    ap.add_argument("--seed", type=int, default=0, help="window order (-1: keep the build order)")
    ap.add_argument("--cuts", default="", help='JSON {"part/id": generated tokens to keep} (turns that end in a loop)')
    a = ap.parse_args()
    from .runctl import atomic_json

    sep = a.pad if a.sep is None else (None if a.sep < 0 else a.sep)
    drop = {int(t) for t in a.drop_tokens.split(",") if t.strip()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    spans: list[tuple[int, int]] = []
    with tempfile.NamedTemporaryFile("w+b", dir=out.parent, prefix=out.name + ".build.") as tmp:

        def sink(_group, name, ids, roles):
            data = (json.dumps({"id": name, "ids": ids, "role": roles.tolist()}) + "\n").encode()
            spans.append((tmp.tell(), len(data)))
            tmp.write(data)

        cuts = json.loads(Path(a.cuts).read_text()) if a.cuts else None
        stats = build(a.seqs, sink, a.seq, a.stride or a.seq // 2, a.pad, sep, drop, cuts)
        if not spans:
            raise SystemExit("no windows: every sequence was dropped or nothing was generated")
        order = list(range(len(spans)))
        if a.seed >= 0:
            random.Random(a.seed).shuffle(order)
        digest = hashlib.sha256()
        part = out.with_name(out.name + ".part")
        with open(part, "wb") as f:
            for k in order:
                tmp.seek(spans[k][0])
                data = tmp.read(spans[k][1])
                digest.update(data)
                f.write(data)
        part.replace(out)  # the data first: stats with complete=true never describe a file that is not there
    stats = {"windows": len(spans), "sha256": digest.hexdigest(), "complete": True, **stats, "seed": a.seed,
             "args": vars(a)}
    atomic_json(out.with_suffix(".stats.json"), stats)
    print(json.dumps({k: v for k, v in stats.items() if k != "args"}))


if __name__ == "__main__":
    main()
