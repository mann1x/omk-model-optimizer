# SPDX-License-Identifier: Apache-2.0
"""Per-language coding prompts for an on-policy corpus, each with a re-fetchable rowmap record.

Per-language coding prompts for an on-policy corpus (``omk_qad.replay generate`` prompt format), with a rowmap
record for every source row taken: repo, revision, path, byte offset, length, sha256 (re-fetchable by HTTP Range).

Sources, in order, per language until ``--per-lang`` (+ ``--eval-per-lang`` held out):
  nemotron    rows kept by ``lang_scan.py`` from nvidia/Nemotron-SFT-OpenCode-v1 (agentic, opencode harness): the
              prompt is the system + first user turn, with the row's tools in OpenAI form; only rows whose prompt
              names exactly one target language
  magicoder   ise-uiuc/Magicoder-OSS-Instruct-75K (MIT): ``problem`` as the user turn
  commit      bigcode/commitpackft (MIT): the file before a real commit + its message, as an edit request
A language short of Nemotron rows is filled half Magicoder, half commits (commits only when Magicoder has none).

  python -m omk_qad.code_prompts --scan DIR --magicoder oss.jsonl --magicoder-rev SHA --commitpack DIR \
      --commitpack-rev SHA --langs go,rust,java,csharp,cpp,typescript[,python] --per-lang 400 --eval-per-lang 20 \
      --sampler '{...}' --max-tokens 24576 --out code.train.jsonl --eval-out code.eval.jsonl
writes <out>, <eval-out>, <out>.rowmap.jsonl (train and eval rows, split field) and <out>.stats.json.
"""
import argparse
import glob
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

FENCE = {"go": "go", "rust": "rust", "java": "java", "csharp": "csharp", "cpp": "cpp", "typescript": "typescript",
         "python": "python"}
SKIP_MSG = re.compile(r"^(merge|bump|version|release|typo|fix typo|update readme|\d+\.\d+)", re.IGNORECASE)


def oa_tools(tools) -> list:
    """Tool schemas in OpenAI ``tools`` form (``{type: function, function: ...}``)."""
    out = []
    for t in tools or []:
        if "function" in t:
            out.append(t)
        elif t.get("id") and t.get("id") != "invalid":
            schema = (t.get("inputSchema") or {}).get("jsonSchema") or {"type": "object", "properties": {}}
            schema = {k: v for k, v in schema.items() if k != "$schema"}
            out.append({"type": "function", "function": {"name": t["id"], "description": t.get("description", ""),
                                                          "parameters": schema}})
    return out


def lines_with_offsets(path: Path):
    """Yield (byte offset, raw line) of a JSONL file, for rowmap records."""
    off = 0
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            yield i, off, line
            off += len(line)


def nemotron(scan: Path, langs: set) -> dict:
    """Nemotron code prompts per language from a lang_scan output."""
    out = {}
    for mp in sorted(glob.glob(str(scan / "*.rowmap.jsonl"))):
        rows = open(mp.replace(".rowmap.jsonl", ".rows.jsonl"), "rb")
        for rec_line in open(mp):
            rec = json.loads(rec_line)
            raw = rows.readline()
            if len(rec["langs"]) != 1 or rec["langs"][0] not in langs:
                continue
            if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
                raise SystemExit(f"rows/rowmap out of step in {mp} at line {rec['line']}")
            r = json.loads(raw)
            msgs = r.get("messages") or []
            sys_m = [m for m in msgs[:1] if m.get("role") == "system"]
            user = next((m for m in msgs if m.get("role") == "user"), None)
            if not user:
                continue
            body = {"messages": [{"role": m["role"], "content": m["content"]} for m in [*sys_m, user]]}
            tl = oa_tools(r.get("tools"))
            if tl:
                body["tools"] = tl
            src = {k: rec[k] for k in ("repo", "rev", "path", "offset", "length", "sha256", "url")}
            out.setdefault(rec["langs"][0], []).append(("nemotron", src, body))
    return out


def magicoder(path: Path, rev: str, langs: set) -> dict:
    """Magicoder prompts per language (pinned revision)."""
    out = {}
    for i, off, line in lines_with_offsets(path):
        r = json.loads(line)
        lang, p = r.get("lang"), (r.get("problem") or "").strip()
        if lang in langs and 200 <= len(p) <= 8000:
            src = {"repo": "ise-uiuc/Magicoder-OSS-Instruct-75K", "rev": rev, "path": path.name, "offset": off,
                   "length": len(line), "sha256": hashlib.sha256(line).hexdigest(), "line": i}
            out.setdefault(lang, []).append(("magicoder", src, {"messages": [{"role": "user", "content": p}]}))
    return out


def commits(d: Path, rev: str, langs: set) -> dict:
    """Commit-message coding tasks per language (pinned revision)."""
    up = {"csharp": "c#", "cpp": "c++"}
    out = {}
    for lang in langs:
        f = d / f"{lang}.jsonl"
        if not f.is_file():
            continue
        for i, off, line in lines_with_offsets(f):
            r = json.loads(line)
            old, msg = r.get("old_contents") or "", (r.get("message") or r.get("subject") or "").strip()
            if not (300 <= len(old) <= 7000) or len(msg) < 15 or SKIP_MSG.match(msg):
                continue
            p = (f"Here is `{r.get('old_file')}` from our repository:\n\n```{FENCE[lang]}\n{old.rstrip()}\n```\n\n"
                 f"{msg}\n\nMake this change and show the updated code.")
            src = {"repo": "bigcode/commitpackft", "rev": rev, "path": f"data/{up.get(lang, lang)}/data.jsonl",
                   "offset": off, "length": len(line), "sha256": hashlib.sha256(line).hexdigest(), "line": i}
            out.setdefault(lang, []).append(("commit", src, {"messages": [{"role": "user", "content": p}]}))
    return out


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="omk_qad.code_prompts")
    ap.add_argument("--scan", required=True)
    ap.add_argument("--magicoder", required=True)
    ap.add_argument("--magicoder-rev", required=True)
    ap.add_argument("--commitpack", required=True)
    ap.add_argument("--commitpack-rev", required=True)
    ap.add_argument("--langs", default="go,rust,java,csharp,cpp,typescript")
    ap.add_argument("--per-lang", type=int, default=400)
    ap.add_argument("--eval-per-lang", type=int, default=20)
    ap.add_argument("--sampler", default="{}")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--enable-thinking", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    for p in (out, Path(a.eval_out), out.with_suffix(".rowmap.jsonl")):
        if p.exists():
            raise SystemExit(f"{p} exists")
    rng = random.Random(a.seed)
    langs = set(a.langs.split(","))
    extra = json.loads(a.sampler) | {"chat_template_kwargs": {"enable_thinking": bool(a.enable_thinking)}}
    if a.max_tokens:
        extra["max_tokens"] = a.max_tokens
    pools = {"nemotron": nemotron(Path(a.scan), langs),
             "magicoder": magicoder(Path(a.magicoder), a.magicoder_rev, langs),
             "commit": commits(Path(a.commitpack), a.commitpack_rev, langs)}
    for by_lang in pools.values():
        for v in by_lang.values():
            rng.shuffle(v)
    need = a.per_lang + a.eval_per_lang
    train, ev, rowmap, stats = [], [], [], {}
    for lang in sorted(langs):
        take = pools["nemotron"].get(lang, [])[:need]
        short = need - len(take)
        mg, cm = pools["magicoder"].get(lang, []), pools["commit"].get(lang, [])
        n_mg = min(len(mg), short // 2 if cm else short)
        take = take + mg[:n_mg] + cm[:short - n_mg]
        if len(take) < need:
            raise SystemExit(f"{lang}: only {len(take)} rows for {need}")
        rng.shuffle(take)
        for k, (kind, src, body) in enumerate(take):
            split = "eval" if k < a.eval_per_lang else "train"
            rid = f"{src['repo']}@{src['rev']}:{src['path']}+{src['offset']}"
            row = {"id": f"code_{lang}/{hashlib.sha1(rid.encode()).hexdigest()[:12]}", "category": f"code_{lang}",
                   "kind": kind, "source": rid, "body": body | extra}
            (ev if split == "eval" else train).append(row)
            rowmap.append({"id": row["id"], "split": split, "lang": lang, "kind": kind, **src})
        stats[lang] = {"available": {k: len(v.get(lang, [])) for k, v in pools.items()},
                       "taken": dict(Counter(k for k, _, _ in take))}
    rng.shuffle(train)
    for path, rows in ((out, train), (Path(a.eval_out), ev), (out.with_suffix(".rowmap.jsonl"), rowmap)):
        with open(path, "w") as w:
            w.writelines(json.dumps(r) + "\n" for r in rows)
    out.with_suffix(".stats.json").write_text(json.dumps({"langs": stats, "args": vars(a)}, indent=1))
    print("CODE_PROMPTS train", len(train), "eval", len(ev), json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
