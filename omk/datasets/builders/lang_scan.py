# SPDX-License-Identifier: Apache-2.0
"""Language scan of a remote JSONL: keep only the rows whose prompt targets given languages, with provenance.

Stream a remote JSONL (HF ``resolve`` URL) once, keep only the rows whose prompt targets given programming
languages, and write each kept row with its provenance: repo, revision, path, byte offset, length, sha256.

Nothing but the kept rows is stored, so a 6 GB file costs bandwidth, not disk. The rowmap record matches
``build_mix.py``'s (``--fetch-rows`` can re-fetch a row by Range and prove it by sha256).

  python lang_scan.py --repo nvidia/Nemotron-SFT-OpenCode-v1 --path general/data.jsonl \
      --langs go,rust,java,csharp,cpp,typescript --out DIR

Language detection looks at the prompt side only (question, agent_prompt, first user turn; never the
system prompt, whose harness boilerplate names languages in every row).
HF_TOKEN must be exported (gated / rate limits); it is sent as a header, never written.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

LANG_RX = {
    "go": r"\bgolang\b|\bgo (code|module|modules|program|function|struct|package|routine)s?\b|\bin go\b|\bgo\.mod\b|"
          r"\b[\w/-]+\.go\b|\bgoroutines?\b",
    "rust": r"\brust\b|\bcargo\b|\b[\w/-]+\.rs\b|\bcrates?\.io\b",
    "java": r"\bjava\b(?!script)|\b[\w/-]+\.java\b|\bspring boot\b|\bmaven\b|\bgradle\b",
    "csharp": r"\bc#|\.net\b|\b[\w/-]+\.cs\b|\bcsharp\b|\basp\.net\b",
    "cpp": r"\bc\+\+|\b[\w/-]+\.(cpp|cc|hpp)\b|\bcmake\b",
    "typescript": r"\btypescript\b|\b[\w/-]+\.tsx?\b|\btsconfig\b",
}


def prompt_text(r: dict) -> str:
    """The row's prompt text (user turns joined), the field the language filter reads."""
    parts = [str(r.get("question") or ""), str(r.get("agent_prompt") or "")[:4000]]
    for m in r.get("messages") or []:
        if m.get("role") == "user":  # not the system prompt: harness boilerplate ("cargo.toml") is in every row
            parts.append(str(m.get("content"))[:6000])
            break
    return "\n".join(parts)


def revision(repo: str, token: str) -> str:
    """The dataset repo's current commit sha (pinned into every rowmap record)."""
    req = urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}",
                                 headers={"Authorization": f"Bearer {token}"})
    return json.load(urllib.request.urlopen(req, timeout=60))["sha"]


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--langs", default=",".join(LANG_RX))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    token = os.environ["HF_TOKEN"]
    rx = {k: re.compile(LANG_RX[k], re.IGNORECASE) for k in a.langs.split(",")}
    rev = revision(a.repo, token)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.repo.replace('/', '__')}__{a.path.replace('/', '__')}"
    rows_f, map_f = out / f"{stem}.rows.jsonl", out / f"{stem}.rowmap.jsonl"
    if rows_f.exists():
        raise SystemExit(f"{rows_f} exists")
    url = f"https://huggingface.co/datasets/{a.repo}/resolve/{rev}/{a.path}"
    resp = urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}),
                                  timeout=120)
    off = n = bad = 0
    hits, t0 = Counter(), time.time()
    with open(rows_f, "w") as rw, open(map_f, "w") as mw:
        for line in resp:
            length = len(line)
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                off += length
                continue
            t = prompt_text(r)
            langs = [k for k, x in rx.items() if x.search(t)]
            if langs:
                sha = hashlib.sha256(line).hexdigest()
                rec = {"repo": a.repo, "rev": rev, "path": a.path, "offset": off, "length": length, "sha256": sha,
                       "url": url, "langs": langs, "line": n,
                       "category": r.get("question_category") or r.get("source") or r.get("dataset"),
                       "n_msgs": len(r.get("messages") or []), "has_tools": bool(r.get("tools"))}
                mw.write(json.dumps(rec) + "\n")
                rw.write(line.decode())
                for k in langs:
                    hits[k] += 1
            off += length
            n += 1
            if n % 20000 == 0:
                print(f"LANGSCAN {a.path} rows {n} {off / 1e9:.2f} GB hits {dict(hits)} {time.time() - t0:.0f}s",
                      flush=True)
    stats = {"repo": a.repo, "rev": rev, "path": a.path, "rows": n, "bytes": off, "bad_lines": bad, "hits": dict(hits),
             "seconds": round(time.time() - t0)}
    (out / f"{stem}.stats.json").write_text(json.dumps(stats, indent=1))
    print("LANGSCAN_DONE", json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
