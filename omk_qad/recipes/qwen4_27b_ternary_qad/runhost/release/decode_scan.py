"""Public-release gate for the run-8 assets (owner 2026-12-25 "Yes they go public"): decode every training/eval window
to text and count hits of the owner's names / identity, internal hosts and secret-shaped strings. Writes the decoded
text (one window per line) for gitleaks. Usage: decode_scan.py OUT_DIR WINDOWS.jsonl ..."""
import json, re, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder/tokenizer-compat")
PAT = {"manni": r"manni(?!x)", "manic_miner": r"manic[_ -]?miner", "fcalpini": r"fcalpini|calpini", "pandorum": r"pandorum",
       "solidpc": r"solidpc", "blackswan/bs2": r"blackswan|\bbs2\b", "eleven2go": r"eleven2go",
       "lan_ip": r"\b(?:192\.168|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b", "users_path": r"[Cc]:\\\\?Users\\\\?\w+|/home/\w+|/root/",
       "hf_token": r"\bhf_[A-Za-z0-9]{30,}", "openai_key": r"\bsk-[A-Za-z0-9_-]{20,}", "github_token": r"\bgh[pousr]_[A-Za-z0-9]{30,}",
       "aws_key": r"\bAKIA[0-9A-Z]{16}\b", "private_key": r"BEGIN [A-Z ]*PRIVATE KEY", "ollama_key": r"ssh-ed25519 AAAA"}
out = sys.argv[1]; hits = {k: 0 for k in PAT}; ex = {k: [] for k in PAT}; n = 0
with open(f"{out}/decoded.txt", "w") as w:
    for path in sys.argv[2:]:
        for line in open(path):
            r = json.loads(line); t = tok.decode(r["ids"]); n += 1
            w.write(t.replace("\n", "\\n") + "\n")
            for k, p in PAT.items():
                for m in re.finditer(p, t, flags=re.I):
                    hits[k] += 1
                    if len(ex[k]) < 6: ex[k].append((r["id"][:60], t[max(0, m.start() - 60):m.end() + 60].replace("\n", " ")))
print("SCAN windows", n)
for k in PAT: print(f"SCAN {k:14s} {hits[k]:7d}", *[f"\n    {i}: ...{s}..." for i, s in ex[k]])
