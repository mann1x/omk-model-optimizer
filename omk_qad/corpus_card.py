"""Corpus card: what a run will train on, diffed against previous runs, with a recorded owner approval.

Protocol: omk/docs/protocols/corpus-gate.md (G1 card, G2 diff, G5 approval). Origin: the v6 QAD incident
(omk/docs/incidents/2026-12-01-v6-qad-corpus.md) -- a corpus built for Gemma-4 was reused for Omnimerge-v6 unreviewed.

  python -m omk_qad.corpus_card build --model M --train fam=a.roles.jsonl ... [--eval fam=e.roles.jsonl ...]
         [--cache C] --whose own|teacher|foreign [--whose-note TEXT] [--own-ref ref.json] --out card.json
  python -m omk_qad.corpus_card diff NEW.json OLD.json [OLD2.json ...]      # changes + RED flags, exit 3 on red
  python -m omk_qad.corpus_card approve card.json --by NAME --words "owner's words"   # writes card.approval.json
  python -m omk_qad.corpus_card check card.json                              # launch guard: exit 0 only if approved

Rows are rendered windows (``{"ids": [...], "role": [...]}``, roles 0..4 = ignore/teacher/anchor/loop/lead).
Thinking blocks are delimited by the model's thinking tokens (``<think>``/``</think>`` or Gemma-4's
``<|channel>thought``/``<channel|>``); the ids come from the tokenizer, or ``--think-ids OPEN,CLOSE``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

N_ROLES = 5
THINK_MARKERS = (("<think>", "</think>"), ("<|channel>", "<channel|>"))
# red-flag thresholds (corpus-gate.md G2/G3)
MIN_THINK_SHARE = 0.20      # thinking model: thinking tokens >= 20 % of scored tokens
REGIME_RATIO = 2.0          # thinking p50/p90 within 2x of the model's own regime
MIN_USED_FRACTION = 0.50    # windows used >= 50 % of available


def sha256_file(p: Path) -> str:
    """sha256 of a file, streamed."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def pct(a, qs=(10, 50, 90)) -> dict:
    """Percentiles of a list, as {p10: .., p50: .., p90: ..}."""
    if len(a) == 0:
        return {f"p{q}": 0 for q in qs} | {"max": 0, "n": 0}
    a = np.asarray(a)
    return {f"p{q}": int(np.percentile(a, q)) for q in qs} | {"max": int(a.max()), "n": len(a)}


def think_ids(model: str | None, given: str | None) -> tuple[int, int] | None:
    """Token ids of the think open/close markers, from the model's tokenizer or the given pair."""
    if given:
        o, c = (int(x) for x in given.split(","))
        return o, c
    if not model:
        return None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    vocab = tok.get_vocab()
    for o, c in THINK_MARKERS:
        if o in vocab and c in vocab:
            return vocab[o], vocab[c]
    return None


def scan_file(path: Path, think: tuple[int, int] | None, max_rows: int = 0) -> dict:
    """Statistics of one rendered roles file."""
    by_role = np.zeros(N_ROLES, np.int64)
    rows = scored = think_tok = think_scored = 0
    blocks_all, blocks_gen, real_len = [], [], []
    o, c = think or (None, None)
    with open(path) as f:
        for line in f:
            if max_rows and rows >= max_rows:
                break
            r = json.loads(line)
            ids = np.asarray(r["ids"], np.int64)
            role = np.asarray(r.get("role", r.get("roles")), np.int64)
            rows += 1
            by_role += np.bincount(role, minlength=N_ROLES)[:N_ROLES]
            s = role > 0
            scored += int(s.sum())
            nz = np.nonzero(ids)[0]
            real_len.append(int(nz[-1]) + 1 if len(nz) else 0)
            if o is None:
                continue
            opens, closes = np.nonzero(ids == o)[0], np.nonzero(ids == c)[0]
            j = 0
            for a in opens:
                while j < len(closes) and closes[j] <= a:
                    j += 1
                b = closes[j] if j < len(closes) else len(ids)
                n = int(b - a - 1)
                inner = s[a + 1:b]
                think_tok += n
                k = int(inner.sum())
                think_scored += k
                blocks_all.append(n)
                if k > 0:
                    blocks_gen.append(n)  # a generated (scored) thinking block, not a stripped history turn
    tot = int(by_role.sum()) or 1
    return {"file": str(path), "sha256": sha256_file(path), "rows": rows, "tokens": int(by_role.sum()),
            "tokens_by_role": by_role.tolist(), "role_share": [round(x / tot, 4) for x in by_role.tolist()],
            "scored": scored, "think_tokens": think_tok, "think_scored": think_scored,
            "think_share_of_scored": round(think_scored / max(scored, 1), 4),
            "think_blocks_all": pct(blocks_all), "think_blocks_generated": pct(blocks_gen),
            "real_len": pct(real_len), "partial": bool(max_rows and rows >= max_rows)}


def merge(stats: list[dict]) -> dict:
    """Sum per-file statistics into one corpus-level record."""
    by_role = np.sum([s["tokens_by_role"] for s in stats], axis=0) if stats else np.zeros(N_ROLES, np.int64)
    scored = sum(s["scored"] for s in stats)
    ts = sum(s["think_scored"] for s in stats)
    return {"rows": sum(s["rows"] for s in stats), "tokens": int(by_role.sum()), "tokens_by_role": by_role.tolist(),
            "scored": scored, "think_share_of_scored": round(ts / max(scored, 1), 4),
            # weighted view of generated thinking blocks: the per-family p50/p90 stay in "families"
            "think_p50_generated_max_family": max((s["think_blocks_generated"]["p50"] for s in stats), default=0),
            "think_p90_generated_max_family": max((s["think_blocks_generated"]["p90"] for s in stats), default=0)}


def parse_specs(specs: list[str]) -> list[tuple[str, Path]]:
    """``name=path`` specs as (name, path) pairs."""
    out = []
    for sp in specs or []:
        fam, _, p = sp.partition("=")
        if not p:
            fam, p = Path(sp).name.split(".")[0], sp
        out.append((fam, Path(p)))
    return out


def model_ident(model: str | None) -> dict:
    """The model the corpus is for: path, config sha256, tokenizer sha256."""
    if not model:
        return {}
    m = Path(model)
    d = {"path": str(m)}
    for name in ("config.json", "tokenizer_config.json", "chat_template.jinja"):
        if (m / name).is_file():
            d[name + "_sha256"] = sha256_file(m / name)
    return d


def build(a) -> dict:
    """Build the corpus card from the CLI arguments."""
    t0 = time.time()
    th = think_ids(a.model, a.think_ids)
    fams = {}
    for split, specs in (("train", a.train), ("eval", a.eval)):
        for fam, p in parse_specs(specs):
            fams.setdefault(split, {})[fam] = scan_file(p, th, a.max_rows)
    card = {"version": 1, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": model_ident(a.model),
            "think_ids": list(th) if th else None, "whose": a.whose, "whose_note": a.whose_note or "",
            "template": {"history_reasoning": a.history_reasoning, "thinking": a.thinking},
            "train": {"families": fams.get("train", {}), "total": merge(list(fams.get("train", {}).values()))},
            "eval": {"families": fams.get("eval", {}), "total": merge(list(fams.get("eval", {}).values()))}}
    tr = {s["sha256"] for s in fams.get("train", {}).values()}
    card["eval"]["shares_file_with_train"] = sorted(tr & {s["sha256"] for s in fams.get("eval", {}).values()})
    if a.cache:
        cj = json.loads((Path(a.cache) / "cache.json").read_text())
        used = int(cj.get("n_seq", 0))
        avail = card["train"]["total"]["rows"]
        card["cache"] = {"path": str(a.cache), "identity": cj.get("identity"),
                         "seq": cj.get("seq"), "topk": cj.get("topk"),
                         "windows_used": used, "windows_available": avail,
                         "used_fraction": round(used / max(avail, 1), 4),
                         "rows_per_source": cj.get("rows_per_source", {})}
    if a.own_ref:
        card["own_regime"] = json.loads(Path(a.own_ref).read_text())
    if a.steps:
        used = card.get("cache", {}).get("windows_used") or card["train"]["total"]["rows"]
        card["epochs_implied"] = round(a.steps * a.bs / max(used, 1), 3)
    card["build_seconds"] = round(time.time() - t0, 1)
    return card


def red_flags(card: dict) -> list[str]:
    """The corpus-gate G2/G3 red flags that can be read off one card."""
    red = []
    if card.get("whose") not in ("own", "teacher"):
        red.append(f"whose text = {card.get('whose')!r}: not the target model's own or its teacher's")
    tt = card["train"]["total"]
    if card.get("think_ids") and card.get("template", {}).get("thinking", True):
        if tt["think_share_of_scored"] < MIN_THINK_SHARE:
            red.append(f"thinking share of scored tokens {tt['think_share_of_scored']:.3f} < {MIN_THINK_SHARE}")
        own = card.get("own_regime")
        if not own:
            red.append("no own-regime reference (the target model's own thinking lengths) to compare against")
        else:
            for q in ("p50", "p90"):
                want, got = own.get(f"think_{q}"), tt.get(f"think_{q}_generated_max_family")
                if want and got is not None and not (want / REGIME_RATIO <= got <= want * REGIME_RATIO):
                    red.append(f"thinking {q} {got} tokens vs the model's own {want} (outside {REGIME_RATIO}x)")
    c = card.get("cache")
    if c and c["used_fraction"] < MIN_USED_FRACTION:
        red.append(f"windows used {c['windows_used']} of {c['windows_available']} ({c['used_fraction']:.1%})")
    if card.get("epochs_implied", 0) > 1.0:
        red.append(f"windows repeated: {card['epochs_implied']} epochs implied")
    if card["eval"].get("shares_file_with_train"):
        red.append("eval shares a file with train")
    if not card["eval"]["families"]:
        red.append("no eval split on the card")
    return red


def flat(d, pre=""):
    """Flatten a nested dict to dotted keys."""
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out |= flat(v, key + ".")
        else:
            out[key] = v
    return out


SKIP = ("built", "build_seconds", ".file", "rows_per_source")


def diff(new: dict, old: dict) -> list[str]:
    """Human-readable changes between two cards (flattened keys)."""
    a, b = flat(new), flat(old)
    lines = []
    for k in sorted(set(a) | set(b)):
        if any(s in k for s in SKIP):
            continue
        if a.get(k) != b.get(k):
            lines.append(f"  {k}: {b.get(k, '—')} -> {a.get(k, '—')}")
    return lines


def approval_path(card: Path) -> Path:
    """Where the owner's approval of a card is recorded."""
    return card.with_suffix(".approval.json")


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="omk_qad.corpus_card")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", default="")
    b.add_argument("--train", nargs="+", required=True, help="fam=path.roles.jsonl ...")
    b.add_argument("--eval", nargs="*", default=[])
    b.add_argument("--cache", default="")
    b.add_argument("--whose", required=True, choices=["own", "teacher", "foreign"])
    b.add_argument("--whose-note", default="")
    b.add_argument("--history-reasoning", default="strip")
    b.add_argument("--thinking", type=int, default=1)
    b.add_argument("--think-ids", default="", help="OPEN,CLOSE token ids (default: from the tokenizer)")
    b.add_argument("--own-ref", default="", help="JSON with think_p50/think_p90 of the model's own generations")
    b.add_argument("--steps", type=int, default=0)
    b.add_argument("--bs", type=int, default=1)
    b.add_argument("--max-rows", type=int, default=0, help="per file (tests / quick look; the card says partial)")
    b.add_argument("--out", required=True)
    d = sub.add_parser("diff")
    d.add_argument("new")
    d.add_argument("old", nargs="+")
    p = sub.add_parser("approve")
    p.add_argument("card")
    p.add_argument("--by", required=True)
    p.add_argument("--words", required=True)
    c = sub.add_parser("check")
    c.add_argument("card")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        out = Path(a.out)
        if out.exists():
            raise SystemExit(f"{out} exists (cards are never overwritten)")
        card = build(a)
        card["red_flags"] = red_flags(card)
        out.write_text(json.dumps(card, indent=1))
        print(f"CORPUS_CARD {out} rows {card['train']['total']['rows']} scored {card['train']['total']['scored']} "
              f"think_share {card['train']['total']['think_share_of_scored']} red {len(card['red_flags'])}")
        for r in card["red_flags"]:
            print("  RED", r)
        return 0
    if a.cmd == "diff":
        new = json.loads(Path(a.new).read_text())
        red = red_flags(new)
        for o in a.old:
            print(f"== {a.new} vs {o}")
            for ln in diff(new, json.loads(Path(o).read_text())):
                print(ln)
        print(f"== red flags of {a.new}: {len(red)}")
        for r in red:
            print("  RED", r)
        return 3 if red else 0
    if a.cmd == "approve":
        card = Path(a.card)
        ap_p = approval_path(card)
        if ap_p.exists():
            raise SystemExit(f"{ap_p} exists: a changed corpus needs a new card")
        rec = {"card": str(card), "card_sha256": sha256_file(card), "by": a.by, "words": a.words,
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "red_flags_at_approval": json.loads(card.read_text()).get("red_flags", [])}
        ap_p.write_text(json.dumps(rec, indent=1))
        print(f"CORPUS_APPROVED {card} sha {rec['card_sha256'][:12]} by {a.by}")
        return 0
    if a.cmd == "check":
        card = Path(a.card)
        ap_p = approval_path(card)
        if not ap_p.is_file():
            print(f"CORPUS_NOT_APPROVED {card}: no {ap_p.name}")
            return 4
        rec = json.loads(ap_p.read_text())
        if rec.get("card_sha256") != sha256_file(card):
            print(f"CORPUS_NOT_APPROVED {card}: card changed after approval")
            return 4
        print(f"CORPUS_OK {card} approved by {rec['by']} at {rec['at']}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
