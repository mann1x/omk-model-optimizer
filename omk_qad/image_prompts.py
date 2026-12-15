# SPDX-License-Identifier: Apache-2.0
"""Image prompts for an on-policy corpus of a vision-language model (``omk_qad.replay generate`` prompt format).

A text-only corpus gives an expert map no evidence about the experts that serve image tokens. This builds a small
image part: one user turn = one image (data URI) + one question / instruction, from several public sources, one
question per image, train and eval images disjoint (split by image sha256).

  python -m omk_qad.image_prompts --src DIR --spec spec.json --per-kind 70 --eval-per-kind 8 \
      --sampler '{...}' --max-tokens 24576 --out img.train.jsonl --eval-out img.eval.jsonl

``spec.json``: ``{kind: {"file": "x.parquet", "repo": ..., "rev": ..., "path": ..., "text": column or null,
"prompt": template or list of templates ({text} and other columns), "answer": column or null}}``.
Writes <out>, <eval-out>, <out>.rowmap.jsonl (source repo / revision / parquet sha / row, image sha256, reference
answer for a later vision check; the answer is never in the prompt) and <out>.stats.json.
An image whose longest side exceeds ``--max-side`` is downscaled (recorded in the rowmap).
"""
import argparse
import base64
import hashlib
import io
import json
import random
from pathlib import Path


def file_sha(p: Path) -> str:
    """sha256 of a file."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def image_of(row: dict) -> bytes | None:
    """The bytes of the row's image column (datasets Image feature: ``{"bytes": ..., "path": ...}``)."""
    v = row.get("image")
    return v.get("bytes") if isinstance(v, dict) else None


def fit(raw: bytes, max_side: int) -> tuple[bytes, str, tuple[int, int], bool]:
    """(bytes, mime, size, resized): the image as sent; downscaled to ``max_side`` when larger."""
    from PIL import Image

    im = Image.open(io.BytesIO(raw))
    fmt = (im.format or "PNG").upper()
    if max(im.size) <= max_side:
        return raw, f"image/{'jpeg' if fmt in ('JPEG', 'JPG') else fmt.lower()}", im.size, False
    scale = max_side / max(im.size)
    im = im.convert("RGB").resize((round(im.size[0] * scale), round(im.size[1] * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue(), "image/png", im.size, True


def main(argv=None) -> int:
    """CLI entry point."""
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(prog="omk_qad.image_prompts")
    ap.add_argument("--src", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--per-kind", type=int, default=70)
    ap.add_argument("--eval-per-kind", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--sampler", default="{}")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    for p in (out, Path(a.eval_out), out.with_suffix(".rowmap.jsonl")):
        if p.exists():
            raise SystemExit(f"{p} exists")
    extra = json.loads(a.sampler)
    if a.max_tokens:
        extra["max_tokens"] = a.max_tokens
    spec = json.loads(Path(a.spec).read_text())
    need = a.per_kind + a.eval_per_kind
    train, ev, rowmap, stats = [], [], [], {}
    for kind in sorted(spec):
        s = spec[kind]
        f = Path(a.src) / s["file"]
        psha = file_sha(f)
        rng = random.Random(f"{a.seed}/{kind}")
        table = pq.read_table(f)
        order = list(range(table.num_rows))
        rng.shuffle(order)
        seen, taken, resized = set(), 0, 0
        templates = s["prompt"] if isinstance(s["prompt"], list) else [s["prompt"]]
        for i in order:
            if taken == need:
                break
            row = table.slice(i, 1).to_pylist()[0]
            raw = image_of(row)
            text = (row.get(s["text"]) or "").strip() if s.get("text") else ""
            if not raw or (s.get("text") and not text):
                continue
            isha = hashlib.sha256(raw).hexdigest()
            if isha in seen:  # one question per image: train and eval never share an image
                continue
            seen.add(isha)
            data, mime, size, was_resized = fit(raw, a.max_side)
            resized += was_resized
            fields = {k: v for k, v in row.items() if isinstance(v, (str, int, float))} | {"text": text}
            prompt = rng.choice(templates).format(**fields)
            url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
            body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                               {"type": "text", "text": prompt}]}]} | extra
            split = "eval" if taken < a.eval_per_kind else "train"
            src = f"{s['repo']}@{s['rev']}:{s['path']}#{i}"
            rid = f"img_{kind}/{isha[:12]}"
            (ev if split == "eval" else train).append({"id": rid, "category": f"img_{kind}", "kind": kind,
                                                       "source": src, "body": body})
            ans = row.get(s["answer"]) if s.get("answer") else None
            rowmap.append({"id": rid, "split": split, "kind": kind, "repo": s["repo"], "rev": s["rev"],
                           "path": s["path"], "parquet_sha256": psha, "row": i, "image_sha256": isha,
                           "size": list(size), "resized": was_resized, "prompt": prompt, "answer": ans})
            taken += 1
        if taken < need:
            raise SystemExit(f"{kind}: only {taken} distinct images for {need}")
        stats[kind] = {"rows": table.num_rows, "taken": taken, "resized": resized, "parquet_sha256": psha}
    random.Random(a.seed).shuffle(train)
    for path, rows in ((out, train), (Path(a.eval_out), ev), (out.with_suffix(".rowmap.jsonl"), rowmap)):
        with open(path, "w") as w:
            w.writelines(json.dumps(r) + "\n" for r in rows)
    out.with_suffix(".stats.json").write_text(json.dumps({"kinds": stats, "args": vars(a)}, indent=1))
    print("IMAGE_PROMPTS train", len(train), "eval", len(ev), json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
