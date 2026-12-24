#!/usr/bin/env python
r"""bm-926: token class of every scored position of a Qwen4 token set (the ternary run's eval.pt, or a replay set).

A scored position p predicts token x[p+1] with role[p+1] > 0 (omk_qad.gguf_score's mask, the trainer's). The class
is that of the PREDICTED token, read from the Qwen4 chat rendering (release encoding_qwen4.py / xollama qwen4 renderer):

  <|im_start|>ROLE\n ... <|im_end|>\n ; assistant = <think>REASONING</think>CONTENT<tool_call>\n<function=NAME>\n
  <parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call><|im_end|>   (tool results: <|im_start|>tool\n...)
  The generation prompt ends "<|im_start|>assistant\n<think>": the first generated token is "</think>" (no reasoning)
  or the first reasoning token.

Fine classes (rolled up into the five asked for):
  1 tool      tool.scaffold     <function=NAME> / <parameter=KEY> / closing tags, newlines between them
              tool.arg          a parameter value (non-shell)
              tool.shell        value of a shell command parameter (command/commands/cmd/script of a non-editor tool)
              tool.shell_awk    the awk / gawk / sed / perl invocation inside a shell value (word .. end of its program)
  2 boundary  b.call_open       the <tool_call> token
              b.call_close      the </tool_call> token
              b.im_end          <|im_end|> (end of turn)
              b.think_close     </think> (not first in its turn)
              b.after_tool      FIRST generated token of an assistant turn whose previous message is a tool result
                                (coordinator class (a): "</think>" here = reasoning skipped; see P(open) in the split)
              b.after_user      the same after a user/system message (control for b.after_tool)
              b.between_calls   text after </tool_call> and before the next <tool_call> / <|im_end|>
  3 think     think             inside <think>..</think>
  4 text      text.prose        assistant content outside ``` fences
              text.code         assistant content inside ``` fences
  5 other     other             anything else that is scored (non-assistant turn, scaffolding tokens, padding)

Orthogonal flags (bit mask ``flags``; any class):
  awk       token in an awk/sed/perl invocation anywhere (think, fenced code, tool arg)
  copy_eq   (b) token of a tool call (open..close) whose body is byte-identical to an EARLIER call in the context
  copy_pre  (b) tool-ARGUMENT-VALUE token where the call body so far, this token included, is a verbatim prefix of an
            earlier call's body (the model is copying an earlier call's arguments; scaffold tokens are not flagged,
            every call to the same tool shares them)
  escape    (c) tool-arg token containing a backslash (\" \\( \n ... inside JSON-string values)
  arg_first (c) first token of a parameter value ('[' vs '"' for a commands list: see the split's token table)
  close_br  (d) tool-arg token made only of closing brackets / ; , ) with at least one } or ]

Writes CLASSES.npz: row, pos (int32: scored position p), tgt (int32: predicted token), cls (int8 into ``names``),
flags (int16, bits ``flag_names``); prints per-class / per-flag position counts. Pure CPU (numpy + tokenizers).

  python classify_tokens.py --tokens eval_tokens.npz --tokenizer tokenizer.json --out classes.npz
``eval_tokens.npz`` (x, role, identity) is cut from an eval.pt by ``--from-eval eval.pt`` (needs torch).
"""

from __future__ import annotations

import argparse
import collections
import json
import re

import numpy as np

NAMES = ["tool.scaffold", "tool.arg", "tool.shell", "tool.shell_awk",
         "b.call_open", "b.call_close", "b.im_end", "b.think_close", "b.after_tool", "b.after_user", "b.between_calls",
         "think", "text.prose", "text.code", "other"]
ROLLUP = {"tool": NAMES[0:4], "boundary": NAMES[4:11], "think": ["think"], "text": ["text.prose", "text.code"],
          "other": ["other"]}
FLAGS = ["awk", "copy_eq", "copy_pre", "escape", "arg_first", "close_br"]
C = {n: i for i, n in enumerate(NAMES)}
VALUE = (C["tool.arg"], C["tool.shell"], C["tool.shell_awk"])
F = {n: 1 << i for i, n in enumerate(FLAGS)}
SHELL_PARAMS = {"command", "commands", "cmd", "script", "bash_command", "shell_command"}
NOT_SHELL_FN = re.compile(r"edit|replace|write|file", re.I)  # str_replace_editor's `command` is view/str_replace
AWK_RE = re.compile(rb"(?<![\w./-])(g?awk|mawk|sed|perl)(?![\w.-])")
CLOSE_RE = re.compile(rb"^\s*[}\])>;,]*[}\]][}\])>;,]*\s*$")
SPECIAL = {"im_start": 248045, "im_end": 248046, "tool_call": 248058, "/tool_call": 248059, "think": 248068,
           "/think": 248069}


def byte_table(tok) -> list[bytes]:
    """Raw bytes of every id (byte-level BPE inverse; added tokens = their content)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    dec = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    size = tok.get_vocab_size(with_added_tokens=True)
    added = {i: t.content for i, t in tok.get_added_tokens_decoder().items()}
    out = []
    for i in range(size):
        if i in added:
            out.append(added[i].encode())
            continue
        s = tok.id_to_token(i)
        out.append(b"" if s is None else bytes(dec.get(ch, 0x3F) for ch in s))
    return out


def load_tokenizer(path: str):
    """(tokenizers.Tokenizer, byte table, special-id dict) with the ids checked against the release's."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    got = {k: tok.token_to_id(v) for k, v in (("im_start", "<|im_start|>"), ("im_end", "<|im_end|>"),
           ("tool_call", "<tool_call>"), ("/tool_call", "</tool_call>"), ("think", "<think>"), ("/think", "</think>"))}
    assert got == SPECIAL, got
    sp = dict(SPECIAL)
    sp["control"] = set(tok.get_added_tokens_decoder())
    return tok, byte_table(tok), sp


def awk_spans(buf: bytes) -> list[tuple[int, int]]:
    """Byte spans of awk/sed/perl invocations: the command word through its quoted program (or to | ; newline)."""
    spans = []
    for m in AWK_RE.finditer(buf):
        i, n = m.end(), len(buf)
        while i < n and buf[i] not in b"'\"|;\n":  # options (-F, -n ...) up to the program's opening quote
            i += 1
        if i < n and buf[i] in b"'\"":
            q, i = buf[i], i + 1
            while i < n and buf[i] != q:
                i += 2 if buf[i] == 0x5C else 1  # backslash escapes (\" in JSON, \' in shell strings)
            end = min(i + 1, n)
        else:
            end = i
        spans.append((m.start(), end))
    return spans


def classify_row(x: np.ndarray, role: np.ndarray, tb: list[bytes], sp: dict) -> tuple[np.ndarray, np.ndarray]:
    """Fine class and flag mask of every TOKEN of the row (index j = the token; position j-1 predicts it)."""
    n = len(x)
    cls = np.full(n, C["other"], np.int8)
    flags = np.zeros(n, np.int16)
    off = np.zeros(n + 1, np.int64)
    for j in range(n):
        off[j + 1] = off[j] + len(tb[x[j]])
    raw = b"".join(tb[t] for t in x)
    starts = off[:-1]

    def tokens_in(a: int, b: int) -> range:  # tokens whose first byte lies in raw[a:b]
        return range(int(np.searchsorted(starts, a, "left")), int(np.searchsorted(starts, b, "left")))

    for a, b in awk_spans(raw):
        for j in tokens_in(a, b):
            flags[j] |= F["awk"]
    seen_bodies: set[tuple] = set()  # earlier tool-call bodies (token tuples), any turn of the context
    seen_prefix: set[int] = set()    # hashes of every prefix of those bodies
    cur_role, prev_role, j = None, None, 0
    in_think = in_code = after_call = first_gen = False
    while j < n:
        t = int(x[j])
        if t == sp["im_start"]:
            nl = raw.find(b"\n", off[j + 1])
            prev_role, cur_role = cur_role, raw[off[j + 1] : nl if nl >= 0 else len(raw)].decode("latin-1").strip()
            if prev_role == "assistant/ended":
                prev_role = "assistant"
            in_think = in_code = after_call = False
            first_gen = cur_role == "assistant"
            j = int(np.searchsorted(starts, nl + 1, "left")) if nl >= 0 else n  # role name + newline: "other"
            continue
        if t == sp["tool_call"]:  # the body is parsed for every call (context calls feed the copy sets)
            c = np.nonzero(x[j + 1 :] == sp["/tool_call"])[0]
            e = j + 1 + int(c[0]) if len(c) else n
            body = tuple(int(v) for v in x[j + 1 : e])
            if cur_role == "assistant":
                cls[j] = C["b.call_open"]
                a0, a1 = int(off[j + 1]), int(off[e])
                braw = raw[a0:a1]
                fm = re.search(rb"<function=([^>\n]*)>", braw)
                fn = fm.group(1).decode("latin-1") if fm else ""
                for k in range(j + 1, e):
                    cls[k] = C["tool.scaffold"]
                for pm in re.finditer(rb"<parameter=([^>\n]*)>\n?", braw):
                    key = pm.group(1).decode("latin-1")
                    v0 = pm.end()
                    vc = braw.find(b"</parameter>", v0)
                    v1 = len(braw) if vc < 0 else (vc - 1 if vc > v0 and braw[vc - 1 : vc] == b"\n" else vc)
                    shell = key in SHELL_PARAMS and not NOT_SHELL_FN.search(fn)
                    toks = tokens_in(a0 + v0, a0 + v1)
                    for k in toks:
                        cls[k] = C["tool.shell"] if shell else C["tool.arg"]
                        bt = tb[x[k]]
                        if b"\\" in bt:
                            flags[k] |= F["escape"]
                        if CLOSE_RE.match(bt):
                            flags[k] |= F["close_br"]
                    if len(toks):
                        flags[toks[0]] |= F["arg_first"]
                    if shell:
                        for s0, s1 in awk_spans(braw[v0:v1]):
                            for k in tokens_in(a0 + v0 + s0, a0 + v0 + s1):
                                cls[k] = C["tool.shell_awk"]
                if body in seen_bodies:
                    for k in range(j, min(e + 1, n)):
                        flags[k] |= F["copy_eq"]
                h = 0
                for i, v in enumerate(body):
                    h = hash((h, v))
                    if h in seen_prefix and cls[j + 1 + i] in VALUE:  # values only: scaffold prefixes match trivially
                        flags[j + 1 + i] |= F["copy_pre"]
                if e < n:
                    cls[e] = C["b.call_close"]
                after_call = True
                if first_gen and role[j] > 0:
                    cls[j] = C["b.after_tool"] if prev_role == "tool" else C["b.after_user"]
                first_gen = False
            if e < n:  # only complete calls are a copy source
                seen_bodies.add(body)
                h = 0
                for v in body:
                    h = hash((h, v))
                    seen_prefix.add(h)
            j = e + 1
            continue
        if cur_role != "assistant":
            j += 1
            continue
        if t == sp["think"]:
            in_think = True
            j += 1
            continue
        if t == sp["im_end"]:
            cls[j] = C["b.im_end"]
        elif t == sp["/think"]:
            cls[j] = C["b.think_close"]
            in_think = False
        elif t in sp["control"]:
            pass  # other
        elif in_think:
            cls[j] = C["think"]
        elif after_call:
            cls[j] = C["b.between_calls"]
        else:
            cls[j] = C["text.code"] if in_code else C["text.prose"]
            if tb[t].count(b"```") % 2:
                in_code = not in_code
        if first_gen and role[j] > 0:
            cls[j] = C["b.after_tool"] if prev_role == "tool" else C["b.after_user"]
            first_gen = False
        if t == sp["im_end"]:
            cur_role = "assistant/ended"  # the "\n" after it is "other"
        j += 1
    return cls, flags


def classify_set(X: np.ndarray, R: np.ndarray, tb: list[bytes], sp: dict) -> dict:
    """Scored positions of every row with their class / flags / predicted token."""
    rows, poss, tgts, clss, flgs = [], [], [], [], []
    for r in range(X.shape[0]):
        x = X[r].astype(np.int64)
        cls, flags = classify_row(x, R[r], tb, sp)
        p = np.nonzero(R[r][1:] > 0)[0]  # position p predicts token p+1
        rows.append(np.full(len(p), r, np.int32))
        poss.append(p.astype(np.int32))
        tgts.append(x[p + 1].astype(np.int32))
        clss.append(cls[p + 1])
        flgs.append(flags[p + 1])
    return {"row": np.concatenate(rows), "pos": np.concatenate(poss), "tgt": np.concatenate(tgts),
            "cls": np.concatenate(clss), "flags": np.concatenate(flgs)}


def report(d: dict) -> dict:
    """Per-class and per-flag counts (printed and returned)."""
    cls, flags = d["cls"], d["flags"]
    cnt = collections.Counter(cls.tolist())
    out = {"scored": len(cls), "classes": {}, "flags": {}}
    print(f"scored positions {len(cls)}")
    for grp, members in ROLLUP.items():
        g = sum(cnt[C[m]] for m in members)
        print(f"{grp:9s} {g:9d}  {100 * g / max(len(cls), 1):6.2f}%")
        for m in members:
            print(f"   {m:16s} {cnt[C[m]]:9d}")
            out["classes"][m] = cnt[C[m]]
    for f in FLAGS:
        k = int(((flags & F[f]) > 0).sum())
        out["flags"][f] = k
        print(f"flag {f:10s} {k:9d}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", required=True, help="npz with x [rows, seq] and role [rows, seq]")
    ap.add_argument("--from-eval", default="", help="eval.pt: write --tokens from it first (torch)")
    ap.add_argument("--tokenizer", required=True, help="release tokenizer-compat/tokenizer.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.from_eval:
        import torch

        ev = torch.load(a.from_eval, weights_only=False, mmap=True)
        np.savez(a.tokens, x=ev["x"].numpy(), role=ev["role"].numpy(), identity=np.array(ev["identity"]))
    _, tb, sp = load_tokenizer(a.tokenizer)
    t = np.load(a.tokens)
    d = classify_set(t["x"], t["role"], tb, sp)
    ident = str(t["identity"]) if "identity" in t.files else ""
    np.savez(a.out, **d, names=np.array(NAMES), flag_names=np.array(FLAGS), identity=np.array(ident))
    rep = report(d)
    with open(a.out.removesuffix(".npz") + ".counts.json", "w") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
