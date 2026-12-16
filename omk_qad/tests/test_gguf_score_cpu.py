# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""CPU tests of omk_qad.gguf_score against a fake ``llama_topk`` (the real pipe protocol, a fixed distribution).

A student equal to the teacher scores klk ~ 0 / top1 1; a teacher whose order is reversed scores top1 0 and the
closed-form KL; only positions predicting a role > 0 token are scored; --expect-scored refuses a mismatch;
--resume-rows reuses finished rows across strides and refuses another GGUF's rows.
"""

import json
import math
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

from omk_qad.gguf_score import score

K = 8
LP = np.log(np.exp(np.arange(K, 0, -1, dtype=np.float64)) / np.exp(np.arange(K + 4, 0, -1)).sum())  # top-8 of 12
FAKE = textwrap.dedent("""\
    #!{py}
    import struct, sys
    k = int(sys.argv[sys.argv.index("--topk") + 1])
    lp = {lp}
    sys.stderr.write("LLAMA_TOPK_READY n_vocab=16\\n"); sys.stderr.flush()
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        h = inp.read(4)
        if len(h) < 4:
            break
        (n,) = struct.unpack("i", h)
        if n == 0:
            break
        inp.read(4 * n + n - 1)
        for _ in range(n - 1):
            out.write(struct.pack(f"{{k}}i", *range(k)) + struct.pack(f"{{k}}f", *lp[:k]) + struct.pack("f", -1.0))
        out.flush()
""")


def _setup(tmp_path, reverse: bool):
    exe = tmp_path / "llama_topk"
    exe.write_text(FAKE.format(py=sys.executable, lp=LP.tolist()))
    exe.chmod(0o755)
    rows, seq, kt = 2, 6, 4
    role = torch.zeros(rows, seq, dtype=torch.int8)
    role[0, 2:] = 1
    role[1, 3:5] = 3
    idx = torch.arange(kt).flip(0) if reverse else torch.arange(kt)
    val = torch.tensor(LP[:kt], dtype=torch.float16)
    ev = {"x": torch.ones(rows, seq, dtype=torch.int32), "role": role,
          "idx": idx.expand(rows, seq - 1, kt).to(torch.int32).contiguous(),
          "val": val.expand(rows, seq - 1, kt).contiguous(), "families": ["a", "b"], "family": torch.tensor([0, 1])}
    torch.save(ev, tmp_path / "eval.pt")
    return exe, tmp_path / "eval.pt", int((role[:, 1:] > 0).sum())


def test_identical_student_scores_zero_kl_and_full_top1(tmp_path):
    exe, ev, n = _setup(tmp_path, reverse=False)
    res = score(str(tmp_path / "x.gguf"), str(ev), str(exe), topk=K, n_vocab=16, device="", log=lambda m: None)
    assert res["scored"] == n == 6 and res["families"]["a"]["n"] == 4 and res["families"]["b"]["n"] == 2
    assert res["top1"] == 1.0 and abs(res["klk"]) < 1e-3 and res["miss_mass"] == 0.0


def test_reversed_teacher_scores_the_closed_form_kl(tmp_path):
    exe, ev, n = _setup(tmp_path, reverse=True)
    res = score(str(tmp_path / "x.gguf"), str(ev), str(exe), topk=K, n_vocab=16, device="", log=lambda m: None)
    lpt = np.float64(np.float16(LP[:4]))  # what the cache holds
    pt, lps = np.exp(lpt), LP[:4][::-1]
    rest_t, rest_s = 1 - pt.sum(), 1 - np.exp(lps).sum()
    want = (pt * (lpt - lps)).sum() + rest_t * math.log(rest_t) - rest_t * math.log(rest_s)
    assert res["top1"] == 0.0 and abs(res["klk"] - want) < 1e-6 and res["scored"] == n


def test_cli_refuses_a_scored_mismatch(tmp_path):
    exe, ev, n = _setup(tmp_path, reverse=False)
    out = tmp_path / "s.json"
    cli = [sys.executable, "-m", "omk_qad.gguf_score", "--gguf", str(tmp_path / "x.gguf"), "--eval", str(ev),
           "--bin", str(exe), "--topk", str(K), "--n-vocab", "16", "--device", "", "--out", str(out)]
    p = subprocess.run([*cli, "--expect-scored", str(n)], capture_output=True, text=True, check=False)
    assert p.returncode == 0 and "GGUF_SCORE OK" in p.stdout, p.stderr[-2000:]
    assert json.loads(out.read_text())["scored"] == n
    p = subprocess.run([*cli, "--expect-scored", str(n + 1)], capture_output=True, text=True, check=False)
    assert p.returncode != 0 and "SCORED_MISMATCH" in p.stderr


def test_resume_rows_reuses_finished_rows_and_extends_a_subset(tmp_path):
    exe, ev, n = _setup(tmp_path, reverse=True)
    gg, rr, lines = str(tmp_path / "x.gguf"), str(tmp_path / "x.rows.json"), []
    kw = {"topk": K, "n_vocab": 16, "device": "", "log": lines.append, "resume_rows": rr}
    sub = score(gg, str(ev), str(exe), stride=2, **kw)
    assert sub["rows"] == 1 and sub["rows_resumed"] == 0 and sub["scored"] == 4 and len(lines) == 1
    full = score(gg, str(ev), str(exe), **kw)
    fresh = score(gg, str(ev), str(exe), topk=K, n_vocab=16, device="", log=lambda m: None)
    assert full["rows_resumed"] == 1 and len(lines) == 2 and full["scored"] == n == fresh["scored"]
    assert abs(full["klk"] - fresh["klk"]) < 1e-12 and full["families"] == fresh["families"]
    again = score(gg, str(ev), str(tmp_path / "no_such_binary"), **kw)  # all rows kept: the engine is not started
    assert again["rows_resumed"] == 2 and abs(again["klk"] - fresh["klk"]) < 1e-12 and len(lines) == 2
    with pytest.raises(SystemExit, match="RESUME_MISMATCH"):
        score(str(tmp_path / "y.gguf"), str(ev), str(exe), **kw)


def test_order_scored_takes_the_fullest_row_first_and_reports_coverage(tmp_path):
    exe, ev, n = _setup(tmp_path, reverse=True)
    lines = []
    kw = {"topk": K, "n_vocab": 16, "device": "", "log": lines.append}
    by_index = score(str(tmp_path / "x.gguf"), str(ev), str(exe), **kw)
    by_scored = score(str(tmp_path / "x.gguf"), str(ev), str(exe), order="scored", **kw)
    assert by_scored["coverage"] == 1.0 and abs(by_scored["klk"] - by_index["klk"]) < 1e-12
    assert lines[2].startswith("row 1/2 (1/2)") and "coverage 0.6667" in lines[2]  # row 0 holds 4 of the 6
    half = score(str(tmp_path / "x.gguf"), str(ev), str(exe), stride=2, **kw)
    assert abs(half["coverage"] - 4 / 6) < 1e-12


def test_shards_split_the_rows_and_a_seeded_run_writes_the_complete_result(tmp_path):
    exe, ev, n = _setup(tmp_path, reverse=True)
    gg = str(tmp_path / "x.gguf")
    kw = {"topk": K, "n_vocab": 16, "device": "", "log": lambda m: None}
    fresh = score(gg, str(ev), str(exe), **kw)
    files = [str(tmp_path / f"x.shard{i}.rows.json") for i in range(2)]
    parts = [score(gg, str(ev), str(exe), shard=(i, 2), resume_rows=files[i], **kw) for i in range(2)]
    assert [p["scored"] for p in parts] == [4, 2] and not parts[0]["complete"] and not parts[1]["complete"]
    full = score(gg, str(ev), str(tmp_path / "no_such_binary"), seed_rows=files, **kw)  # nothing left to compute
    assert full["complete"] and full["scored"] == n and abs(full["klk"] - fresh["klk"]) < 1e-12
    assert full["families"] == fresh["families"]
