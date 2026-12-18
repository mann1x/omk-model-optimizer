# SPDX-License-Identifier: Apache-2.0
"""bm-926 test 3, block-wise (owner 2026-12-18 20:07 CET): capture + the three arms on the tiny Qwen4 (CPU).

Capture: the routed experts' input, selection and output of two layers; a drained capture resumed is the
uninterrupted one, tensor for tensor. Train: arms A (K-FAC seeds), C (plain) and B (nested grid -> kfac_round
--base-ckpt re-round -> ternary) run to DONE.json; a drained run resumed, and a crashed run resumed from its last
snapshot, end with the latents, evals and losses of one uninterrupted run (bit for bit on CPU).
"""

import json
import os
import subprocess
import sys
import time

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True)

from omk_qad.tests.test_qwen4_e2e_cpu import _run, _seqs  # noqa: E402
from omk_qad.tests.test_qwen4_progressive_cpu import _layout  # noqa: E402
from omk_qad.tests.test_qwen4_tiny_cpu import _llama_cpp_with_qwen4  # noqa: E402
from omk_qad.tiny import make_tiny  # noqa: E402


def _popen(*args, env=None):
    return subprocess.Popen([sys.executable, "-W", "ignore", "-m", *map(str, args)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env)


def _until(proc, needle):
    """Read the process's output until a line holds ``needle``; returns the lines read."""
    lines = []
    for ln in proc.stdout:
        lines.append(ln)
        if needle in ln:
            break
    return lines


def _shards(cap):
    return {str(f.relative_to(cap)): torch.load(f, weights_only=False) for f in sorted(cap.glob("L*/*.pt"))}


def _same_shards(a, b):
    """Two captures hold the same windows: per (layer, split) the concatenated tensors are equal."""
    def cat(sh):
        out = {}
        for name, d in sh.items():
            key = name.split("/")[0] + "/" + name.split("/")[1].split("_")[0]
            for t in ("x", "idx", "w", "y"):
                out.setdefault((key, t), []).append(d[t])
            out.setdefault((key, "windows"), []).extend(d["windows"])
        return {k: (torch.cat(v) if k[1] != "windows" else v) for k, v in out.items()}
    ca, cb = cat(a), cat(b)
    assert ca.keys() == cb.keys()
    for k in ca:
        assert (ca[k] == cb[k]) if k[1] == "windows" else torch.equal(ca[k], cb[k]), k


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Tiny Qwen4, its cache, K-FAC factors, ternary seeds and a capture of layers 1 and 2."""
    llama_cpp = _llama_cpp_with_qwen4()
    if llama_cpp is None:
        pytest.skip("no built llama.cpp with the qwen4exp architecture (set OMK_LLAMA_CPP)")
    tmp = tmp_path_factory.mktemp("blk")
    tiny = make_tiny("qwen4_moe", tmp / "m", mtp=False)
    for name, n in (("train", 24), ("eval", 8)):
        _seqs(tmp / f"seqs.{name}.jsonl", n, name, len(name))
        _run("omk_qad.ids_windows", "--seqs", tmp / f"seqs.{name}.jsonl", "--out", tmp / f"{name}.roles.jsonl",
             "--seq", 64)
    lay = _layout(tiny, llama_cpp, tmp, "PTQ1_0")
    log = _run("omk_qad.train", "--phase", "cache", "--mode", "qad", "--model", tiny, "--cache", tmp / "cache",
               "--seq", 64, "--topk", 16, "--device", "cpu", "--llama-cpp", llama_cpp, "--layout", lay,
               "--data", tmp / "train.roles.jsonl", "--eval-data", tmp / "eval.roles.jsonl", "--eval-roles",
               "--n-eval", 4, "--n-seq", 8, "--shard", 4, "--imatrix-seqs", 4)
    assert "CACHE_DONE" in log
    _run("omk_qad.kfac", "--model", tiny, "--cache", tmp / "cache", "--out", tmp / "fac", "--device", "cpu",
         "--windows", 8, "--seq", 64, "--layers-per-pass", 2)
    _run("omk_qad.kfac_round", "--factors", tmp / "fac", "--imatrix", tmp / "cache/imatrix.gguf", "--qtype", "PTQ1_0",
         "--stems", "qwen_routed", "--ternary-layout", lay, "--imatrix-folded", tmp / "cache/imatrix.folded.pt",
         "--method", "gptq", "--ste", 3, "--device", "cpu", "--base-hf", tiny, "--save-latents", tmp / "seeds")
    cap = ("omk_qad.block_test", "capture", "--model", tiny, "--cache", tmp / "cache", "--layers", "1,2",
           "--train-windows", 5, "--eval-windows", 2, "--seq", 64, "--shard", 2, "--device", "cpu",
           "--min-free-gb", 0)
    log = _run(*cap, "--out", tmp / "cap")
    assert "BLK_CAPTURE_DONE" in log
    return {"tmp": tmp, "tiny": tiny, "lay": lay, "llama_cpp": llama_cpp, "cap": cap}


def test_capture_drain_resume_equals_uninterrupted(setup):
    """A capture drained after its first shard and relaunched holds the uninterrupted capture's tensors."""
    tmp = setup["tmp"]
    d = tmp / "cap_drain"
    proc = _popen(*setup["cap"], "--out", d)
    lines = _until(proc, "BLK_CAPTURE train 2/5")
    (d / "control").write_text("drain\n")
    lines += proc.stdout.readlines()
    assert proc.wait() == 75 and any("BLK_CAPTURE_DRAINED" in ln for ln in lines), "".join(lines)[-3000:]
    assert not (d / "DONE.json").exists()
    log = _run(*setup["cap"], "--out", d)
    assert "BLK_CAPTURE_DONE" in log
    _same_shards(_shards(tmp / "cap"), _shards(d))
    meta = json.loads((tmp / "cap/meta.json").read_text())
    assert set(meta["windows"]["train"]).isdisjoint(meta["windows"]["eval"])
    # an unfinished capture dir of other settings is refused, never mixed
    other = tmp / "cap_other"
    _run(*[4 if x == 5 else x for x in setup["cap"]], "--out", other)
    (other / "DONE.json").unlink()
    with pytest.raises(AssertionError, match="BLK_REFUSED"):
        _run(*setup["cap"], "--out", other)


def _train(setup, arm, out, *extra):
    tmp = setup["tmp"]
    args = ["omk_qad.block_test", "train", "--capture", tmp / "cap", "--layer", 1, "--arm", arm, "--layout",
            setup["lay"], "--imatrix", tmp / "cache/imatrix.gguf", "--llama-cpp", setup["llama_cpp"], "--out", out,
            "--steps", 8, "--tokens-per-step", 128, "--lr", "1e-3", "--warmup", 2, "--log-every", 1,
            "--snapshot-steps", 0, "--snapshot-minutes", 1000, "--device", "cpu", "--eval-n", 4]
    if arm == "A":
        args += ["--seeds", tmp / "seeds"]
    if arm == "B":
        args += ["--factors", tmp / "fac", "--kr-ste", 3]
    return [*args, *extra]


def _final(out):
    d = json.loads((out / "DONE.json").read_text())
    return d, torch.load(out / "final_latents.pt", weights_only=False)


def test_three_arms_and_table(setup):
    """A, C and B finish; A starts from the seeds (a lower init error than C's plain ternarization); the table."""
    tmp = setup["tmp"]
    res = {}
    for arm in ("A", "C", "B"):
        log = _run(*_train(setup, arm, tmp / f"arm_{arm}"))
        assert "BLK_ARM_DONE" in log, log[-2000:]
        res[arm] = _final(tmp / f"arm_{arm}")[0]
    assert "already complete" in _run(*_train(setup, "A", tmp / "arm_A"))  # a done dir returns at once
    tags = {a: [(e["step"], e["tag"]) for e in r["evals"]] for a, r in res.items()}
    assert (0, "init") in tags["A"] and (8, "final") in tags["C"]
    assert (4, "grid_end") in tags["B"] and (4, "rerounded") in tags["B"]
    init = {a: r["evals"][0]["eval_rel_mse"] for a, r in res.items()}
    assert init["A"] < init["C"], init  # K-FAC seeds start closer to the teacher than plain rounding
    assert init["B"] < init["C"], init  # the 7-level grid of the BF16 weights is finer than ternary
    assert (tmp / "arm_B/seeds_B/layer_01.done.json").exists()
    log = _run("omk_qad.block_test", "table", tmp / "arm_A", tmp / "arm_C", tmp / "arm_B")
    assert "BLK_TABLE layer 1 step 0 init" in log and "A-C" in log


@pytest.mark.parametrize("arm", ["C", "B"])
def test_drain_and_crash_resume_bitwise(setup, arm):
    """Drained mid-run (control file / SIGTERM) or crashed after a snapshot: the resumed run == the uninterrupted."""
    tmp = setup["tmp"]
    ref_d, ref_l = _final(tmp / f"arm_{arm}") if (tmp / f"arm_{arm}/DONE.json").exists() else (None, None)
    if ref_d is None:
        _run(*_train(setup, arm, tmp / f"arm_{arm}"))
        ref_d, ref_l = _final(tmp / f"arm_{arm}")

    def check(out):
        d, lat = _final(out)
        assert all(torch.equal(lat[k], ref_l[k]) for k in ref_l)
        strip = lambda ev: [{k: v for k, v in e.items() if k != "time"} for e in ev]  # noqa: E731
        assert strip(d["evals"]) == strip(ref_d["evals"])

    # drain through the control file at step 3 (B: inside the grid phase), then at step 6 by SIGTERM
    out = tmp / f"drain_{arm}"
    proc = _popen(*_train(setup, arm, out))
    lines = _until(proc, "step 3/8")
    (out / "control").write_text("drain\n")
    lines += proc.stdout.readlines()
    assert proc.wait() == 75 and any("BLK_DRAINED" in ln for ln in lines), "".join(lines)[-3000:]
    proc = _popen(*_train(setup, arm, out))
    lines = _until(proc, "step 6/8")
    proc.terminate()
    lines += proc.stdout.readlines()
    assert proc.wait() == 75 and any("BLK_RESUME" in ln for ln in lines), "".join(lines)[-3000:]
    log = _run(*_train(setup, arm, out))
    assert "BLK_RESUME" in log and "BLK_ARM_DONE" in log
    check(out)

    # a crash (kill -9 equivalent) at step 7 after a snapshot every 2 steps: resumed from step 6
    out = tmp / f"crash_{arm}"
    env = {**os.environ, "OMK_BLK_CRASH_AT": "7"}
    args = _train(setup, arm, out)
    i = args.index("--snapshot-steps")
    args[i + 1] = 2
    proc = _popen(*args, env=env)
    lines = proc.stdout.readlines()
    assert proc.wait() == 9, "".join(lines)[-2000:]
    log = _run(*args)
    assert "BLK_RESUME" in log and "at step 6" in log and "BLK_ARM_DONE" in log
    check(out)


RUNNER = "omk_qad/recipes/qwen4_27b_ternary_qad/runhost/bs2_block_test.sh"


def _runner_env(setup, v):
    """A bs2-shaped run dir ``v`` (symlinks to the tiny artifacts) and the runner's environment for a CPU run."""
    from pathlib import Path

    tmp = setup["tmp"]
    for src, dst in ((tmp / "cache", "cache_27b_razor"), (tmp / "fac", "kfac/factors"), (tmp / "seeds", "seeds"),
                     (setup["lay"], "layout/layout_v2_experts_ptq1_mtp.pt")):
        (v / dst).parent.mkdir(parents=True, exist_ok=True)
        if not (v / dst).exists():
            (v / dst).symlink_to(src)
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "BLK_V": str(v), "BLK_PY": sys.executable, "MODEL": str(setup["tiny"]),
           "LLAMA_CPP": str(setup["llama_cpp"]), "BLK_LAYERS": "1 2", "BLK_TRAIN_WINDOWS": "5", "BLK_EVAL_WINDOWS": "2",
           "BLK_SEQ": "64", "BLK_CAPTURE_ARGS": "--shard 2 --min-free-gb 0", "BLK_DEVICE": "cpu",
           "BLK_NO_GPU_CHECK": "1", "OMK": str(root),
           "BLK_TRAIN_ARGS": "--steps 8 --tokens-per-step 128 --lr 1e-3 --warmup 2 --log-every 1 --snapshot-steps 0 "
                             "--eval-n 4 --kr-ste 3"}
    return root / RUNNER, env


def test_runner_drain_resume_equals_uninterrupted(setup):
    """bs2_block_test.sh end to end on CPU: drained while the arms run, rerun -> every arm == the uninterrupted run."""
    tmp = setup["tmp"]
    sh, env = _runner_env(setup, tmp / "v_ref")
    proc = subprocess.run(["bash", str(sh), "cpu"], env=env, capture_output=True, text=True)
    log = (tmp / "v_ref/block_test.log").read_text()
    assert proc.returncode == 0 and "BLK_DONE" in log and "BLK_TABLE layer 2" in log, log[-3000:] + proc.stderr[-2000:]

    sh, env = _runner_env(setup, tmp / "v_dr")
    p = subprocess.Popen(["bash", str(sh), "cpu"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    arm_log = tmp / "v_dr/block_test/L1_C.log"
    for _ in range(600):  # until arm L1_C has trained a few steps
        if arm_log.exists() and "step 3/8" in arm_log.read_text():
            break
        assert p.poll() is None
        time.sleep(0.5)
    out = subprocess.run(["bash", str(sh), "drain"], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and "drain requested" in out.stdout
    assert p.wait(timeout=600) == 0
    log = (tmp / "v_dr/block_test.log").read_text()
    assert "BLK_DRAINED arms" in log and "BLK_DONE" not in log, log[-3000:]
    st = subprocess.run(["bash", str(sh), "status"], env=env, capture_output=True, text=True).stdout
    assert "capture: DONE" in st
    proc = subprocess.run(["bash", str(sh), "cpu"], env=env, capture_output=True, text=True)
    log = (tmp / "v_dr/block_test.log").read_text()
    assert proc.returncode == 0 and "BLK_DONE" in log, log[-3000:]
    for d in sorted((tmp / "v_ref/block_test").glob("L*_*")):
        if not d.is_dir():
            continue
        a = torch.load(d / "final_latents.pt", weights_only=False)
        b = torch.load(tmp / "v_dr/block_test" / d.name / "final_latents.pt", weights_only=False)
        assert all(torch.equal(a[k], b[k]) for k in a), d.name
