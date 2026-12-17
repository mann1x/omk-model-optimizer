# SPDX-License-Identifier: Apache-2.0
"""bm-926 v2 on the tiny Qwen4: K-FAC factors -> ternary expert rounding -> seeded, experts-only QAD (CPU).

Stage A (omk_qad.kfac + omk_qad.kfac_round --qtype PTQ1_0 --ternary-layout, W0 from the HF checkpoint) writes folded
seeds; stage B (omk_qad.train --init-latents --train-classes routed_experts) starts from them with every always-on
class at a block type, frozen. The seeded student's routed experts are the seeds bit for bit, and its step-0 eval
differs from the unseeded one only through the experts.
"""

import json
import subprocess
import sys

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True)

from omk_qad.tests.test_qwen4_e2e_cpu import _run, _seqs  # noqa: E402
from omk_qad.tests.test_qwen4_tiny_cpu import _llama_cpp_with_qwen4  # noqa: E402
from omk_qad.tiny import make_tiny  # noqa: E402

LAYOUT = ("import sys, torch; from pathlib import Path; from omk_qad.layout import build_layout\n"
          "f = {'routed_experts': 'PTQ1_0', 'shared_experts': 'Q8_0', 'dense_mlp': 'Q8_0'}\n"
          "o = dict.fromkeys(('attention', 'linear_attn', 'embedding', 'lm_head'), 'Q8_0')\n"
          "lay = build_layout(Path(sys.argv[1]), Path(sys.argv[2]), 'Q8_0', fixed=f, overrides=o,"
          " work=Path(sys.argv[3]), mtp=False, mtp_type='trunk')\n"
          "torch.save(lay, sys.argv[4])\n")


def test_kfac_ternary_seed_then_experts_only_qad(tmp_path):
    """Factors -> folded ternary seeds -> a seeded experts-only run that starts elsewhere than the plain one."""
    llama_cpp = _llama_cpp_with_qwen4()
    if llama_cpp is None:
        pytest.skip("no built llama.cpp with the qwen4exp architecture (set OMK_LLAMA_CPP)")
    tiny = make_tiny("qwen4_moe", tmp_path / "m", mtp=False)
    for name, n in (("train", 24), ("eval", 8)):
        _seqs(tmp_path / f"seqs.{name}.jsonl", n, name, len(name))
        _run("omk_qad.ids_windows", "--seqs", tmp_path / f"seqs.{name}.jsonl", "--out",
             tmp_path / f"{name}.roles.jsonl", "--seq", 64)
    lay = tmp_path / "layout.pt"
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", LAYOUT, str(tiny), str(llama_cpp),
                           str(tmp_path / "lay"), str(lay)], capture_output=True, text=True)
    assert proc.returncode == 0 and lay.exists(), proc.stderr[-3000:]
    layout = torch.load(lay, weights_only=False)
    types = {(t["cls"], t["type"]) for t in layout["targets"].values() if t["cls"] in ("routed_experts", "attention")}
    assert types == {("routed_experts", "PTQ1_0"), ("attention", "Q8_0")}

    common = ("--mode", "qad", "--model", tiny, "--cache", tmp_path / "cache", "--layout", lay, "--seq", 64,
              "--topk", 16, "--device", "cpu", "--llama-cpp", llama_cpp)
    log = _run("omk_qad.train", "--phase", "cache", *common, "--data", tmp_path / "train.roles.jsonl", "--eval-data",
               tmp_path / "eval.roles.jsonl", "--eval-roles", "--n-eval", 4, "--n-seq", 8, "--shard", 4,
               "--imatrix-seqs", 4)
    assert "CACHE_DONE" in log

    # stage A: factors on the BF16 model, ternary rounding of the routed experts in the folded basis
    _run("omk_qad.kfac", "--model", tiny, "--cache", tmp_path / "cache", "--out", tmp_path / "fac", "--device", "cpu",
         "--windows", 8, "--seq", 64, "--layers-per-pass", 2)
    n_layers = len(list((tmp_path / "fac").glob("layer_*.pt")))
    assert n_layers >= 2
    seeds = tmp_path / "seed"
    log = _run("omk_qad.kfac_round", "--factors", tmp_path / "fac", "--base-hf", tiny, "--imatrix",
               tmp_path / "cache/imatrix.gguf", "--qtype", "PTQ1_0", "--stems", "qwen_routed", "--ternary-layout", lay,
               "--imatrix-folded", tmp_path / "cache/imatrix.folded.pt", "--method", "gptq", "--ste", 5,
               "--save-latents", seeds, "--report", tmp_path / "kfacr.json", "--device", "cpu")
    assert "KFACR_TERNARY" in log and "KFACR_DONE" in log
    rep = json.loads((tmp_path / "kfacr.json").read_text())
    assert rep["total"]["final"]["kfac"] < rep["total"]["rtn"]["kfac"]  # the rounding beats plain ternarization
    files = sorted(seeds.glob("layer_*.pt"))
    assert len(files) == 3 * n_layers
    ck = torch.load(files[0], weights_only=False)
    assert ck["basis"] == "folded" and ck["qtype"] == "PTQ1_0" and ck["latent"].dtype == torch.float16

    # stage B: seeded, experts only; the always-on classes frozen at their block types
    tern = ("--imatrix", tmp_path / "cache/imatrix.gguf", "--imatrix-convention", "msq", "--ternary-method", "top:86",
            "--latent-dtype", "fp16")
    train = ("omk_qad.train", "--phase", "train", *common, *tern, "--data-order", "cache", "--n-seq", 8, "--bs", 1,
             "--cache-epochs", 1, "--steps", 2, "--lr", "1e-4", "--fp-lr", "1e-4", "--warmup", 1, "--beta1", 0,
             "--clip", "1.0", "--loss", "kl", "--export-only", "embedding", "--eval-every", 2, "--save-every", 2,
             "--no-wandb", "--train-classes", "routed_experts")
    log = _run(*train, "--init-latents", seeds, "--out", tmp_path / "run_seed")
    assert "SEED_LATENTS" in log
    assert "folded) <- K-FAC" in log and "TRAINABLE" in log and "QAD_DONE" in log
    log0 = _run(*train, "--out", tmp_path / "run_plain")
    assert "QAD_DONE" in log0

    def step0(run):
        res = json.loads((run / "stage1" / "summary.json").read_text())["results"]
        return next(r for r in res if r["tag"] == "init")["klk"]

    k_seed, k_plain = step0(tmp_path / "run_seed"), step0(tmp_path / "run_plain")
    print(f"step0 klk plain {k_plain:.5f} seeded {k_seed:.5f}")
    assert k_seed != k_plain
