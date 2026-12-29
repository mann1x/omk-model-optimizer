# SPDX-License-Identifier: Apache-2.0
"""bm-935: the indexer loss end to end under data parallel, on the tiny Qwen4 with its MTP head.

``--dp 2`` (two gloo processes): every class but the embedding trains, ``--indexer-loss`` trains the indexers
(windows longer than the indexer budget, so it selects), ``--lr-by-type`` scales the latents. On the 27B the indexer
gradient first arrived after the data-parallel reduce order was fixed ("11 gradients delivered after their latent
was reduced"); this runs that path on CPU. Needs a built llama.cpp that knows ``qwen4exp`` (``OMK_LLAMA_CPP``).
"""

import os
import re
import subprocess
import sys

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True)

from omk_qad.tests.test_qwen4_e2e_cpu import _exports_mtp, _run, _seqs  # noqa: E402
from omk_qad.tests.test_qwen4_tiny_cpu import _llama_cpp_with_qwen4  # noqa: E402
from omk_qad.tiny import make_tiny  # noqa: E402

SEQ = 192  # tiny indexer_budget 64: the indexer selects past position 64

LAYOUT = ("import sys, torch; from pathlib import Path; from omk_qad.layout import build_layout\n"
          "f = {'routed_experts': 'PQ2_0', 'shared_experts': 'Q8_0', 'dense_mlp': 'Q8_0'}\n"
          "o = {'attention': 'Q8_0', 'linear_attn': 'Q8_0', 'embedding': 'Q8_0', 'lm_head': 'Q8_0'}\n"
          "lay = build_layout(Path(sys.argv[1]), Path(sys.argv[2]), 'Q8_0', fixed=f, overrides=o,"
          " work=Path(sys.argv[3]), mtp=sys.argv[5] == '1', mtp_type='trunk')\n"
          "torch.save(lay, sys.argv[4])\n")


@pytest.mark.parametrize("mtp", [False, True], ids=["trunk", "with_mtp_head"])
def test_indexer_loss_trains_under_dp(tmp_path, mtp):
    """3 steps at --dp 2: every step logs the indexer KL, the run finishes, and the indexer weights moved."""
    llama_cpp = _llama_cpp_with_qwen4()
    if llama_cpp is None:
        pytest.skip("no built llama.cpp with the qwen4exp architecture (set OMK_LLAMA_CPP)")
    if mtp and not _exports_mtp(llama_cpp):
        pytest.skip(f"{llama_cpp} has no Qwen4 MTP export")
    tiny = make_tiny("qwen4_moe", tmp_path / "m", mtp=mtp)
    for name, n in (("train", 16), ("eval", 6)):
        _seqs(tmp_path / f"seqs.{name}.jsonl", n, name, len(name))
        _run("omk_qad.ids_windows", "--seqs", tmp_path / f"seqs.{name}.jsonl", "--out",
             tmp_path / f"{name}.roles.jsonl", "--seq", SEQ)
    lay = tmp_path / "layout.pt"
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", LAYOUT, str(tiny), str(llama_cpp),
                           str(tmp_path / "lay"), str(lay), str(int(mtp))], capture_output=True, text=True)
    assert proc.returncode == 0 and lay.exists(), proc.stderr[-3000:]
    layout = torch.load(lay, weights_only=False)
    classes = sorted(set(layout["classes"].values()) - {"embedding"})
    assert "indexer" in classes
    common = ("--mode", "qad", "--model", tiny, "--cache", tmp_path / "cache", "--layout", lay, "--seq", SEQ,
              "--topk", 16, "--device", "cpu", "--llama-cpp", llama_cpp, "--mtp", "train" if mtp else "freeze")
    _run("omk_qad.train", "--phase", "cache", *common, "--data", tmp_path / "train.roles.jsonl", "--eval-data",
         tmp_path / "eval.roles.jsonl", "--eval-roles", "--n-eval", 4, "--n-seq", 8, "--shard", 4, "--imatrix-seqs", 4)
    env = {**os.environ, "OMK_QAD_DP_SELFTEST_MB": "4", "OMK_QAD_DP_GRACE": "10",
           "OMP_NUM_THREADS": str(max(1, len(os.sched_getaffinity(0)) // 2))}
    cmd = [sys.executable, "-W", "ignore", "-m", "omk_qad.train", "--phase", "train", *map(str, common),
           "--imatrix", str(tmp_path / "cache/imatrix.gguf"), "--imatrix-convention", "msq", "--latent-dtype", "fp16",
           "--export-only", "", "--data-order", "cache", "--n-seq", "8", "--bs", "1", "--dp", "2", "--cache-epochs",
           "1", "--steps", "3", "--lr", "1e-3", "--fp-lr", "1e-3", "--fp-lr-scale", "rms", "--warmup", "1",
           "--beta1", "0", "--clip", "1.0", "--loss", "kl", "--eval-every", "3", "--save-every", "3", "--no-wandb",
           "--train-classes", ",".join(classes), "--indexer-loss", "1", "--indexer-queries", "16",
           "--latent-min", "32768",  # the tiny indexer (49,152 weights) is a latent, as on the 27B
           "--lr-by-type", "Q8_0=0.1,F32=0.1" + (",F16=0.1" if mtp else ""), "--skip-init-eval",
           "--out", str(tmp_path / "run")]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    log = p.stdout + p.stderr
    assert p.returncode == 0 and "QAD_DONE" in log, log[-5000:]
    assert "INDEXER_LOSS weight 1.0" in log and "LR_BY_TYPE" in log and "INIT_EVAL skipped" in log
    kls = [float(v) for v in re.findall(r"^step \d+ .* indexer_kl (\S+)", log, re.MULTILINE)]
    assert len(kls) == 3 and all(v > 0 for v in kls), kls
    assert "delivered after" not in log
    final = torch.load(tmp_path / "run/stage1/final.pt", weights_only=False, map_location="cpu")
    lat = final["latents"]
    from safetensors.torch import load_file

    w0 = {}
    for f in sorted(tiny.glob("*.safetensors")):
        w0.update(load_file(f))
    w0 = {k.replace("model.language_model.", "model."): v for k, v in w0.items()}  # checkpoint -> text-model names
    ix = [n for n in lat if ".indexer.index_qk_proj." in n]
    assert ix and all(n in w0 for n in ix), (ix, [k for k in w0 if "index_qk" in k])
    moved = [n for n in ix if not torch.equal(lat[n].to(torch.float16).float(), w0[n].to(torch.float16).float())]
    assert moved, [n for n in lat if "indexer" in n][:4]
