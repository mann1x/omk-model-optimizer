# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE (bm-926): the trainer's gradients on a full-ternary student equal plain autograd.

The hook path (served weights, use counting, checkpoint recompute, chunked head, folded ternary latents) against a
reference forward of the same served weights through ``torch.func.functional_call``. Covers what Qwen4 adds to the
trainer: hyper-connection streams, the per-layer embedding block with a ternary table buffer, the sparse-attention
indexer (a discrete selection, the same in both), fused expert tensors. Needs a llama.cpp that knows ``qwen4exp``.
"""

import subprocess
import sys

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True)

from omk_qad.tests.test_qad_cpu import _args  # noqa: E402
from omk_qad.tests.test_qwen4_e2e_cpu import _run, _seqs  # noqa: E402
from omk_qad.tests.test_qwen4_tiny_cpu import _llama_cpp_with_qwen4  # noqa: E402
from omk_qad.tiny import make_tiny  # noqa: E402

LAYOUT = ("import sys, torch; from pathlib import Path; from omk_qad.layout import build_layout\n"
          "t = dict.fromkeys(('routed_experts', 'shared_experts', 'dense_mlp', 'attention', 'linear_attn',"
          " 'embedding', 'lm_head'), 'PQ2_0')\n"
          "f = {k: t[k] for k in ('routed_experts', 'shared_experts', 'dense_mlp')}\n"
          "o = {k: v for k, v in t.items() if k not in f}\n"
          "lay = build_layout(Path(sys.argv[1]), Path(sys.argv[2]), 'Q8_0', fixed=f, overrides=o,"
          " work=Path(sys.argv[3]), mtp=False)\n"
          "torch.save(lay, sys.argv[4])\n")


def test_gradients_match_autograd_on_qwen4(tmp_path):
    """Every trunk latent's update gradient and every float parameter's gradient, against autograd."""
    from omk_qad import train as T
    from omk_qad.ptq import load_text_causal_lm

    llama_cpp = _llama_cpp_with_qwen4()
    if llama_cpp is None:
        pytest.skip("no built llama.cpp with the qwen4exp architecture (set OMK_LLAMA_CPP)")
    tiny = make_tiny("qwen4_moe", tmp_path / "m")
    for name, n in (("train", 24), ("eval", 8)):
        _seqs(tmp_path / f"seqs.{name}.jsonl", n, name, len(name))
        _run("omk_qad.ids_windows", "--seqs", tmp_path / f"seqs.{name}.jsonl", "--out",
             tmp_path / f"{name}.roles.jsonl", "--seq", 64)
    lay = tmp_path / "layout.pt"
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", LAYOUT, str(tiny), str(llama_cpp),
                           str(tmp_path / "lay"), str(lay)], capture_output=True, text=True)
    assert proc.returncode == 0 and lay.exists(), proc.stderr[-3000:]
    cache = tmp_path / "cache"
    _run("omk_qad.train", "--phase", "cache", "--mode", "qad", "--model", tiny, "--cache", cache, "--layout", lay,
         "--seq", 64, "--topk", 16, "--device", "cpu", "--llama-cpp", llama_cpp, "--data",
         tmp_path / "train.roles.jsonl", "--eval-data", tmp_path / "eval.roles.jsonl", "--eval-roles", "--n-eval", 4,
         "--n-seq", 8, "--shard", 4, "--imatrix-seqs", 4)

    a = _args(tiny, ce_weight=0.3, loss_chunk=24, mtp="freeze", export_only="", llama_cpp=str(llama_cpp))
    student, lats, fp, ctl, head = T.build_student(a, torch.load(lay, weights_only=False))
    folded = [n for n, lat in lats.items() if lat.basis is not None]
    assert "model.embed_tokens.weight" in folded and lats["model.embed_tokens.weight"].segments  # trained, ternary
    assert any(".mlp.experts." in n for n in folded) and any("linear_attn" in n for n in folded)
    sh = torch.load(cache / "train_0000.pt")
    x, idx, val = sh["x"][:2].long(), sh["idx"][:2], sh["val"][:2]
    cap = {}
    for n, lat in lats.items():
        lat.update = lambda g, n=n: cap.__setitem__(n, g.clone())
    served = {n: lat.served().clone() for n, lat in lats.items()}
    T.train_step(student, lats, lats[head], fp, None, x, idx, val, a)
    assert set(cap) == set(lats) and ctl.stats["undelivered"] == 0
    named = dict(student.named_parameters())
    fp_names = [n for n, p in named.items() if p.requires_grad and n not in lats]
    ref, _ = load_text_causal_lm(a.model, "cpu", torch.float32, "tern")
    leaves = {n: t.clone().requires_grad_() for n, t in served.items()}
    fpl = {n: named[n].detach().clone().requires_grad_() for n in fp_names}
    lg = torch.func.functional_call(ref, {**leaves, **fpl}, (x,)).logits[:, :-1].float()
    j, _, ce, _ = T.token_terms(lg.reshape(-1, lg.shape[-1]), idx.reshape(-1, idx.shape[-1]),
                               val.reshape(-1, val.shape[-1]), x[:, 1:].reshape(-1))
    ((j.sum() + a.ce_weight * ce.sum()) / j.numel()).backward()
    for n, g in cap.items():
        lat, r = lats[n], leaves[n].grad
        assert r is not None and r.norm() > 0, n
        if lat.basis is not None:  # the update is in the latent's own (folded) basis
            r = lat._to_latent(r.reshape(lat.rows, lat.cols)).reshape(lat.shape)
        assert (g - r).norm() / r.norm() < 1e-4, (n, float((g - r).norm() / r.norm()))
    dead = []
    for n in fp_names:
        r = fpl[n].grad
        if r is None or float(r.abs().max()) == 0:  # e.g. the indexer's projection: its output is a selection
            assert named[n].grad is None or float(named[n].grad.abs().max()) == 0, n
            dead.append(n)
            continue
        assert named[n].grad is not None, n
        assert (named[n].grad - r).norm() / r.norm() < 1e-4, (n, float((named[n].grad - r).norm() / r.norm()))
    assert all("indexer" in n for n in dead), dead
