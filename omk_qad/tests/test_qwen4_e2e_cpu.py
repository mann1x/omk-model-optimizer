# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE end to end on the tiny model (bm-926): windows -> layout -> teacher cache -> QAD steps -> ternary GGUF.

Full-ternary plan (experts, attention, linear attention, embedding, head as PQ2_0); the n-gram table is the
teacher's host table in the cache phase, a per-row ternary table in the student, never in a checkpoint, and one
unfolded PQ2_0 tensor in the GGUF. Needs a built llama.cpp that knows ``qwen4exp`` (``OMK_LLAMA_CPP``).
"""

import json
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no qwen4_moe (use the omk-modelopt-q4 env)", allow_module_level=True)

from omk_qad.tests.test_qwen4_tiny_cpu import _llama_cpp_with_qwen4, _plan  # noqa: E402
from omk_qad.tiny import make_tiny  # noqa: E402


def _run(*args):
    """A module of this package in its own process; its output on failure."""
    proc = subprocess.run([sys.executable, "-W", "ignore", "-m", *map(str, args)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout + proc.stderr


def _seqs(path, n, tag, seed):
    """``n`` answered prompts of random token ids (the seqs.<part>.jsonl schema)."""
    r = random.Random(seed)
    rows = [{"id": f"{tag}/{i}", "part": tag, "category": "chat",
             "prompt_ids": [248045] + [r.randrange(1000, 200000) for _ in range(r.randrange(8, 30))],
             "gen_ids": [r.randrange(1000, 200000) for _ in range(r.randrange(10, 60))] + [248046]} for i in range(n)]
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))


IDS = "760 3841 13477 37550 33075 888 279 15217 5388 13 733 220 16 24 21 24 11 33986 220 16 16 25286 383 279"


def _exports_mtp(llama_cpp) -> bool:
    """Whether this llama.cpp tree's converter writes the Qwen4 MTP head (b12386 does; older trees drop it)."""
    text = (llama_cpp / "conversion/qwen4exp.py").read_text()
    return "supports_mtp_export = True" in text and "no_mtp = True" not in text


@pytest.mark.parametrize("mtp", [False, True], ids=["trunk", "with_mtp_head"])
def test_windows_cache_train_export(tmp_path, mtp):
    """Every phase runs; the checkpoint has no table; the GGUF table is the student's table bit for bit.

    With the MTP head: it is loaded, trained and exported typed like the trunk (its experts and attention ternary,
    the two-source ``nextn.eh_proj`` F16). The reference logits serve the export-only embedding as the file holds it.
    """
    llama_cpp = _llama_cpp_with_qwen4()
    if llama_cpp is None:
        pytest.skip("no built llama.cpp with the qwen4exp architecture (set OMK_LLAMA_CPP)")
    if mtp and not _exports_mtp(llama_cpp):
        pytest.skip(f"the converter of {llama_cpp} does not export the Qwen4 MTP head (needs llama.cpp >= b12386)")
    tiny = make_tiny("qwen4_moe", tmp_path / "m", mtp=mtp)
    for name, n in (("train", 24), ("eval", 8)):
        _seqs(tmp_path / f"seqs.{name}.jsonl", n, name, len(name))
        _run("omk_qad.ids_windows", "--seqs", tmp_path / f"seqs.{name}.jsonl", "--out",
             tmp_path / f"{name}.roles.jsonl", "--seq", 64)
    over = dict.fromkeys(("attention", "linear_attn", "embedding", "lm_head"), "PQ2_0")
    snippet = ("import sys, torch; from pathlib import Path; from omk_qad.layout import build_layout\n"
               "t = dict.fromkeys(('routed_experts', 'shared_experts', 'dense_mlp', 'attention', 'linear_attn',"
               " 'embedding', 'lm_head'), 'PQ2_0')\n"
               "f = {k: t[k] for k in ('routed_experts', 'shared_experts', 'dense_mlp')}\n"
               "o = {k: v for k, v in t.items() if k not in f}\n"
               "lay = build_layout(Path(sys.argv[1]), Path(sys.argv[2]), 'Q8_0', fixed=f, overrides=o,"
               " work=Path(sys.argv[3]), mtp=sys.argv[5] == '1', mtp_type='trunk')\n"
               "torch.save(lay, sys.argv[4])\n")
    assert _plan(tiny, llama_cpp, tmp_path / "probe", over)[0] is not None
    lay = tmp_path / "layout.pt"
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", snippet, str(tiny), str(llama_cpp),
                           str(tmp_path / "lay"), str(lay), str(int(mtp))], capture_output=True, text=True)
    assert proc.returncode == 0 and lay.exists(), proc.stderr[-3000:]

    common = ("--mode", "qad", "--model", tiny, "--cache", tmp_path / "cache", "--layout", lay, "--seq", 64,
              "--topk", 16, "--device", "cpu", "--llama-cpp", llama_cpp)
    log = _run("omk_qad.train", "--phase", "cache", *common, "--data", tmp_path / "train.roles.jsonl", "--eval-data",
               tmp_path / "eval.roles.jsonl", "--eval-roles", "--n-eval", 4, "--n-seq", 8, "--shard", 4,
               "--imatrix-seqs", 4)
    assert "CACHE_DONE" in log and "'policy': 'host'" in log
    tern = ("--imatrix", tmp_path / "cache/imatrix.gguf", "--imatrix-convention", "msq", "--ternary-method", "top:86",
            "--latent-dtype", "fp16")
    log = _run("omk_qad.train", "--phase", "train", *common, *tern, "--data-order", "cache", "--n-seq", 8, "--bs", 1,
               "--cache-epochs", 1, "--steps", 2, "--lr", "1e-4", "--fp-lr", "1e-4", "--warmup", 1, "--beta1", 0,
               "--clip", "1.0", "--loss", "kl", "--export-only", "embedding", "--eval-every", 2, "--save-every", 2,
               "--no-wandb", "--out", tmp_path / "run")
    assert "QAD_DONE" in log and "'policy': 'tern'" in log
    assert ("MTP head: 31 tensors loaded" in log) == mtp
    final = tmp_path / "run/stage1/final.pt"
    assert final.stat().st_size < 400e6  # fp16 latents of 0.14B weights; the table is not in it

    def names(obj, out):
        if isinstance(obj, dict):
            for k, v in obj.items():
                out.append(str(k))
                names(v, out)
        return out

    assert not [k for k in names(torch.load(final, weights_only=False, map_location="cpu"), []) if "ngram" in k]

    out = tmp_path / "tiny.gguf"
    _run("omk_qad.train", "--phase", "export", *common, *tern, "--load", final, "--gguf", out, "--ternary-type",
         "PQ2_0", "--file-type", "PQ2_0", "--out", tmp_path / "export")
    rep = json.loads(out.with_suffix(".export.json").read_text())
    assert rep["ok"] and not rep["verify_failures"] and not rep["type_mismatches"] and not rep["source_not_exported"]
    assert rep["ple_table"]["type"] == "PQ2_0" and rep["tensors"]["per_layer_token_embd.weight"]["how"] == "ple-table"
    assert rep["type_counts"]["PQ2_0"] == (50 if mtp else 40)
    if mtp:
        head = {n: t["type"] for n, t in rep["tensors"].items() if n.startswith("blk.4.")}
        assert head["blk.4.nextn.eh_proj.weight"] == "F16" and sum(t == "PQ2_0" for t in head.values()) == 10
        assert head["blk.4.ffn_gate_exps.weight"] == "PQ2_0" and head["blk.4.hc_attn_down.weight"] == "Q8_0"
    log = _run("omk_qad.train", "--phase", "export", *common, *tern, "--load", final, "--ternary-type", "PQ2_0",
               "--file-type", "PQ2_0", "--out", tmp_path / "export", "--ref-ids", IDS, "--ref-logits",
               tmp_path / "ref.npy", "--ref-dump", tmp_path / "dump")
    assert "REF_EXPORT_ONLY served as exported: ['token_embd.weight']" in log
    assert np.load(tmp_path / "ref.npy").shape == (len(IDS.split()), 248320)

    check = ("import sys, numpy as np, torch\n"
             "sys.path.insert(0, sys.argv[1] + '/gguf-py')\n"
             "import gguf\n"
             "from omk_qad.ternary import register_gguf_types, unpack, decode, HadamardBasis\n"
             "from omk_qad.ternary_gate import _sign_table\n"
             "from omk_qad.ptq import load_text_causal_lm\n"
             "register_gguf_types(gguf)\n"
             "r = gguf.GGUFReader(sys.argv[2])\n"
             "t = next(x for x in r.tensors if x.name == 'per_layer_token_embd.weight')\n"
             "vals = decode(*unpack('PQ2_0', np.asarray(t.data).reshape(-1, 34), 128))\n"
             "m, _ = load_text_causal_lm(sys.argv[3], 'cpu', torch.float32, 'tern')\n"
             "tab = m.model.layers[1].ple.ple_embedding.ngram_embedding\n"
             "same = torch.equal(vals, tab(torch.arange(tab.num_embeddings)).float())\n"
             "keys = sorted(f for f in r.fields if '.ple.' in f)\n"
             "e = next(x for x in r.tensors if x.name == 'token_embd.weight')\n"
             "rows = decode(*unpack('PQ2_0', np.asarray(e.data).reshape(-1, e.data.shape[-1]), 256))\n"
             "ids = [int(i) for i in sys.argv[5].split()]\n"
             "block = int(r.fields['prism.hadamard.block_size'].contents())\n"
             "emb = HadamardBasis(256, signs=_sign_table(r)[256], block=block).unfold(rows[ids])\n"
             "ref = torch.from_numpy(np.load(sys.argv[4] + '/tok_embd.npy'))\n"
             "print('REF_EMBD_IS_THE_FILE', bool((emb - ref).abs().max() < 1e-6))\n"
             "width = r.fields['qwen4exp.embedding_length_per_layer_input'].contents()\n"
             "ratios = r.fields['qwen4exp.attention.compress_ratios'].contents()\n"
             "assert 'conv' not in r.fields['general.name'].contents().lower(), r.fields['general.name'].contents()\n"
             "print('TABLE_SAME', same, list(map(int, t.shape)), len(keys), 'ROW_WIDTH', int(width), 'RATIOS',"
             " list(map(int, ratios)))\n")
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", check, str(llama_cpp), str(out), str(tiny),
                           str(tmp_path / "dump"), IDS], capture_output=True, text=True)
    # the reference computes with the rows the file holds (not a re-quantization of the trained embedding)
    assert "REF_EMBD_IS_THE_FILE True" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-3000:]
    # the row width and the attention layer's compress ratio are metadata the runtime needs and the converter, fed a
    # hidden table and a config read through transformers, left out (opencoti mails 2901 / 2903)
    ratios = "[0, 0, 0, 4, 4]" if mtp else "[0, 0, 0, 4]"  # the head's block is an attention layer too
    assert f"TABLE_SAME True [128, 16832] 9 ROW_WIDTH 128 RATIOS {ratios}\n" in proc.stdout, (
        proc.stdout[-2000:] + proc.stderr[-3000:])
    assert np.isfinite(rep["size_bytes"])
