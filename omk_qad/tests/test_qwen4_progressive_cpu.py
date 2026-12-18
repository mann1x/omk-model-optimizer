# SPDX-License-Identifier: Apache-2.0
"""bm-926 progressive-bit start on the tiny Qwen4 (CPU): nested 7-level grid -> K-FAC ternary re-round -> ternary.

Owner 2026-12-18 19:18 CET: phase 1 trains the routed experts on the symmetric grid {-3..3} x d (``--grid-levels 3``,
same folded basis and 128-groups as PTQ1_0, so ternary is a nested subset); ``kfac_round --base-ckpt`` unfolds those
latents and rounds them to ternary with the BF16 factors; phase 3 starts a ternary run from those seeds, its data
cursor after phase 1's rows (``--data-skip``). ``--base-ckpt`` on a checkpoint holding the HF weights reproduces
``--base-hf`` (bit for bit in the model basis, to fp16 rounding when folded).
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
          "f = {'routed_experts': sys.argv[5], 'shared_experts': 'Q8_0', 'dense_mlp': 'Q8_0'}\n"
          "o = dict.fromkeys(('attention', 'linear_attn', 'embedding', 'lm_head'), 'Q8_0')\n"
          "lay = build_layout(Path(sys.argv[1]), Path(sys.argv[2]), 'Q8_0', fixed=f, overrides=o,"
          " work=Path(sys.argv[3]), mtp=False, mtp_type='trunk')\n"
          "torch.save(lay, sys.argv[4])\n")


def _layout(tiny, llama_cpp, tmp_path, qtype):
    out = tmp_path / f"layout_{qtype}.pt"
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", LAYOUT, str(tiny), str(llama_cpp),
                           str(tmp_path / f"lay_{qtype}"), str(out), qtype], capture_output=True, text=True)
    assert proc.returncode == 0 and out.exists(), proc.stderr[-3000:]
    return out


def _seed_files(d):
    return {f.name: torch.load(f, weights_only=False)["latent"] for f in sorted(d.glob("layer_*.pt"))}


def test_grid_quant_nests_ternary_and_fits_the_scale():
    """{-L..L} x d per 128-group; L=3 fits better than L=1; d is a weighted least-squares fixed point (fp16)."""
    from omk_qad.ternary import G, grid_quant

    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 4 * G, generator=g)
    imp = torch.rand(4, G, generator=g) + 0.1
    for levels in (1, 3):
        q, d = grid_quant(x, levels, imp, return_qd=True)
        assert torch.equal(q, q.round()) and int(q.abs().max()) == levels  # integers in [-L, L], the grid is used
        assert torch.equal(d, d.half().float()) and (d > 0).all()  # fp16 scales, one per 128-group
        assert torch.equal(grid_quant(x, levels, imp), (q * d[..., None]).reshape(16, 4 * G))
    e1 = ((grid_quant(x, 1, imp) - x) ** 2).mean()
    e3 = ((grid_quant(x, 3, imp) - x) ** 2).mean()
    assert e3 < 0.5 * e1
    y = grid_quant(x, 3, imp).reshape(16, 4, G)  # perturbing a group's scale (same integers) costs weighted error
    w = x.reshape(16, 4, G)
    base = (imp * (y - w) ** 2).sum()
    for f in (0.97, 1.03):
        assert (imp * (y * f - w) ** 2).sum() > base


def test_grid_phase_then_kfac_ternary_reround_then_ternary_phase(tmp_path):
    """Grid QAD -> --base-ckpt ternary seeds (== --base-hf on HF weights) -> seeded ternary QAD after --data-skip."""
    llama_cpp = _llama_cpp_with_qwen4()
    if llama_cpp is None:
        pytest.skip("no built llama.cpp with the qwen4exp architecture (set OMK_LLAMA_CPP)")
    tiny = make_tiny("qwen4_moe", tmp_path / "m", mtp=False)
    for name, n in (("train", 24), ("eval", 8)):
        _seqs(tmp_path / f"seqs.{name}.jsonl", n, name, len(name))
        _run("omk_qad.ids_windows", "--seqs", tmp_path / f"seqs.{name}.jsonl", "--out",
             tmp_path / f"{name}.roles.jsonl", "--seq", 64)
    lay_t = _layout(tiny, llama_cpp, tmp_path, "PTQ1_0")

    base = ("--mode", "qad", "--model", tiny, "--cache", tmp_path / "cache", "--seq", 64, "--topk", 16,
            "--device", "cpu", "--llama-cpp", llama_cpp, "--layout", lay_t)
    log = _run("omk_qad.train", "--phase", "cache", *base, "--data", tmp_path / "train.roles.jsonl",
               "--eval-data", tmp_path / "eval.roles.jsonl", "--eval-roles", "--n-eval", 4, "--n-seq", 8, "--shard", 4,
               "--imatrix-seqs", 4)
    assert "CACHE_DONE" in log
    _run("omk_qad.kfac", "--model", tiny, "--cache", tmp_path / "cache", "--out", tmp_path / "fac", "--device", "cpu",
         "--windows", 8, "--seq", 64, "--layers-per-pass", 2)

    tern = ("--imatrix", tmp_path / "cache/imatrix.gguf", "--imatrix-convention", "msq", "--ternary-method", "top:86",
            "--latent-dtype", "fp16")
    opt = ("--data-order", "cache", "--n-seq", 8, "--bs", 1, "--cache-epochs", 1, "--steps", 4, "--stop-at", 2,
           "--lr", "1e-3", "--fp-lr", "1e-4", "--warmup", 1, "--beta1", 0, "--clip", "1.0", "--loss", "kl",
           "--export-only", "embedding", "--eval-every", 2, "--save-every", 100, "--snapshot-every", 0, "--no-wandb",
           "--train-classes", "routed_experts")
    # phase 1: the routed experts on the nested 7-level grid (same layout, same folded basis)
    log = _run("omk_qad.train", "--phase", "train", *base, *tern, *opt, "--grid-levels", 3, "--out", tmp_path / "b1")
    assert "GRID_LEVELS" in log and "QAD_DONE" in log
    ck1 = tmp_path / "b1/stage1/last.pt"
    assert ck1.exists() and not (tmp_path / "b1/stage1/final.pt").exists()  # --stop-at: last.pt, never final.pt
    assert any(".experts." in k for k in torch.load(ck1, weights_only=False, mmap=True)["folded"])

    kr = ("omk_qad.kfac_round", "--factors", tmp_path / "fac", "--imatrix", tmp_path / "cache/imatrix.gguf",
          "--qtype", "PTQ1_0", "--stems", "qwen_routed", "--ternary-layout", lay_t,
          "--imatrix-folded", tmp_path / "cache/imatrix.folded.pt", "--method", "gptq", "--ste", 3, "--device", "cpu")
    from omk_qad.kfac_round import HfExperts
    from omk_qad.ternary import HadamardBasis, install_layout_signs

    hf = HfExperts(str(tiny))
    names = [k for k in hf.map if ".mlp.experts." in k and "mtp" not in k]
    w_hf = {k: hf.get_fused(int(k.split(".layers.")[1].split(".")[0]), k.rsplit(".", 1)[1]) for k in names}
    _run(*kr, "--base-hf", tiny, "--save-latents", tmp_path / "s_hf")
    a = _seed_files(tmp_path / "s_hf")
    # model-basis checkpoint of the HF weights == --base-hf, bit for bit
    torch.save({"step": 0, "latents": w_hf}, tmp_path / "hf_plain.pt")
    log = _run(*kr, "--base-ckpt", tmp_path / "hf_plain.pt", "--save-latents", tmp_path / "s_plain")
    assert "KFACR_BASE_CKPT" in log
    b = _seed_files(tmp_path / "s_plain")
    assert a and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    # folded checkpoint of the HF weights: unfolded back, the same seeds up to the fold round trip
    lay = torch.load(lay_t, weights_only=False)
    install_layout_signs(lay)
    blk = lay["hadamard_block"]
    fold = {k: HadamardBasis(v.shape[-1], "cpu", block=blk).fold(v.reshape(-1, v.shape[-1])).reshape(v.shape)
            for k, v in w_hf.items()}
    folded = {"step": 0, "latents": fold, "folded": dict.fromkeys(fold, blk), "args": {"layout": str(lay_t)}}
    torch.save(folded, tmp_path / "hf_folded.pt")
    _run(*kr, "--base-ckpt", tmp_path / "hf_folded.pt", "--save-latents", tmp_path / "s_fold")
    c = _seed_files(tmp_path / "s_fold")
    assert c.keys() == a.keys()
    same = sum(int(torch.eq(a[k], c[k]).sum()) for k in a) / sum(a[k].numel() for k in a)
    assert same > 0.99, same
    torch.save({**folded, "args": {"layout": str(tmp_path / "other.pt")}}, tmp_path / "hf_other.pt")
    with pytest.raises(AssertionError, match="--ternary-layout must be that file"):
        _run(*kr, "--base-ckpt", tmp_path / "hf_other.pt", "--save-latents", tmp_path / "s_other")

    # phase 2: the trained grid latents re-rounded to ternary; they moved, so the seeds differ from the HF ones
    log = _run(*kr, "--base-ckpt", ck1, "--save-latents", tmp_path / "s_b", "--report", tmp_path / "kr_b.json")
    assert "KFACR_DONE" in log and json.loads((tmp_path / "kr_b.json").read_text())["base"] == str(ck1)
    d = _seed_files(tmp_path / "s_b")
    assert d.keys() == a.keys() and any(not torch.equal(a[k], d[k]) for k in a)

    # the re-round resumes per layer: a drain exits 75 at a layer boundary, a partial launch's layers are skipped,
    # a layer without its done marker (a crash mid-layer) is rounded again -- the seeds equal one uninterrupted run
    sdr = tmp_path / "s_drain"  # a drain written while it runs: exit 75 at the next layer boundary, then resume
    cmd = [sys.executable, "-W", "ignore", "-m", *map(str, kr[:-4]), "--ste", "400", "--device", "cpu", "--base-ckpt",
           str(ck1), "--save-latents", str(sdr), "--control", str(tmp_path / "ctl")]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for ln in proc.stdout:
        lines.append(ln)
        if ln.startswith("KFACR_LAYER "):
            (tmp_path / "ctl").write_text("drain\n")
            break
    lines += proc.stdout.readlines()
    assert proc.wait() == 75 and any(ln.startswith("KFACR_DRAINED ") for ln in lines), "".join(lines)[-2000:]
    n_before = len(list(sdr.glob("layer_*.done.json")))
    log = _run(*cmd[4:])
    assert log.count("KFACR_LAYER_RESUMED") == n_before >= 1 and "KFACR_DONE" in log
    sr = tmp_path / "s_r"
    first = sorted(int(f.name[6:8]) for f in (tmp_path / "fac").glob("layer_*.pt"))[0]
    _run(*kr, "--base-ckpt", ck1, "--save-latents", sr, "--layers", str(first))
    stem_file = f"layer_{first + 1:02d}.ffn_gate_exps.pt"
    (sr / stem_file).write_text("crashed")  # an unfinished layer's leftover stem file, no done marker
    log = _run(*kr, "--base-ckpt", ck1, "--save-latents", sr, "--report", tmp_path / "kr_r.json")
    assert f"KFACR_LAYER_RESUMED {first} " in log
    assert f"KFACR_REDO {stem_file}" in log
    e = _seed_files(sr)
    assert e.keys() == d.keys() and all(torch.equal(d[k], e[k]) for k in d)
    tot_b = json.loads((tmp_path / "kr_b.json").read_text())["total"]
    tot_r = json.loads((tmp_path / "kr_r.json").read_text())["total"]
    assert all(abs(tot_b[k]["kfac"] - tot_r[k]["kfac"]) <= 1e-9 * max(1.0, abs(tot_b[k]["kfac"])) for k in tot_b)
    with pytest.raises(AssertionError, match="belongs to another rounding"):  # same dir, other inputs
        _run(*kr[:-4], "--ste", 2, "--device", "cpu", "--base-ckpt", ck1, "--save-latents", sr)
    legacy = tmp_path / "s_legacy"  # a seed dir from before the identity file: never overwritten, no resume
    legacy.mkdir()
    name = f"layer_{first:02d}.ffn_gate_exps.pt"
    (legacy / name).write_bytes((sr / name).read_bytes())
    with pytest.raises(AssertionError, match="exists \\(never overwritten\\)"):
        _run(*kr, "--base-ckpt", ck1, "--save-latents", legacy)

    # phase 3: ternary from those seeds, data after phase 1's two rows
    log = _run("omk_qad.train", "--phase", "train", *base, *tern, *opt, "--init-latents", tmp_path / "s_b",
               "--data-skip", 2, "--out", tmp_path / "b3")
    assert "DATA_SKIP the data cursor starts at row 2" in log and "SEED_LATENTS" in log and "QAD_DONE" in log
    assert "rows [2]" in log and "rows [0]" not in log
    with pytest.raises(AssertionError, match="--data-skip"):  # the order must hold skip + the run's rows
        _run("omk_qad.train", "--phase", "train", *base, *tern, *opt, "--data-skip", 7, "--out", tmp_path / "b_over")
