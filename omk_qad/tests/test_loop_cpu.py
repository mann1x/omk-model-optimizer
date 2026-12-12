# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""omk_qad.loop (bm-918): the PyTorch port of upstream's MLX loop adapter.

- names + shapes of the full-size Qwen3.8-27B adapter == upstream ``ckpt_200`` (fixture of its header), meta device;
- zero-init identity: a fresh adapter gives T=2 / T=3 logits bit-identical to T=1 (upstream's Gate 1);
- once the gates move, T>1 differs, gradients reach the adapter only (base frozen), and grad checkpointing gives the
  same loss and gradients as the plain forward;
- save / load round trip (upstream names, ``.json`` with ``loop_config``) restores the outputs exactly.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from omk_qad.loop import LoopConfig, LoopedModel

DATA = Path(__file__).parent / "data"


def _tiny_lm(seed: int = 0):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from omk_qad.ptq import use_torch_kernels

    cfg = Qwen3_5TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=12,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 3, full_attention_interval=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, max_position_embeddings=512, tie_word_embeddings=False)
    torch.manual_seed(seed)
    lm = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for p in lm.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.05)
    use_torch_kernels(lm)
    return lm


def _loop(seed: int = 0, **kw) -> LoopedModel:
    kw.setdefault("grad_checkpoint", True)
    cfg = LoopConfig(core_start=4, core_end=8, coda_lora_layers=2, num_passes=3, deep_supervision=False, **kw)
    torch.manual_seed(seed + 1)
    return LoopedModel(_tiny_lm(seed), cfg)


def _perturb(m: LoopedModel, scale: float = 0.05, seed: int = 7) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in m.named_adapter_params():
            p.add_(torch.randn(p.shape, generator=g) * scale)


IDS = torch.randint(0, 512, (1, 48), generator=torch.Generator().manual_seed(3))


def test_full_size_names_and_shapes_match_upstream_ckpt200():
    from huggingface_hub import hf_hub_download
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    hdr = json.loads((DATA / "loop_ckpt200_header.json").read_text())
    try:
        raw = json.loads(Path(hf_hub_download("ManniX-ITA/Qwen3.8-27B-Omnimerge-v6", "config.json")).read_text())
    except Exception as exc:  # offline
        pytest.skip(f"v6 config.json not reachable: {exc}")
    text = dict(raw.get("text_config", raw))
    for k in ("model_type", "architectures", "transformers_version", "dtype", "torch_dtype"):
        text.pop(k, None)
    with torch.device("meta"):
        lm = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text))
        m = LoopedModel(lm, LoopConfig.from_metadata({"version": 2, "loop_config": hdr["loop_config"]}))
    ours = {k: list(p.shape) for k, p in m.named_adapter_params()}
    assert ours == hdr["tensors"]
    assert m.num_trainable_parameters() == sum(int(torch.Size(s).numel()) for s in hdr["tensors"].values())


def test_zero_init_is_identity_at_every_depth():
    m = _loop()
    with torch.no_grad():
        t1 = m(IDS, num_passes=1)
        for t in (2, 3, 4):
            assert torch.equal(m(IDS, num_passes=t), t1), f"T={t} differs from T=1 at init"


def test_zero_init_identity_with_delta_rms_match():
    m = _loop(delta_rms_match=True)
    with torch.no_grad():
        assert torch.equal(m(IDS, num_passes=3), m(IDS, num_passes=1))


def test_moved_gates_change_output_and_train_adapter_only():
    m = _loop()
    _perturb(m)
    with torch.no_grad():
        assert not torch.allclose(m(IDS, num_passes=3), m(IDS, num_passes=1))
    m.train()
    anchor, s0, ctx = m.compute_stem(IDS)
    out = m.forward_from_stem(anchor, s0, ctx, 3, deep_supervision=True)
    assert len(out) == 3
    loss = sum(torch.nn.functional.cross_entropy(o[0, :-1].float(), IDS[0, 1:]) for o in out)
    loss.backward()
    assert all(p.grad is None for p in m.lm.parameters() if not p.requires_grad)
    assert not any(p.requires_grad for n, p in m.lm.named_parameters()
                   if not any(t in n for t in ("lora_a", "lora_b", "pass_delta", "rem_delta")))
    got = {k for k, p in m.named_adapter_params() if p.grad is not None and p.grad.abs().sum() > 0}
    assert any(k.startswith("workspace_entry.") for k in got)
    assert any(".mixer." in k for k in got)
    assert any(k.startswith("core_steps.") and ".layer." in k for k in got)
    assert any(k.startswith("coda.") for k in got)


def test_grad_checkpoint_matches_plain_forward():
    grads = []
    for ck in (True, False):
        m = _loop(grad_checkpoint=ck)
        _perturb(m)
        m.train()
        anchor, s0, ctx = m.compute_stem(IDS)
        out = m.forward_from_stem(anchor, s0, ctx, 3, deep_supervision=False)
        loss = torch.nn.functional.cross_entropy(out[0, :-1].float(), IDS[0, 1:])
        loss.backward()
        grads.append((loss.item(), {k: p.grad.clone() for k, p in m.named_adapter_params() if p.grad is not None}))
    (l1, g1), (l2, g2) = grads
    assert l1 == pytest.approx(l2, rel=1e-6)
    assert g1.keys() == g2.keys()
    for k in g1:
        torch.testing.assert_close(g1[k], g2[k], rtol=1e-4, atol=1e-7, msg=k)


def test_save_load_round_trip(tmp_path):
    a = _loop()
    _perturb(a)
    a.save_adapters(tmp_path / "ckpt_1.safetensors", extra={"step": 1})
    meta = json.loads((tmp_path / "ckpt_1.json").read_text())
    assert meta["version"] == 2 and meta["loop_config"]["core_start"] == 4 and meta["step"] == 1
    b = _loop(seed=0)
    rep = b.load_adapters(tmp_path / "ckpt_1.safetensors")
    assert not rep["missing"] and not rep["unexpected"] and not rep["shape"]
    with torch.no_grad():
        assert torch.equal(a(IDS, num_passes=3), b(IDS, num_passes=3))
    with pytest.raises(ValueError):
        _strict_mismatch(tmp_path)


def _strict_mismatch(tmp_path):
    from safetensors.torch import load_file, save_file

    st = load_file(str(tmp_path / "ckpt_1.safetensors"))
    st.pop(next(iter(st)))
    save_file(st, str(tmp_path / "bad.safetensors"))
    _loop().load_adapters(tmp_path / "bad.safetensors", strict=True)


def test_v1_kappa_is_translated(tmp_path):
    from safetensors.torch import load_file, save_file

    a = _loop()
    a.save_adapters(tmp_path / "c.safetensors")
    st = load_file(str(tmp_path / "c.safetensors"))
    k = "core_steps.0.mixer.delta_kappa"
    st["core_steps.0.mixer.kappa"] = st.pop(k) + 1.25  # v1 stored kappa = 1 + delta_kappa
    save_file(st, str(tmp_path / "v1.safetensors"))
    b = _loop()
    b.load_adapters(tmp_path / "v1.safetensors")
    torch.testing.assert_close(dict(b.named_adapter_params())[k].detach(), torch.full((64,), 0.25))


def _corpus(path: Path, n: int, length: int, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with path.open("w") as f:
        for i in range(n):
            ids = torch.randint(0, 512, (length,), generator=g).tolist()
            role = [0] * (length // 3) + [1] * (length - length // 3)
            f.write(json.dumps({"id": f"w{i}", "ids": ids, "role": role}) + "\n")


def test_trainer_end_to_end_and_resume(tmp_path):
    import shutil

    from huggingface_hub import hf_hub_download

    from omk_qad.loop import train
    from omk_qad.tiny import REFERENCE, TOKENIZER_FILES

    model_dir = tmp_path / "tiny"
    _tiny_lm().save_pretrained(model_dir)
    for fname in TOKENIZER_FILES:  # load_text_causal_lm returns a tokenizer too (the trainer does not use it)
        shutil.copy(hf_hub_download(REFERENCE["dense"], fname), model_dir / fname)
    _corpus(tmp_path / "train.jsonl", 6, 64, 1)
    _corpus(tmp_path / "eval.jsonl", 2, 64, 2)
    out = tmp_path / "run"
    base = ["--model", str(model_dir), "--data", str(tmp_path / "train.jsonl"), "--eval", str(tmp_path / "eval.jsonl"),
            "--out", str(out), "--device", "cpu", "--seq-len", "64", "--grad-accum", "1", "--max-train-passes", "3",
            "--core-start", "4", "--core-end", "8", "--coda-lora-layers", "2", "--mixer-rank", "8", "--lora-rank", "4",
            "--coda-lora-rank", "4", "--kl-window", "8", "--kl-topk", "16", "--ckpt-every", "2", "--keep", "1",
            "--val-every", "2", "--val-n", "2", "--freeze-lora-steps", "1", "--lam-margin", "0.1",
            "--anchor-dropout", "0.25", "--delta-rms-match", "--lr", "1e-3", "--gate-lr", "2e-3"]
    train.main([*base, "--steps", "2"])
    assert (out / "last.pt").exists() and (out / "ckpt_2.safetensors").exists()
    train.main([*base, "--steps", "4"])  # resumes at step 2
    recs = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in recs] == [0, 1, 2, 3]
    assert recs[0]["lora_frozen"] and not recs[1]["lora_frozen"]
    assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in recs)
    assert {"gnorm/gate_state_nowd", "upd/lora_wd", "clip/gate_wd"} <= set(recs[1])
    assert not (out / "ckpt_2.safetensors").exists() and (out / "ckpt_4.safetensors").exists()  # --keep 1
    vals = [json.loads(x) for x in (out / "val.jsonl").read_text().splitlines()]
    assert [v["step"] for v in vals] == [0, 2, 4] and "nll_t3.p0_4k" in vals[0]
    assert vals[0]["nll_t2.all"] == pytest.approx(vals[0]["nll_base_t1.all"], abs=1e-6)  # zero-init identity
    assert (out / "final.safetensors").exists() and json.loads((out / "state.json").read_text())["status"] == "done"
    m = _loop(delta_rms_match=True, mixer_rank=8, entry_rank=8, lora_rank=4, coda_lora_rank=4)
    assert not m.load_adapters(out / "final.safetensors")["missing"]


def _tiny_model_dir(tmp_path: Path) -> Path:
    import shutil

    from huggingface_hub import hf_hub_download

    from omk_qad.tiny import REFERENCE, TOKENIZER_FILES

    model_dir = tmp_path / "tiny"
    _tiny_lm().save_pretrained(model_dir)
    for fname in TOKENIZER_FILES:
        shutil.copy(hf_hub_download(REFERENCE["dense"], fname), model_dir / fname)
    return model_dir


def _teacher_cache(path: Path, n: int, length: int, k: int, seed: int, teacher=None, empty_unscored=False) -> None:
    """An omk_qad QAD cache (cache.json + one train_0000.pt shard): x / role / top-k idx / log-prob val.

    ``teacher`` = a causal LM whose log-softmax gives the cached top-k (default: a random distribution per position).
    ``empty_unscored`` mimics a GGUF-teacher cache, which leaves unscored positions zero.
    """
    path.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 512, (n, length), generator=g)
    role = torch.zeros(n, length, dtype=torch.int8)
    role[:, length // 3:] = 1
    if teacher is not None:
        with torch.no_grad():
            lp_full = torch.log_softmax(teacher(x).logits[:, :-1].float(), -1)
    else:
        lp_full = torch.log_softmax(torch.randn(n, length - 1, 512, generator=g) * 3.0, -1)
    val, idx = torch.topk(lp_full, k, dim=-1)
    if empty_unscored:
        un = ~(role[:, 1:] > 0)
        idx[un], val[un] = 0, 0.0
    torch.save({"x": x.to(torch.int32), "idx": idx.to(torch.int32), "val": val.to(torch.float16), "role": role},
               path / "train_0000.pt")
    (path / "cache.json").write_text(json.dumps({"n_seq": n, "shard": 64, "topk": k, "seq": length}))


def _cache_args(model_dir: Path, tmp_path: Path, cache: Path, out: Path) -> list[str]:
    return ["--model", str(model_dir), "--teacher-cache", str(cache), "--eval", str(tmp_path / "eval.jsonl"),
            "--out", str(out), "--device", "cpu", "--seq-len", "64", "--grad-accum", "1", "--max-train-passes", "3",
            "--core-start", "4", "--core-end", "8", "--coda-lora-layers", "2", "--mixer-rank", "8", "--lora-rank", "4",
            "--coda-lora-rank", "4", "--kl-window", "8", "--ckpt-every", "2", "--keep", "1", "--val-every", "2",
            "--val-n", "2", "--freeze-lora-steps", "1", "--delta-rms-match", "--lr", "1e-3", "--gate-lr", "2e-3",
            "--ret-frac", "0.5", "--seed", "3"]


def test_teacher_cache_rows_and_teacher_match_the_cache(tmp_path):
    from omk_qad.loop.train import CacheRows

    _teacher_cache(tmp_path / "c", 3, 64, 16, 5)
    sh = torch.load(tmp_path / "c" / "train_0000.pt")
    rows = CacheRows(str(tmp_path / "c"), 48)
    assert len(rows.rows) == 3
    rid, ids, role = rows.tensors(1, "cpu")
    assert rid == "cache1" and ids.shape == (1, 48) and torch.equal(ids[0], sh["x"][1, :48].long())
    assert torch.equal(role, sh["role"][1, :48])
    pos = torch.tensor([20, 30, 46])
    idx, lp = rows.teacher(1, pos, "cpu")
    assert idx.shape == (1, 3, 16) and torch.equal(idx[0], sh["idx"][1, pos].long())
    assert torch.equal(lp[0], sh["val"][1, pos].float())


def test_teacher_cache_refuses_positions_the_cache_did_not_score(tmp_path):
    from omk_qad.loop.train import CacheRows

    _teacher_cache(tmp_path / "c", 2, 64, 16, 5, empty_unscored=True)
    rows = CacheRows(str(tmp_path / "c"), 64)
    rows.teacher(0, torch.tensor([40, 50]), "cpu")  # scored positions: fine
    with pytest.raises(SystemExit, match="not a log-probability"):
        rows.teacher(0, torch.tensor([5, 50]), "cpu")  # position 5 is unscored (role 0)


def test_trainer_with_teacher_cache(tmp_path):
    from omk_qad.loop import train

    model_dir = _tiny_model_dir(tmp_path)
    _corpus(tmp_path / "eval.jsonl", 2, 64, 2)
    # 1. the cache's teacher IS the frozen base: a zero-init adapter starts at KL ~ 0 (same as the T=1 self-teacher)
    _teacher_cache(tmp_path / "self", 4, 64, 16, 7, teacher=_tiny_lm())
    out1 = tmp_path / "run_self"
    train.main([*_cache_args(model_dir, tmp_path, tmp_path / "self", out1), "--steps", "1", "--lam-kl", "1.0"])
    r1 = json.loads((out1 / "train.jsonl").read_text().splitlines()[0])
    assert r1["kl"] < 0.05, r1["kl"]  # top-16 of 512 + tail term, the base equals the teacher
    # 2. a different teacher (random distributions): KL is large, training runs, resumes, refuses a teacher change
    _teacher_cache(tmp_path / "other", 4, 64, 16, 8)
    out = tmp_path / "run"
    base = _cache_args(model_dir, tmp_path, tmp_path / "other", out)
    train.main([*base, "--steps", "2", "--lam-kl", "1.0"])
    train.main([*base, "--steps", "4", "--lam-kl", "1.0"])
    recs = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in recs] == [0, 1, 2, 3]
    assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in recs)
    assert recs[0]["kl"] > 10 * max(r1["kl"], 1e-3)
    assert (out / "final.safetensors").exists()
    with pytest.raises(SystemExit, match="RUN_REFUSED"):
        train.main([*_cache_args(model_dir, tmp_path, tmp_path / "self", out), "--steps", "6"])
    with pytest.raises(SystemExit, match="exactly one"):
        train.main([*base, "--data", str(tmp_path / "eval.jsonl"), "--steps", "6"])


def test_probe_matches_the_trainers_validation_and_resumes(tmp_path):
    """bm-920: omk_qad.loop.probe's ``scored`` bucket == the trainer's own validation of the same adapter and rows.

    Without an adapter the probe's T=1 is the plain model's CE; position buckets partition ``all``; a rerun skips
    the windows already written. Then the gate readouts on the run's val.jsonl and the probe summary.
    """
    import shutil
    import subprocess
    import sys

    from huggingface_hub import hf_hub_download

    from omk_qad.loop import gate, probe, train
    from omk_qad.tiny import REFERENCE, TOKENIZER_FILES

    model_dir = tmp_path / "tiny"
    lm = _tiny_lm()
    lm.save_pretrained(model_dir)
    for fname in TOKENIZER_FILES:
        shutil.copy(hf_hub_download(REFERENCE["dense"], fname), model_dir / fname)
    _corpus(tmp_path / "train.jsonl", 6, 64, 1)
    _corpus(tmp_path / "eval.jsonl", 2, 64, 2)
    out = tmp_path / "run"
    train.main(["--model", str(model_dir), "--data", str(tmp_path / "train.jsonl"), "--eval",
                str(tmp_path / "eval.jsonl"), "--out", str(out), "--device", "cpu", "--seq-len", "64",
                "--grad-accum", "1", "--max-train-passes", "3", "--core-start", "4", "--core-end", "8",
                "--coda-lora-layers", "2", "--mixer-rank", "8", "--lora-rank", "4", "--coda-lora-rank", "4",
                "--kl-window", "8", "--kl-topk", "16", "--ckpt-every", "2", "--keep", "1", "--val-every", "2",
                "--val-n", "2", "--freeze-lora-steps", "1", "--delta-rms-match", "--lr", "1e-3", "--gate-lr", "2e-3",
                "--steps", "4"])
    v = [json.loads(x) for x in (out / "val.jsonl").read_text().splitlines()][-1]

    pa = ["--model", str(model_dir), "--data", str(tmp_path / "eval.jsonl"), "--device", "cpu", "--seq-len", "64"]
    probe.main([*pa, "--adapter", str(out / "final.safetensors"), "--passes", "2,3", "--chunk", "16",
                "--out", str(tmp_path / "p.jsonl"), "--summary", str(tmp_path / "p.json")])
    s = json.loads((tmp_path / "p.json").read_text())["buckets"]
    sc = s["scored"]
    assert sc["nll_t1"] == pytest.approx(v["nll_base_t1.all"], abs=2e-5)
    assert sc["nll_t2"] == pytest.approx(v["nll_t2.all"], abs=2e-5)
    assert sc["nll_t3"] == pytest.approx(v["nll_t3.all"], abs=2e-5)
    assert s["all"]["tokens"] == 2 * 63 and s["scored"]["tokens"] == 2 * (64 - 64 // 3)
    assert s["p0_4k"]["tokens"] == s["all"]["tokens"] and "role0" in s and "role1_p0_4k" in s

    # no adapter: T=1 of the plain model == its own CE
    probe.main([*pa, "--out", str(tmp_path / "b.jsonl"), "--summary", str(tmp_path / "b.json")])
    rows = [json.loads(x) for x in (tmp_path / "eval.jsonl").read_text().splitlines()]
    with torch.no_grad():
        ce = [torch.nn.functional.cross_entropy(lm(torch.tensor([r["ids"]])).logits[0, :-1].float(),
                                                torch.tensor(r["ids"][1:]), reduction="sum") for r in rows]
    base = json.loads((tmp_path / "b.json").read_text())["buckets"]["all"]
    assert base["nll_t1"] == pytest.approx(float(sum(ce)) / (2 * 63), abs=2e-4) and "nll_t2" not in base
    n_lines = len((tmp_path / "b.jsonl").read_text().splitlines())
    probe.main([*pa, "--out", str(tmp_path / "b.jsonl"), "--summary", str(tmp_path / "b.json")])  # resumes: no-op
    assert len((tmp_path / "b.jsonl").read_text().splitlines()) == n_lines == 2
    with pytest.raises(SystemExit, match="needs --adapter"):
        probe.main([*pa, "--passes", "2", "--out", str(tmp_path / "c.jsonl"), "--summary", str(tmp_path / "c.json")])

    # gates: verdict from the same numbers, exit code = verdict
    ok, msg = gate.gate_a(out / "val.jsonl")
    want = v["nll_t2.all"] < v["nll_base_t1.all"] and v["max_abs_tanh_gs"] >= 0.08
    assert ok == want and msg.startswith(f"LOOP_GATE_A {'PASS' if want else 'FAIL'}")
    ok, msg = gate.gate_final(tmp_path / "p.json", ["all", "scored"])
    want = all(s[b]["nll_t3"] < s[b]["nll_t2"] < s[b]["nll_t1"] for b in ("all", "scored"))
    assert ok == want and "LOOP_GATE_FINAL" in msg
    syn = tmp_path / "syn.json"
    syn.write_text(json.dumps({"buckets": {"all": {"nll_t1": 1.0, "nll_t2": 0.9, "nll_t3": 0.8, "tokens": 9},
                                           "p8k": {"nll_t1": 1.0, "nll_t2": 0.9, "nll_t3": 0.95, "tokens": 9}}}))
    assert gate.gate_final(syn, ["all"])[0] and not gate.gate_final(syn, ["all", "p8k"])[0]
    assert not gate.gate_final(syn, ["all"], margin=0.2)[0]
    with pytest.raises(SystemExit, match="lacks T=1/2/3"):
        gate.gate_final(tmp_path / "b.json", ["all"])
    rc = subprocess.run([sys.executable, "-m", "omk_qad.loop.gate", "final", str(syn), "--buckets", "all,p8k"],
                        capture_output=True, text=True, check=False)
    assert rc.returncode == 1 and rc.stdout.startswith("LOOP_GATE_FINAL FAIL")


def _eval_pt(path: Path, lm, n: int, length: int, k: int, seed: int, self_teacher: bool) -> dict:
    """A QAD cache eval.pt: x / role / teacher top-k (idx, val) / family. Teacher = ``lm`` or a random one."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 512, (n, length), generator=g)
    role = torch.zeros(n, length, dtype=torch.int8)
    role[:, length // 4:] = 1
    role[0, length // 2: length // 2 + 5] = 2  # anchor positions: not teacher-scored
    with torch.no_grad():
        lp = torch.log_softmax((lm(x).logits[:, :-1].float() if self_teacher
                                else torch.randn(n, length - 1, 512, generator=g) * 3.0), -1)
    val, idx = torch.topk(lp, k, dim=-1)
    ev = {"x": x.to(torch.int32), "idx": idx.to(torch.int32), "val": val.to(torch.float16), "role": role,
          "family": torch.tensor([i % 2 for i in range(n)]), "families": ["fa", "fb"]}
    torch.save(ev, path)
    return ev


def test_loop_score_is_the_trainers_arithmetic_and_gates_kl(tmp_path):
    """bm-920: omk_qad.loop.score == token_terms over teacher-scored positions, as omk_qad.train._score.

    A teacher equal to the model scores klk 0 / top-1 1; a zero-init adapter changes nothing at T=2; a rerun resumes;
    ``omk_qad.loop.gate kl`` reads the verdict off the summary.
    """
    from omk_qad.loop import gate, score
    from omk_qad.train import teacher_scored, token_terms

    model_dir = _tiny_model_dir(tmp_path)
    lm = _tiny_lm()
    ev = _eval_pt(tmp_path / "eval.pt", lm, 3, 48, 16, 5, self_teacher=False)
    base = ["--model", str(model_dir), "--eval", str(tmp_path / "eval.pt"), "--device", "cpu", "--chunk", "7"]
    score.main([*base, "--out", str(tmp_path / "s.jsonl"), "--summary", str(tmp_path / "s.json")])
    s = json.loads((tmp_path / "s.json").read_text())
    ref, per_fam = {"klk": 0.0, "top1": 0.0, "n": 0}, {}
    with torch.no_grad():
        for i in range(3):
            x = ev["x"][i].long()
            lg = lm(x[None]).logits[0, :-1].float()
            j, k, ce, t1 = token_terms(lg, ev["idx"][i], ev["val"][i], x[1:])
            m = teacher_scored(ev["role"][i, 1:])
            f = per_fam.setdefault(ev["families"][i % 2], [0.0, 0])
            ref["klk"] += k[m].sum().item()
            ref["top1"] += t1[m].sum().item()
            ref["n"] += int(m.sum())
            f[0] += k[m].sum().item()
            f[1] += int(m.sum())
    t1s = s["t1"]
    assert t1s["scored"] == ref["n"] == 3 * (48 - 48 // 4) - 5
    assert t1s["klk"] == pytest.approx(ref["klk"] / ref["n"], rel=1e-5)
    assert t1s["top1"] == pytest.approx(ref["top1"] / ref["n"], rel=1e-6)
    for nm, (kk, nn) in per_fam.items():
        assert t1s["families"][nm]["klk"] == pytest.approx(kk / nn, rel=1e-5)
    assert sum(b["scored"] for b in t1s["buckets"].values()) == ref["n"]

    score.main([*base, "--out", str(tmp_path / "s.jsonl"), "--summary", str(tmp_path / "s.json")])  # resumes: no-op
    assert len((tmp_path / "s.jsonl").read_text().splitlines()) == 3

    _eval_pt(tmp_path / "self.pt", lm, 2, 40, 16, 6, self_teacher=True)
    score.main(["--model", str(model_dir), "--eval", str(tmp_path / "self.pt"), "--device", "cpu",
                "--out", str(tmp_path / "self.jsonl"), "--summary", str(tmp_path / "self.json")])
    me = json.loads((tmp_path / "self.json").read_text())["t1"]
    assert me["klk"] < 1e-4 and me["top1"] == 1.0

    m = _loop(delta_rms_match=True, mixer_rank=8, entry_rank=8, lora_rank=4, coda_lora_rank=4)  # zero init
    m.save_adapters(tmp_path / "zero.safetensors")
    score.main([*base, "--adapter", str(tmp_path / "zero.safetensors"), "--passes", "2,3",
                "--out", str(tmp_path / "z.jsonl"), "--summary", str(tmp_path / "z.json")])
    z = json.loads((tmp_path / "z.json").read_text())
    assert z["t1"]["klk"] == pytest.approx(t1s["klk"], rel=1e-5)
    assert z["t2"]["klk"] == pytest.approx(z["t1"]["klk"], abs=1e-6) and abs(z["kl_gain_t3"]) < 1e-6
    ok, msg = gate.gate_kl(tmp_path / "z.json", 3)
    assert not ok and msg.startswith("LOOP_GATE_KL FAIL")  # no gain is not a pass
    _perturb(m)  # opened gates: T=2 / T=3 must move off T=1 (the passes are really run)
    m.save_adapters(tmp_path / "moved.safetensors")
    score.main([*base, "--adapter", str(tmp_path / "moved.safetensors"), "--passes", "2",
                "--out", str(tmp_path / "mv.jsonl"), "--summary", str(tmp_path / "mv.json")])
    mv = json.loads((tmp_path / "mv.json").read_text())
    assert mv["t1"]["klk"] == pytest.approx(t1s["klk"], rel=1e-5) and abs(mv["kl_gain_t2"]) > 1e-4
    syn = tmp_path / "syn.json"
    syn.write_text(json.dumps({"t1": {"klk": 0.08, "scored": 9, "buckets": {"p0_4k": {"klk": 0.08}}},
                               "t3": {"klk": 0.07, "buckets": {"p0_4k": {"klk": 0.075}}}}))
    assert gate.gate_kl(syn, 3)[0] and not gate.gate_kl(syn, 3, margin=0.006)[0]
    with pytest.raises(SystemExit, match="needs T=1 and T=3"):
        gate.gate_kl(tmp_path / "s.json", 3)
