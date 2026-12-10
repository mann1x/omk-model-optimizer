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
