# SPDX-License-Identifier: Apache-2.0
"""CPU test of omk_qad.grpo_train's merged-generation wrapper on a tiny Gemma-4 MoE (run in the omk-grpo env).

The LoRA scope (attention + dense MLP + router as nn.Linear, the fused experts through target_parameters) attaches to
exactly the intended tensors; a merged forward equals the adapter forward; after the merged block every base tensor is
bit-identical to its snapshot and the adapter forward is unchanged; a backward step reaches the expert LoRA.
"""
import os

import torch  # the omk-grpo env (torch, peft 0.20, transformers 5.9); it has no pytest: run the function directly


def tiny_gemma4():
    """A 2-layer Gemma-4 MoE with the real architecture config, random weights."""
    from transformers import AutoConfig, AutoModelForImageTextToText
    # only the architecture config is read (any Gemma-4 26B-A4B dir); the vendor dir it used is gone from bs2
    cfg = AutoConfig.from_pretrained(os.environ.get("OMK_GEMMA4_26B_CONFIG_DIR",
                                                    "/mnt/sdc/ml/models/gemma-4-26B-A4B-agentic-sft11final"))
    t = cfg.text_config
    t.hidden_size, t.intermediate_size, t.moe_intermediate_size = 64, 48, 16
    t.num_hidden_layers, t.num_attention_heads, t.num_key_value_heads = 2, 4, 2
    t.head_dim, t.global_head_dim, t.num_experts, t.top_k_experts = 16, 32, 8, 2
    t.vocab_size = 512
    if getattr(t, "layer_types", None):
        t.layer_types = t.layer_types[:2]
    for k in ("vision_config", "audio_config"):
        v = getattr(cfg, k, None)
        if v is not None:
            for a, val in (("hidden_size", 32), ("intermediate_size", 32), ("num_hidden_layers", 1),
                           ("num_attention_heads", 2), ("num_key_value_heads", 2), ("head_dim", 16)):
                if hasattr(v, a):
                    setattr(v, a, val)
    torch.manual_seed(0)
    return AutoModelForImageTextToText.from_config(cfg).to(torch.float32)


def test_merge_restore_exact():
    """Merged forward == adapter forward; after the merge block every base tensor is bit-identical."""
    from peft import LoraConfig, get_peft_model

    from omk_qad.grpo_train import LORA_LINEAR, LORA_PARAMS, Pristine, lora_layers

    m = tiny_gemma4()
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_LINEAR, target_parameters=LORA_PARAMS,
                                      lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    layers = lora_layers(pm)
    assert sum(1 for _, x in layers if not hasattr(x, "get_param")) == 2 * 8
    assert sum(1 for _, x in layers if hasattr(x, "get_param")) == 2 * 2
    assert not [n for n, _ in layers if "vision" in n or "audio" in n or "lm_head" in n]
    for _, x in layers:  # non-zero adapters, so a merge changes the output
        for p in x.lora_B.parameters():
            torch.nn.init.normal_(p, std=0.05)
    pr = Pristine.__new__(Pristine)
    pr.torch = torch
    pr.items = []
    from omk_qad.grpo_train import base_tensor
    for _, x in layers:
        t = base_tensor(x)
        pr.items.append((x, t, t.detach().clone()))
    ids = torch.randint(3, 500, (2, 12))
    pm.eval()
    with torch.no_grad():
        ref = pm(input_ids=ids).logits
        base_off = None
        with pm.disable_adapter():
            base_off = pm(input_ids=ids).logits
    assert not torch.allclose(ref, base_off), "adapters must change the output for the test to mean anything"
    torch.cuda.synchronize = lambda: None  # CPU run
    with pr.merged(), torch.no_grad():
        merged = pm(input_ids=ids).logits
    assert torch.allclose(merged, ref, atol=1e-4), (merged - ref).abs().max()
    assert pr.check() == 0
    with torch.no_grad():
        after = pm(input_ids=ids).logits
    assert torch.equal(after, ref)
    pm.train()
    out = pm(input_ids=ids, labels=ids)
    out.loss.backward()
    exp = [x for _, x in layers if hasattr(x, "get_param")]
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for x in exp for p in x.lora_A.parameters())


if __name__ == "__main__":
    test_merge_restore_exact()
    print("TEST_GRPO_MERGE_CPU PASS")
