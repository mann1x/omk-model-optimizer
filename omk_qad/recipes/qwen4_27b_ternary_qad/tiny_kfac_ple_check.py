#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU check of omk_qad.kfac_ple on a miniature random-weight Qwen4 MoE text model (no checkpoint, no GPU).

Builds the real Qwen4 architecture from a checkpoint's config.json at toy sizes (n-gram table included) and checks:
  1. self_check: the hooked forward leaves the loss unchanged and the hooked gradient matches a finite difference
     (float32 here, so tighter than the 10 % the bf16 run allows);
  2. the accumulators of fisher_backward windows equal an independent computation: G_h / C_h from torch.autograd.grad
     of the same sampled-label loss at the gathered vector, counts / row Fisher by a plain loop over the row ids.

  python tiny_kfac_ple_check.py --config /path/to/Qwen4-27B-A3B-Coder/config.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

TOY_TEXT = {"hidden_size": 64, "head_dim": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            "num_hidden_layers": 4, "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                                                    "full_attention"],
            "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32, "hc_lowrank": 16, "indexer_head_dim": 16, "indexer_budget": 64,
            "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_value_head_dim": 16, "ngram_vocab_size_base": 4096, "split_ngram_parts": 2,
            "make_ngram_vocab_size_divisible_by": 16, "heads_per_ngram": 2, "ple_embed_dim": 64, "dtype": "float32",
            "vocab_size": 512, "ple_layer_ids": [1],
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [3, 3, 2], "partial_rotary_factor": 0.25,
                                "rope_theta": 10000000, "rope_type": "default"}, "partial_rotary_factor": 0.25}


def main(argv=None) -> int:
    """Run the checks; exit 0 when all hold."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    from transformers import AutoConfig, AutoModelForCausalLM

    from omk_qad import kfac_ple as kp
    from omk_qad.kfac import fisher_backward

    raw = json.loads(Path(a.config).read_text())
    text = dict(raw.get("text_config", raw))
    text.update(TOY_TEXT)
    for k in ("eos_token_id", "bos_token_id", "pad_token_id"):
        if isinstance(text.get(k), int) and text[k] >= TOY_TEXT["vocab_size"]:
            text[k] = TOY_TEXT["vocab_size"] - 1
    mt = text.pop("model_type", "qwen4_moe_text")
    cfg = AutoConfig.for_model(mt, **text)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = kp.ngram_modules(model)
    assert mods, "no n-gram module in the toy model"
    print("TINY", type(model).__name__, {j: (m.ngram_heads, m.ngram_embedding.embedding_dim,
                                          m.ngram_embedding.num_embeddings) for j, m in mods.items()}, flush=True)
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(1)
    xs = [torch.randint(0, TOY_TEXT["vocab_size"] - 1, (1, 96), generator=g) for _ in range(3)]
    roles = [torch.ones_like(x, dtype=torch.int8) for x in xs]
    roles[1][:, :40] = 0  # an unscored prefix

    kp.self_check(model, mods, xs[0], roles[0], dev)

    # exact: the hooked gradients scattered to their rows == autograd's gradient of the table itself
    for j, e in mods.items():
        grabbed = {}
        acc = kp.PleAcc(e, dev)
        hs = kp.attach({j: e}, {j: acc})
        acc.add = lambda g, grabbed=grabbed: grabbed.__setitem__("g", g.detach())
        loss, y = kp.fixed_label_loss(model, xs[1], roles[1])
        loss.backward()
        for h in hs:
            h.remove()
        heads, hd = e.ngram_heads, e.ngram_embedding.embedding_dim
        scat = torch.zeros_like(e.ngram_embedding.weight).index_add_(
            0, acc.ids.reshape(-1), grabbed["g"].reshape(-1, hd))
        w = e.ngram_embedding.weight
        w.requires_grad_(True)
        loss2, _ = kp.fixed_label_loss(model, xs[1], roles[1], y)
        (gw,) = torch.autograd.grad(loss2, w)
        w.requires_grad_(False)
        r = float((scat - gw).norm() / gw.norm())
        print(f"TINY_TABLE_GRAD layer {j} rel_diff {r:.2e} rows_touched {int((gw.abs().amax(1) > 0).sum())}",
              flush=True)
        if r > 1e-5:
            print("TINY_FAIL", flush=True)
            return 1

    # accumulators vs an independent computation with the same labels
    accs = {j: kp.PleAcc(e, dev) for j, e in mods.items()}
    hooks = kp.attach(mods, accs)
    gen = torch.Generator().manual_seed(7)
    for x, r in zip(xs, roles):
        fisher_backward(model, x, r, gen)
        assert all(acc.pending == 0 for acc in accs.values())
    for h in hooks:
        h.remove()

    gen = torch.Generator().manual_seed(7)
    for j, e in mods.items():
        acc, heads, hd = accs[j], e.ngram_heads, e.ngram_embedding.embedding_dim
        g_ref = torch.zeros(heads, hd, hd, dtype=torch.float64)
        c_ref = torch.zeros_like(g_ref)
        count = torch.zeros(e.ngram_embedding.num_embeddings, dtype=torch.int64)
        fis = torch.zeros(e.ngram_embedding.num_embeddings, dtype=torch.float64)
        for x, r in zip(xs, roles):
            got = {}

            def pre(_m, args, got=got):
                got["ids"] = args[0].detach().reshape(-1, heads)

            def post(_m, _a, out, got=got):
                leaf = out.detach().requires_grad_(True)
                got["leaf"] = leaf
                return leaf

            h1 = e.ngram_embedding.register_forward_pre_hook(pre)
            h2 = e.register_forward_hook(post)
            hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
            h1.remove()
            h2.remove()
            mask = r[:, 1:] > 0
            logits = model.lm_head(hidden[:, :-1][mask]).float()
            with torch.no_grad():
                y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)
                torch.randint(0, 2, (y.shape[0],), generator=gen)  # fisher_backward draws the signs too
            nll = -torch.log_softmax(logits, -1).gather(1, y).sum()
            (gl,) = torch.autograd.grad(nll, got["leaf"])
            gh = gl.reshape(-1, heads, hd).double()
            eh = got["leaf"].detach().reshape(-1, heads, hd).double()
            keep = gh.abs().amax(dim=(1, 2)) > 0
            for p in range(gh.shape[0]):
                for hh in range(heads):
                    row = int(got["ids"][p, hh])
                    count[row] += 1
                    if keep[p]:
                        g_ref[hh] += torch.outer(gh[p, hh], gh[p, hh])
                        c_ref[hh] += torch.outer(eh[p, hh], eh[p, hh])
                        fis[row] += float(gh[p, hh].square().sum())
        rel = lambda a, b: float((a.double() - b).norm() / b.norm())  # noqa: E731
        out = {"G": rel(acc.G, g_ref), "C": rel(acc.C, c_ref), "fisher": rel(acc.fisher, fis),
               "count_equal": bool(torch.equal(acc.count.long(), count)), "positions": acc.n}
        print(f"TINY_ACC layer {j}", json.dumps(out), flush=True)
        if not (out["G"] < 1e-4 and out["C"] < 1e-5 and out["fisher"] < 1e-4 and out["count_equal"]):
            print("TINY_FAIL", flush=True)
            return 1
    print("TINY_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
