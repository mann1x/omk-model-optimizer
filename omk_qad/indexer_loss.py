# SPDX-License-Identifier: Apache-2.0
"""Training signal for Qwen4's sparse-attention indexer (bm-935, owner 2026-12-29 "train indexer and output layer").

The indexer only SELECTS which key groups a full-attention layer reads (top ``indexer_budget`` tokens, in groups of
``indexer_compress_ratio``): the distillation loss sends it no gradient, so runs 1-9 kept it at the teacher's values
while the hidden states it reads drifted (up to 50 % in the deep layers of run 9). This module gives it the
DeepSeek-V3.2 (DSA) indexer objective: at sampled query positions the indexer's score distribution over the causal
key groups is pulled, by KL, towards the attention mass the layer's own dense attention puts on those groups
(softmax over all causal keys, mean over heads, summed per group). The attention side is the target: computed without
gradient from the layer's served q/k weights; the hidden states are detached, so only the indexer's weights (its
``index_qk_proj`` latent and its two RMSNorm weights) learn from it.

Use: ``IndexerLoss(student, weight, n_query)`` installs forward hooks on every attention block that owns an indexer;
the training forward records each block's input, ``backward()`` (after the main backward, before the latents flush)
computes the loss on the recorded inputs, backpropagates it and clears the record. Eval / no-grad forwards and the
gradient-checkpoint recompute record nothing.
"""

from __future__ import annotations

import importlib
import math

import torch
import torch.nn.functional as F


def indexer_blocks(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """(name, attention block) of every module that owns a Qwen4 QSA indexer."""
    return [(n, m) for n, m in model.named_modules()
            if type(getattr(m, "indexer", None)).__name__ == "Qwen4MoeTextQSAIndexer"]


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_fn, unsqueeze_dim: int) -> torch.Tensor:
    return rope_fn(x, x, cos, sin, unsqueeze_dim=unsqueeze_dim)[0]


def attention_group_target(attn, hs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qpos: torch.Tensor,
                           group: int, rope_fn) -> tuple[torch.Tensor, torch.Tensor]:
    """([nq, n_groups] attention mass of the block's dense causal attention on each complete key group (rows sum 1).

    ``hs`` [n_t, H] is the block input of one row; ``cos``/``sin`` [n_t, rope]; ``qpos`` the sampled query positions.
    Mean over heads of softmax(q k^n_t * scaling) over keys <= the query, summed per group of ``group`` tokens; groups
    not complete at the query (the indexer cannot pick them) are dropped and the rest renormalised.
    Returns (target, valid mask).
    """
    n_t, hd = hs.shape[0], attn.head_dim
    q, _ = torch.chunk(attn.q_proj(hs[qpos][None]).view(1, len(qpos), -1, hd * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(1, 2)  # [1, nh, nq, hd]
    k = attn.k_norm(attn.k_proj(hs[None]).view(1, n_t, -1, hd)).transpose(1, 2)  # [1, nkv, n_t, hd]
    q = _rope(q, cos[None, qpos], sin[None, qpos], rope_fn, 1)
    k = _rope(k, cos[None], sin[None], rope_fn, 1)
    nh, nkv = q.shape[1], k.shape[1]
    k = k.repeat_interleave(nh // nkv, dim=1)
    lg = torch.matmul(q.float(), k.float().transpose(-1, -2)) * attn.scaling  # [1, nh, nq, n_t]
    keys = torch.arange(n_t, device=hs.device)
    lg = lg.masked_fill(keys[None, None, None, :] > qpos[None, None, :, None], float("-inf"))
    p = lg.softmax(-1).mean(1)[0]  # [nq, n_t]
    ng = n_t // group
    pg = p[:, : ng * group].reshape(len(qpos), ng, group).sum(-1)
    valid = torch.arange(ng, device=hs.device)[None, :] < ((qpos + 1) // group)[:, None]
    pg = pg * valid
    return pg / pg.sum(-1, keepdim=True).clamp(min=1e-30), valid


def indexer_group_logits(idx, hs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qpos: torch.Tensor,
                         rope_fn) -> torch.Tensor:
    """[nq, n_groups] the indexer's scores of the complete key groups (with gradient to its weights).

    The scoring of ``Qwen4MoeTextQSAIndexer.forward`` for an unpadded row: queries RMS-normed + roped at their own
    position; keys meaned per group of ``compress_ratio``, RMS-normed and roped at the group's first position;
    score = sum over indexer heads of relu(q . k) / sqrt(head_dim).
    """
    n_t, hd, g = hs.shape[0], idx.index_head_dim, idx.compress_ratio
    qk = idx.index_qk_proj(hs[None])  # [1, n_t, (nq_h + nkv_h) * hd]
    nqh = idx.index_n_heads
    q = qk[:, qpos, : nqh * hd].reshape(1, len(qpos), nqh, hd)
    q = _rope(idx.q_layernorm(q), cos[None, qpos], sin[None, qpos], rope_fn, 2)
    ng = n_t // g
    k = qk[:, : ng * g, nqh * hd:].reshape(1, ng, g, hd)
    k = idx.k_layernorm(k.float().mean(2).to(qk.dtype))  # [1, ng, hd]
    k = _rope(k.unsqueeze(2), cos[None, : ng * g : g], sin[None, : ng * g : g], rope_fn, 2).squeeze(2)
    s = torch.matmul(q.float(), k.float().transpose(-1, -2).unsqueeze(1))  # [1, nq, nqh, ng]
    return (s.relu().sum(-2) / math.sqrt(hd))[0]


class IndexerLoss:
    """Records full-attention block inputs during the training forward; ``backward()`` applies the indexer loss."""

    def __init__(self, model: torch.nn.Module, weight: float, n_query: int = 64, seed: int = 0):
        """Hook every indexer-owning attention block of ``model``; ``n_query`` sampled queries per row and block."""
        self.weight, self.n_query = float(weight), int(n_query)
        self.blocks = indexer_blocks(model)
        if not self.blocks:
            raise SystemExit("--indexer-loss: this model has no Qwen4 sparse-attention indexer")
        self.rope = importlib.import_module(type(self.blocks[0][1]).__module__).apply_rotary_pos_emb
        self.rec: list = []
        self.gen = torch.Generator().manual_seed(seed)
        self.last: dict = {}
        self.handles = [m.register_forward_hook(self._hook, with_kwargs=True) for _, m in self.blocks]
        # The selection itself (the model's own indexer forward) carries no gradient: run it without autograd, so a
        # trainable indexer weight does not put its [T*H, T/4] score tensor (1 GiB per block at 16,384 tokens) and
        # the norm / rope graph under autograd in every forward (OOM on the 27B, 2026-12-29). Its weights learn only
        # through backward() below, which calls index_qk_proj / the norms directly.
        for _, m in self.blocks:
            m.indexer.forward = torch.no_grad()(m.indexer.forward)

    def _hook(self, mod, args, kwargs, out):
        del out
        if not torch.is_grad_enabled() or torch._C._current_graph_task_id() != -1:
            return  # eval / no-grad forward, or the gradient-checkpoint recompute inside backward
        hs = kwargs.get("hidden_states", args[0] if args else None)
        pe = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
        if hs is None or pe is None:
            raise RuntimeError("IndexerLoss: the attention block was called without hidden_states / "
                               "position_embeddings")
        self.rec.append((mod, hs.detach(), pe[0].detach(), pe[1].detach()))

    def clear(self) -> None:
        """Drop the record (a forward whose loss is not taken, e.g. a refused batch)."""
        self.rec = []

    def backward(self) -> float:
        """Loss over the recorded blocks (mean over blocks and rows), backpropagated; returns its value (0: none)."""
        rec, self.rec = self.rec, []
        terms, ent, top = [], [], []
        for mod, hs, cos, sin in rec:
            idx = mod.indexer
            g, budget = idx.compress_ratio, idx.token_budget
            for b in range(hs.shape[0]):
                n_t = hs.shape[1]
                if budget + g >= n_t:  # the indexer selects everything: nothing to learn at this length
                    continue
                qpos = torch.randint(budget, n_t, (self.n_query,), generator=self.gen).sort().values.to(hs.device)
                cb = cos[b] if cos.dim() == 3 else cos
                sb = sin[b] if sin.dim() == 3 else sin
                with torch.no_grad():
                    tgt, valid = attention_group_target(mod, hs[b], cb, sb, qpos, g, self.rope)
                lg = indexer_group_logits(idx, hs[b], cb, sb, qpos, self.rope)
                lg = lg.masked_fill(~valid, float("-inf"))
                logq = F.log_softmax(lg, -1)
                kl = (tgt * (tgt.clamp(min=1e-30).log() - logq)).masked_fill(~valid, 0).sum(-1).mean()
                terms.append(kl)
                with torch.no_grad():  # telemetry: share of the target mass inside the indexer's budget
                    k = max(1, budget // g)
                    pick = lg.topk(min(k, lg.shape[-1]), dim=-1).indices
                    top.append(float(tgt.gather(-1, pick).sum(-1).mean()))
                    ent.append(float(-(tgt * tgt.clamp(min=1e-30).log()).sum(-1).mean()))
        if not terms:
            self.last = {}
            return 0.0
        loss = torch.stack(terms).mean()
        (self.weight * loss).backward()
        self.last = {"indexer/kl": float(loss), "indexer/mass_in_budget": sum(top) / len(top),
                     "indexer/target_entropy": sum(ent) / len(ent), "indexer/terms": len(terms)}
        return float(loss)
