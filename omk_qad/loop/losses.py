"""Loop-adapter training loss, ported from upstream ``train_loop.py`` (bm-918).

Upstream supervises a prompt/answer suffix; omk's corpora are fixed windows with a per-token role (0 = context, > 0 =
scored model output), so CE runs on the scored targets and the T=1 KL anchor on the last ``kl_window`` of them.
Everything vocab-wide is chunked (64 positions) and checkpointed, so a 248k-vocab head never materialises over a 16k
window. Formulas follow upstream: quadratic pass weights (or final pass only), sparse top-k KL with a tail-mass term,
``0.5 * lam_kl`` KL on supervised rows / ``lam_kl`` on retention rows, phase-B state / progression margins.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    import random


def pass_weights(n_pass: int, final_only: bool = False) -> list[float]:
    """Pass 0 is frozen; quadratic weights over passes 1..T-1, or the final pass only (upstream default)."""
    if n_pass <= 1:
        return [1.0]
    if final_only:
        return [0.0] * (n_pass - 1) + [1.0]
    raw = [float(p * p) for p in range(1, n_pass)]
    s = sum(raw)
    return [0.0] + [r / s for r in raw]


def lr_at(step: int, steps: int, warmup_frac: float = 0.15, min_ratio: float = 0.1) -> float:
    """Linear warmup then cosine to ``min_ratio``, as upstream."""
    w = max(1, min(max(12, int(steps * warmup_frac)), max(1, steps // 2)))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def sample_depth(rng: random.Random, max_train_passes: int = 4, t2_prob: float = 0.45) -> int:
    """Training depth T in {2, 3, 4}, as upstream."""
    if max_train_passes <= 2:
        return 2
    r = rng.random()
    p2 = max(0.20, min(0.90, float(t2_prob)))
    if max_train_passes == 3:
        return 2 if r < p2 else 3
    p3 = p2 + 0.70 * (1.0 - p2)
    return 2 if r < p2 else (3 if r < p3 else 4)


def _ce_chunk(head, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(head(h).float().reshape(-1, head.out_features), t.reshape(-1), reduction="sum")


def chunked_ce(head, normed: torch.Tensor, targets: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """Mean CE of ``head(normed)`` vs ``targets`` ([1, N, D] / [1, N]), checkpointed per chunk."""
    n = int(normed.shape[1])
    if n == 0:
        return normed.sum() * 0.0
    tot = normed.new_zeros((), dtype=torch.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        tot = tot + checkpoint(_ce_chunk, head, normed[:, s:e], targets[:, s:e], use_reentrant=False)
    return tot / float(n * normed.shape[0])


@torch.no_grad()
def topk_teacher(logits: torch.Tensor, k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """``(idx, logprob)`` of the teacher's top-k per position (upstream ``extract_topk_teacher``)."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    kk = min(k, lp.shape[-1])
    top, idx = torch.topk(lp, kk, dim=-1)
    return idx, top


def _kl_chunk(head, h: torch.Tensor, idx: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
    s = head(h).float()
    s_top = torch.gather(s, -1, idx) - torch.logsumexp(s, dim=-1, keepdim=True)
    p_top = lp.exp()
    kl_top = (p_top * (lp - s_top)).sum(-1)
    p_tail = torch.clamp(1.0 - p_top.sum(-1), min=1e-7)
    q_tail = torch.clamp(1.0 - torch.clamp(s_top.exp().sum(-1), max=1.0 - 1e-7), min=1e-7)
    kl_tail = p_tail * (p_tail.log() - q_tail.log())
    return (kl_top + torch.clamp(kl_tail, min=0.0)).sum()


def chunked_sparse_kl(head, normed: torch.Tensor, idx: torch.Tensor, lp: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """Mean KL(teacher top-k || student) with the tail-mass term, checkpointed per chunk (upstream formula)."""
    n = int(normed.shape[1])
    if n == 0:
        return normed.sum() * 0.0
    tot = normed.new_zeros((), dtype=torch.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        tot = tot + checkpoint(_kl_chunk, head, normed[:, s:e], idx[:, s:e], lp[:, s:e], use_reentrant=False)
    return tot / float(n * normed.shape[0])


def scored_positions(role: torch.Tensor) -> torch.Tensor:
    """Hidden positions whose NEXT token is scored (role > 0): position j predicts token j + 1."""
    return torch.nonzero(role[1:] > 0).flatten()


def step_loss(model, anchor, s0, ctx, ids: torch.Tensor, role: torch.Tensor, weights: list[float], is_ret: bool,
              kl_window: int, ref: tuple | None, lam_kl: float, lam_margin: float = 0.0, state_margin: float = 0.02,
              lam_prog: float = 0.0, prog_margin: float = 0.012, force_carry: bool = False,
              ce_ao_ref: torch.Tensor | None = None, ce_prev_ref: torch.Tensor | None = None):
    """One micro-batch's loss (upstream ``build_step_loss``) -> ``(total, {ce_terms, kl})``.

    ``ref`` = ``(positions, idx, logprob)`` of the T=1 top-k teacher (positions = hidden indices), or None.
    """
    head = model.lm.get_output_embeddings()
    n_pass = len(weights)
    if is_ret:
        assert ref is not None, "a retention row needs the T=1 teacher"
        pos, idx, lp = ref
        out = model.forward_from_stem(anchor, s0, ctx, n_pass, deep_supervision=False, logit_slice=pos,
                                      skip_lm_head=True, force_carry=force_carry)
        kl = chunked_sparse_kl(head, out, idx, lp)
        return lam_kl * kl, {"ce_terms": [], "kl": kl}
    pos = scored_positions(role)
    tgt = ids[:, pos + 1]
    passes = [p for p, w in enumerate(weights) if w > 0]
    single = passes == [n_pass - 1]
    out = model.forward_from_stem(anchor, s0, ctx, n_pass, deep_supervision=not single, logit_slice=pos,
                                  skip_lm_head=True, force_carry=force_carry)
    heads = [None] * (n_pass - 1) + [out] if single else out
    total = anchor.new_zeros((), dtype=torch.float32)
    ce_terms = []
    for p, h in enumerate(heads):
        if h is None or weights[p] == 0:
            continue
        ce = chunked_ce(head, h, tgt)
        total = total + weights[p] * ce
        ce_terms.append(ce)
    if lam_margin > 0.0 and ce_ao_ref is not None and ce_terms:
        total = total + lam_margin * torch.clamp(ce_terms[-1] - ce_ao_ref.detach() + state_margin, min=0.0)
    if lam_prog > 0.0 and ce_prev_ref is not None and ce_terms:
        total = total + lam_prog * torch.clamp(ce_terms[-1] - ce_prev_ref.detach() + prog_margin, min=0.0)
    kl = total.new_zeros(())
    if ref is not None and lam_kl > 0.0:
        rpos, idx, lp = ref
        w = int(rpos.numel())
        kl = chunked_sparse_kl(head, heads[-1][:, -w:], idx, lp)  # ref = the last w scored positions
        total = total + 0.5 * lam_kl * kl
    return total, {"ce_terms": ce_terms, "kl": kl}
