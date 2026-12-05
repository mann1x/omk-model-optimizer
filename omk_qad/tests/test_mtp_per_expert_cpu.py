# SPDX-License-Identifier: Apache-2.0
"""MTP head weights stored per expert are fused into the module's expert tensors.

bm-909: Cyber-Tiel-Coder-27B-A3B has a fused trunk but an MTP layer saved as
``mtp.layers.0.mlp.experts.E.{gate,up,down}_proj.weight``; they go into ``gate_up_proj`` [E, 2I, H] (gate rows, then up
rows: HF ``chunk(2)``) and ``down_proj`` [E, H, I]; a missing expert is refused.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from omk_qad import mtp as M

E, INTER, H = 4, 3, 5


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(E, 2 * INTER, H))
        self.down_proj = nn.Parameter(torch.zeros(E, H, INTER))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = _Experts()
        self.gate = nn.Linear(H, E, bias=False)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _Mlp()


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer()])
        self.fc = nn.Linear(2 * H, H, bias=False)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.mtp = _Head()


def _ref():
    g = torch.Generator().manual_seed(0)
    gate = torch.randn(E, INTER, H, generator=g)
    up = torch.randn(E, INTER, H, generator=g)
    down = torch.randn(E, H, INTER, generator=g)
    rest = {"mtp.layers.0.mlp.gate.weight": torch.randn(E, H, generator=g),
            "mtp.fc.weight": torch.randn(H, 2 * H, generator=g)}
    return gate, up, down, rest


def _per_expert(gate, up, down, rest, skip=None):
    sd = dict(rest)
    for e in range(E):
        for nm, t in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
            k = f"mtp.layers.0.mlp.experts.{e}.{nm}.weight"
            if k != skip:
                sd[k] = t[e].contiguous()
    return sd


def test_per_expert_mtp_is_fused_exactly(tmp_path):
    """Per-expert gate / up / down land in the fused tensors in HF order."""
    gate, up, down, rest = _ref()
    save_file(_per_expert(gate, up, down, rest), str(tmp_path / "model-mtp.safetensors"))
    m = _Model()
    assert M.load_weights(m, tmp_path) == len(dict(m.mtp.named_parameters()))
    ex = m.mtp.layers[0].mlp.experts
    assert torch.equal(ex.gate_up_proj.data, torch.cat([gate, up], 1))
    assert torch.equal(ex.down_proj.data, down)
    assert torch.equal(m.mtp.fc.weight.data, rest["mtp.fc.weight"])
    # the HF forward splits gate / up with chunk(2): expert 2's gate half must be the checkpoint's gate_proj of expert 2
    g2, u2 = ex.gate_up_proj.data[2].chunk(2, dim=0)
    assert torch.equal(g2, gate[2]) and torch.equal(u2, up[2])


def test_incomplete_per_expert_mtp_is_refused(tmp_path):
    """One missing expert tensor refuses the load (never zero-filled)."""
    gate, up, down, rest = _ref()
    save_file(_per_expert(gate, up, down, rest, skip="mtp.layers.0.mlp.experts.3.up_proj.weight"),
              str(tmp_path / "model-mtp.safetensors"))
    with pytest.raises(SystemExit, match="incomplete"):
        M.load_weights(_Model(), tmp_path)


def test_fused_mtp_checkpoint_still_loads(tmp_path):
    """A checkpoint that already stores the fused tensors loads as before."""
    gate, up, down, rest = _ref()
    sd = {**rest, "mtp.layers.0.mlp.experts.gate_up_proj": torch.cat([gate, up], 1),
          "mtp.layers.0.mlp.experts.down_proj": down}
    save_file(sd, str(tmp_path / "model-mtp.safetensors"))
    m = _Model()
    M.load_weights(m, tmp_path)
    assert torch.equal(m.mtp.layers[0].mlp.experts.down_proj.data, down)
