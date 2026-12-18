# SPDX-License-Identifier: Apache-2.0
"""CPU check of omk_qad.kfac_seqa's drain / resume contract on a tiny stand-in (bm-926, owner 2026-12-18 19:23 CET).

A two-layer MoE stand-in (fp32 router, bf16 experts through kfac's real eager experts loop, under kfac_seqa.amp: the
trainer's regime) is collected four ways, each compared BITWISE with an uninterrupted run (A sums, n, positions, the
saved layer files):
  1. drain through the control file (``python -m omk_qad.runctl drain`` writes it) at window 7 -> exit 75 path -> resume
  2. SIGTERM at window 11 (runctl turns it into a drain) -> resume
  3. crash: periodic snapshots, the process dies at window 9 -> resume from the last one
  3b. torn snapshot (a layer file ahead of the head) -> detected, the pass restarts at window 0
  4. merge: drained (OMK_DRAIN_FILE) after layer 0, resumed from its .partial: identical to an uninterrupted merge
  python omk_qad/recipes/qwen4_27b_ternary_qad/tiny_kfac_seqa_drain_check.py   (prints SEQA_DRAIN_CHECK OK)
"""

import json
import os
import signal
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn.functional as F

import omk_qad.runctl as rc
from omk_qad import kfac, kfac_seqa
from omk_qad.runctl import Control

E, H, INTER, W, T = 6, 16, 12, 24, 40  # experts, hidden, moe inter, windows, tokens a window


class Experts(torch.nn.Module):
    """The HF experts interface kfac._experts_forward reads (bf16 weights, as the served student's)."""

    def __init__(self):
        """Random bf16 expert weights."""
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn = E, H, INTER, F.silu
        self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * INTER, H).bfloat16())
        self.down_proj = torch.nn.Parameter(torch.randn(E, H, INTER).bfloat16() * 0.1)
        self.forward = types.MethodType(kfac._experts_forward, self)
        self._kfac = None


class Tiny(torch.nn.Module):
    """Embedding + 2 MoE blocks; fp32 routers (the trainer's fp masters)."""

    def __init__(self):
        """Fixed random weights."""
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(50, H)
        self.routers = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(E, H)) for _ in range(2)])
        self.experts = torch.nn.ModuleList([Experts() for _ in range(2)])

    def forward(self, ids):
        """Residual MoE stack, top-2."""
        h = self.emb(ids).bfloat16()
        for r, ex in zip(self.routers, self.experts):
            lg = F.linear(h, r)
            idx = lg.topk(2, -1).indices
            w = lg.float().softmax(-1).gather(1, idx).to(h.dtype)
            h = h + ex(h, idx, w)
        return h


def window(w):
    """Window w: a fixed token sequence (the cache rows + seed of the real run)."""
    g = torch.Generator().manual_seed(1000 + w)
    return torch.randint(0, 50, (T,), generator=g)


class Interrupt:
    """A Control that turns into a drain (file or SIGTERM) or a crash at a given window."""

    def __init__(self, ctl, at=None, how=None):
        """``how``: file | sigterm | crash at window ``at``."""
        self.ctl, self.at, self.how, self.w = ctl, at, how, 0

    def boundary(self):
        """Inject the event at its window, then ask the real Control."""
        if self.w == self.at:
            if self.how == "file":
                self.ctl.path.write_text("drain\n")  # what `python -m omk_qad.runctl drain DIR` writes
            elif self.how == "sigterm":
                os.kill(os.getpid(), signal.SIGTERM)
            elif self.how == "crash":
                raise RuntimeError("crash")
        self.w += 1
        return self.ctl.boundary()


def collect(model, d: Path, at=None, how=None, snapshot_s=0.0, start_w=0):
    """One process's worth of kfac_seqa.run_pass over both layers; returns (complete, pos, accs)."""
    accs = {j: kfac_seqa.SeqAcc(model.experts[j], torch.device("cpu"), ["gu_A", "dn_A"]) for j in (0, 1)}
    for j, ex in enumerate(model.experts):
        ex._kfac = accs[j]
    ctl = Control(d / "control", name="tiny", log=lambda m: None)
    it = Interrupt(ctl, at, how)
    it.w = start_w

    def fwd(w):
        with torch.no_grad(), kfac_seqa.amp(torch.device("cpu")):
            model(window(w))
        return T

    try:
        return (*kfac_seqa.run_pass(fwd, W, accs, d / kfac_seqa.SNAPSHOT, {"layers": [0, 1], "keys": "gu,dn"},
                                    it, lambda m: print(m), snapshot_s), accs)
    finally:
        ctl.restore()
        for ex in model.experts:
            ex._kfac = None


def same(a, b, what):
    """Bitwise equality of two runs' accumulators."""
    for j in a:
        assert torch.equal(a[j].n, b[j].n), f"{what}: n differs layer {j}"
        for k in a[j].f:
            assert torch.equal(a[j].f[k], b[j].f[k]), f"{what}: {k} differs layer {j}"


def main():
    """Run the four cases."""
    model = Tiny()
    root = Path(tempfile.mkdtemp(prefix="seqa_drain_", dir=os.environ.get("TMPDIR")))
    (root / "ref").mkdir()
    ok, pos_ref, ref = collect(model, root / "ref")
    assert ok and pos_ref == W * T and ref[0].n.sum() > 0
    for how, at in (("file", 7), ("sigterm", 11)):
        d = root / how
        d.mkdir()
        ok, _, _ = collect(model, d, at, how)
        assert not ok and (d / kfac_seqa.SNAPSHOT / "head.json").exists(), f"{how}: no drain"
        snap_w = json.loads((d / kfac_seqa.SNAPSHOT / "head.json").read_text())["w"]
        assert snap_w == at, (how, snap_w)
        ok, pos, acc = collect(model, d, start_w=at)  # the relaunch: Control resets the file to run
        assert ok and pos == pos_ref, (how, pos)
        same(ref, acc, how)
        print(f"case {how}: drained at window {at}, resumed, bitwise equal to the uninterrupted run")
    d = root / "crash"
    d.mkdir()
    try:  # periodic snapshots (here after every window), then the process dies at window 9 without a drain
        collect(model, d, 9, "crash", snapshot_s=1e-9)
        raise AssertionError("no crash")
    except RuntimeError:
        pass
    st = json.loads((d / kfac_seqa.SNAPSHOT / "head.json").read_text())
    assert st["w"] == 9, st["w"]
    ok, pos, acc = collect(model, d, start_w=9)
    assert ok and pos == pos_ref
    same(ref, acc, "crash")
    print("case crash: resumed from the last periodic snapshot (window 9), bitwise equal")
    # torn: a crash while writing a snapshot leaves one layer file ahead of the head -> the pass restarts at 0
    d = root / "torn"
    d.mkdir()
    ok, _, _ = collect(model, d, 6, "file")
    ok, _, part = collect(model, d, 10, "file", start_w=6)  # drains again at 10: head + layers at 10
    torn = torch.load(d / kfac_seqa.SNAPSHOT / "L1.pt", weights_only=False)
    torn["w"] = 12  # layer 1 already rewritten for a later window, the head not yet
    torch.save(torn, d / kfac_seqa.SNAPSHOT / "L1.pt")
    ok, pos, acc_t = collect(model, d, start_w=0)
    assert ok and pos == pos_ref
    same(ref, acc_t, "torn")
    print("case torn snapshot: detected, pass restarted at window 0, bitwise equal")
    # saved files: the same _save_layer output for interrupted and uninterrupted runs
    for name, accs in (("ref", ref), ("resumed", acc)):
        for j, a in accs.items():
            kfac._save_layer(a, root / f"{name}_{j}.pt", {"layer": j})
    for j in (0, 1):
        x, y = (torch.load(root / f"{n}_{j}.pt", weights_only=False) for n in ("ref", "resumed"))
        assert all(torch.equal(x[k], y[k]) for k in ("gu_A", "gu_A_scale", "dn_A", "dn_A_scale", "n"))
    print("saved layer files identical")
    # merge: a .partial left by a crash is rebuilt, the final dir appears only whole
    base, seq = root / "base", root / "seq"
    base.mkdir()
    seq.mkdir()
    meta = {"args": {}, "cache_identity": "c", "rows": [1]}
    for j, a in acc.items():
        b = kfac.LayerAcc(model.experts[j], None, "cpu", "diag", False)
        b.f["gu_A"] += torch.eye(H)
        b.f["dn_A"] += torch.eye(INTER)
        b.f["gu_G"] += torch.eye(2 * INTER)
        b.f["dn_G"] += 1.0
        b.n += 3
        kfac._save_layer(b, base / f"layer_{j:02d}.pt", {"layer": j, "scored": 1})
        kfac._save_layer(a, seq / f"layer_{j:02d}.pt", {"layer": j})
    (base / "meta.json").write_text(json.dumps(meta))
    (seq / "meta.json").write_text(json.dumps(meta))
    direct = root / "merged_direct"
    kfac_seqa.main(["merge", "--base", str(base), "--seq-a", str(seq), "--out", str(direct)])
    out = root / "merged"
    drain = root / "drain"
    os.environ["OMK_DRAIN_FILE"] = str(drain)
    calls = []
    orig = rc.atomic_torch_save

    def save_then_drain(obj, path):
        orig(obj, path)
        calls.append(path)
        drain.touch()  # the drain arrives while layer 0 is being written

    rc.atomic_torch_save = save_then_drain
    code = None
    try:
        kfac_seqa.main(["merge", "--base", str(base), "--seq-a", str(seq), "--out", str(out)])
        raise AssertionError("merge did not drain")
    except SystemExit as e:
        code = e.code
    finally:
        rc.atomic_torch_save = orig
    assert code == 75, code
    assert len(calls) == 1 and not out.exists() and (root / "merged.partial" / "layer_00.pt").exists()
    drain.unlink()
    kfac_seqa.main(["merge", "--base", str(base), "--seq-a", str(seq), "--out", str(out)])
    del os.environ["OMK_DRAIN_FILE"]
    assert (out / "meta.json").exists() and not (root / "merged.partial").exists()
    for j in (0, 1):
        x, y = (torch.load(d_ / f"layer_{j:02d}.pt", weights_only=False) for d_ in (direct, out))
        assert all(torch.equal(x[k], y[k]) for k in ("gu_A", "dn_A", "gu_G", "dn_G", "n")), j
    mx, my = (json.loads((d_ / "meta.json").read_text())["seq_a"]["merged"] for d_ in (direct, out))
    assert mx == my, (mx, my)
    print("merge: drained after layer 0, resumed, identical to an uninterrupted merge")
    print(f"SEQA_DRAIN_CHECK OK ({root})")


if __name__ == "__main__":
    sys.exit(main())
