# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""What a resume keeps of a memory-mapped checkpoint shares nothing with the file (bm-930).

A data-parallel resume loads ``last.pt`` with ``mmap=True``. Whatever tensor of it stays referenced pins the mapping,
and when the next save replaces the file its blocks stay allocated until the process exits (63 GB a run on bs2).
``train.load_state`` therefore returns only the small entries, as copies (``train._owned``); the whole path is checked
on a real checkpoint in test_qad_cpu.py.
"""

import gc
from pathlib import Path

import pytest
import torch

from omk_qad import train as T

MAPS = Path("/proc/self/maps")


def test_owned_copies_every_tensor_and_keeps_the_structure():
    t = torch.arange(6.0)
    x = {"a": t, "b": [t, (t, 3, "s")], "c": None, "d": {"e": t}}
    y = T._owned(x)
    assert y["b"][1][1:] == (3, "s") and y["c"] is None and isinstance(y["b"][1], tuple)
    for got in (y["a"], y["b"][0], y["b"][1][0], y["d"]["e"]):
        assert torch.equal(got, t) and got.data_ptr() != t.data_ptr()


@pytest.mark.skipif(not MAPS.exists(), reason="needs /proc/self/maps")
def test_the_light_copy_of_a_mapped_checkpoint_releases_the_file(tmp_path):
    f = tmp_path / "unmap_probe_last.pt"
    torch.save({"step": 7, "latents": {"w": torch.randn(1 << 16)}, "fp": {"b": torch.randn(64)},
                "rng": {"cpu": torch.get_rng_state()}, "results": [{"klk": 1.0}], "args": {"bs": 1}}, f)
    ck = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
    assert f.name in MAPS.read_text()  # the premise: a mapped load does pin the file
    kept = ck  # what the trainer did: keep the loaded dict for the run
    light = {k: T._owned(v) for k, v in ck.items() if k not in T.HEAVY_STATE}
    del ck
    gc.collect()
    assert f.name in MAPS.read_text()  # still pinned through `kept`
    del kept
    gc.collect()
    assert f.name not in MAPS.read_text()
    assert light["step"] == 7 and set(light) == {"step", "rng", "results", "args"}
    assert torch.equal(light["rng"]["cpu"], torch.load(f, weights_only=False)["rng"]["cpu"])


@pytest.mark.skipif(not MAPS.exists(), reason="needs /proc/self/maps")
def test_load_state_with_an_optimizer_leaves_nothing_mapped(tmp_path):
    """The whole restore, with what the real run has and the tiny trainer tests lack: an AdamW over fp params.

    ``Optimizer.load_state_dict`` keeps the ``step`` tensor of every parameter as it is given (it only casts the
    others to the parameter's device), so a mapped checkpoint's 0-dim ``step`` tensors pinned the whole file after the
    rest had been fixed (2026-12-16, second restart: SWAP_MAPS 2).
    """
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        model(torch.randn(4, 8)).square().sum().backward()
        opt.step()
    f = tmp_path / "unmap_probe_opt_last.pt"
    torch.save({"step": 3, "args": {}, "latents": {}, "adafactor": {}, "adamw": opt.state_dict(), "stats": {},
                "fp": {n: p.detach().clone() for n, p in model.named_parameters()}, "rng": T._rng_state(None),
                "results": [{"tag": "init"}]}, f)
    fresh = torch.nn.Linear(8, 8)
    opt2 = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
    ck = T.load_state(str(f), {}, fresh, opt2, mmap=True)
    gc.collect()
    assert f.name not in MAPS.read_text(), "something restored from the checkpoint still references the file"
    assert ck["step"] == 3 and ck["results"] == [{"tag": "init"}] and not set(ck) & set(T.HEAVY_STATE)
    for (n, a), (_, b) in zip(model.named_parameters(), fresh.named_parameters(), strict=True):
        assert torch.equal(a, b), n
    s1, s2 = opt.state_dict()["state"], opt2.state_dict()["state"]
    assert s1.keys() == s2.keys()
    for i in s1:
        for k in s1[i]:
            assert torch.equal(torch.as_tensor(s1[i][k]), torch.as_tensor(s2[i][k])), (i, k)
