# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""omk_qad.tern_cuda: the ternary serve kernels give the torch path's BITS (bm-930). CUDA only.

``encode`` against ``pack("PQ2_0", *ternarize(...))`` and ``unfold`` against ``HadamardBasis.unfold(decode(unpack))``
with the column gather, compared as bit patterns (``torch.equal`` would let -0.0 pass for 0.0): random and adversarial
groups (ties at the threshold, zero groups, scales that round to 0 or overflow fp16, one-signed groups, K = 1 and 128),
with and without importance, one and several stacked blocks, every Hadamard block size, with and without a column
permutation, and payloads no encoder writes (code 3).

bm-934 (``OMK_QAD_TERNARY_FUSED=1``): the one-kernel encode ``tern_encode`` (latent read as fp32 / fp16 / bf16, scale
sums in torch's reduction order) is held to the same bits, at every group count from the fallback boundary up, and
on the 4B ptq1 arm's real K-FAC seed latents when they are on this host; the unfold's fp16 / bf16 output to
``.to(dtype)``; the PTQ1_0 export repack on the GPU to the CPU one.
"""

import math
import os
from pathlib import Path

import pytest
import torch

from omk_qad import tern_cuda
from omk_qad.ternary import G, HadamardBasis, clamped_importance, decode, pack, ternarize, unpack
from omk_qad.tests.test_qad_cpu import (
    setup,  # noqa: F401  (the tiny teachers of the export round trip)
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
DEV = os.environ.get("OMK_TEST_DEVICE", "cuda:0")
if not DEV.startswith("cuda"):
    DEV = "cuda:0"


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.uint8)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _x(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, generator=g) * 0.02
    x[0, :G] = 0.0  # a group of zeros: scale 0, all codes 1
    x[1, :G] = 0.01  # all equal: every value ties at the threshold
    x[2, :G] = torch.where(torch.arange(G) % 3 == 0, 0.5, 0.25)  # ties below the threshold's rank
    x[3, :G] = x[3, :G].abs()  # one-signed
    x[4, :G] = 1e-9  # scale below fp16's smallest subnormal: rounds to 0, the codes become 1
    x[5, :G] = 1e30  # scale above fp16's largest: inf
    x[6, :G] = torch.where(torch.arange(G) < 3, -7.0, 0.0)  # fewer nonzero values than K: zeros at the threshold
    x[7, :G] = (torch.arange(G) - 64).float() * 2.0 ** -20  # an exact +-ramp through 0
    return x.to(DEV)


@pytest.mark.parametrize("method", ["top:86", "top:1", "top:64", "top:128"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(("rows", "cols", "batch"), [(8, 128, 1), (16, 512, 1), (24, 2048, 4), (64, 1024, 8),
                                                    (4096, 2048, 4)])
def test_encode_is_pack_of_ternarize(method, weighted, rows, cols, batch):
    x = _x(rows, cols, rows + cols)
    ready = None
    if weighted:
        g = torch.Generator().manual_seed(batch)
        imps = [torch.rand(cols, generator=g) ** 4 for _ in range(batch)]
        imps[0][:9] = 0.0  # zero importance: floored
        ready = torch.stack([clamped_importance(v.to(DEV), rows // batch, cols, DEV) for v in imps])[:, None]
    ref = pack("PQ2_0", *ternarize(x, method, ready=ready, batch=batch))
    got = tern_cuda.encode(x, method, ready, batch)
    assert _same(ref, got), f"{int((ref != got).sum())} of {ref.numel()} bytes differ"


def test_encode_takes_fp16_latents_as_the_torch_path():
    x = _x(32, 2048, 5).half()
    ref = pack("PQ2_0", *ternarize(x.float(), "top:86"))
    assert _same(ref, tern_cuda.encode(x.float(), "top:86"))


@pytest.mark.parametrize("block", [128, 256, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("warp", [False, True])
def test_unfold_is_decode_hadamard_signs_gather(block, permuted, warp):
    cols, rows = max(block, 512) * 2, 37
    x = _x(rows, cols, block)
    payload = pack("PQ2_0", *ternarize(x, "top:86"))
    g = torch.Generator().manual_seed(block)
    signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float().to(DEV)
    perm = torch.randperm(cols, generator=g).to(DEV) if permuted else None
    basis = HadamardBasis(cols, DEV, signs=signs, block=block)
    ref = basis.unfold(decode(*unpack("PQ2_0", payload, cols)))
    if permuted:
        ref = ref[:, torch.argsort(perm)]
    got = tern_cuda.unfold(payload, rows, cols, block, signs, perm, warp=warp)
    assert _same(ref, got), f"{int((_bits(ref) != _bits(got)).sum())} of {ref.numel()} values differ"
    assert math.isfinite(float(got[8:].abs().max()))  # rows 0-7 hold the adversarial groups (one scale is inf)


@pytest.mark.parametrize("warp", [False, True])
@pytest.mark.parametrize("block", [128, 512, 1024])
def test_unfold_of_any_pq2_payload(warp, block):
    """Bytes no encoder writes: code 3 (decoded as +2, as unpack) and arbitrary finite fp16 scales."""
    rows, cols = 19, 1024
    g = torch.Generator().manual_seed(9)
    raw = torch.randint(0, 256, (rows, cols // G, 34), generator=g, dtype=torch.uint8)
    d = (torch.randn(rows, cols // G, generator=g) * 3).half()
    raw[..., :2] = d.view(torch.uint8).reshape(rows, cols // G, 2)
    payload = raw.reshape(rows, -1).to(DEV)
    signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float().to(DEV)
    ref = HadamardBasis(cols, DEV, signs=signs, block=block).unfold(decode(*unpack("PQ2_0", payload, cols)))
    assert _same(ref, tern_cuda.unfold(payload, rows, cols, block, signs, warp=warp))


def test_round_trip_of_the_two_kernels_is_the_torch_serve():
    """What the trainer runs per batch: latent -> payload -> served bf16 weight."""
    rows, cols, block, batch = 1024, 2048, 1024, 4
    x = _x(rows + 8, cols, 77)[8:].half()  # without the adversarial rows: finite values only
    g = torch.Generator().manual_seed(1)
    ready = torch.stack([clamped_importance((torch.rand(cols, generator=g) ** 4).to(DEV), rows // batch, cols, DEV)
                         for _ in range(batch)])[:, None]
    signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float().to(DEV)
    perm = torch.randperm(cols, generator=g).to(DEV)
    trits, d = ternarize(x.float(), "top:86", ready=ready, batch=batch)
    ref = HadamardBasis(cols, DEV, signs=signs, block=block).unfold(decode(trits, d))[:, torch.argsort(perm)]
    payload = tern_cuda.encode(x.float(), "top:86", ready, batch)
    assert _same(pack("PQ2_0", trits, d), payload)
    got = tern_cuda.unfold(payload, rows, cols, block, signs, perm)
    assert _same(ref.to(torch.bfloat16).float(), got.to(torch.bfloat16).float()) and _same(ref, got)


def test_arguments_are_checked():
    x = _x(8, 256, 0)
    with pytest.raises(ValueError, match="top:K"):
        tern_cuda.encode(x, "top:129")
    with pytest.raises(ValueError, match="multiple"):
        tern_cuda.encode(x[:, :100], "top:86")
    assert not tern_cuda.usable("cpu", "top:86") and not tern_cuda.usable(DEV, "opt")
    payload = tern_cuda.encode(x, "top:86")
    with pytest.raises(RuntimeError, match="payload holds"):
        tern_cuda.unfold(payload, 9, 256, 256, torch.ones(256, device=DEV))


def test_verify_counts_and_raises(monkeypatch, capsys):
    monkeypatch.setattr(tern_cuda, "VERIFY", 2)
    monkeypatch.setattr(tern_cuda, "_checked", {"calls": 0, "values": 0})
    a = torch.zeros(4, device=DEV)
    assert tern_cuda.verifying()
    tern_cuda.check("x", a, a.clone())
    with pytest.raises(RuntimeError, match="1 of 4 elements differ"):
        tern_cuda.check("x", a, -a + torch.tensor([0.0, 0.0, 0.0, 1.0], device=DEV))
    with pytest.raises(RuntimeError, match="differ"):
        tern_cuda.check("x", a, -a)  # -0.0 is not 0.0
    tern_cuda.check("x", a, a.clone())
    assert not tern_cuda.verifying() and "TERN_KERNEL_VERIFIED 2 kernel calls" in capsys.readouterr().out


# ---------------------------------------------------------------- bm-934: OMK_QAD_TERNARY_FUSED (one-kernel encode)
SEEDS = Path(os.environ.get("OMK_PTQ1_SEEDS",
                            "/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b/seeds/ptq1"))


def _ready(rows: int, cols: int, batch: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    imps = [torch.rand(cols, generator=g) ** 4 for _ in range(batch)]
    imps[0][:9] = 0.0  # zero importance: floored
    return torch.stack([clamped_importance(v.to(DEV), rows // batch, cols, DEV) for v in imps])[:, None]


@pytest.mark.parametrize("method", ["top:86", "top:1", "top:64", "top:128"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(("rows", "cols", "batch"), [(8, 128, 1), (16, 512, 1), (24, 2048, 4), (64, 1024, 8),
                                                    (4096, 2048, 4), (2048, 512, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fused_encode_is_pack_of_ternarize(method, weighted, rows, cols, batch, dtype):
    x = _x(rows, cols, rows + cols)
    if dtype != torch.float32:
        x = x.clamp(-6e4, 6e4).to(dtype)  # fp16: the 1e30 group becomes 6e4 (still a scale)
    ready = _ready(rows, cols, batch, batch) if weighted else None
    ref = pack("PQ2_0", *ternarize(x.float(), method, ready=ready, batch=batch))
    got = tern_cuda.encode(x, method, ready, batch, fused=True)
    assert _same(ref, got), f"{int((ref != got).sum())} of {ref.numel()} bytes differ"


@pytest.mark.parametrize("weighted", [False, True])
def test_fused_encode_at_every_group_count(weighted):
    """1..80 groups (torch's reduction picks its block shape by the group count): the torch path's bytes at each."""
    g = torch.Generator().manual_seed(11)
    for groups in range(1, 81):
        rows, cols = (groups, G) if groups % 2 else (groups // 2, 2 * G)
        x = (torch.randn(rows, cols, generator=g) * torch.rand(rows, 1, generator=g) * 0.1).to(DEV)
        ready = _ready(rows, cols, 1, groups) if weighted else None
        x = x.half()
        ref = pack("PQ2_0", *ternarize(x.float(), "top:86", ready=ready))
        got = tern_cuda.encode(x, "top:86", ready, fused=True)
        assert _same(ref, got), f"{groups} groups: {int((ref != got).sum())} bytes differ"


def test_torch_sum_order_is_the_kernels():
    assert all(v == 1.0 for v in tern_cuda.sum_order().values())


def test_fused_encode_is_deterministic_and_ignores_the_env_default(monkeypatch):
    x = _x(512, 4096, 3).half()
    monkeypatch.setattr(tern_cuda, "FUSED", True)
    a = tern_cuda.encode(x, "top:86")
    monkeypatch.setattr(tern_cuda, "FUSED", False)
    b = tern_cuda.encode(x, "top:86")
    c = tern_cuda.encode(x, "top:86", fused=True)
    assert _same(a, b) and _same(a, c)


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("warp", [False, True])
def test_unfold_out_dtype_is_one_rounding(out_dtype, permuted, warp):
    rows, cols, block = 41, 2048, 512
    x = _x(rows + 8, cols, 5)[8:]
    payload = tern_cuda.encode(x, "top:86", fused=True)
    g = torch.Generator().manual_seed(2)
    signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float().to(DEV)
    perm = torch.randperm(cols, generator=g).to(DEV) if permuted else None
    ref = tern_cuda.unfold(payload, rows, cols, block, signs, perm, warp=False).to(out_dtype)
    got = tern_cuda.unfold(payload, rows, cols, block, signs, perm, out_dtype, warp)
    assert got.dtype == out_dtype and torch.equal(ref.view(torch.int16 if out_dtype != torch.float32 else torch.int32),
                                                  got.view(torch.int16 if out_dtype != torch.float32 else torch.int32))


def test_ptq1_repack_on_the_gpu_is_the_cpu_bytes(monkeypatch):
    from omk_qad.fakequant import Codec

    x = _x(256, 4096, 8)
    payload = tern_cuda.encode(x, "top:86", fused=True)
    monkeypatch.setattr(tern_cuda, "FUSED", False)
    cpu = Codec.to_bytes(object.__new__(Codec), "PTQ1_0", payload, 256)
    monkeypatch.setattr(tern_cuda, "FUSED", True)
    gpu = Codec.to_bytes(object.__new__(Codec), "PTQ1_0", payload, 256)
    assert cpu.shape == gpu.shape == (256, 4096 // G * 28) and (cpu == gpu).all()


@pytest.mark.skipif(not SEEDS.is_dir(), reason="no 4B ptq1 seed latents here")
@pytest.mark.parametrize("weighted", [False, True])
def test_fused_encode_on_real_4b_ptq1_seed_latents(weighted):
    """The 4B ptq1 arm's own K-FAC seed latents (folded, fp16, read as fp16): the torch path's bytes.

    Layers 0-1 here; ``python -m omk_qad.tern_cuda identity --seeds DIR`` runs every tensor (plain and weighted).
    """
    files = sorted(SEEDS.glob("layer_0[0-1].*.pt"))
    assert files
    for f in files:
        lat = torch.load(f, map_location="cpu", weights_only=False)["latent"]
        x = lat.reshape(-1, lat.shape[-1]).to(DEV)
        ready = _ready(x.shape[0], x.shape[1], 1, 0) if weighted else None
        ref = pack("PQ2_0", *ternarize(x.float(), "top:86", ready=ready))
        got = tern_cuda.encode(x, "top:86", ready, fused=True)
        assert _same(ref, got), f"{f.name}: {int((ref != got).sum())} bytes differ"


def test_fused_ptq1_export_is_the_default_paths_file(setup):  # noqa: F811  (test_qad_cpu's tiny teachers)
    """PTQ1_0 student trained on CUDA, exported on CUDA with OMK_QAD_TERNARY_FUSED=0 and =1: the same GGUF tensors.

    The fused export encodes each latent with tern_encode and repacks PQ2_0 -> PTQ1_0 on the GPU; both files verify,
    and every tensor's bytes are equal. A training run with the flag on completes and its export verifies too.
    """
    import json
    import shutil
    import subprocess
    import sys

    import numpy as np

    from omk_qad.tests.test_qad_cpu import LLAMA_CPP, TRAIN, WORK, _ternary_layout

    torch.cuda.empty_cache()

    def run(fused: str, *args):
        env = {**os.environ, "WANDB_MODE": "disabled", "OMK_QAD_TERNARY_FUSED": fused}
        proc = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        return proc.stdout

    model, lay = setup["dense_tied"]
    tl = _ternary_layout(lay, WORK / "layout_tied_ptq1_fused.pt", "PTQ1_0")
    train = tuple("cuda" if a == "cpu" else a for a in TRAIN)
    files = {}
    for fused in ("0", "1"):
        rd = WORK / f"run_tied_ptq1_fused{fused}"
        if rd.exists():
            shutil.rmtree(rd)
        run(fused, "-m", "omk_qad.train", *train, "--model", str(model), "--layout", str(tl), "--cache",
            str(setup["cache_tied"]), "--out", str(rd), "--steps", "2", "--eval-every", "2", "--save-every", "2",
            "--lr", "6e-5", "--loss", "kl")
    final = WORK / "run_tied_ptq1_fused0" / "stage1" / "final.pt"
    for fused, src in (("0", final), ("1", final), ("1t", WORK / "run_tied_ptq1_fused1" / "stage1" / "final.pt")):
        files[fused] = WORK / f"tied_ptq1_fused{fused}.gguf"
        run(fused[0], "-m", "omk_qad.train", "--phase", "export", "--model", str(model), "--layout", str(tl),
            "--device", "cuda", "--load", str(src), "--gguf", str(files[fused]), "--latent-dtype", "fp16",
            "--latent-min", "65536")
        rep = json.loads(files[fused].with_suffix(".export.json").read_text())
        assert rep["verify_failures"] == [] and rep["type_mismatches"] == [] and rep["type_counts"]["PTQ1_0"] > 0
    sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
    import gguf

    from omk_qad.ternary import register_gguf_types

    register_gguf_types(gguf)
    want = {t.name: t for t in gguf.GGUFReader(files["0"]).tensors}
    got = list(gguf.GGUFReader(files["1"]).tensors)
    assert sorted(t.name for t in got) == sorted(want) and any(t.tensor_type == 143 for t in got)
    for t in got:
        assert t.tensor_type == want[t.name].tensor_type, t.name
        assert np.array_equal(np.asarray(t.data), np.asarray(want[t.name].data)), t.name
