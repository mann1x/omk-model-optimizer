# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3 r15s16 grid quant on CUDA (``ktq3_cuda.table_quant_r15s16``, ``kernels/ktq3/r15s16.cu``).

The kernel must be BIT-EXACT with the torch path (``ternary._subscale_quant`` on CUDA): the same codes q (signed
zeros included), served scales d, fp16 super-scales D and 3-bit sub-scales k, and values q * d -- on random tensors
(plain / weighted, float32 / float16 / bfloat16 latents, both of torch's 256-sum orders) and on edge cases (all-zero
blocks, outliers, subnormals, values on the level midpoints). It follows torch's CUDA reduce order; the first test
pins that order, so a torch upgrade that changes it fails here instead of silently drifting.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA kernels", allow_module_level=True)

from omk_qad import ktq3_codec as k
from omk_qad import ktq3_cuda as kc
from omk_qad.ternary import _subscale_quant, clamped_importance, grid_quant, subscale_full
from omk_qad.tests.test_qad_cpu import (
    setup,  # noqa: F401  (tiny teachers + caches, the export test)
)

DEV = torch.device("cuda")


def _bits(a: torch.Tensor) -> torch.Tensor:
    return a.view(torch.int32) if a.dtype == torch.float32 else a


def _check(x, ready, iters=4):
    """CUDA == torch, every returned tensor bit for bit, and the values path == q * d."""
    ref = _subscale_quant(x, "r15s16", ready, iters)
    got = kc.table_quant_r15s16(x, ready, iters, False, full=True)
    for name, a, b in zip(("q", "d", "D", "k"), ref, got, strict=True):
        assert a.shape == b.shape, name
        assert torch.equal(_bits(a), _bits(b)), f"{name}: {int((a != b).sum())} differ"
    rows, n = x.shape
    v = kc.table_quant_r15s16(x, ready, iters, False)
    assert torch.equal(_bits(v), _bits((ref[0] * ref[1][..., None]).reshape(rows, n)))
    q, d = kc.table_quant_r15s16(x, ready, iters, True)
    assert torch.equal(_bits(q), _bits(ref[0])) and torch.equal(_bits(d), _bits(ref[1]))
    return ref


def test_torch_reduce_order_is_the_kernels():
    """torch.sum over 16 / 256 contiguous float32 = the orders r15s16.cu reproduces (W32 >= 16 outputs, else W64)."""
    g = torch.Generator(device=DEV).manual_seed(1)

    def tree(v, offs):
        for off in offs:
            v = v[..., :off] + v[..., off:2 * off]
        return v[..., 0]

    def s256(x, wide):
        if wide:  # 64 lanes, one float4 each, then lane t + (t + 32)
            v = 0.0 + x.reshape(*x.shape[:-1], 64, 4)
            a = ((v[..., 0] + v[..., 1]) + v[..., 2]) + v[..., 3]
            a = a[..., :32] + a[..., 32:]
        else:  # 32 lanes, float4 t and t + 32
            v = x.reshape(*x.shape[:-1], 2, 32, 4)
            v = (0.0 + v[..., 0, :, :]) + v[..., 1, :, :]
            a = ((v[..., 0] + v[..., 1]) + v[..., 2]) + v[..., 3]
        return tree(a, (16, 8, 4, 2, 1))

    for m in (1, 5, 15, 16, 17, 4096):
        x = torch.randn(m, 16, device=DEV, generator=g) * torch.exp(torch.randn(m, 16, device=DEV, generator=g) * 6)
        assert torch.equal(x.sum(-1), tree(0.0 + x, (8, 4, 2, 1))), m
        y = torch.randn(m, 256, device=DEV, generator=g) * torch.exp(torch.randn(m, 256, device=DEV, generator=g) * 6)
        assert torch.equal(y.sum(-1), s256(y, m < 16)), m


@pytest.mark.parametrize(("rows", "n"), [(1, 256), (3, 256), (5, 768), (1, 4096), (16, 256), (17, 512),
                                         (64, 2560), (257, 1024)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weighted", [False, True])
def test_random_bit_exact(rows, n, dtype, weighted):
    """Random latents (Gaussian with heavy-tailed rows), both 256-sum orders, odd half-warp tails."""
    g = torch.Generator(device=DEV).manual_seed(rows * 7919 + n)
    x = torch.randn(rows, n, device=DEV, generator=g) * 0.02
    x = x / torch.rand(rows, n, device=DEV, generator=g).clamp_min(0.05).sqrt()  # Student-t-like tails
    x = x.to(dtype)
    ready = None
    if weighted:
        ready = clamped_importance(torch.rand(n, device=DEV, generator=g) ** 4 + 1e-3, rows, n, DEV)
    _check(x, ready)


def test_ready_shapes_and_iters():
    """A 3-D [rows, n / 128, 128] ready (the serve's batched form) and iters 0 / 1 / 7 match too."""
    g = torch.Generator(device=DEV).manual_seed(3)
    rows, n = 24, 1536
    x = torch.randn(rows, n, device=DEV, generator=g) * 0.03
    r2 = clamped_importance(torch.rand(n, device=DEV, generator=g) + 0.1, rows, n, DEV)
    r3 = torch.rand(rows, n // 128, 128, device=DEV, generator=g) + 0.05
    for ready in (r2, r3):
        for iters in (0, 1, 4, 7):
            _check(x, ready, iters)


def test_edge_cases():
    """All-zero super-groups / sub-groups / rows, one outlier per block, subnormals, values on level midpoints."""
    g = torch.Generator(device=DEV).manual_seed(5)
    rows, n = 40, 1024
    x = torch.randn(rows, n, device=DEV, generator=g) * 0.01
    x[0] = 0  # a whole row
    x[1, 256:512] = 0  # one super-group
    x[2, 16:32] = 0  # one sub-group inside a live super-group
    x[3, 7] = -0.0
    x[4, ::16] = 5.0  # an outlier in every sub-group
    x[5, 100] = 1e4  # one huge outlier: the other sub-groups' k clamp at 1
    x[6] = torch.randn(n, device=DEV, generator=g) * 1e-39  # subnormals (below float32 tiny)
    x[7, :256] = 1e-45  # the smallest subnormal
    x[8] = torch.randn(n, device=DEV, generator=g) * 1e30  # large magnitudes
    lv = torch.tensor([-5.0, -3, -2, -1, 0, 1, 2, 3, 5], device=DEV)
    x[9] = lv[torch.randint(0, 9, (n,), device=DEV, generator=g)] * 0.0078125  # exactly on the grid
    mids = torch.tensor([0.5, 1.5, 2.5, 4.0, -0.5, -1.5, -2.5, -4.0], device=DEV)
    x[10] = mids[torch.randint(0, 8, (n,), device=DEV, generator=g)] * 0.0078125  # level midpoints (ties)
    x[10, ::64] = 5 * 0.0078125
    x[11] = torch.where(torch.rand(n, device=DEV, generator=g) < 0.9, 0.0, x[11])  # mostly zeros
    imp = torch.rand(n // 128, 128, device=DEV, generator=g)
    imp[0] = 0  # zero importance on a whole 128-group (the LS denominators clamp at tiny)
    imp[1, :16] = 0  # and on one sub-group
    for ready in (None, clamped_importance(torch.rand(n, device=DEV, generator=g) + 0.1, rows, n, DEV), imp,
                  torch.zeros_like(imp)):
        q, _, _, _ = _check(x, ready)
        assert not q[0].any() and not q[1, 16:32].any() and not q[2, 1].any()


def test_width_not_multiple_of_256_is_refused():
    """The format has one fp16 D per 256 weights: both paths refuse other widths."""
    x = torch.randn(4, 384, device=DEV)
    with pytest.raises(ValueError):
        _subscale_quant(x, "r15s16", None, 4)
    with pytest.raises(ValueError):
        kc.table_quant_r15s16(x, None, 4, False)


def test_grid_quant_hook(monkeypatch):
    """OMK_QAD_GRID_KERNEL=1 routes grid_quant(table="r15s16") on CUDA through the kernel, same bits both returns."""
    g = torch.Generator(device=DEV).manual_seed(9)
    rows, n = 32, 2048
    x = (torch.randn(rows, n, device=DEV, generator=g) * 0.02).half()
    ready = clamped_importance(torch.rand(n, device=DEV, generator=g) + 0.1, rows, n, DEV)
    monkeypatch.setenv("OMK_QAD_GRID_KERNEL", "0")
    v0 = grid_quant(x, 0, ready, table="r15s16")
    q0, d0 = grid_quant(x, 0, ready, return_qd=True, table="r15s16")
    called = []
    real = kc.table_quant_r15s16
    monkeypatch.setattr(kc, "table_quant_r15s16", lambda *a, **k: called.append(1) or real(*a, **k))
    monkeypatch.setenv("OMK_QAD_GRID_KERNEL", "1")
    v1 = grid_quant(x, 0, ready, table="r15s16")
    q1, d1 = grid_quant(x, 0, ready, return_qd=True, table="r15s16")
    assert len(called) == 2
    assert torch.equal(_bits(v0), _bits(v1)) and torch.equal(_bits(q0), _bits(q1)) and torch.equal(d0, d1)


def test_subscale_full_hook_and_codec(monkeypatch):
    """subscale_full (the exporter's call) takes the kernel with OMK_QAD_GRID_KERNEL=1, bit-exact with torch.

    Its (q, D, k) pack to KTQ3_0 v2 bytes that decode to exactly the served values (signed zeros aside).
    """
    g = torch.Generator(device=DEV).manual_seed(12)
    rows, n = 16, 1024
    x = torch.randn(rows, n, device=DEV, generator=g) * 0.02
    x[0, :256] = 0
    x[1, 16:32] = 0
    ready = clamped_importance(torch.rand(n, device=DEV, generator=g) + 0.1, rows, n, DEV)
    monkeypatch.setenv("OMK_QAD_GRID_KERNEL", "0")
    ref = subscale_full(x, "r15s16", ready)
    called = []
    real = kc.table_quant_r15s16
    monkeypatch.setattr(kc, "table_quant_r15s16", lambda *a, **kw: called.append(1) or real(*a, **kw))
    monkeypatch.setenv("OMK_QAD_GRID_KERNEL", "1")
    got = subscale_full(x, "r15s16", ready)
    assert called and all(torch.equal(_bits(a), _bits(b)) for a, b in zip(ref, got, strict=True))
    served = grid_quant(x, 0, ready, table="r15s16").cpu().numpy()
    vals = k.decode(k.pack(*k.from_trainer(*got)), n)
    assert np.array_equal(vals, served)
    assert not ((vals.view(np.int32) != served.view(np.int32)) & (vals != 0)).any()


def _export_check(model: str, layout: str, final: str, gguf_path: str, imatrix: str) -> None:
    """In a FRESH process (test_grid_r15s16_export_round_trip_cuda): GGUF KTQ3_0 v2 bytes == the kernel serve's.

    Fresh, because the extension's modelopt import pulls in a pip gguf, after which build_student's Codec refuses the
    llama.cpp tree's gguf ("a different gguf is already imported", bug-973) -- a test-order trap only: the trainer
    binds the tree's gguf before the first grid serve loads the extension.
    """
    import sys

    from omk_qad import train as T
    from omk_qad.tests.test_qad_cpu import LLAMA_CPP, _args

    assert os.environ.get("OMK_QAD_GRID_KERNEL") == "1"
    a = _args(Path(model), device="cuda", latent_dtype="fp16", loss="kl", imatrix=imatrix, grid_table="r15s16",
              phase="train")
    student, lats, _, _, _ = T.build_student(a, torch.load(layout, weights_only=False))
    T.load_state(final, lats, student, None, weights_only=True)
    sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
    import gguf

    from omk_qad.ternary import register_gguf_types

    register_gguf_types(gguf)
    ktq = {t.name: t for t in gguf.GGUFReader(gguf_path).tensors if t.tensor_type == k.TYPE_ID_TBD}
    calls = []
    real = kc.table_quant_r15s16
    kc.table_quant_r15s16 = lambda *a, **kw: calls.append(1) or real(*a, **kw)
    seen = 0
    for lat in lats.values():
        if lat.basis is None:
            continue
        pays = lat.grid_payloads()
        served = lat.served(torch.float32).reshape(lat.rows, lat.cols).cpu()
        for seg in lat.segments:
            raw = np.concatenate([p.numpy() for p in pays[seg.gguf]])
            assert np.array_equal(raw.reshape(-1), np.asarray(ktq[seg.gguf].data).reshape(-1)), seg.gguf
            vals = torch.from_numpy(k.decode(raw, lat.cols)).to(DEV)
            a0 = 0
            for rows, n, _ in seg.chunks:
                assert torch.equal(lat._to_model(vals[a0 : a0 + n]).cpu(), served[rows]), seg.gguf
                a0 += n
            seen += 1
    assert ktq and seen == len(ktq) and calls, (len(ktq), seen, len(calls))
    print(f"EXPORT_CHECK_OK tensors={seen} fused_calls={len(calls)}")


def test_grid_r15s16_export_round_trip_cuda(setup):  # noqa: F811  (test_qad_cpu's tiny teachers)
    """--grid-table r15s16 trained AND exported on CUDA with the kernel on: KTQ3_0 v2 bytes = what training served.

    The GGUF's KTQ3_0 bytes are the kernel serve's (Latent.grid_payloads -> ternary.subscale_full), and they decode
    (numpy reference) and unfold to exactly Latent.served() with the kernel on (fresh process: :func:`_export_check`).
    """
    import json
    import shutil
    import subprocess
    import sys

    from omk_qad.tests.test_qad_cpu import TRAIN, WORK, _ternary_layout

    env = {**os.environ, "WANDB_MODE": "disabled", "OMK_QAD_GRID_KERNEL": "1"}
    torch.cuda.empty_cache()  # the earlier tests' cached blocks: the subprocesses need the room (a shared GPU)

    def run(*args):
        proc = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        return proc.stdout

    model, lay = setup["dense_tied"]
    tl = _ternary_layout(lay, WORK / "layout_tied_ktq3.pt", "PTQ1_0")
    rd, out = WORK / "run_tied_ktq3v2_cuda", WORK / "tied_ktq3_0_v2_cuda.gguf"
    if rd.exists():
        shutil.rmtree(rd)
    train = tuple("cuda" if a == "cpu" else a for a in TRAIN)
    run("-m", "omk_qad.train", *train, "--model", str(model), "--layout", str(tl), "--cache",
        str(setup["cache_tied"]), "--out", str(rd), "--steps", "2", "--eval-every", "2", "--save-every", "2",
        "--lr", "6e-5", "--loss", "kl", "--grid-table", "r15s16")
    final = rd / "stage1" / "final.pt"
    run("-m", "omk_qad.train", "--phase", "export", "--model", str(model), "--layout", str(tl), "--device", "cuda",
        "--load", str(final), "--gguf", str(out), "--latent-dtype", "fp16", "--latent-min", "65536",
        "--ternary-type", "KTQ3_0", "--grid-table", "r15s16")
    rep = json.loads(out.with_suffix(".export.json").read_text())
    assert rep["verify_failures"] == [] and rep["type_mismatches"] == [] and rep["type_counts"]["KTQ3_0"] > 0
    args = [str(model), str(tl), str(final), str(out), str(setup["cache_tied"] / "imatrix.pt")]
    stdout = run("-c", f"from omk_qad.tests.test_ktq3_r15s16_cuda import _export_check; _export_check(*{args!r})")
    assert "EXPORT_CHECK_OK" in stdout
