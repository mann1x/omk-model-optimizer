# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3_0 CUDA prototype (CUDA only).

Dequant / mat-vec against the numpy reference. Fused r15 grid quant (one kernel, its own sum order -- not the torch
path's bits, by the owner's ruling): valid (levels, fp16 d, d == 0 -> q == 0, finite), deterministic, never a worse
per-group fit than the torch path (>= 99.9 % of groups within 1e-5, total error within 1e-6), and the KTQ3_0 export
of a CUDA-trained student decodes to exactly what training served.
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
from omk_qad.ternary import G, _table_quant_torch, clamped_importance, grid_quant
from omk_qad.tests.test_qad_cpu import (
    setup,  # noqa: F401  (tiny teachers + caches, the export test)
)

DEV = torch.device("cuda")
GOLD = Path(__file__).parent / "data" / "ktq3_0_golden.npz"
SEEDS = Path(os.environ.get("OMK_KTQ3_SEEDS", "/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/"
                            "backup_models/ktq3_4b/seeds/r15"))


def _ref_dot(w_vals: np.ndarray, y: torch.Tensor, k_: int) -> np.ndarray:
    """float64 dot of decoded weights with the dequantized q8 activation (what the int8 kernel computes exactly)."""
    yb = y.cpu().numpy().reshape(-1, 36)
    d = yb[:, :2].copy().view("<f2")[:, 0].astype(np.float64)
    q = yb[:, 4:].view(np.int8).astype(np.float64)
    a = (q * d[:, None]).reshape(k_)
    return w_vals.astype(np.float64) @ a


def test_golden_q8_dequant_and_mmv():
    """The golden activation quantizes to the golden q8 bytes; dequant == fp16(decode); mmv == dot_ref."""
    g = np.load(GOLD)
    y = kc.quantize_q8x(torch.from_numpy(g["x"]).to(DEV)).cpu().numpy().reshape(-1, 36)
    assert np.array_equal(y[:, 4:].view(np.int8).reshape(-1), g["xq"])
    assert np.array_equal(y[:, :2].copy().view("<f2")[:, 0].astype(np.float32), g["xd"])
    assert np.array_equal(y[:, 2:4].copy().view("<i2")[:, 0], g["xs"])
    raw = torch.from_numpy(g["raw"]).to(DEV)
    deq = kc.dequant(raw).cpu().numpy()
    assert np.array_equal(deq.view(np.uint16), g["values"].astype(np.float16).view(np.uint16))
    yt = torch.from_numpy(np.ascontiguousarray(y).reshape(-1)).to(DEV)
    for lpr in (8, 16, 32):
        out = kc.mmv("KTQ3_0", raw, yt, lpr).cpu().numpy()
        np.testing.assert_allclose(out, g["dot_ref"], rtol=2e-6, atol=1e-6 * float(np.abs(g["dot_ref"]).max()))


@pytest.mark.parametrize(("rows", "kk"), [(64, 4096), (37, 2560), (16, 9728)])
def test_mmv_all_formats_match_reference(rows, kk):
    """KTQ3_0 / PTQ1_0 / Q4_0 mat-vec == the float64 reference to fp32 accumulation error; dequant exact."""
    x = torch.randn(kk, device=DEV)
    x[5] = 9.0
    y = kc.quantize_q8x(x)
    for fmt in kc.FMT:
        w = kc._rand_rows(fmt, rows, kk, DEV)
        raw = w.cpu().numpy()
        if fmt == "KTQ3A":
            ref_w = kc._rand_rows("KTQ3_0", rows, kk, DEV)  # same codes / scales, the 54 B layout
            assert torch.equal(kc.mmv(fmt, w, y), kc.mmv("KTQ3_0", ref_w, y))
            continue
        if fmt == "KTQ3_0":
            vals = k.decode(raw, kk)
            assert np.array_equal(kc.dequant(w).cpu().numpy().view(np.uint16),
                                  vals.astype(np.float16).view(np.uint16))
        elif fmt == "PTQ1_0":
            from omk_qad.ternary import decode, unpack

            vals = decode(*unpack("PTQ1_0", raw, kk)).numpy()
        else:
            b = raw.reshape(rows, -1, 18)
            d = b[..., :2].copy().view("<f2")[..., 0].astype(np.float32)
            lo, hi = (b[..., 2:] & 15).astype(np.float32) - 8, (b[..., 2:] >> 4).astype(np.float32) - 8
            vals = (np.concatenate([lo, hi], -1) * d[..., None]).reshape(rows, kk)
        ref = _ref_dot(vals, y, kk)
        got = kc.mmv(fmt, w, y).cpu().numpy()
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * float(np.abs(ref).max()), err_msg=fmt)


def _fused_vs_torch(x, ready, cmp=None, iters=4):
    """Fused r15 on ``x``: valid, deterministic, values == q * d (every out dtype); vs torch: error per group."""
    q1, d1 = kc.table_quant_r15(x, ready, iters, True)
    kc.r15_valid(q1, d1)
    q2, d2 = kc.table_quant_r15(x, ready, iters, True)  # determinism: bit-identical twice
    assert torch.equal(q1, q2) and torch.equal(d1.view(torch.int32), d2.view(torch.int32))
    v = (q1 * d1[..., None]).reshape(x.shape)
    assert torch.equal(kc.table_quant_r15(x, ready, iters, False).view(torch.int32), v.view(torch.int32))
    for dt in (torch.float16, torch.bfloat16):
        assert torch.equal(kc.table_quant_r15(x, ready, iters, False, out_dtype=dt), v.to(dt))
    q0, d0 = _table_quant_torch(x.float(), "r15", ready, iters, True)
    own = cmp is None
    cmp = cmp or kc.R15Compare()
    cmp.add(x.float(), ready, q0, d0, q1, d1)
    if own:
        _check(cmp.report())
    return cmp


def _check(r):
    """The acceptance: >= 99.9 % of groups no worse than torch (1e-5 relative), total error no worse (1e-6)."""
    assert r["ok_frac"] >= 0.999, r
    assert r["total_err_fused"] <= r["total_err_torch"] * (1 + 1e-6) + 1e-30, r


@pytest.mark.parametrize("weighted", [False, True])
def test_fused_r15_random_and_edges(weighted):
    """Random + edge groups (zero, fp16-underflow scale, exact midpoints, outliers, all-negative), several shapes."""
    g = torch.Generator(device=DEV).manual_seed(7)
    cmp = kc.R15Compare()
    for rows, n in ((7, 128), (64, 1024), (300, 2560), (33, 9728)):
        x = torch.randn(rows, n, generator=g, device=DEV) * 0.02
        x[0, :G] = 0.0
        if rows > 1:
            x[1, :G] *= 1e-7
        if rows > 2:
            x[2, :G] = torch.tensor([0.5, 1.5, 2.5, 4.0] * 32, device=DEV) * 0.01  # exact midpoints at d = 0.01
        if rows > 3:
            x[3, 5] = 3.0
        if rows > 4:
            x[4, :G] = -x[4, :G].abs()
        ready = clamped_importance(torch.rand(n, generator=g, device=DEV) ** 4, rows, n, DEV) if weighted else None
        _fused_vs_torch(x, ready, cmp)
    q, d = kc.table_quant_r15(torch.zeros(3, 256, device=DEV), None, 4, True)
    assert not q.any() and not d.any()
    _check(cmp.report())


def test_fused_r15_dtypes_and_ready_shapes():
    """fp16 / bf16 latents are read as is (== their float32 values); every ready shape the callers pass; iters 0..6."""
    g = torch.Generator(device=DEV).manual_seed(8)
    x = torch.randn(96, 1024, generator=g, device=DEV) * 0.02
    r = clamped_importance(torch.rand(1024, generator=g, device=DEV) + 0.05, 96, 1024, DEV)
    for dt in (torch.float16, torch.bfloat16):
        xd = x.to(dt)
        for ready in (None, r):
            a, b = kc.table_quant_r15(xd, ready, 4, True), kc.table_quant_r15(xd.float(), ready, 4, True)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    q, d = kc.table_quant_r15(x, r, 4, True)
    for rr in (r[None], r.expand(96, *r.shape), r.expand(96, *r.shape).contiguous()):
        q2, d2 = kc.table_quant_r15(x, rr, 4, True)
        assert torch.equal(q, q2) and torch.equal(d, d2)
    imps = [clamped_importance(torch.rand(1024, generator=g, device=DEV), 32, 1024, DEV) for _ in range(3)]
    ready = torch.stack(imps)[:, None].expand(3, 32, 8, G).reshape(96, 8, G)  # the serve's batched importance
    _fused_vs_torch(x, ready)
    for i in range(3):  # batching changes nothing: each block alone gives its rows' result
        qi, di = kc.table_quant_r15(x[32 * i : 32 * (i + 1)], imps[i], 4, True)
        qb, db = kc.table_quant_r15(x, ready, 4, True)
        assert torch.equal(qi, qb[32 * i : 32 * (i + 1)]) and torch.equal(di, db[32 * i : 32 * (i + 1)])
    for iters in (0, 1, 6):
        _fused_vs_torch(x, r, iters=iters)
    xs = x[:, 128:]  # a non-contiguous / offset view is accepted
    kc.r15_valid(*kc.table_quant_r15(xs, None, 4, True))


def test_fused_r15_lanes_per_group_and_starts_mask():
    """Lanes per group 4 / 16 and the starts mask: valid, deterministic, within the acceptance.

    lpg 4 / 16 sum in another order (other bits); a starts subset is a valid result no better than all three.
    """
    g = torch.Generator(device=DEV).manual_seed(9)
    x = torch.randn(256, 2560, generator=g, device=DEV) * 0.02
    r = clamped_importance(torch.rand(2560, generator=g, device=DEV) ** 4, 256, 2560, DEV)
    q0, d0 = _table_quant_torch(x, "r15", r, 4, True)
    for lpg in (4, 16):
        cmp = kc.R15Compare()
        q1, d1 = kc.table_quant_r15(x, r, 4, True, lpg=lpg)
        kc.r15_valid(q1, d1)
        q2, d2 = kc.table_quant_r15(x, r, 4, True, lpg=lpg)
        assert torch.equal(q1, q2) and torch.equal(d1, d2)
        cmp.add(x, r, q0, d0, q1, d1)
        _check(cmp.report())
    q7, d7 = kc.table_quant_r15(x, r, 4, True)
    e7 = kc.r15_group_err(x, r, q7, d7)
    for m in (1, 2, 4, 3, 5, 6):
        qm, dm = kc.table_quant_r15(x, r, 4, True, starts=m)
        kc.r15_valid(qm, dm)
        assert (kc.r15_group_err(x, r, qm, dm) >= e7 * (1 - 1e-6)).all()


def _ref_kernel(commit: str = "0abb90122"):
    """The r15 kernel as committed at ``commit`` (built from ``git show``), or None without git / that commit."""
    import subprocess

    from omk_qad.tests.test_qad_cpu import WORK

    repo = Path(__file__).resolve().parents[2]
    out = WORK / f"ktq3_ref_{commit}"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("ktq3.cu", "ktq3.cpp", "ktq3_launch.h"):
        r = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:omk_qad/kernels/ktq3/{f}"], capture_output=True,
                           check=False)
        if r.returncode:
            return None
        if not (out / f).exists() or (out / f).read_bytes() != r.stdout:
            (out / f).write_bytes(r.stdout)
    return kc._build(f"omk_ktq3_r15_ref_{commit}", out)


def test_fused_r15_early_exit_is_exact():
    """The early exit (d fixed point) and the branch-free level change no bit: == the 0abb90122 kernel (all passes)."""
    ref = _ref_kernel()
    if ref is None:
        pytest.skip("no git checkout with 0abb90122")
    cur = kc._ext()
    g = torch.Generator(device=DEV).manual_seed(10)
    xs = [torch.randn(300, 2560, generator=g, device=DEV) * 0.02]
    files = sorted(SEEDS.glob("layer_0[0-1].*.pt")) if SEEDS.is_dir() else []
    for f in files:
        w = torch.load(f, map_location="cpu", weights_only=False)["latent"]
        xs.append(w.reshape(-1, w.shape[-1]).to(DEV))
    for x in xs:
        rows, n = x.shape
        for ready in (None, kc.seed_importance(n, rows, DEV)):
            imp = kc._tiled_importance(ready, rows, n // G, DEV)
            for iters in (0, 4, 8):
                q0, d0 = ref.r15_fused(x, imp, iters, True, torch.float32)
                q1, d1 = cur.r15_fused(x, imp, iters, True, torch.float32, 7, 8)
                assert torch.equal(q0, q1) and torch.equal(d0.view(torch.int32), d1.view(torch.int32))
                v0 = ref.r15_fused(x, imp, iters, False, torch.bfloat16)[0]
                assert torch.equal(v0.view(torch.int16), cur.r15_fused(x, imp, iters, False, torch.bfloat16, 7, 8)[0]
                                   .view(torch.int16))


def test_grid_quant_env_switch(monkeypatch):
    """OMK_QAD_GRID_KERNEL=1 routes grid_quant(table r15) on CUDA through the fused kernel, same contract."""
    x = torch.randn(32, 512, device=DEV)
    q0, d0 = grid_quant(x, 0, None, return_qd=True, table="r15")
    v0 = grid_quant(x, 0, None, table="r15")
    calls = []
    real = kc.table_quant_r15
    monkeypatch.setattr(kc, "table_quant_r15", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setenv("OMK_QAD_GRID_KERNEL", "1")
    q1, d1 = grid_quant(x, 0, None, return_qd=True, table="r15")
    v1 = grid_quant(x, 0, None, table="r15")
    assert len(calls) == 2
    assert q1.shape == q0.shape and q1.dtype == q0.dtype and d1.shape == d0.shape and d1.dtype == d0.dtype
    assert v1.shape == v0.shape and v1.dtype == v0.dtype
    kc.r15_valid(q1, d1)
    assert torch.equal(v1, (q1 * d1[..., None]).reshape(x.shape))


@pytest.mark.skipif(not SEEDS.is_dir(), reason="no 4B r15 seed latents here")
@pytest.mark.parametrize("weighted", [False, True])
def test_fused_r15_on_real_4b_seed_latents(weighted):
    """The 4B r15 arm's own K-FAC seed latents (folded, fp16, read as fp16): valid, deterministic, never a worse fit.

    Layers 0-1 here; ``python -m omk_qad.ktq3_cuda r15 --seeds DIR`` runs all 176 (docs/formats/ktq3_0.md section 7).
    """
    files = sorted(SEEDS.glob("layer_0[0-1].*.pt"))
    assert files
    cmp = kc.R15Compare()
    for f in files:
        w = torch.load(f, map_location="cpu", weights_only=False)["latent"]
        x = w.reshape(-1, w.shape[-1]).to(DEV)
        ready = kc.seed_importance(x.shape[1], x.shape[0], DEV) if weighted else None
        _fused_vs_torch(x, ready, cmp)
    _check(cmp.report())


def _export_check(model: str, layout: str, final: str, gguf_path: str, imatrix: str) -> None:
    """In a FRESH process (test_grid_r15_export_round_trip_cuda): GGUF KTQ3_0 bytes == the fused serve's.

    Fresh, because the extension's modelopt import pulls in a pip gguf, after which build_student's Codec refuses the
    llama.cpp tree's gguf ("a different gguf is already imported", bug-973) -- a test-order trap only: the trainer
    binds the tree's gguf before the first grid serve loads the extension.
    """
    import sys

    from omk_qad import train as T
    from omk_qad.tests.test_qad_cpu import LLAMA_CPP, _args

    assert os.environ.get("OMK_QAD_GRID_KERNEL") == "1"
    a = _args(Path(model), device="cuda", latent_dtype="fp16", loss="kl", imatrix=imatrix, grid_table="r15",
              phase="train")
    student, lats, _, _, _ = T.build_student(a, torch.load(layout, weights_only=False))
    T.load_state(final, lats, student, None, weights_only=True)
    sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
    import gguf

    from omk_qad.ternary import register_gguf_types

    register_gguf_types(gguf)
    ktq = {t.name: t for t in gguf.GGUFReader(gguf_path).tensors if t.tensor_type == k.TYPE_ID_TBD}
    calls = []
    real = kc.table_quant_r15
    kc.table_quant_r15 = lambda *a, **kw: calls.append(1) or real(*a, **kw)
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


def test_grid_r15_export_round_trip_cuda(setup):  # noqa: F811  (test_qad_cpu's tiny teachers)
    """--grid-table r15 trained AND exported on CUDA with the fused kernel on: GGUF bytes = what training served.

    The GGUF's KTQ3_0 bytes are the fused serve's (Latent.grid_payloads), and they decode (numpy reference) and
    unfold to exactly Latent.served() with the fused kernel on (checked in a fresh process: :func:`_export_check`).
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
    rd, out = WORK / "run_tied_ktq3_cuda", WORK / "tied_ktq3_0_cuda.gguf"
    if rd.exists():
        shutil.rmtree(rd)
    train = tuple("cuda" if a == "cpu" else a for a in TRAIN)
    run("-m", "omk_qad.train", *train, "--model", str(model), "--layout", str(tl), "--cache",
        str(setup["cache_tied"]), "--out", str(rd), "--steps", "2", "--eval-every", "2", "--save-every", "2",
        "--lr", "6e-5", "--loss", "kl", "--grid-table", "r15")
    final = rd / "stage1" / "final.pt"
    run("-m", "omk_qad.train", "--phase", "export", "--model", str(model), "--layout", str(tl), "--device", "cuda",
        "--load", str(final), "--gguf", str(out), "--latent-dtype", "fp16", "--latent-min", "65536",
        "--ternary-type", "KTQ3_0", "--grid-table", "r15")
    rep = json.loads(out.with_suffix(".export.json").read_text())
    assert rep["verify_failures"] == [] and rep["type_mismatches"] == [] and rep["type_counts"]["KTQ3_0"] > 0
    args = [str(model), str(tl), str(final), str(out), str(setup["cache_tied"] / "imatrix.pt")]
    stdout = run("-c", f"from omk_qad.tests.test_ktq3_cuda import _export_check; _export_check(*{args!r})")
    assert "EXPORT_CHECK_OK" in stdout
