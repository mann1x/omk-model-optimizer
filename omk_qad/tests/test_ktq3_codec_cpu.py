# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3_0 reference codec (CPU): byte layout, round trip, PTQ1_0-plane compatibility, encoder, golden files."""

from pathlib import Path

import numpy as np
import pytest
import torch

from omk_qad import ktq3_codec as k
from omk_qad.ternary import G, clamped_importance, grid_quant
from omk_qad.ternary import pack as tern_pack
from omk_qad.ternary import unpack as tern_unpack
from omk_qad.tests.test_qad_cpu import (
    setup,  # noqa: F401  (tiny teachers + caches, for the export test)
)

DATA = Path(__file__).parent / "data"


def _codes(rows, n, seed):
    rng = np.random.default_rng(seed)
    q = np.array([-5, -3, -2, -1, 0, 1, 2, 3, 5], np.int8)[rng.integers(0, 9, (rows, n))]
    d = np.float16(rng.random((rows, n // G)) * 0.1).astype(np.float32)
    return q, d


def test_r15_table_is_the_two_trit_code():
    """3 t1 + 2 t2 over t1, t2 in {-1,0,1} is a bijection onto {0, +-1, +-2, +-3, +-5} = ternary.GRID_TABLES r15."""
    from omk_qad.ternary import GRID_TABLES

    vals = sorted(3 * a + 2 * b for a in (-1, 0, 1) for b in (-1, 0, 1))
    assert vals == sorted({s * v for v in GRID_TABLES["r15"] for s in (-1, 1)})
    assert tuple(GRID_TABLES["r15"]) == k.TABLE
    q = np.array(vals, np.int8)
    t1, t2 = k.q_to_trits(q)
    assert np.array_equal(k.trits_to_q(t1, t2), q)
    with pytest.raises(ValueError):
        k.q_to_trits(np.array([4], np.int8))


def test_round_trip_and_block_size():
    """Pack / unpack invert each other; 54 B per 128 weights; d is the block's last two bytes."""
    q, d = _codes(5, 6 * G, 0)
    raw = k.pack(q, d)
    assert raw.shape == (5, 6 * k.BLOCK_BYTES) and k.BLOCK_BYTES == 54
    assert 8 * k.BLOCK_BYTES / G == 3.375
    t1, t2, d2 = k.unpack(raw, 6 * G)
    assert np.array_equal(k.trits_to_q(t1, t2), q) and np.array_equal(d2, d)
    v = k.decode(raw, 6 * G)
    assert np.array_equal(v, (q.astype(np.float32).reshape(5, 6, G) * d[..., None]).reshape(5, -1))
    # the d bytes are the last 2 of each block, little-endian fp16
    assert np.array_equal(raw.reshape(5, 6, 54)[..., 52:].copy().view("<f2")[..., 0].astype(np.float32), d)


def test_each_plane_is_a_ptq1_0_block():
    """Plane p's 26 bytes + d are a PTQ1_0 block of trits t_p.

    The existing omk packer writes the same bytes; the existing reader and test_ternary's C port decode them.
    """
    from omk_qad.tests.test_ternary import c_dequantize_ptq1_0

    q, d = _codes(4, 3 * G, 1)
    raw = k.pack(q, d)
    t1, t2 = k.q_to_trits(q)
    for p, t in ((1, t1), (2, t2)):
        blk = k.to_ptq1_0_block(raw, p)
        ref = tern_pack("PTQ1_0", torch.from_numpy(t.astype(np.int8)), torch.from_numpy(d)).numpy()
        assert np.array_equal(blk, ref), p
        tt, dd = tern_unpack("PTQ1_0", blk, 3 * G)
        assert np.array_equal(tt.numpy(), t) and np.array_equal(dd.numpy(), d)
    # decode == 3 * PTQ1_0(plane 1) + 2 * PTQ1_0(plane 2), with the C port's own float values (exact in fp32)
    for r in range(4):
        a = c_dequantize_ptq1_0(bytes(k.to_ptq1_0_block(raw[r : r + 1], 1)[0]))
        b = c_dequantize_ptq1_0(bytes(k.to_ptq1_0_block(raw[r : r + 1], 2)[0]))
        assert np.array_equal(np.float32(3) * a + np.float32(2) * b, k.decode(raw[r : r + 1], 3 * G)[0])


@pytest.mark.parametrize("weighted", [False, True])
def test_quantize_is_the_trainer_serve(weighted):
    """Quantize -> decode == grid_quant(table r15) (the --grid-table r15 student's served values), bit for bit."""
    g = torch.Generator().manual_seed(3)
    x = torch.randn(16, 4 * G, generator=g) * 0.02
    x[0, :G] = 0.0
    x[1, G : 2 * G] *= 1e-7  # fp16 scale underflow -> d = 0, codes zeroed
    imp = torch.rand(4 * G, generator=g) ** 4 if weighted else None
    raw = k.quantize(x.numpy(), None if imp is None else imp.numpy())
    ready = None if imp is None else clamped_importance(imp, 16, 4 * G)
    ref = grid_quant(x, 0, ready, table="r15").numpy()
    assert np.array_equal(k.decode(raw, 4 * G), ref)


def test_encode_given_d_is_table_round():
    """encode_given_d = the trainer's nearest-level rule (ternary._table_round), ties to the smaller magnitude."""
    from omk_qad.ternary import _table_round

    g = torch.Generator().manual_seed(4)
    x = torch.randn(8, 2 * G, generator=g)
    d = torch.rand(8, 2, generator=g).half().float() * 0.7 + 0.05
    ref = _table_round(x.reshape(8, 2, G) / d[..., None], torch.tensor(k.TABLE, dtype=torch.float32))
    assert np.array_equal(k.encode_given_d(x.numpy(), d.numpy()), ref.reshape(8, -1).to(torch.int8).numpy())
    mids = np.float32([0.5, 1.5, 2.5, 4.0])
    got = k.encode_given_d(np.concatenate([mids, -mids, np.zeros(G - 8, np.float32)])[None], np.ones((1, 1)))
    assert got[0, :8].tolist() == [0, 1, 2, 3, 0, -1, -2, -3]
    assert not k.encode_given_d(np.ones((1, G), np.float32), np.zeros((1, 1))).any()


def test_golden_files_are_current():
    """The committed golden vectors are what ktq3_golden.build() produces, and they are self-consistent."""
    from omk_qad.recipes.ktq3.ktq3_golden import N, build

    g = build()
    f = np.load(DATA / "ktq3_0_golden.npz")
    assert sorted(f.files) == sorted(g)
    for key, v in g.items():
        assert np.array_equal(f[key], v), key
    assert np.array_equal(np.fromfile(DATA / "ktq3_0_golden.ktq3", np.uint8).reshape(g["raw"].shape), g["raw"])
    assert np.array_equal(np.fromfile(DATA / "ktq3_0_golden.f32", "<f4").reshape(g["values"].shape), g["values"])
    assert np.array_equal(k.decode(g["raw"], N), g["values"])
    assert np.array_equal(k.pack(g["q"], g["d"]), g["raw"])
    q8 = np.fromfile(DATA / "ktq3_0_golden.q8", np.uint8).reshape(-1, 36)
    assert np.array_equal(q8[:, 4:].view(np.int8).reshape(-1), g["xq"])
    assert np.array_equal(q8[:, :2].copy().view("<f2")[:, 0].astype(np.float32), g["xd"])
    # the integer identity the int8 kernels use: sum q * a = 3 sum u1 a + 2 sum u2 a - 5 sum a  (u = t + 1)
    t1, t2, _ = k.unpack(g["raw"], N)
    a = g["xq"].astype(np.int32).reshape(1, -1, 32)
    u1 = (t1.astype(np.int32) + 1).reshape(8, -1, 32)
    u2 = (t2.astype(np.int32) + 1).reshape(8, -1, 32)
    alt = 3 * (u1 * a).sum(-1) + 2 * (u2 * a).sum(-1) - 5 * g["xs"][None]
    assert np.array_equal(alt, g["sumi"])
    assert np.array_equal(((3 * u1 + 2 * u2) * a).sum(-1) - 5 * g["xs"][None], g["sumi"])


def test_grid_r15_student_exports_ktq3_0_gguf(setup):  # noqa: F811  (the test_qad_cpu tiny-teacher fixture)
    """--grid-table r15 train -> --ternary-type KTQ3_0 GGUF: type 151 (provisional), verified, bytes = the serve.

    The GGUF's KTQ3_0 bytes are Latent.grid_payloads() (the codes / scales of the grid serve itself), and those decode
    (numpy reference) and unfold to exactly Latent.served() -- the weights the student trained with.
    """
    import json
    import shutil
    import sys

    from omk_qad import train as T
    from omk_qad.tests.test_qad_cpu import LLAMA_CPP, TRAIN, WORK, _args, _run, _ternary_layout

    sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
    import gguf

    from omk_qad.ternary import register_gguf_types

    register_gguf_types(gguf)
    model, lay = setup["dense_tied"]
    tl = _ternary_layout(lay, WORK / "layout_tied_ktq3.pt", "PTQ1_0")
    run, out = WORK / "run_tied_ktq3", WORK / "tied_ktq3_0.gguf"
    if run.exists():
        shutil.rmtree(run)
    _run("omk_qad.train", *TRAIN, "--model", str(model), "--layout", str(tl), "--cache", str(setup["cache_tied"]),
         "--out", str(run), "--steps", "2", "--eval-every", "2", "--save-every", "2", "--lr", "6e-5", "--loss", "kl",
         "--grid-table", "r15")
    final = run / "stage1" / "final.pt"
    exp = ("omk_qad.train", "--phase", "export", "--model", str(model), "--layout", str(tl), "--device", "cpu",
           "--load", str(final), "--gguf", str(out), "--latent-dtype", "fp16", "--latent-min", "65536",
           "--ternary-type", "KTQ3_0")
    with pytest.raises(AssertionError, match="grid-table r15"):
        _run(*exp)  # KTQ3_0 holds the r15 grid: refused without it
    _run(*exp, "--grid-table", "r15")
    rep = json.loads(out.with_suffix(".export.json").read_text())
    assert rep["verify_failures"] == [] and rep["type_mismatches"] == [] and rep["type_counts"]["KTQ3_0"] > 0
    assert "PTQ1_0" not in rep["type_counts"]
    reader = gguf.GGUFReader(out)
    ktq = {t.name: t for t in reader.tensors if t.tensor_type == k.TYPE_ID_TBD}
    assert ktq and all(t.tensor_type.name == "KTQ3_0" for t in ktq.values())
    assert "prism.hadamard.weight_names" in reader.fields

    a = _args(model, latent_dtype="fp16", loss="kl", imatrix=str(setup["cache_tied"] / "imatrix.pt"),
              grid_table="r15", phase="train")
    student, lats, _, _, _ = T.build_student(a, torch.load(tl, weights_only=False))
    T.load_state(str(final), lats, student, None, weights_only=True)
    seen = 0
    for lat in lats.values():
        if lat.basis is None:
            continue
        pays = lat.grid_payloads()
        served = lat.served(torch.float32).reshape(lat.rows, lat.cols).cpu()
        for seg in lat.segments:
            raw = np.concatenate([p.numpy() for p in pays[seg.gguf]])
            assert np.array_equal(raw.reshape(-1), np.asarray(ktq[seg.gguf].data).reshape(-1)), seg.gguf
            vals = torch.from_numpy(k.decode(raw, lat.cols))
            a0 = 0
            for rows, n, _ in seg.chunks:
                assert torch.equal(lat._to_model(vals[a0 : a0 + n]), served[rows]), seg.gguf
                a0 += n
            seen += 1
    assert seen == len(ktq)


@pytest.mark.parametrize("weighted", [False, True])
def test_fused_r15_orchestration_equals_torch_on_cpu(weighted):
    """ktq3_cuda.table_quant_r15 with the kernel's contract in torch (TorchFused) == _table_quant, bit for bit (CPU).

    Checks the wrapper (the ready -> tiled importance mapping, every ready shape the callers pass); the CUDA kernel
    itself is checked for validity / optimality / determinism in test_ktq3_cuda.py.
    """
    from omk_qad.ktq3_cuda import TorchFused, table_quant_r15
    from omk_qad.ternary import _table_quant

    g = torch.Generator().manual_seed(11)
    for rows, n in ((7, 128), (48, 1024)):
        x = torch.randn(rows, n, generator=g) * 0.02
        x[0, :G] = 0.0
        x[1, :G] *= 1e-7
        x[2, :G] = torch.tensor([0.5, 1.5, 2.5, 4.0] * 32) * 0.01
        ready = clamped_importance(torch.rand(n, generator=g) ** 4, rows, n) if weighted else None
        q0, d0 = _table_quant(x, "r15", ready, 4, True)
        q1, d1 = table_quant_r15(x, ready, 4, True, ext=TorchFused)
        assert torch.equal(q0, q1) and torch.equal(d0.view(torch.int32), d1.view(torch.int32))
        assert torch.equal(table_quant_r15(x, ready, 4, False, ext=TorchFused), _table_quant(x, "r15", ready, 4, False))
        if ready is not None:  # [1, ng, 128] and a fully expanded [rows, ng, 128]: the same tiles
            for r in (ready[None], ready.expand(rows, *ready.shape)):
                assert torch.equal(table_quant_r15(x, r, 4, True, ext=TorchFused)[0], q0)
    ready = torch.stack([clamped_importance(torch.rand(512, generator=g), 16, 512) for _ in range(3)])
    ready = ready[:, None].expand(3, 16, 4, G).reshape(48, 4, G)
    x = torch.randn(48, 512, generator=g)
    q0, d0 = _table_quant(x, "r15", ready, 4, True)
    q1, d1 = table_quant_r15(x, ready, 4, True, ext=TorchFused)
    assert torch.equal(q0, q1) and torch.equal(d0.view(torch.int32), d1.view(torch.int32))
