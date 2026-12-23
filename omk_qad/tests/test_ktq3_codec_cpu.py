# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3_0 v2 (r15s16) reference codec (CPU).

Byte layout, round trip, PTQ1_0 half-planes, the scales bit stream, encoder == the trainer's serve, golden files, and
the GGUF export of a --grid-table r15s16 student (an r15 student's KTQ3_0 export is refused: v1 retired).
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from omk_qad import ktq3_codec as k
from omk_qad.ternary import _subscale_quant, clamped_importance, grid_quant, subscale_full
from omk_qad.ternary import pack as tern_pack
from omk_qad.ternary import unpack as tern_unpack
from omk_qad.tests.test_qad_cpu import (
    setup,  # noqa: F401  (tiny teachers + caches, for the export test)
)

DATA = Path(__file__).parent / "data"
CODES = np.array([-5, -3, -2, -1, 0, 1, 2, 3, 5], np.int8)


def _codes(rows, n, seed):
    rng = np.random.default_rng(seed)
    q = CODES[rng.integers(0, 9, (rows, n))]
    sup = np.float16(rng.random((rows, n // k.QK)) * 0.1 + 1e-3).astype(np.float32)
    kk = rng.integers(1, 9, (rows, n // k.SUB)).astype(np.int8)
    return q, sup, kk


def _same_weights(a, b):
    """Equal values, and equal bits except signed zeros (the trainer serves 0 * sign(-x) = -0.0; KTQ3_0 stores 0)."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return np.array_equal(a, b) and not ((a.view(np.int32) != b.view(np.int32)) & (a != 0)).any()


def test_r15_table_is_the_two_trit_code():
    """3 t1 + 2 t2 over t1, t2 in {-1,0,1} is a bijection onto {0, +-1, +-2, +-3, +-5} = GRID_TABLES r15s16."""
    from omk_qad.ternary import GRID_TABLES, SUBSCALE_TABLES

    vals = sorted(3 * a + 2 * b for a in (-1, 0, 1) for b in (-1, 0, 1))
    assert vals == sorted({s * v for v in GRID_TABLES["r15s16"] for s in (-1, 1)})
    assert tuple(GRID_TABLES["r15s16"]) == k.TABLE and SUBSCALE_TABLES["r15s16"] == (k.QK, k.SUB, k.KBITS)
    t1, t2 = k.q_to_trits(np.array(vals, np.int8))
    assert np.array_equal(k.trits_to_q(t1, t2), np.array(vals, np.int8))
    with pytest.raises(ValueError):
        k.q_to_trits(np.array([4], np.int8))


def test_round_trip_block_size_and_offsets():
    """Pack / unpack invert each other; 112 B per 256 weights (3.5 bpw); sc at 104..109, D at 110..111."""
    q, sup, kk = _codes(5, 3 * k.QK, 0)
    raw = k.pack(q, sup, kk)
    assert raw.shape == (5, 3 * k.BLOCK_BYTES) and k.BLOCK_BYTES == 112 and 8 * k.BLOCK_BYTES / k.QK == 3.5
    assert (k.OFF_QS1, k.OFF_QH1, k.OFF_QS2, k.OFF_QH2, k.OFF_SC, k.OFF_D) == (0, 48, 52, 100, 104, 110)
    t1, t2, sup2, k2 = k.unpack(raw, 3 * k.QK)
    assert np.array_equal(k.trits_to_q(t1, t2), q) and np.array_equal(sup2, sup) and np.array_equal(k2, kk)
    d = (sup.reshape(5, 3, 1) * kk.reshape(5, 3, 16).astype(np.float32) / 8).reshape(5, 48)
    want = (q.reshape(5, 48, 16).astype(np.float32) * d[..., None]).reshape(5, -1)
    assert np.array_equal(k.decode(raw, 3 * k.QK), want)
    blk = raw.reshape(5, 3, 112)
    assert np.array_equal(blk[..., 110:].copy().view("<f2")[..., 0].astype(np.float32), sup)
    assert np.array_equal(k.unpack_scales(blk[..., 104:110]) + 1, kk.reshape(5, 3, 16))


def test_scales_bit_stream():
    """16 x 3-bit c_j = k_j - 1, little-endian: c_0 = bits 0..2 of sc[0], c_2 straddles sc[0] / sc[1], ..."""
    one = np.eye(16, dtype=np.int64)
    for j in range(16):
        assert int.from_bytes(bytes(k.pack_scales(7 * one[j])), "little") == 7 << (3 * j), j
    assert k.pack_scales(np.array([1] + [0] * 15)).tolist() == [1, 0, 0, 0, 0, 0]
    assert k.pack_scales(np.array([0, 0, 1] + [0] * 13)).tolist() == [64, 0, 0, 0, 0, 0]  # bit 6
    assert k.pack_scales(np.array([0, 0, 7] + [0] * 13)).tolist() == [192, 1, 0, 0, 0, 0]  # bits 6..8
    assert k.pack_scales(np.full(16, 7)).tolist() == [255] * 6
    c = np.random.default_rng(1).integers(0, 8, (40, 16))
    assert np.array_equal(k.unpack_scales(k.pack_scales(c)), c)


def test_each_half_plane_is_a_ptq1_0_block():
    """Half h of plane p (qs[24 h:], qh[2 h:]) + D is a PTQ1_0 block of those 128 trits (v1 / PTQ1_0 packing).

    omk's PTQ1_0 packer writes the same bytes; omk's reader and test_ternary's C port decode them, and
    decode == (3 PTQ1_0(plane 1) + 2 PTQ1_0(plane 2)) x k_j / 8 with the C port's own floats (all exact in fp32).
    """
    from omk_qad.tests.test_ternary import c_dequantize_ptq1_0

    q, sup, kk = _codes(4, 2 * k.QK, 2)
    raw = k.pack(q, sup, kk)
    t1, t2 = k.q_to_trits(q)
    for p, t in ((1, t1), (2, t2)):
        th = t.reshape(4, 2, 2, k.G)  # [row, block, half, 128]
        for h in (0, 1):
            blk = k.to_ptq1_0_block(raw, p, h)  # [4, 2 * 28]: one PTQ1_0 block per KTQ3_0 block
            ref = tern_pack("PTQ1_0", torch.from_numpy(th[:, :, h].reshape(4, -1).astype(np.int8)),
                            torch.from_numpy(sup)).numpy()
            assert np.array_equal(blk, ref), (p, h)
            tt, dd = tern_unpack("PTQ1_0", blk, 2 * k.G)
            assert np.array_equal(tt.numpy(), th[:, :, h].reshape(4, -1)) and np.array_equal(dd.numpy(), sup)
    v = k.decode(raw, 2 * k.QK)
    kf = np.repeat(kk.astype(np.float32), 16, axis=1)

    def half(r, b, p):
        blks = [k.to_ptq1_0_block(raw[r : r + 1], p, h)[0, 28 * b : 28 * b + 28] for h in (0, 1)]
        return np.concatenate([c_dequantize_ptq1_0(bytes(x)) for x in blks])

    for r in range(4):
        for b in range(2):
            s = slice(256 * b, 256 * b + 256)
            alt = (np.float32(3) * half(r, b, 1) + np.float32(2) * half(r, b, 2)) * kf[r, s] / np.float32(8)
            assert np.array_equal(alt, v[r, s]), (r, b)


def test_pack_is_strict():
    """Non-fp16 D, k outside 1..8, a D = 0 block with codes or k != 1, a width not a multiple of 256: refused."""
    q, sup, kk = _codes(2, k.QK, 3)
    with pytest.raises(ValueError, match="fp16"):
        k.pack(q, sup + np.float32(1e-6), kk)
    with pytest.raises(ValueError, match=r"1\.\.8"):
        k.pack(q, sup, np.where(kk == kk.max(), 9, kk))
    z = sup.copy()
    z[0, 0] = 0
    with pytest.raises(ValueError, match="D == 0"):
        k.pack(q, z, kk)
    q0 = q.copy()
    q0[0] = 0
    k1 = kk.copy()
    k1[0] = 1
    if (kk[0] != 1).any():
        with pytest.raises(ValueError, match="D == 0"):
            k.pack(q0, z, kk)  # k != 1 in the zero block
    raw = k.pack(q0, z, k1)
    assert (raw[0, 104:112] == 0).all() and not k.decode(raw, k.QK)[0].any()  # sc = 0 and D = 0
    with pytest.raises(ValueError, match="multiple of 256"):
        k.pack(q[:, :128], sup, kk[:, :8])


@pytest.mark.parametrize("weighted", [False, True])
def test_quantize_is_the_trainer_serve(weighted):
    """Quantize -> decode == grid_quant(table r15s16) (the --grid-table r15s16 student's served values).

    Equal as values and bit for bit except signed zeros. Includes a zero super-block, an underflowing one (the trainer
    serves q = 0 there; KTQ3_0 stores D = 0, k = 1), and a zero sub-block in a non-zero block. Where D != 0 the
    stored D and k are the trainer's own.
    """
    g = torch.Generator().manual_seed(3)
    x = torch.randn(16, 4 * k.QK, generator=g) * 0.02
    x[0, : k.QK] = 0.0
    x[1, k.QK : 2 * k.QK] *= 1e-30
    x[2, 16:32] = 0.0
    imp = torch.rand(4 * k.QK, generator=g) ** 4 if weighted else None
    raw = k.quantize(x.numpy(), None if imp is None else imp.numpy())
    ready = None if imp is None else clamped_importance(imp, 16, 4 * k.QK)
    ref = grid_quant(x, 0, ready, table="r15s16").numpy()
    assert _same_weights(k.decode(raw, 4 * k.QK), ref)
    _, _, sup, kk = k.unpack(raw, 4 * k.QK)
    assert sup[0, 0] == 0 and sup[1, 1] == 0 and (kk[0, :16] == 1).all() and (kk[1, 16:32] == 1).all()
    _, _, big, kt = _subscale_quant(x, "r15s16", ready, 4)
    nz = sup > 0
    assert nz.sum() == 62 and np.array_equal(sup[nz], big.numpy()[nz])
    assert np.array_equal(kk.reshape(16, 4, 16)[nz], kt.numpy().reshape(16, 4, 16)[nz])


def test_subscale_full_is_the_serve_on_cpu():
    """ternary.subscale_full (what the exporter stores) == _subscale_quant, and its q * d == grid_quant's values."""
    g = torch.Generator().manual_seed(5)
    x = torch.randn(8, 512, generator=g)
    ready = clamped_importance(torch.rand(512, generator=g), 8, 512)
    a, b = subscale_full(x, "r15s16", ready), _subscale_quant(x, "r15s16", ready, 4)
    assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))
    assert torch.equal((a[0] * a[1][..., None]).reshape(8, 512), grid_quant(x, 0, ready, table="r15s16"))
    with pytest.raises(ValueError):
        subscale_full(x, "r15")


def test_from_trainer_checks_the_scales():
    """from_trainer stores the served values exactly, and refuses a (D, k) that does not reproduce d."""
    g = torch.Generator().manual_seed(6)
    x = torch.randn(4, 512, generator=g)
    q, d, big, kt = subscale_full(x, "r15s16")
    qi, sup, kk = k.from_trainer(q, d, big, kt)
    assert _same_weights(k.decode(k.pack(qi, sup, kk), 512), (q * d[..., None]).reshape(4, 512).numpy())
    bad = kt.clone()
    bad[0, 0] = bad[0, 0] % 8 + 1
    with pytest.raises(ValueError, match="reproduce"):
        k.from_trainer(q, d, big, bad)


def test_encode_given_is_table_round():
    """encode_given = the trainer's nearest-level rule at d_j = D k_j / 8 (ties to the smaller magnitude); D 0 -> 0."""
    from omk_qad.ternary import _table_round

    g = torch.Generator().manual_seed(4)
    x = torch.randn(8, 512, generator=g)
    sup = (torch.rand(8, 2, generator=g) * 0.7 + 0.05).half().float()
    kk = torch.randint(1, 9, (8, 32), generator=g)
    d = (sup[..., None] * kk.reshape(8, 2, 16) / 8).reshape(8, 32)
    ref = _table_round(x.reshape(8, 32, 16) / d[..., None], torch.tensor(k.TABLE, dtype=torch.float32))
    got = k.encode_given(x.numpy(), sup.numpy(), kk.numpy())
    assert np.array_equal(got, ref.reshape(8, -1).to(torch.int8).numpy())
    q, _, big, kt = _subscale_quant(x, "r15s16", None, 4)  # the encoder's last step IS encode_given
    assert np.array_equal(k.encode_given(x.numpy(), big.numpy(), kt.numpy()), q.reshape(8, -1).to(torch.int8).numpy())
    mids = np.float32([0.5, 1.5, 2.5, 4.0])
    row = np.concatenate([mids, -mids, np.zeros(k.QK - 8, np.float32)])[None]
    got = k.encode_given(row, np.ones((1, 1), np.float32), np.full((1, 16), 8))
    assert got[0, :8].tolist() == [0, 1, 2, 3, 0, -1, -2, -3]
    assert not k.encode_given(np.ones((1, k.QK), np.float32), np.zeros((1, 1)), np.ones((1, 16))).any()


def test_gguf_type_size_is_registered():
    """gguf-py learns KTQ3_0 = 151 with 256 weights per 112 B block (re-registration fixes a stale entry)."""
    import sys

    from omk_qad.tests.test_qad_cpu import LLAMA_CPP

    sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
    import gguf

    from omk_qad.ternary import register_gguf_types

    register_gguf_types(gguf)
    m = gguf.GGMLQuantizationType(k.TYPE_ID_TBD)
    assert m.name == "KTQ3_0" and gguf.GGML_QUANT_SIZES[m] == (256, 112)
    gguf.GGML_QUANT_SIZES[m] = (128, 54)
    register_gguf_types(gguf)
    assert gguf.GGML_QUANT_SIZES[m] == (256, 112)


def test_golden_files_are_current():
    """The committed golden vectors are what ktq3_golden.build() produces; self-consistent; every edge case present."""
    from omk_qad.recipes.ktq3.ktq3_golden import ROWS, N, build

    g = build()
    f = np.load(DATA / "ktq3_0_golden.npz")
    assert sorted(f.files) == sorted(g)
    for key, v in g.items():
        assert np.array_equal(f[key], v), key
    assert np.array_equal(np.fromfile(DATA / "ktq3_0_golden.ktq3", np.uint8).reshape(g["raw"].shape), g["raw"])
    assert np.array_equal(np.fromfile(DATA / "ktq3_0_golden.f32", "<f4").reshape(g["values"].shape), g["values"])
    assert np.array_equal(k.decode(g["raw"], N), g["values"])
    assert np.array_equal(k.pack(g["q"], g["D"], g["k"]), g["raw"])
    assert np.array_equal(k.scales(g["D"], g["k"]), g["d"])
    q8 = np.fromfile(DATA / "ktq3_0_golden.q8", np.uint8).reshape(-1, 36)
    assert np.array_equal(q8[:, 4:].view(np.int8).reshape(-1), g["xq"])
    assert np.array_equal(q8[:, :2].copy().view("<f2")[:, 0].astype(np.float32), g["xd"])
    # edge cases: all 9 levels, every k, zero super-blocks, zero sub-blocks in non-zero blocks, fp16 D extremes
    assert sorted(set(g["q"][0].tolist())) == CODES.tolist() and sorted(set(g["k"][0].tolist())) == list(range(1, 9))
    zero_sb = g["D"] == 0
    assert zero_sb.sum() >= 2 and (g["raw"].reshape(ROWS, 2, 112)[zero_sb][:, 104:] == 0).all()
    sub0 = (g["q"].reshape(ROWS, 32, 16) == 0).all(-1) & ~np.repeat(zero_sb, 16, axis=1)
    assert sub0.sum() >= 2
    assert {2.0**-24, 2.0**-14, 2.0**-20, 65504.0} <= set(g["D"].reshape(-1).tolist())
    # the integer identity the int8 kernels use, per 16-sub-block: sum q a = 3 sum u1 a + 2 sum u2 a - 5 sum a
    t1, t2, _, _ = k.unpack(g["raw"], N)
    a = g["xq"].astype(np.int32).reshape(1, -1, 16)
    u1 = (t1.astype(np.int32) + 1).reshape(ROWS, -1, 16)
    u2 = (t2.astype(np.int32) + 1).reshape(ROWS, -1, 16)
    assert np.array_equal(((3 * u1 + 2 * u2) * a).sum(-1) - 5 * a.sum(-1), g["sumi"])
    dot = (g["d"].astype(np.float64) * np.repeat(g["xd"].astype(np.float64), 2)[None] * g["sumi"]).sum(-1)
    assert np.array_equal(dot.astype(np.float32), g["dot_ref"])


def test_grid_r15s16_student_exports_ktq3_0_gguf(setup):  # noqa: F811  (the test_qad_cpu tiny-teacher fixture)
    """--grid-table r15s16 train -> --ternary-type KTQ3_0 GGUF: type 151 (provisional), verified, bytes = the serve.

    The GGUF's KTQ3_0 bytes are Latent.grid_payloads() (the codes / D / k of the grid serve itself), and those decode
    (numpy reference) and unfold to exactly Latent.served(). Exporting KTQ3_0 without --grid-table r15s16, or with
    --grid-table r15 (the retired 54 B block), is refused.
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
    run, out = WORK / "run_tied_ktq3v2", WORK / "tied_ktq3_0_v2.gguf"
    for p in (run, out):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    _run("omk_qad.train", *TRAIN, "--model", str(model), "--layout", str(tl), "--cache", str(setup["cache_tied"]),
         "--out", str(run), "--steps", "2", "--eval-every", "2", "--save-every", "2", "--lr", "6e-5", "--loss", "kl",
         "--grid-table", "r15s16")
    final = run / "stage1" / "final.pt"
    exp = ("omk_qad.train", "--phase", "export", "--model", str(model), "--layout", str(tl), "--device", "cpu",
           "--load", str(final), "--gguf", str(out), "--latent-dtype", "fp16", "--latent-min", "65536",
           "--ternary-type", "KTQ3_0")
    with pytest.raises(AssertionError, match="grid-table r15s16"):
        _run(*exp)  # KTQ3_0 holds the r15s16 grid: refused without it
    with pytest.raises(AssertionError, match="retired"):
        _run(*exp, "--grid-table", "r15")  # the r15 54 B block is retired: no GGUF for an r15 student
    assert not out.exists()
    _run(*exp, "--grid-table", "r15s16")
    rep = json.loads(out.with_suffix(".export.json").read_text())
    assert rep["verify_failures"] == [] and rep["type_mismatches"] == [] and rep["type_counts"]["KTQ3_0"] > 0
    assert "PTQ1_0" not in rep["type_counts"]
    reader = gguf.GGUFReader(out)
    ktq = {t.name: t for t in reader.tensors if t.tensor_type == k.TYPE_ID_TBD}
    assert ktq and all(t.tensor_type.name == "KTQ3_0" for t in ktq.values())
    assert all(t.n_bytes == t.n_elements // 256 * 112 for t in ktq.values())
    assert "prism.hadamard.weight_names" in reader.fields

    a = _args(model, latent_dtype="fp16", loss="kl", imatrix=str(setup["cache_tied"] / "imatrix.pt"),
              grid_table="r15s16", phase="train")
    student, lats, _, _, _ = T.build_student(a, torch.load(tl, weights_only=False))
    T.load_state(str(final), lats, student, None, weights_only=True)
    from omk_qad.gguf_merge import PAIRS

    covered = set()

    def file_raw(name: str, nbytes: int) -> np.ndarray:
        """The file bytes of split tensor ``name``: itself, or its half of the merged pair.

        KTQ3_0 exports merge (bm-926 2026-12-22): merged = [first | second], byte concatenation.
        """
        if name in ktq:
            covered.add(name)
            return np.asarray(ktq[name].data).reshape(-1)
        p = name.split(".")
        for a, b, m in PAIRS:
            if p[2] in (a, b) and f"blk.{p[1]}.{m}.weight" in ktq:
                merged = f"blk.{p[1]}.{m}.weight"
                covered.add(merged)
                full = np.asarray(ktq[merged].data).reshape(-1)
                return full[:nbytes] if p[2] == a else full[len(full) - nbytes:]
        raise AssertionError(f"{name}: neither split nor merged in the GGUF")

    for lat in lats.values():
        if lat.basis is None:
            continue
        pays = lat.grid_payloads()
        served = lat.served(torch.float32).reshape(lat.rows, lat.cols).cpu()
        for seg in lat.segments:
            raw = np.concatenate([p.numpy() for p in pays[seg.gguf]])
            assert np.array_equal(raw.reshape(-1), file_raw(seg.gguf, raw.size)), seg.gguf
            vals = torch.from_numpy(k.decode(raw, lat.cols))
            a0 = 0
            for rows, n, _ in seg.chunks:
                assert torch.equal(lat._to_model(vals[a0 : a0 + n]), served[rows]), seg.gguf
                a0 += n
    assert covered == set(ktq)  # every KTQ3_0 tensor of the file (split or merged) was checked against the serve
