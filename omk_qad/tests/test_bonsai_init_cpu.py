# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: D103
"""bm-905 Bonsai-2 init: PrismML sign table (read / layout / install), census, seeding latents from a ternary GGUF.

A tiny synthetic PrismML file (random sign table, block 256, one PQ2_0 + one PTQ1_0 tensor, the second with a row
permutation and a column order of its own) stands in for Ternary-Bonsai-2: the checks are structural, not numerical.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from omk_qad import ternary
from omk_qad.ternary import TYPES, decode, pack, ternarize

LLAMA_CPP = Path(os.environ.get("OMK_LLAMA_CPP", "/opt/llama.cpp"))
BLOCK = 256
SHAPES = {"blk.0.attn_q.weight": ("PQ2_0", 8, 512), "blk.0.ffn_down.weight": ("PTQ1_0", 6, 768)}


@pytest.fixture(autouse=True)
def _seeded_after():
    yield
    ternary.set_sign_table(None)  # never leak an installed table into another test


def _gguf():
    from omk_qad.gguf_export import _import_llama_cpp

    try:
        gguf = _import_llama_cpp(LLAMA_CPP)[0]
    except Exception as e:
        pytest.skip(f"no llama.cpp gguf-py at {LLAMA_CPP}: {e}")
    ternary.register_gguf_types(gguf)
    return gguf


def _table(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {w: (torch.randint(0, 2, (w,), generator=g) * 2 - 1).float() for w in (512, 768)}


def _encodings(seed=0):
    """Name -> (fmt, trits [rows, n], d): top:86 of random rows, one group forced to 90 tied nonzeros."""
    g = torch.Generator().manual_seed(seed + 1)
    out = {}
    for name, (fmt, rows, n) in SHAPES.items():
        x = torch.randn(rows, n, generator=g)
        x[0, :90] = 0.5 * torch.sign(x[0, :90])  # 90 equal magnitudes in group 0: ties kept -> 90 nonzeros
        x[0, 90:128] = 0.01
        tr, d = ternarize(x, "top:86")
        out[name] = (fmt, tr, d)
    return out


def _write(path: Path, table, enc, extra_f32=("blk.0.attn_norm.weight",)):
    gguf = _gguf()
    w = gguf.GGUFWriter(path, "qwen35")
    w.add_uint32("prism.hadamard.block_size", BLOCK)
    w.add_array("prism.hadamard.sign_widths", sorted(table))
    w.add_array("prism.hadamard.sign_values", [int(v) for k in sorted(table) for v in table[k].tolist()])
    for name, (fmt, tr, d) in enc.items():
        w.add_tensor(name, pack(fmt, tr, d).numpy(), raw_dtype=gguf.GGMLQuantizationType(TYPES[fmt]))
    for name in extra_f32:
        w.add_tensor(name, np.ones(512, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _layout(perm_rows, perm_cols):
    """Targets as omk_qad.layout writes them (shape = [rows, cols]); one non-ternary target the file lacks."""
    tg = {}
    for name, (fmt, rows, n) in SHAPES.items():
        p = f"src.{name}"
        ffn = name.endswith("ffn_down.weight")
        tg[name] = {"shape": [rows, n], "type": "PQ2_0", "src": p, "cls": "mlp",
                    "rows": perm_rows if ffn else torch.arange(rows), "colperm": perm_cols if ffn else None,
                    "mapping": "direct"}
    tg["blk.0.attn_norm.weight"] = {"shape": [512], "type": "F32", "src": None, "rows": None, "colperm": None,
                                    "mapping": "unsupported: norm"}
    tg["token_embd.weight"] = {"shape": [16, 512], "type": "Q8_0", "src": "emb", "rows": torch.arange(16),
                               "colperm": None, "mapping": "direct"}
    params = {f"src.{n}": [r, c] for n, (_, r, c) in SHAPES.items()} | {"emb": [16, 512]}
    return {"hadamard_block": BLOCK, "params": params, "targets": tg}


def _latents(layout):
    from omk_qad.fakequant import Control, Latent, Segment

    ctl = Control(hadamard_block=BLOCK)
    out = {}
    for name in SHAPES:
        t = layout["targets"][name]
        r, c = t["shape"]
        cp = t["colperm"]
        seg = Segment(gguf=name, qtype="PQ2_0", rows=t["rows"], colperm=cp,
                      inv=None if cp is None else torch.argsort(cp), n_rows=r)
        out[t["src"]] = Latent(t["src"], nn.Parameter(torch.randn(r, c)), [seg], ctl, None, torch.float16)
    return out


def test_sign_table_roundtrip_is_ternary_gate_unfold(tmp_path):
    from omk_qad import ternary_gate

    table, enc = _table(), _encodings()
    f = _write(tmp_path / "prism.gguf", table, enc)
    block, got = ternary.read_prism_signs(f)
    assert block == BLOCK and sorted(got) == sorted(table)
    assert all(torch.equal(got[w], table[w]) for w in table)
    seeded = ternary.seeded_signs(512).clone()
    tag = ternary.set_sign_table(got)
    assert tag == ternary.sign_basis_tag() == ternary.table_tag(table) and tag.startswith("prism:")
    assert torch.equal(ternary.seeded_signs(768), table[768])
    with pytest.raises(KeyError):
        ternary.seeded_signs(1024)
    dst = tmp_path / "unfolded.gguf"
    ternary_gate.build("unfold", f, dst, LLAMA_CPP)
    reader = _gguf().GGUFReader(dst)
    data = {t.name: np.asarray(t.data) for t in reader.tensors}
    for name, (_, tr, d) in enc.items():
        ours = ternary.HadamardBasis(tr.shape[1], block=block).unfold(decode(tr, d))
        assert torch.equal(ours, torch.from_numpy(data[name].reshape(ours.shape).copy())), name
    ternary.set_sign_table(None)
    assert ternary.sign_basis_tag() == "seeded" and torch.equal(ternary.seeded_signs(512), seeded)


def test_layout_persists_and_installs_the_table(tmp_path):
    from omk_qad.train import check_folded_basis

    table = _table()
    f = _write(tmp_path / "prism.gguf", table, _encodings())
    lay = ternary.attach_prism_signs(_layout(torch.arange(6), None), f)
    torch.save(lay, tmp_path / "layout.pt")
    back = torch.load(tmp_path / "layout.pt", weights_only=False)
    tag = ternary.install_layout_signs(back)
    assert tag == back["hadamard_signs"]["tag"] == ternary.table_tag(table)
    assert torch.equal(ternary.HadamardBasis(512, block=BLOCK).signs, table[512])
    with pytest.raises(SystemExit, match="basis 'seeded'"):
        check_folded_basis({"basis": "seeded"}, "imatrix.folded.pt")
    check_folded_basis({"basis": tag}, "imatrix.folded.pt")
    bad = dict(back, hadamard_block=512)
    with pytest.raises(SystemExit, match="block"):
        ternary.install_layout_signs(bad)
    with pytest.raises(SystemExit, match="prism block"):
        ternary.attach_prism_signs(dict(_layout(torch.arange(6), None), hadamard_block=512), f)
    wide = _layout(torch.arange(6), None)
    wide["params"]["src.blk.0.attn_q.weight"] = [8, 1024]
    with pytest.raises(SystemExit, match="no signs for folded widths"):
        ternary.attach_prism_signs(wide, f)
    assert ternary.install_layout_signs({"hadamard_block": BLOCK}) == "seeded"


def test_seeding_reproduces_the_file_trits_and_scale(tmp_path):
    from omk_qad.train import seed_from_ternary_gguf

    table, enc = _table(), _encodings()
    f = _write(tmp_path / "prism.gguf", table, enc)
    g = torch.Generator().manual_seed(7)
    perm_rows, perm_cols = torch.randperm(6, generator=g), torch.randperm(768, generator=g)
    lay = ternary.attach_prism_signs(_layout(perm_rows, perm_cols), f)
    ternary.install_layout_signs(lay)
    lat = _latents(lay)
    log = []
    what = seed_from_ternary_gguf(str(f), lat, log.append, lay, "top:86")
    assert any(m.startswith("SEED_CENSUS") for m in log) and "SEED_TERNARY_GGUF" in log[-1]
    for name, (_, tr, d) in enc.items():
        t = lay["targets"][name]
        lt = lat[t["src"]]
        y = decode(tr, d)
        view = lt.param.data.view(lt.rows, lt.cols).float()
        assert torch.equal(view[t["rows"]], y), name  # the folded latent IS trits x d, bit for bit
        served = lt.model_weight().reshape(lt.rows, lt.cols)[t["rows"]]  # model basis, model column order
        ref = ternary.HadamardBasis(lt.cols, block=BLOCK).unfold(y)  # what the runtime serves (GGUF column order)
        if t["colperm"] is not None:
            served = served[:, t["colperm"]]
        assert torch.allclose(served, ref, atol=1e-6), name
    groups = sum(tr.numel() // 128 for _, tr, _ in enc.values())
    assert f"0/{groups} groups change" in what  # top:86 with ties kept reproduces its own encoding
    assert "2 groups (" in what  # the two forced 90-nonzero groups


def test_census_mismatch_is_refused(tmp_path):
    from omk_qad.train import seed_from_ternary_gguf, ternary_census

    table, enc = _table(), _encodings()
    f = _write(tmp_path / "prism.gguf", table, enc)
    index, _ = ternary.gguf_tensor_index(f)
    good = _layout(torch.arange(6), None)
    rep = ternary_census(index, good)
    assert rep["ternary"] == 2 and rep["layout_only"] == 1 and rep["file_ternary_types"] == {"PQ2_0": 1, "PTQ1_0": 1}
    shape = _layout(torch.arange(6), None)
    shape["targets"]["blk.0.attn_q.weight"]["shape"] = [8, 256]
    with pytest.raises(SystemExit, match="shape differences"):
        ternary_census(index, shape)
    notern = _layout(torch.arange(6), None)
    notern["targets"]["blk.0.ffn_down.weight"]["type"] = "Q4_K"
    with pytest.raises(SystemExit, match="does not make ternary"):
        ternary_census(index, notern)
    missing = _layout(torch.arange(6), None)
    missing["targets"]["token_embd.weight"]["type"] = "PQ2_0"
    with pytest.raises(SystemExit, match="missing from the file"):
        ternary_census(index, missing)
    emb = dict(index, **{"token_embd.weight": {"type": TYPES["PQ2_0"], "shape": [512, 16], "offset": 0}})
    rep = ternary_census(emb, good)  # Bonsai-2 ships the embedding ternary; the layout keeps it a K-quant: reported
    assert rep["file_ternary_kept_nonternary"] == {"token_embd.weight": "Q8_0"} and rep["layout_only"] == 0
    with pytest.raises(SystemExit, match="does not make ternary"):
        ternary_census(emb, good, keep_nonternary=())
    lay = ternary.attach_prism_signs(_layout(torch.arange(6), None), f)
    with pytest.raises(SystemExit, match="no hadamard_signs"):
        seed_from_ternary_gguf(str(f), {}, print, _layout(torch.arange(6), None))
    ternary.set_sign_table(None)  # the layout carries the table but it was never installed
    with pytest.raises(SystemExit, match="installed seeded"):
        seed_from_ternary_gguf(str(f), {}, print, lay)


class _KV:
    """Records what qad_export._prism_kv writes."""

    def __init__(self):
        self.kv = {}

    def __getattr__(self, name):
        if not name.startswith("add_"):
            raise AttributeError(name)
        return lambda key, value: self.kv.__setitem__(key, value)


def test_embedding_arm_seeds_bonsai_embedding_and_writes_its_convention(tmp_path):
    """Arm E-bonsai: token_embd ternary in the layout too.

    No census difference, seeded bit for bit, and the export's prism.hadamard KV puts it where PrismML does
    (inverse_weight_names, version 1, untied).
    """
    from omk_qad.fakequant import Control, Latent, Segment
    from omk_qad.qad_export import _prism_kv
    from omk_qad.train import seed_from_ternary_gguf, ternary_census

    table, enc = _table(), _encodings()
    g = torch.Generator().manual_seed(3)
    etr, ed = ternarize(torch.randn(16, 512, generator=g), "top:86")
    enc_e = dict(enc, **{"token_embd.weight": ("PQ2_0", etr, ed)})
    f = _write(tmp_path / "prism_embd.gguf", table, enc_e)
    base = _layout(torch.arange(6), None)
    index, _ = ternary.gguf_tensor_index(f)
    rep_v6 = ternary_census(index, base)  # arm E-v6: the embedding difference is reported
    assert rep_v6["file_ternary_kept_nonternary"] == {"token_embd.weight": "Q8_0"}
    lay = _layout(torch.arange(6), None)
    lay["targets"]["token_embd.weight"].update(type="PQ2_0", cls="embedding")
    lay = ternary.attach_prism_signs(lay, f)
    rep = ternary_census(index, lay)
    assert rep["file_ternary_kept_nonternary"] == {} and rep["ternary"] == 3 and rep["layout_only"] == 0
    ternary.install_layout_signs(lay)
    lat = _latents(lay)
    seg = Segment(gguf="token_embd.weight", qtype="PQ2_0", rows=torch.arange(16), colperm=None, inv=None, n_rows=16)
    lat["emb"] = Latent("emb", nn.Parameter(torch.randn(16, 512)), [seg], Control(hadamard_block=BLOCK), None,
                        torch.float16)
    what = seed_from_ternary_gguf(str(f), lat, lambda m: None, lay, "top:86")
    assert torch.equal(lat["emb"].param.data.float(), decode(etr, ed)) and "3 ternary latents" in what
    tg = dict(lay["targets"], **{"output.weight": {"shape": [16, 512], "type": "PQ2_0"}})
    w = _KV()
    kv = _prism_kv(w, tg, BLOCK)
    assert kv["version"] == 1 and kv["tied_output"] is False
    assert w.kv["prism.hadamard.inverse_weight_names"] == ["token_embd.weight"]
    assert "token_embd.weight" not in w.kv["prism.hadamard.weight_names"]
    assert w.kv["prism.hadamard.sign_widths"] == [512, 768]
    assert w.kv["prism.hadamard.sign_values"][:512] == [int(v) for v in table[512].tolist()]  # the installed table
