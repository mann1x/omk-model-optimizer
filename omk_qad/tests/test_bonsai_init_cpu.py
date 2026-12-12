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


def _write(path: Path, table, enc, extra_f32=("blk.0.attn_norm.weight",), gdn=None, extra_kv=None):
    """A PrismML-style file: the full prism.hadamard KV set (``gdn`` = (n_v, n_k) adds gdn_v_grouped + geometry)."""
    gguf = _gguf()
    w = gguf.GGUFWriter(path, "qwen35")
    w.add_uint32("prism.hadamard.version", 1)
    w.add_uint32("prism.hadamard.block_size", BLOCK)
    w.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
    w.add_string("prism.hadamard.axis", "input-last-dimension")
    w.add_string("prism.hadamard.sign_mode", "explicit")
    w.add_array("prism.hadamard.weight_names", sorted(n for n in enc if n != "token_embd.weight"))
    if "token_embd.weight" in enc:
        w.add_array("prism.hadamard.inverse_weight_names", ["token_embd.weight"])
    w.add_array("prism.hadamard.sign_widths", sorted(table))
    w.add_array("prism.hadamard.sign_values", [int(v) for k in sorted(table) for v in table[k].tolist()])
    if gdn is not None:
        w.add_bool("prism.hadamard.gdn_v_grouped", True)
        w.add_uint32("qwen35.ssm.time_step_rank", gdn[0])
        w.add_uint32("qwen35.ssm.group_count", gdn[1])
    for k, v in (extra_kv or {}).items():
        w.add_bool(k, v)
    for name, (fmt, tr, d) in enc.items():
        w.add_tensor(name, pack(fmt, tr, d).numpy(), raw_dtype=gguf.GGMLQuantizationType(TYPES[fmt]))
    for name in extra_f32:
        w.add_tensor(name, np.ones((16, 512) if name == "output.weight" else 512, dtype=np.float32))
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
    f = _write(tmp_path / "prism_embd.gguf", table, enc_e, extra_f32=("blk.0.attn_norm.weight", "output.weight"))
    base = _layout(torch.arange(6), None)
    index, _ = ternary.gguf_tensor_index(f)
    base["targets"]["output.weight"] = {"shape": [16, 512], "type": "F32", "src": None, "rows": None, "colperm": None,
                                        "mapping": "unsupported: test"}
    rep_v6 = ternary_census(index, base)  # arm E-v6: the embedding difference is reported
    assert rep_v6["file_ternary_kept_nonternary"] == {"token_embd.weight": "Q8_0"}
    lay = _layout(torch.arange(6), None)
    lay["targets"]["token_embd.weight"].update(type="PQ2_0", cls="embedding")
    lay["targets"]["output.weight"] = {"shape": [16, 512], "type": "F32", "src": None, "rows": None, "colperm": None,
                                       "mapping": "unsupported: test"}  # untied (as Qwen3.8-27B), F32 here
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


def _gdn_setup(tmp_path, cp):
    """One GDN ssm_out [8, 768] (n_v 6, n_k 2 -> hd 128, rep 3) in a gdn_v_grouped PrismML file + its layout."""
    table = _table()
    g = torch.Generator().manual_seed(11)
    tr, d = ternarize(torch.randn(8, 768, generator=g), "top:86")
    name = "blk.0.ssm_out.weight"
    f = _write(tmp_path / "prism_gdn.gguf", table, {name: ("PQ2_0", tr, d)}, gdn=(6, 2))
    lay = {"hadamard_block": BLOCK, "params": {"src.ssm": [8, 768]}, "by_param": {"src.ssm": [name]},
           "targets": {name: {"shape": [8, 768], "type": "PQ2_0", "src": "src.ssm", "cls": "linear_attn",
                              "rows": torch.arange(8), "colperm": cp, "mapping": "direct"},
                       "blk.0.attn_norm.weight": {"shape": [512], "type": "F32", "src": None, "rows": None,
                                                  "colperm": None, "mapping": "unsupported: norm"}}}
    return f, lay, table, tr, d, name


def _runtime_grouped(x_gguf, n_v, n_k):
    """The c14r10 activation permute, written as the ggml ops: [hd, nk, rep] -> permute(0, 2, 1, 3) -> [hd, rep, nk]."""
    hd = x_gguf.shape[-1] // n_v
    return x_gguf.reshape(-1, n_v // n_k, n_k, hd).transpose(1, 2).reshape(x_gguf.shape)


def test_gdn_grouped_ssm_out_student_is_the_runtime_weight(tmp_path):
    """gdn_v_grouped: the seeded student's HF weight == dequant + unfold + the runtime permute; HF forward matches."""
    from omk_qad.fakequant import Control, Latent, build_segments
    from omk_qad.imatrix import folded_candidates
    from omk_qad.train import seed_from_ternary_gguf

    cp = torch.randperm(768, generator=torch.Generator().manual_seed(5))  # HF -> GGUF column order (V-head reorder)
    f, lay, table, tr, d, name = _gdn_setup(tmp_path, cp)
    lay = ternary.attach_prism_signs(lay, f)
    hs = lay["hadamard_signs"]
    assert hs["gdn_v_grouped"] and (hs["ssm_dt_rank"], hs["ssm_n_group"]) == (6, 2)
    ternary.install_layout_signs(lay)
    src = ternary.gdn_grouped_src(768, 6, 2)
    x = torch.randn(3, 768)
    assert torch.equal(_runtime_grouped(x, 6, 2), x[:, src])  # the index formula IS the ggml permute
    want = cp[src]
    assert torch.equal(ternary.fold_colperm(lay, name), want)
    assert torch.equal(folded_candidates(lay)[0]["src.ssm"], want)  # the folded imatrix statistic uses it too
    segs = build_segments(lay, "src.ssm")
    lat = {"src.ssm": Latent("src.ssm", nn.Parameter(torch.randn(8, 768)), segs, Control(hadamard_block=BLOCK), None,
                             torch.float16)}
    assert torch.equal(lat["src.ssm"].colperm, want)
    seed_from_ternary_gguf(str(f), lat, lambda m: None, lay, "top:86")
    w_hf = lat["src.ssm"].model_weight().reshape(8, 768)
    wf = decode(tr, d)
    x_hf = torch.randn(4, 768, dtype=torch.float64).float()
    x_gguf = x_hf[:, cp]  # what the runtime's activation holds (llama.cpp column order)
    y_rt = ternary.fwht(_runtime_grouped(x_gguf, 6, 2) * table[768], BLOCK) @ wf.T
    assert torch.allclose(x_hf @ w_hf.T, y_rt, atol=1e-4), (x_hf @ w_hf.T - y_rt).abs().max()
    eff = torch.zeros(8, 768)
    eff[:, cp[src]] = ternary.HadamardBasis(768, block=BLOCK).unfold(wf)  # runtime effective weight in HF order
    assert torch.allclose(w_hf, eff, atol=1e-6)
    ternary.set_sign_table(None)
    ternary.install_layout_signs(lay)
    lay_flat = dict(lay, hadamard_signs=dict(hs, gdn_v_grouped=False))  # without the flag: scrambled, as bm-905 found
    lat2 = {"src.ssm": Latent("src.ssm", nn.Parameter(torch.randn(8, 768)), build_segments(lay_flat, "src.ssm"),
                              Control(hadamard_block=BLOCK), None, torch.float16)}
    lat2["src.ssm"].param.data.copy_(lat["src.ssm"].param.data)
    assert not torch.allclose(x_hf @ lat2["src.ssm"].model_weight().reshape(8, 768).T, y_rt, atol=1e-2)


def test_gdn_export_only_fold_and_prism_kv(tmp_path):
    """Export: an export-only fold of a gdn ssm_out reproduces the file's trits; _prism_kv writes gdn_v_grouped."""
    from omk_qad.fakequant import Codec
    from omk_qad.qad_export import _prism_kv, _ternary_tensor

    cp = torch.randperm(768, generator=torch.Generator().manual_seed(5))
    f, lay, table, tr, d, name = _gdn_setup(tmp_path, cp)
    lay = ternary.attach_prism_signs(lay, f)
    ternary.install_layout_signs(lay)
    src = ternary.gdn_grouped_src(768, 6, 2)
    w_gguf = torch.zeros(8, 768)
    w_gguf[:, src] = ternary.HadamardBasis(768, block=BLOCK).unfold(decode(tr, d))  # the runtime weight, GGUF order
    try:
        codec = Codec(LLAMA_CPP)
    except Exception as e:
        pytest.skip(f"no codec: {e}")
    raw, _ = _ternary_tensor(name, lay["targets"][name], w_gguf, "export-only", {}, codec, lay, None)
    t2, d2 = ternary.unpack("PQ2_0", torch.as_tensor(raw).reshape(8, -1), 768)
    assert torch.equal(t2, tr) and torch.equal(d2, d)
    w = _KV()
    assert _prism_kv(w, lay["targets"], BLOCK, gdn_v_grouped=True)["gdn_v_grouped"]
    assert w.kv["prism.hadamard.gdn_v_grouped"] is True
    w = _KV()
    _prism_kv(w, lay["targets"], BLOCK)
    assert "prism.hadamard.gdn_v_grouped" not in w.kv


def test_prism_kv_census_refuses_unhandled_keys_and_a_missing_gdn_flag(tmp_path):
    from omk_qad.train import prism_kv_census

    cp = torch.randperm(768, generator=torch.Generator().manual_seed(5))
    f, lay, table, tr, d, name = _gdn_setup(tmp_path, cp)
    good = ternary.attach_prism_signs(lay, f)
    kv = ternary.gguf_kv(f, prefix="prism.hadamard.")
    rep = prism_kv_census(kv, good)
    assert rep["gdn_v_grouped"] and "gdn_v_grouped" in rep["keys"]
    no_flag = dict(good, hadamard_signs=dict(good["hadamard_signs"], gdn_v_grouped=False))  # e.g. a pre-fix layout
    with pytest.raises(SystemExit, match="gdn_v_grouped file True != layout False"):
        prism_kv_census(kv, no_flag)
    with pytest.raises(SystemExit, match=r"unhandled prism\.hadamard keys"):
        prism_kv_census(dict(kv, **{"prism.hadamard.some_future_flag": True}), good)
    with pytest.raises(SystemExit, match="axis"):
        prism_kv_census(dict(kv, **{"prism.hadamard.axis": "output-first"}), good)
    old = dict(lay)  # a layout attached before this fix: no gdn flag stored at all
    old["hadamard_signs"] = {k: v for k, v in good["hadamard_signs"].items() if k != "gdn_v_grouped"}
    with pytest.raises(SystemExit, match="gdn_v_grouped"):
        prism_kv_census(kv, old)


def _hf_dir(path: Path, tensors: dict) -> Path:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path / "model.safetensors"))
    return path


def _delta_case(tmp_path, seed=21):
    """Bonsai file + layout (ffn_down with row/col perms) + v6 / base HF dirs whose difference is a known delta."""
    table, enc = _table(), _encodings()
    f = _write(tmp_path / "prism.gguf", table, enc)
    g = torch.Generator().manual_seed(seed)
    perm_rows, perm_cols = torch.randperm(6, generator=g), torch.randperm(768, generator=g)
    lay = ternary.attach_prism_signs(_layout(perm_rows, perm_cols), f)
    ternary.install_layout_signs(lay)
    v6 = {f"src.{n}": 0.05 * torch.randn(r, c, generator=g) for n, (_, r, c) in SHAPES.items()}
    delta = {k: 0.01 * torch.randn(v.shape, generator=g) for k, v in v6.items()}
    dv6 = _hf_dir(tmp_path / "v6", v6)
    dbase = _hf_dir(tmp_path / "base", {k: v6[k] - delta[k] for k in v6})
    return f, lay, table, enc, v6, delta, dv6, dbase


def _v6_latents(lay, v6):
    from omk_qad.fakequant import Control, Latent, build_segments

    lay = dict(lay, by_param={t["src"]: [n] for n, t in lay["targets"].items() if t["type"] == "PQ2_0"})
    return {p: Latent(p, nn.Parameter(v6[p].clone()), build_segments(lay, p), Control(hadamard_block=BLOCK), None,
                      torch.float16) for p in v6}


def test_delta_seed_is_bonsai_plus_alpha_folded_delta(tmp_path):
    """Alpha 0 == the plain seed bit for bit; alpha 0.5 == fp16(trits x d + 0.5 fold(delta[:, fold order]))."""
    from omk_qad.train import seed_from_ternary_gguf

    f, lay, table, enc, v6, delta, dv6, dbase = _delta_case(tmp_path)
    plain = _v6_latents(lay, v6)
    seed_from_ternary_gguf(str(f), plain, lambda m: None, lay)
    zero = _v6_latents(lay, v6)
    seed_from_ternary_gguf(str(f), zero, lambda m: None, lay, delta_model=str(dv6), delta_base=str(dbase),
                           delta_alpha=0.0)
    assert all(torch.equal(plain[p].param.data, zero[p].param.data) for p in plain)
    half = _v6_latents(lay, v6)
    log = []
    seed_from_ternary_gguf(str(f), half, log.append, lay, delta_model=str(dv6), delta_base=str(dbase),
                           delta_alpha=0.5)
    assert any("SEED_DELTA alpha 0.5" in m for m in log) and "DELTA alpha 0.5" in log[-1]
    for name, (_, tr, d) in enc.items():
        t = lay["targets"][name]
        p = t["src"]
        cp = ternary.fold_colperm(lay, name)
        exact = v6[p] - (v6[p] - delta[p])  # what the checkpoints hold (fp32 v6 - base, not the drawn delta)
        dd = exact if cp is None else exact[:, cp]
        ref = ternary.HadamardBasis(dd.shape[1], signs=table[dd.shape[1]], block=BLOCK).fold(dd)  # independent basis
        want = torch.zeros_like(ref)
        want[t["rows"]] = decode(tr, d)
        want = (want + 0.5 * ref).half()
        assert torch.equal(half[p].param.data.view(want.shape), want), name


def test_delta_seeded_student_forward_is_bonsai_unfold_plus_alpha_delta(tmp_path):
    """Ternarization off: the HF-side weight == Bonsai's dequant+unfold (HF order) + alpha * (W_v6 - W_base)."""
    from omk_qad.train import seed_from_ternary_gguf

    f, lay, table, enc, v6, delta, dv6, dbase = _delta_case(tmp_path)
    lat = _v6_latents(lay, v6)
    seed_from_ternary_gguf(str(f), lat, lambda m: None, lay, delta_model=str(dv6), delta_base=str(dbase),
                           delta_alpha=1.0)
    for name, (_, tr, d) in enc.items():
        t = lay["targets"][name]
        p = t["src"]
        n = tr.shape[1]
        u = ternary.HadamardBasis(n, signs=table[n], block=BLOCK).unfold(decode(tr, d))  # GGUF rows, folded col order
        bon = torch.zeros(v6[p].shape)
        cp = ternary.fold_colperm(lay, name)
        cols = cp if cp is not None else torch.arange(n)
        bon[t["rows"][:, None], cols[None, :]] = u  # back to HF rows / columns
        w = lat[p].model_weight().reshape(v6[p].shape)
        assert torch.allclose(w, bon + delta[p], atol=2e-3), (name, (w - bon - delta[p]).abs().max())
        x = torch.randn(3, n, generator=torch.Generator().manual_seed(1))
        err = (w - bon - delta[p]).abs().max()  # fp16 latent rounding; the forward error is bounded by it
        assert torch.allclose(x @ w.T, x @ (bon + delta[p]).T, atol=float(err * x.abs().sum(1).max()) + 1e-5)


def test_delta_stats_tool_streams_the_same_numbers(tmp_path):
    from omk_qad.delta_seed import delta_stats

    f, lay, table, enc, v6, delta, dv6, dbase = _delta_case(tmp_path)
    torch.save(lay, tmp_path / "layout.pt")
    res = delta_stats(dv6, dbase, tmp_path / "layout.pt", f, (0.0, 0.5, 1.0), log=lambda m: None)
    num = sum(float(v.square().sum()) for v in delta.values())
    rel = (num / sum(float(v.square().sum()) for v in v6.values())) ** 0.5
    assert abs(res["total"]["rel_delta"] - rel) < 1e-5
    assert res["total"]["changed_a0.0"] == 0.0  # alpha 0 = the file's own encoding
    assert 0 < res["total"]["changed_a0.5"] <= res["total"]["changed_a1.0"] <= 1


def test_delta_seed_on_a_gdn_ssm_out_matches_the_runtime_plus_delta(tmp_path):
    """gdn_v_grouped ssm_out: HF forward of the delta-seeded latent == runtime forward of Bonsai + alpha * delta."""
    from omk_qad.fakequant import Control, Latent, build_segments
    from omk_qad.train import seed_from_ternary_gguf

    cp = torch.randperm(768, generator=torch.Generator().manual_seed(5))
    f, lay, table, tr, d, name = _gdn_setup(tmp_path, cp)
    lay = ternary.attach_prism_signs(lay, f)
    ternary.install_layout_signs(lay)
    g = torch.Generator().manual_seed(9)
    v6 = 0.05 * torch.randn(8, 768, generator=g)
    base = v6 - 0.01 * torch.randn(8, 768, generator=g)
    dv6, dbase = _hf_dir(tmp_path / "v6", {"src.ssm": v6}), _hf_dir(tmp_path / "base", {"src.ssm": base})
    lat = {"src.ssm": Latent("src.ssm", nn.Parameter(v6.clone()), build_segments(lay, "src.ssm"),
                             Control(hadamard_block=BLOCK), None, torch.float16)}
    seed_from_ternary_gguf(str(f), lat, lambda m: None, lay, delta_model=str(dv6), delta_base=str(dbase),
                           delta_alpha=0.5)
    x_hf = torch.randn(4, 768, generator=torch.Generator().manual_seed(2))
    y_rt = ternary.fwht(_runtime_grouped(x_hf[:, cp], 6, 2) * table[768], BLOCK) @ decode(tr, d).T
    w = lat["src.ssm"].model_weight().reshape(8, 768)
    y = x_hf @ w.T
    want = y_rt + 0.5 * x_hf @ (v6 - base).T
    tol = 4e-3 * float(x_hf.abs().sum(1).max())  # fp16 latent (|values| ~1: ulp 1e-3) folded back: well inside
    assert torch.allclose(y, want, atol=tol), (y - want).abs().max()
    assert (y - want).abs().max() < 0.05 * want.abs().max()


def _fp_case(tmp_path):
    """A PrismML-like file with the non-ternary kinds of Bonsai-2 (F32 norms / ssm_*, BF16 small_proj) + layout."""
    gguf = _gguf()
    g = torch.Generator().manual_seed(31)
    perm6 = torch.randperm(6, generator=g)
    vals = {"blk.0.attn_norm.weight": 1 + 0.3 * torch.rand(512, generator=g),  # stored +1 (HF w ~ 0.0-0.3)
            "output_norm.weight": 0.6 + torch.rand(512, generator=g),
            "blk.0.ssm_a": -torch.exp(torch.randn(6, generator=g)),
            "blk.0.ssm_dt.bias": torch.randn(6, generator=g),
            "blk.0.ssm_alpha.weight": torch.randn(6, 512, generator=g).bfloat16().float()}
    w = gguf.GGUFWriter(tmp_path / "prism_fp.gguf", "qwen35")
    for n, v in vals.items():
        if n.endswith("ssm_alpha.weight"):
            w.add_tensor(n, v.bfloat16().view(torch.uint16).numpy(), raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            w.add_tensor(n, v.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    un = {"src": None, "rows": None, "colperm": None, "mapping": "unsupported: transformed", "type": "F32"}
    lay = {"targets": {
        "blk.0.attn_norm.weight": dict(un, shape=[512]), "output_norm.weight": dict(un, shape=[512]),
        "blk.0.ssm_a": dict(un, shape=[6]),
        "blk.0.ssm_dt.bias": {"shape": [6], "type": "F32", "src": "model.layers.0.linear_attn.dt_bias",
                              "rows": torch.tensor([0]), "colperm": perm6, "mapping": "direct"},
        "blk.0.ssm_alpha.weight": {"shape": [6, 512], "type": "Q8_0", "cls": "small_proj",
                                   "src": "model.layers.0.linear_attn.in_proj_a.weight", "rows": perm6,
                                   "colperm": None, "mapping": "direct"}}}
    student = nn.Module()
    for n, shp in (("model.layers.0.input_layernorm.weight", (512,)), ("model.norm.weight", (512,)),
                   ("model.layers.0.linear_attn.A_log", (6,)), ("model.layers.0.linear_attn.dt_bias", (6,)),
                   ("model.layers.0.linear_attn.in_proj_a.weight", (6, 512))):
        mod = student
        parts = n.split(".")
        for q in parts[:-1]:
            if not hasattr(mod, q):
                mod.add_module(q, nn.Module())
            mod = getattr(mod, q)
        mod.register_parameter(parts[-1], nn.Parameter(torch.zeros(shp)))
    return tmp_path / "prism_fp.gguf", lay, vals, perm6, student


def _convert(student, perm6):
    """What the qwen35 converter writes from the student (the transforms measured on the v6 export)."""
    p = dict(student.named_parameters())
    return {"blk.0.attn_norm.weight": p["model.layers.0.input_layernorm.weight"].data + 1,
            "output_norm.weight": p["model.norm.weight"].data + 1,
            "blk.0.ssm_a": -torch.exp(p["model.layers.0.linear_attn.A_log"].data[perm6]),
            "blk.0.ssm_dt.bias": p["model.layers.0.linear_attn.dt_bias"].data[perm6],
            "blk.0.ssm_alpha.weight": p["model.layers.0.linear_attn.in_proj_a.weight"].data[perm6]}


def test_fp_seed_inverts_the_converter_so_the_export_writes_the_file_back(tmp_path):
    from omk_qad.train import seed_fp_from_ternary_gguf

    f, lay, vals, perm6, student = _fp_case(tmp_path)
    log = []
    seed_fp_from_ternary_gguf(str(f), student, {}, lay, log.append, exact=False)
    assert log[-1].startswith("SEED_FP_GGUF") and "5 non-ternary tensors" in log[-1]
    back = _convert(student, perm6)
    for n in ("blk.0.attn_norm.weight", "output_norm.weight", "blk.0.ssm_dt.bias", "blk.0.ssm_alpha.weight"):
        assert torch.equal(back[n], vals[n]), n  # bit for bit (norms in [0.5, 2]: y - 1 + 1 is exact)
    assert torch.allclose(back["blk.0.ssm_a"], vals["blk.0.ssm_a"], rtol=4e-7, atol=0)  # log/exp: <= ~2 ulp


def test_export_writes_unchanged_seeded_floats_bit_exact(tmp_path):
    """bm-905: an fp param still equal to its seed is exported as the file's exact values, never via -exp / +1.

    The converter's ``-exp(A_log)`` loses the last bit of ssm_a (the step-1350 export: 13 of 2304 values 1 ulp off);
    the export must write the file's bits. A trained (changed) param goes the normal way; a converter value that is
    not the file's up to round-off (a wrong seed mapping) stops the export.
    """
    from omk_qad.qad_export import _exact_float
    from omk_qad.train import exact_fp_sources, seed_fp_from_ternary_gguf

    f, lay, vals, perm6, student = _fp_case(tmp_path)
    cand = -torch.exp(torch.randn(4096, generator=torch.Generator().manual_seed(5)) * 2)
    vals["blk.0.ssm_a"] = cand[-torch.exp(torch.log(-cand)) != cand][:6]  # values whose log/exp round trip loses bits
    assert vals["blk.0.ssm_a"].numel() == 6
    from omk_qad.delta_seed import gguf_float  # rewrite the file with them

    w = _gguf().GGUFWriter(tmp_path / "rt.gguf", "qwen35")
    for n, v in vals.items():
        if n.endswith("ssm_alpha.weight"):
            w.add_tensor(n, v.bfloat16().view(torch.uint16).numpy(), raw_dtype=_gguf().GGMLQuantizationType.BF16)
        else:
            w.add_tensor(n, v.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    f = tmp_path / "rt.gguf"
    seed_fp_from_ternary_gguf(str(f), student, {}, lay, lambda m: None, exact=False)
    conv = _convert(student, perm6)
    lossy = not torch.equal(conv["blk.0.ssm_a"], vals["blk.0.ssm_a"])
    log = []
    src = exact_fp_sources(str(f), student, {}, lay, log.append)
    assert "EXPORT_FP_EXACT 5 float tensors unchanged" in log[-1]
    for n in ("blk.0.attn_norm.weight", "output_norm.weight", "blk.0.ssm_a", "blk.0.ssm_dt.bias"):
        got = _exact_float(n, "F32", conv[n].numpy(), src[n])
        assert np.array_equal(got.view(np.uint32), vals[n].numpy().view(np.uint32)), n  # bit for bit
        assert np.array_equal(got, gguf_float(f, src[n]["info"]).numpy())
    assert lossy, "the case must exercise a lossy -exp(log(.)) round trip"
    p = dict(student.named_parameters())
    with torch.no_grad():
        p["model.norm.weight"].add_(1e-3)  # trained
    log = []
    src = exact_fp_sources(str(f), student, {}, lay, log.append)
    assert "output_norm.weight" not in src and "1 changed by training" in log[-1]
    with pytest.raises(SystemExit, match="EXPORT_FP_EXACT_FAIL"):
        _exact_float("blk.0.ssm_a", "F32", (conv["blk.0.ssm_a"] * 1.01).numpy(), src["blk.0.ssm_a"])


def test_fp_seed_into_a_quantized_latent_and_refusals(tmp_path):
    from omk_qad.delta_seed import fp_seed_plan
    from omk_qad.fakequant import Control, Latent
    from omk_qad.train import seed_fp_from_ternary_gguf

    f, lay, vals, perm6, student = _fp_case(tmp_path)
    p = dict(student.named_parameters())["model.layers.0.linear_attn.in_proj_a.weight"]
    lat = {"model.layers.0.linear_attn.in_proj_a.weight": Latent("model.layers.0.linear_attn.in_proj_a.weight", p, [],
                                                                 Control(), None, torch.float32)}
    seed_fp_from_ternary_gguf(str(f), student, lat, lay, lambda m: None, exact=False)
    w = lat["model.layers.0.linear_attn.in_proj_a.weight"].model_weight()
    assert torch.equal(w[perm6], vals["blk.0.ssm_alpha.weight"])
    index, _ = ternary.gguf_tensor_index(f)
    bad = dict(lay, targets={k: v for k, v in lay["targets"].items() if k != "blk.0.ssm_dt.bias"})
    with pytest.raises(SystemExit, match="FP_SEED_FAIL"):
        fp_seed_plan(bad, index)
    unmapped = dict(lay, targets=dict(lay["targets"], **{"blk.0.ssm_alpha.weight": dict(
        lay["targets"]["blk.0.ssm_alpha.weight"], mapping="unsupported: merged")}))
    with pytest.raises(SystemExit, match="without a mapping"):
        fp_seed_plan(unmapped, index)


def test_compare_fp_and_q8_0_decode(tmp_path):
    from omk_qad.delta_seed import compare_fp, gguf_q8_0

    f, lay, vals, perm6, student = _fp_case(tmp_path)
    res = compare_fp(f, f)
    assert res["ssm_a"]["max_abs"] == 0 and res["attn_norm.weight"]["n"] == 1
    d = np.float16(0.5)
    q = np.arange(-16, 16, dtype=np.int8)
    raw = np.concatenate([np.frombuffer(d.tobytes(), np.uint8), q.view(np.uint8)])
    path = tmp_path / "q8.bin"
    path.write_bytes(raw.tobytes())
    out = gguf_q8_0(path, {"shape": [32], "offset": 0})
    assert torch.equal(out, torch.from_numpy(q.astype(np.float32) * 0.5))


def test_exact_seed_the_training_forward_sees_the_file_bit_for_bit(tmp_path):
    """bm-905 (owner 2026-12-12: no byte off): exact=True seeds give the training forward the file's float32.

    ``1.0 + w.float()`` for the norms and ``-A_log.float().exp()`` for ssm_a, including values whose log/exp round
    trip loses bits; the export still writes the file's bytes, and a resume re-verifies.
    """
    from omk_qad.delta_seed import ExactExpParameter
    from omk_qad.train import exact_fp_sources, seed_fp_from_ternary_gguf, verify_fp_exact

    f, lay, vals, perm6, student = _fp_case(tmp_path)
    cand = -torch.exp(torch.randn(4096, generator=torch.Generator().manual_seed(5)) * 2)
    vals["blk.0.ssm_a"] = cand[-torch.exp(torch.log(-cand)) != cand][:6]
    w = _gguf().GGUFWriter(tmp_path / "rt.gguf", "qwen35")
    for n, v in vals.items():
        if n.endswith("ssm_alpha.weight"):
            w.add_tensor(n, v.bfloat16().view(torch.uint16).numpy(), raw_dtype=_gguf().GGMLQuantizationType.BF16)
        else:
            w.add_tensor(n, v.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    f = tmp_path / "rt.gguf"
    p = dict(student.named_parameters())
    with pytest.raises(SystemExit, match="SEED_EXACT_FAIL"):  # a TRAINABLE A_log cannot carry an exact decay
        seed_fp_from_ternary_gguf(str(f), student, {}, lay, lambda m: None)
    student.requires_grad_(False)
    log = []
    seed_fp_from_ternary_gguf(str(f), student, {}, lay, log.append)
    assert any(m.startswith("SEED_EXACT 5 fp params") for m in log), log
    a_log = p["model.layers.0.linear_attn.A_log"]
    assert isinstance(a_log, ExactExpParameter)
    g = -a_log.float().exp()  # transformers qwen3_5 GatedDeltaNet, verbatim
    assert torch.equal(g[perm6], vals["blk.0.ssm_a"])  # bit for bit, though log/exp alone is lossy here
    assert not torch.equal(-torch.exp(a_log.data[perm6]), vals["blk.0.ssm_a"])
    assert torch.equal(1.0 + p["model.norm.weight"].float(), vals["output_norm.weight"])
    assert torch.equal(1.0 + p["model.layers.0.input_layernorm.weight"].float(), vals["blk.0.attn_norm.weight"])
    log = []
    exact_fp_sources(str(f), student, {}, lay, log.append)
    assert "EXPORT_FP_EXACT 5 float tensors unchanged" in log[-1]
    verify_fp_exact(str(f), student, {}, lay, log.append)
    assert log[-1].startswith("SEED_EXACT_VERIFIED")
    with torch.no_grad():
        p["model.norm.weight"].add_(1e-3)  # a checkpoint whose frozen norm is off the file
    with pytest.raises(SystemExit, match="SEED_EXACT_FAIL"):
        verify_fp_exact(str(f), student, {}, lay, log.append)
