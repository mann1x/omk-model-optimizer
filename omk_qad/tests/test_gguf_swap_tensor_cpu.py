"""omk_qad.gguf_swap_tensor + omk_qad.ple_q2_0 on tiny inputs.

* the swap: one tensor changes type and size, every KV and every other tensor's bytes stay, gguf-py reads OUT;
* the Q2_0 codec: our bytes = libggml's own reference encoder (absmax rounding), and libggml's decoder of our q2_0s
  bytes = omnimergekit's ``q2_0_rows(x, search=True)`` (skipped when libggml / omnimergekit are not on the host).
"""

from __future__ import annotations

import os
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from omk_qad import ple_q2_0
from omk_qad.gguf_swap_tensor import parse, swap_tensor

NGQ = Path(os.environ.get("OMK_NGQ", "/shared/dev/omnimergekit/recipes/qwen4_35b_a3b_prune/ngram_table_quant.py"))
LLAMA = Path(os.environ.get("LLAMA_CPP", "/opt/llama.cpp"))


def _lib_has_q2_0() -> bool:
    lib = LLAMA / "build/bin/libggml-base.so"
    if not lib.exists():
        return False
    import ctypes

    c = ctypes.CDLL(str(lib))
    c.ggml_type_name.restype, c.ggml_type_name.argtypes = ctypes.c_char_p, (ctypes.c_int,)
    c.ggml_row_size.restype, c.ggml_row_size.argtypes = ctypes.c_size_t, (ctypes.c_int, ctypes.c_int64)
    return c.ggml_row_size(42, 128) == 36 and c.ggml_type_name(42) == b"q2_0"  # a build older than Q2_0 has neither


def _rows(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 128, generator=g) * 0.02
    x[: n // 4] = torch.distributions.StudentT(2.0).sample((n // 4, 128)) * 0.01
    x[n // 4] = 0
    x[n // 4 + 1, 5] = 0.3
    return x


def _write(path, tensors, extra_kv=True):
    w = gguf.GGUFWriter(str(path), arch="qwen35")
    w.add_string("general.name", "tiny")
    if extra_kv:
        w.add_array("tokenizer.ggml.tokens", ["a", "bb", "ccc"])
        w.add_array("test.ints", [1, 2, 3])
        w.add_float32("test.f", 0.5)
    for name, arr in tensors.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_codec_roundtrip_numpy():
    """Pack -> numpy decode = codes x d for both roundings; the search never loses to absmax."""
    g = _rows(512).reshape(-1, 64)
    for search in (False, True):
        codes, d = ple_q2_0.encode(g, search=search)
        assert codes.max() <= 3
        raw = ple_q2_0.pack(codes, d)
        want = (codes.float() - 1) * d.float().unsqueeze(1)
        assert np.array_equal(ple_q2_0.decode(raw), want.numpy())
    e0 = ((ple_q2_0.decode(ple_q2_0.pack(*ple_q2_0.encode(g, False))) - g.numpy()) ** 2).sum(1)
    e1 = ((ple_q2_0.decode(ple_q2_0.pack(*ple_q2_0.encode(g, True))) - g.numpy()) ** 2).sum(1)
    assert (e1 <= e0 + 1e-12).all() and e1.sum() < e0.sum()


@pytest.mark.skipif(not _lib_has_q2_0(), reason="no libggml-base.so with GGML_TYPE_Q2_0 (set LLAMA_CPP)")
def test_codec_matches_libggml():
    """Absmax rounding: our bytes = ggml_quantize_chunk(Q2_0); q2_0s: libggml's decoder = our values (and q2_0_rows)."""
    gl = ple_q2_0._ggml(LLAMA)
    x = _rows(2048)
    ref = gl.quantize(ple_q2_0.GGML_TYPE_Q2_0, x.numpy())
    ours = ple_q2_0.pack(*ple_q2_0.encode(x.reshape(-1, 64), search=False)).reshape(2048, 36)
    assert np.array_equal(ours, ref)
    raw = ple_q2_0.pack(*ple_q2_0.encode(x.reshape(-1, 64), search=True)).reshape(2048, 36)
    dec = gl.dequantize(ple_q2_0.GGML_TYPE_Q2_0, raw, 128)
    assert np.array_equal(dec, ple_q2_0.decode(raw).reshape(2048, 128))
    if NGQ.exists():
        want = ple_q2_0.load_ngq(NGQ).q2_0_rows(x.reshape(-1, 64), search=True).numpy().reshape(2048, 128)
        assert np.array_equal(dec, want)


def test_swap_tensor_changes_only_the_target(tmp_path):
    """The table goes F32 -> Q2_0 (smaller); KVs, other tensors' bytes, order and shapes stay; refusals."""
    rng = np.random.default_rng(0)
    table = _rows(64).numpy()
    ts = {"token_embd.weight": rng.standard_normal((8, 32)).astype(np.float32),
          "per_layer_token_embd.weight": table,
          "blk.0.ssm_a": rng.standard_normal(7).astype(np.float32),
          "output.weight": rng.standard_normal((8, 32)).astype(np.float16)}
    _write(tmp_path / "in.gguf", ts)
    raw = ple_q2_0.pack(*ple_q2_0.encode(torch.from_numpy(table).reshape(-1, 64))).reshape(64, 36)
    (tmp_path / "t.raw").write_bytes(raw.tobytes())
    rep = swap_tensor(tmp_path / "in.gguf", tmp_path / "out.gguf", "per_layer_token_embd.weight", 42,
                      tmp_path / "t.raw", say=lambda *_: None)
    assert rep["type"] == {"in": 0, "out": 42} and rep["other_tensors_identical"] == 3
    a, b = parse(tmp_path / "in.gguf"), parse(tmp_path / "out.gguf")
    ib, ob = (tmp_path / "in.gguf").read_bytes(), (tmp_path / "out.gguf").read_bytes()
    assert ib[: a["kv_end"]] == ob[: b["kv_end"]]
    for ta, tb in zip(a["tensors"], b["tensors"], strict=True):
        assert (ta["name"], ta["dims"]) == (tb["name"], tb["dims"])
        if ta["name"] != "per_layer_token_embd.weight":
            assert ta["type"] == tb["type"]
            sa, sb = a["data_start"] + ta["offset"], b["data_start"] + tb["offset"]
            assert ib[sa:sa + ta["span"]] == ob[sb:sb + ta["span"]]
    qt = gguf.GGMLQuantizationType
    if 42 not in qt._value2member_map_:  # gguf-py older than Q2_0 (omk-modelopt env): teach its reader the type
        member = int.__new__(qt, 42)
        member._name_, member._value_ = "Q2_0", 42
        qt._member_map_["Q2_0"], qt._value2member_map_[42] = member, member
        qt._member_names_.append("Q2_0")
        gguf.GGML_QUANT_SIZES[member] = (64, 18)
    r = gguf.GGUFReader(str(tmp_path / "out.gguf"))
    got = {t.name: t for t in r.tensors}
    assert int(got["per_layer_token_embd.weight"].tensor_type) == 42
    assert bytes(np.asarray(got["per_layer_token_embd.weight"].data).reshape(-1).view(np.uint8)) == raw.tobytes()
    for k in ("token_embd.weight", "blk.0.ssm_a", "output.weight"):
        assert np.array_equal(np.asarray(got[k].data).reshape(-1), ts[k].reshape(-1)), k
    assert r.fields["tokenizer.ggml.tokens"].contents() == ["a", "bb", "ccc"]
    with pytest.raises(SystemExit, match="never overwritten"):
        swap_tensor(tmp_path / "in.gguf", tmp_path / "out.gguf", "per_layer_token_embd.weight", 42, tmp_path / "t.raw")
    (tmp_path / "short.raw").write_bytes(raw.tobytes()[:-1])
    with pytest.raises(SystemExit, match="needs"):
        swap_tensor(tmp_path / "in.gguf", tmp_path / "o2.gguf", "per_layer_token_embd.weight", 42,
                    tmp_path / "short.raw")
    with pytest.raises(SystemExit, match="no tensor"):
        swap_tensor(tmp_path / "in.gguf", tmp_path / "o3.gguf", "nope", 42, tmp_path / "t.raw")
    with pytest.raises(SystemExit, match="sha256"):
        swap_tensor(tmp_path / "in.gguf", tmp_path / "o4.gguf", "per_layer_token_embd.weight", 42,
                    tmp_path / "t.raw", raw_sha256="0" * 64)
