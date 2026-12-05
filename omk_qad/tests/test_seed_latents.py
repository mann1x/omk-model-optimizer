"""omk_qad.train.seed_latents: K-FAC W_adj files land in the right routed latents, partial seeds are refused."""

import pytest
import torch

from omk_qad.train import seed_latents


class Lat:
    """The three Latent attributes seed_latents touches."""

    def __init__(self, shape):
        """A zero fp16 latent of ``shape`` in the model basis."""
        self.shape, self.basis = tuple(shape), None
        self.param = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float16), requires_grad=False)

    def set_model_weight(self, w):
        """Copy a model-basis weight in (what Latent.set_model_weight does without a Hadamard basis)."""
        self.param.data.copy_(w.reshape(self.shape).to(self.param.dtype))


def _files(tmp, layers, shape=(4, 6, 8)):
    for j in layers:
        torch.save({"stem": "ffn_gate_up_exps", "layer": j, "qtype": "IQ2_XXS", "method": "gptq", "ref": "",
                    "latent": torch.full(shape, float(j + 1), dtype=torch.float16)}, tmp / f"layer_{j:02d}.pt")


def test_seeds_every_routed_layer(tmp_path):
    """Each layer file lands in that layer's gate_up latent; down_proj and attention are untouched."""
    lats = {f"model.language_model.layers.{j}.experts.gate_up_proj": Lat((4, 6, 8)) for j in range(3)}
    lats["model.language_model.layers.0.experts.down_proj"] = Lat((4, 8, 3))
    lats["model.language_model.layers.0.self_attn.q_proj.weight"] = Lat((8, 8))
    _files(tmp_path, range(3))
    msgs = []
    what = seed_latents(str(tmp_path), lats, msgs.append)
    assert "3 gate_up latents" in what and msgs and msgs[0].startswith("SEED_LATENTS")
    for j in range(3):
        assert torch.all(lats[f"model.language_model.layers.{j}.experts.gate_up_proj"].param == j + 1)
    assert torch.all(lats["model.language_model.layers.0.experts.down_proj"].param == 0)


def test_partial_seed_is_refused(tmp_path):
    """A routed layer without a seed file is a silent mix of two roundings: refused by name."""
    lats = {f"model.language_model.layers.{j}.experts.gate_up_proj": Lat((4, 6, 8)) for j in range(3)}
    _files(tmp_path, [0, 2])
    with pytest.raises(SystemExit, match=r"SEED_FAIL.*\[1\]"):
        seed_latents(str(tmp_path), lats, print)


def test_shape_mismatch_is_refused(tmp_path):
    """A file whose W_adj does not match the latent's shape is refused."""
    lats = {"model.language_model.layers.0.experts.gate_up_proj": Lat((4, 6, 9))}
    _files(tmp_path, [0])
    with pytest.raises(SystemExit, match="SEED_FAIL"):
        seed_latents(str(tmp_path), lats, print)


class DLat(Lat):
    """A dense latent: seed_latents reads its current model-basis weight to fill the rows a file covers."""

    def model_weight(self):
        """The latent in the model basis, float32."""
        return self.param.data.float()


def _layout(nl, rows, cols):
    """Two GGUF targets per layer cut from one HF param (a split qkv|gate).

    Rows [0, rows) and [rows, 2*rows); the second carries a column permutation, as ssm_out does.
    """
    perm = torch.randperm(cols, generator=torch.Generator().manual_seed(0))
    t = {}
    for j in range(nl):
        src = f"model.layers.{j}.linear_attn.in_proj.weight"
        t[f"blk.{j}.attn_qkv.weight"] = {"mapping": "direct", "src": src, "rows": torch.arange(rows), "colperm": None}
        t[f"blk.{j}.attn_gate.weight"] = {"mapping": "direct", "src": src, "rows": torch.arange(rows, 2 * rows),
                                          "colperm": perm}
    return {"targets": t}, perm


def _dense_file(tmp, j, stem, x):
    torch.save({"stem": stem, "layer": j, "qtype": "IQ3_XXS", "method": "gptq", "ref": "", "latent": x[None]},
               tmp / f"layer_{j:02d}.{stem}.pt")


def test_dense_stems_map_back_through_the_layout(tmp_path):
    """bm-903: per-stem files (GGUF order) land in the right rows of the HF param; colperm is undone."""
    rows, cols, nl = 3, 5, 2
    layout, perm = _layout(nl, rows, cols)
    lats = {f"model.layers.{j}.linear_attn.in_proj.weight": DLat((2 * rows, cols)) for j in range(nl)}
    want = {}
    for j in range(nl):
        hf = torch.arange(2 * rows * cols, dtype=torch.float32).reshape(2 * rows, cols) + 100 * j
        want[j] = hf
        _dense_file(tmp_path, j, "attn_qkv", hf[:rows].half())
        _dense_file(tmp_path, j, "attn_gate", hf[rows:][:, perm].half())  # the GGUF tensor is HF[:, colperm]
    what = seed_latents(str(tmp_path), lats, print, layout)
    assert "0 gate_up latents + 2 dense/attention latents" in what and "attn_gate x2" in what
    for j in range(nl):
        assert torch.equal(lats[f"model.layers.{j}.linear_attn.in_proj.weight"].param.float(), want[j])


def test_dense_partial_rows_refused(tmp_path):
    """Only one of the two targets cut from a param: the other rows would stay at W0 -> refused."""
    rows, cols = 3, 5
    layout, _ = _layout(1, rows, cols)
    layout["targets"] = {k: v for k, v in layout["targets"].items() if "attn_qkv" in k} | {
        "blk.0.attn_gate.weight": layout["targets"]["blk.0.attn_gate.weight"]}
    lats = {"model.layers.0.linear_attn.in_proj.weight": DLat((2 * rows, cols))}
    _dense_file(tmp_path, 0, "attn_qkv", torch.ones(rows, cols, dtype=torch.float16))
    with pytest.raises(SystemExit, match=r"SEED_FAIL .* covers 3/6 rows"):
        seed_latents(str(tmp_path), lats, print, layout)


def test_dense_missing_layer_refused(tmp_path):
    """A stem seeded for some layers only is refused (the layout has it in every layer)."""
    rows, cols = 3, 5
    layout, perm = _layout(2, rows, cols)
    lats = {f"model.layers.{j}.linear_attn.in_proj.weight": DLat((2 * rows, cols)) for j in range(2)}
    for j in range(2):
        _dense_file(tmp_path, j, "attn_gate", torch.ones(rows, cols, dtype=torch.float16))
    _dense_file(tmp_path, 0, "attn_qkv", torch.ones(rows, cols, dtype=torch.float16))
    with pytest.raises(SystemExit, match="SEED_FAIL"):
        seed_latents(str(tmp_path), lats, print, layout)


def test_an_mtp_layer_outside_the_seed_starts_from_w0(tmp_path):
    """bm-903 2026-11-30: K-FAC is trunk-only; the MTP layer (class mtp) is exempt and logged; trunk stays strict."""
    rows, cols = 3, 5
    layout, perm = _layout(2, rows, cols)  # layer 1 plays the MTP block
    layout["classes"] = {"model.layers.0.linear_attn.in_proj.weight": "linear_attn",
                         "model.layers.1.linear_attn.in_proj.weight": "mtp"}
    lats = {f"model.layers.{j}.linear_attn.in_proj.weight": DLat((2 * rows, cols)) for j in range(2)}
    w0 = lats["model.layers.1.linear_attn.in_proj.weight"].param.clone()
    hf = torch.arange(2 * rows * cols, dtype=torch.float32).reshape(2 * rows, cols)
    _dense_file(tmp_path, 0, "attn_qkv", hf[:rows].half())
    _dense_file(tmp_path, 0, "attn_gate", hf[rows:][:, perm].half())
    what = seed_latents(str(tmp_path), lats, print, layout)
    assert "MTP layers [1] start from W0" in what
    assert torch.equal(lats["model.layers.1.linear_attn.in_proj.weight"].param, w0)
    layout["classes"]["model.layers.1.linear_attn.in_proj.weight"] = "linear_attn"  # a trunk layer: refused
    with pytest.raises(SystemExit, match="seeded for 1 layers, the layout has 2"):
        seed_latents(str(tmp_path), lats, print, layout)


def test_cache_epochs_repeat_every_row_once_per_pass():
    """bm-903 2026-11-30: --cache-epochs N = N passes, each its own permutation; pass 0 = the single-pass order."""
    from omk_qad.train import CacheRows

    one = CacheRows("/nonexistent", 8, 4, "shuffle", 3).rows
    two = CacheRows("/nonexistent", 8, 4, "shuffle", 3, epochs=2).rows
    assert len(two) == 16 and two[:8] == one and sorted(two[8:]) == list(range(8)) and two[8:] != one
    assert CacheRows("/nonexistent", 4, 4, "cache", 3, epochs=2).rows == [0, 1, 2, 3, 0, 1, 2, 3]
