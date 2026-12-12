"""Split the qwen35 shared-input merges of a llama.cpp >= b12386 GGUF back into the tensor names older loaders expect.

``python -m omk_qad.gguf_unmerge IN.gguf OUT.gguf`` (opencoti c14, older llama.cpp / ollama):

  blk.N.attn_qkv_gate.weight  (2*key_dim + 2*value_dim rows) -> attn_qkv (2*key_dim + value_dim) + attn_gate (value_dim)
  blk.N.ssm_beta_alpha.weight (2*n_v_heads rows)           -> ssm_beta (n_v_heads) + ssm_alpha (n_v_heads)

The converter builds each merge as torch.cat([a, b], dim=0) over output rows, and every GGUF type quantizes rows
independently, so the split is a byte slice of whole rows: same type, same bytes, no re-quantization. b12386 still loads
the split names. key_dim = ssm.state_size * ssm.group_count, value_dim = ssm.state_size * ssm.time_step_rank,
n_v_heads = ssm.time_step_rank. Every KV is copied unchanged; every other tensor byte for byte; refuses to overwrite;
the output is read back and compared before it is renamed into place. Ported from the bm-914 ladder's v6_unmerge.py
(recipes/v6_kfac_ladder_onpolicy/history/), same arithmetic.
"""

from __future__ import annotations

import argparse
import os

import gguf
import numpy as np


def unmerge(src: str, dst: str) -> str:
    """Write DST = SRC with the qwen35 shared-input merges split (bytes unchanged); returns the UNMERGE_OK line."""
    if os.path.exists(dst):
        raise SystemExit(f"UNMERGE_FAIL refusing to overwrite {dst}")
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    kv = {k: r.fields[k].contents() for k in r.fields if k.startswith(f"{arch}.ssm.")}
    d_state, n_group = kv[f"{arch}.ssm.state_size"], kv[f"{arch}.ssm.group_count"]
    n_v = kv[f"{arch}.ssm.time_step_rank"]
    key_dim, value_dim = d_state * n_group, d_state * n_v
    splits = {"attn_qkv_gate": (("attn_qkv", 2 * key_dim + value_dim), ("attn_gate", value_dim)),
              "ssm_beta_alpha": (("ssm_beta", n_v), ("ssm_alpha", n_v))}

    out = []  # (name, data, type)
    n_split = 0
    for t in r.tensors:
        stem = t.name.split(".")[2] if t.name.startswith("blk.") else ""
        if stem in splits and t.name.endswith(".weight"):
            (a, ra), (b, rb) = splits[stem]
            rows = t.data.shape[0]
            assert rows == ra + rb, f"{t.name}: {rows} rows != {ra} + {rb}"
            pre = t.name[: t.name.index(stem)]
            out.append((f"{pre}{a}.weight", t.data[:ra], t.tensor_type))
            out.append((f"{pre}{b}.weight", t.data[ra:], t.tensor_type))
            assert np.array_equal(np.concatenate([t.data[:ra], t.data[ra:]]), t.data)
            n_split += 1
        else:
            out.append((t.name, t.data, t.tensor_type))

    w = gguf.GGUFWriter(dst + ".partial", arch=arch, endianess=r.endianess)
    if r.alignment != gguf.GGUF_DEFAULT_ALIGNMENT:
        w.data_alignment = r.alignment
    for f in r.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    for name, data, tt in out:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, tt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, data, _ in out:
        w.write_tensor_data(np.ascontiguousarray(data), tensor_endianess=r.endianess)
    w.close()

    # read back: every tensor's bytes equal the source rows, the merged names are gone
    v = gguf.GGUFReader(dst + ".partial")
    got = {t.name: t for t in v.tensors}
    assert len(got) == len(out) == len(r.tensors) + n_split
    assert not any(s in n for n in got for s in splits)
    for name, data, tt in out:
        g = got[name]
        assert g.tensor_type == tt and np.array_equal(np.asarray(g.data), np.asarray(data)), name
    assert {f for f in v.fields if not f.startswith("GGUF.")} == {f for f in r.fields if not f.startswith("GGUF.")}
    os.rename(dst + ".partial", dst)
    return (f"UNMERGE_OK {n_split} split, tensors {len(r.tensors)} -> {len(got)}, "
            f"key_dim {key_dim} value_dim {value_dim} n_v {n_v}")


def main(argv: list[str] | None = None) -> None:
    """CLI: IN.gguf OUT.gguf."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args(argv)
    print(unmerge(a.src, a.dst), flush=True)


if __name__ == "__main__":
    main()
