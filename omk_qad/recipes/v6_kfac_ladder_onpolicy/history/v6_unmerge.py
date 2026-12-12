#!/usr/bin/env python3
"""v6_unmerge.py IN.gguf OUT.gguf -- split the qwen35 shared-input merges of a llama.cpp >= b12386 GGUF back into the
tensor names every older loader expects (opencoti c14, older llama.cpp / ollama):

  blk.N.attn_qkv_gate.weight  [n_embd, 2*key_dim + 2*value_dim] -> attn_qkv [.., 2*key_dim + value_dim] + attn_gate [.., value_dim]
  blk.N.ssm_beta_alpha.weight [n_embd, 2*n_v_heads]              -> ssm_beta [.., n_v_heads]           + ssm_alpha [.., n_v_heads]

The converter builds each merge as torch.cat([a, b], dim=0) over output rows (conversion/qwen.py _merge_shared_input), and
every GGUF type quantizes rows independently, so the split is a byte slice of whole rows: same type, same bytes, no
re-quantization. b12386 still loads the split names (src/models/qwen35.cpp falls back when the merged tensor is absent).
key_dim = ssm.state_size * ssm.group_count, value_dim = ssm.state_size * ssm.time_step_rank, n_v_heads = ssm.time_step_rank
(the loader's own formulas). Every KV is copied unchanged; every other tensor is copied byte for byte. Refuses to overwrite.
Prints UNMERGE_OK <n split> <tensors in> -> <tensors out>."""
import os
import sys

import gguf
import numpy as np


def main():
    src, dst = sys.argv[1], sys.argv[2]
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    kv = {k: r.fields[k].contents() for k in r.fields if k.startswith(f"{arch}.ssm.")}
    d_state, n_group, n_v = kv[f"{arch}.ssm.state_size"], kv[f"{arch}.ssm.group_count"], kv[f"{arch}.ssm.time_step_rank"]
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
    print(f"UNMERGE_OK {n_split} split, tensors {len(r.tensors)} -> {len(got)}, key_dim {key_dim} value_dim {value_dim} n_v {n_v}")


if __name__ == "__main__":
    main()
