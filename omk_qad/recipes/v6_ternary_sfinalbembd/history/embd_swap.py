"""bm-905 (owner 2026-12-11 08:55 "Put the Bonsai-2 embedding in"): copy a v6 ternary GGUF with token_embd replaced by
Bonsai 2's own ternary token_embd (raw bytes, same type) and prism.hadamard.inverse_weight_names = Bonsai's, so the engine
inverse-rotates it exactly as in Bonsai 2. Every other KV and tensor byte is copied unchanged.

usage: embd_swap.py OURS.gguf BONSAI.gguf OUT.gguf
"""
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/sdc/opencoti-tools/gguf-py-c14r28/gguf-py")
import gguf  # noqa: E402

ours_p, bon_p, out_p = map(Path, sys.argv[1:4])
if out_p.exists():
    raise SystemExit(f"{out_p} exists")
ours, bon = gguf.GGUFReader(ours_p), gguf.GGUFReader(bon_p)
E = "token_embd.weight"
IWN = "prism.hadamard.inverse_weight_names"
bt = next(t for t in bon.tensors if t.name == E)
ot = next(t for t in ours.tensors if t.name == E)
if list(bt.shape) != list(ot.shape):
    raise SystemExit(f"shape {list(bt.shape)} != {list(ot.shape)}")
for k in ("prism.hadamard.sign_values", "prism.hadamard.sign_widths", "prism.hadamard.block_size",
          "prism.hadamard.transform", "prism.hadamard.axis", "prism.hadamard.sign_mode"):
    if ours.fields[k].contents() != bon.fields[k].contents():
        raise SystemExit(f"{k} differs between the files: the embedding would be rotated with the wrong signs")
iwn = bon.fields[IWN].contents()
wn = ours.fields["prism.hadamard.weight_names"].contents()
print("bonsai inverse_weight_names", iwn, "| ours has", ours.fields[IWN].contents() if IWN in ours.fields else None,
      "| output.weight in our weight_names:", "output.weight" in wn, "| token_embd in our weight_names:", E in wn)
if E in wn:
    raise SystemExit("token_embd is in our weight_names (forward-rotated); refusing")
arch = ours.fields["general.architecture"].contents()
w = gguf.GGUFWriter(out_p, arch=arch, endianess=ours.endianess)
for f in ours.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF.") or f.name == IWN:
        continue
    vt = f.types[0]
    w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
w.add_key_value(IWN, iwn, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.STRING)
tensors = [bt if t.name == E else t for t in ours.tensors]
for t in tensors:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in tensors:
    w.write_tensor_data(t.data, tensor_endianess=ours.endianess)
w.close()
r = gguf.GGUFReader(out_p)
nt = next(t for t in r.tensors if t.name == E)
assert nt.tensor_type == bt.tensor_type and bytes(nt.data) == bytes(bt.data), "embedding bytes differ"
same = sum(1 for a, b in zip(r.tensors, ours.tensors) if a.name != E and a.tensor_type == b.tensor_type
           and a.n_bytes == b.n_bytes)
print("EMBD_SWAP_OK", out_p.name, "token_embd", nt.tensor_type.name, "other tensors same type+size:", same, "/",
      len(ours.tensors) - 1, "file_type", r.fields["general.file_type"].contents(), "iwn", r.fields[IWN].contents())
