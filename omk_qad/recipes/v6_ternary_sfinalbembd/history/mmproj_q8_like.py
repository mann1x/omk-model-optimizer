"""bm-905 lvision- tags: re-encode an F16 mmproj to Q8_0 with the SAME per-tensor type choice as a reference Q8_0 mmproj
(PrismML's Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf: 83 Q8_0 / 27 F16 / 224 F32). Tensors the reference keeps non-Q8_0 are
copied byte for byte; KVs copied, general.file_type -> MOSTLY_Q8_0 (7). Refuses unless names + shapes match exactly.
usage: mmproj_q8_like.py SRC_F16.gguf REF_Q8_0.gguf OUT.gguf
"""
import sys

import gguf
import numpy as np

src_p, ref_p, out_p = sys.argv[1:4]
src, ref = gguf.GGUFReader(src_p), gguf.GGUFReader(ref_p)
rt = {t.name: (t.tensor_type, tuple(int(x) for x in t.shape)) for t in ref.tensors}
st = {t.name: t for t in src.tensors}
if set(rt) != set(st) or any(rt[n][1] != tuple(int(x) for x in st[n].shape) for n in st):
    raise SystemExit("MMPROJ_Q8_FAIL names/shapes differ from the reference")
arch = bytes(src.fields["general.architecture"].parts[-1]).decode()
w = gguf.GGUFWriter(out_p, arch)
for k, f in src.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    if k == "general.file_type":
        w.add_uint32(k, int(gguf.LlamaFileType.MOSTLY_Q8_0))
        continue
    vt = f.types[0]
    if vt == gguf.GGUFValueType.ARRAY:
        et = f.types[-1]
        vals = [bytes(f.parts[i]).decode() if et == gguf.GGUFValueType.STRING else f.parts[i].tolist()[0] for i in f.data]
        w.add_array(k, vals)
    elif vt == gguf.GGUFValueType.STRING:
        w.add_string(k, bytes(f.parts[-1]).decode())
    else:
        w.add_key_value(k, f.parts[-1].tolist()[0], vt)
n_q = 0
worst = 0.0
for t in src.tensors:
    want = rt[t.name][0]
    data = np.array(t.data)
    if want == gguf.GGMLQuantizationType.Q8_0 and t.tensor_type == gguf.GGMLQuantizationType.F16:
        x = data.astype(np.float32)
        q = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0)
        back = gguf.quants.dequantize(q, gguf.GGMLQuantizationType.Q8_0).reshape(x.shape)
        worst = max(worst, float(np.abs(back - x).max() / (np.abs(x).max() + 1e-12)))
        w.add_tensor(t.name, q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        n_q += 1
    else:
        w.add_tensor(t.name, data, raw_shape=data.shape, raw_dtype=t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
chk = gguf.GGUFReader(out_p)
ct = {t.name: t.tensor_type for t in chk.tensors}
bad = [n for n in rt if (rt[n][0] == gguf.GGMLQuantizationType.Q8_0) != (ct[n] == gguf.GGMLQuantizationType.Q8_0)]
verdict = "OK" if not bad else "FAIL"
print(f"MMPROJ_Q8_{verdict} {out_p} quantized {n_q} tensors, max rel err {worst:.4g}, type mismatches {len(bad)}")
