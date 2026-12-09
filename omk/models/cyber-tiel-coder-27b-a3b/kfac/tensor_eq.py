import sys, json, numpy as np, torch
sys.path.insert(0, "/mnt/sdc/ml/llama.cpp-b12386/gguf-py")
import gguf
from safetensors import safe_open
hf, gg = sys.argv[1], sys.argv[2]
idx = json.load(open(f"{hf}/model.safetensors.index.json"))["weight_map"]
r = {t.name: t for t in gguf.GGUFReader(gg).tensors}
def hf_t(k):
    with safe_open(f"{hf}/{idx[k]}", "pt") as f: return f.get_tensor(k)
def gg_t(n):
    t = r[n]; a = np.asarray(t.data)
    return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16) if t.tensor_type.name == "BF16" else torch.from_numpy(np.array(a))
pre = next(k.split("layers.")[0] for k in idx if ".layers.0." in k)
pairs = [("token_embd.weight", next(k for k in idx if k.endswith("embed_tokens.weight"))),
         ("blk.0.ffn_gate_inp.weight", f"{pre}layers.0.mlp.gate.weight"),
         ("blk.3.attn_k.weight", f"{pre}layers.3.self_attn.k_proj.weight"),
         ("blk.3.attn_output.weight", f"{pre}layers.3.self_attn.o_proj.weight"),
         ("blk.0.ffn_down_shexp.weight", f"{pre}layers.0.mlp.shared_expert.down_proj.weight"),
         ("blk.10.ffn_down_exps.weight", f"{pre}layers.10.mlp.experts.down_proj")]
for g, h in pairs:
    if h not in idx: print("NO HF KEY", h); continue
    a = gg_t(g).float().reshape(-1); b = hf_t(h).float().reshape(-1)
    print(g, r[g].tensor_type.name, "numel", a.numel(), b.numel(), "max|diff|", float((a - b).abs().max()) if a.numel() == b.numel() else "SHAPE")
