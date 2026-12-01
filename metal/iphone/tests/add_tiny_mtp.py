"""Adds a random MTP head (real tensor names/shapes) to the tiny Qwen test checkpoint.
    python tests/add_tiny_mtp.py TINY_DIR OUT_DIR
"""
import json, os, shutil, sys
import torch
from safetensors.torch import load_file, save_file
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for f in os.listdir(src):
    if f != "model.safetensors": shutil.copy(os.path.join(src, f), out)
sd = load_file(os.path.join(src, "model.safetensors"))
c = json.load(open(os.path.join(src, "config.json")))
D, I, H, KV, HD = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
torch.manual_seed(1)
def w(*s): return (torch.randn(*s) / s[-1] ** 0.5).to(torch.bfloat16)
def n(d): return (0.3 * torch.randn(d)).to(torch.bfloat16)
p = "mtp.layers.0."
sd.update({
    "mtp.fc.weight": w(D, 2 * D), "mtp.norm.weight": n(D),
    "mtp.pre_fc_norm_embedding.weight": n(D), "mtp.pre_fc_norm_hidden.weight": n(D),
    p + "input_layernorm.weight": n(D), p + "post_attention_layernorm.weight": n(D),
    p + "self_attn.q_proj.weight": w(H * HD * 2, D), p + "self_attn.k_proj.weight": w(KV * HD, D),
    p + "self_attn.v_proj.weight": w(KV * HD, D), p + "self_attn.o_proj.weight": w(D, H * HD),
    p + "self_attn.q_norm.weight": n(HD), p + "self_attn.k_norm.weight": n(HD),
    p + "mlp.gate_proj.weight": w(I, D), p + "mlp.up_proj.weight": w(I, D), p + "mlp.down_proj.weight": w(D, I),
})
save_file(sd, os.path.join(out, "model.safetensors"))
print("wrote", out, len(sd), "tensors")
