"""Tiny random Qwen3.5/3.6-MoE checkpoint (+ random MTP head) and reference logits.

    python tests/make_tiny_qwen_moe.py OUT_DIR path/to/qwen/tokenizer.json
"""
import json, os, shutil, sys

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

out, tok_json = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
D, E, EI = 64, 8, 32
cfg = Qwen3_5MoeTextConfig(
    vocab_size=248320, hidden_size=D, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=32, linear_value_head_dim=32,
    linear_conv_kernel_dim=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
    num_experts=E, num_experts_per_tok=2, moe_intermediate_size=EI, shared_expert_intermediate_size=EI,
    rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                     "mrope_section": [3, 3, 2], "mrope_interleaved": True},
    rms_norm_eps=1e-6, tie_word_embeddings=False, eos_token_id=248044,
)
cfg._attn_implementation = "eager"
model = Qwen3_5MoeForCausalLM(cfg).float().eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if "norm" in n:
            p.copy_((0.3 * torch.randn_like(p)) if "linear_attn.norm" not in n else 1 + 0.2 * torch.randn_like(p))
        elif "A_log" in n or "dt_bias" in n:
            p.copy_(0.5 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    for p in model.parameters():
        p.copy_(p.to(torch.bfloat16).float())

sd = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
print("expert tensor names:", sorted(k for k in sd if "experts" in k)[:2])

def w(*s): return (torch.randn(*s) / s[-1] ** 0.5).to(torch.bfloat16)
def nrm(d): return (0.3 * torch.randn(d)).to(torch.bfloat16)
p = "mtp.layers.0."
H, KV, HD = 4, 2, 64
sd.update({
    "mtp.fc.weight": w(D, 2 * D), "mtp.norm.weight": nrm(D),
    "mtp.pre_fc_norm_embedding.weight": nrm(D), "mtp.pre_fc_norm_hidden.weight": nrm(D),
    p + "input_layernorm.weight": nrm(D), p + "post_attention_layernorm.weight": nrm(D),
    p + "self_attn.q_proj.weight": w(H * HD * 2, D), p + "self_attn.k_proj.weight": w(KV * HD, D),
    p + "self_attn.v_proj.weight": w(KV * HD, D), p + "self_attn.o_proj.weight": w(D, H * HD),
    p + "self_attn.q_norm.weight": nrm(HD), p + "self_attn.k_norm.weight": nrm(HD),
    p + "mlp.gate.weight": w(E, D), p + "mlp.shared_expert_gate.weight": w(1, D),
    p + "mlp.experts.gate_up_proj": w(E, 2 * EI, D), p + "mlp.experts.down_proj": w(E, D, EI),
    p + "mlp.shared_expert.gate_proj.weight": w(EI, D), p + "mlp.shared_expert.up_proj.weight": w(EI, D),
    p + "mlp.shared_expert.down_proj.weight": w(D, EI),
})
save_file(sd, os.path.join(out, "model.safetensors"))
c = cfg.to_dict()
c["model_type"] = "qwen3_5_moe_text"
json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1, default=str)
json.dump({"eos_token_id": [248046, 248044]}, open(os.path.join(out, "generation_config.json"), "w"))
shutil.copy(tok_json, os.path.join(out, "tokenizer.json"))

ids = [248045, 846, 198, 9707, 11, 1246, 525, 498, 30, 248046, 198, 248045, 77091, 198, 151, 42, 7, 1000]
with torch.no_grad():
    logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
json.dump({"ids": ids, "logits": [l[:4096].tolist() for l in logits]}, open(os.path.join(out, "reference.json"), "w"))
print("wrote", out, "tensors:", len(sd))
