"""Build a tiny random GLM-5.3-Flash checkpoint (same architecture & tensor names as
zai-org/GLM-5.3-Flash, tiny sizes) plus reference logits from the official
transformers implementation.

    python tests/make_tiny.py OUT_DIR path/to/tokenizer.json

Writes OUT_DIR/{config.json, model.safetensors, tokenizer.json, reference.json}.
Expert / attention weights are stored as FP8-E4M3 with 128x128 block scales,
like the real checkpoint, so the converter's FP8 path is exercised too.
"""
import json, os, shutil, sys

import torch
from safetensors.torch import save_file
from transformers import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

out, tok_json = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)

layer_types = ["linear_attention", "deepseek_sparse_attention", "linear_attention", "deepseek_sparse_attention"]
cfg = Glm5NextTextConfig(
    vocab_size=154880, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
    n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1,
    kv_lora_rank=64, q_lora_rank=64, qk_rope_head_dim=0, qk_nope_head_dim=32, v_head_dim=32,
    index_head_dim=32, index_n_heads=2, index_topk=2048, index_kpool=4,
    layer_types=layer_types, indexer_types=["full"] * 4,
    mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
    linear_head_dim=32, linear_num_heads=4, linear_conv_kernel_dim=4, linear_lower_bound=-5.0,
    hc_mult=4, hc_sinkhorn_iters=20, eos_token_id=[154820, 154827, 154829],
)
cfg._attn_implementation = "eager"
model = Glm5NextTextModel(cfg).float().eval()

# Make the random weights less degenerate than the default init.
with torch.no_grad():
    for n, p in model.named_parameters():
        if n.endswith("norm.weight") or "layernorm" in n or "o_norm" in n:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "hc.base" in n or "hc.scale" in n:
            p.copy_(0.5 * torch.randn_like(p))
        elif "e_score_correction_bias" in n:
            p.copy_(0.1 * torch.randn_like(p))
        elif "A_log" in n or "dt_bias" in n:
            p.copy_(0.5 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)

def fp8_blocks(w):
    """Quantize to e4m3 with 128x128 block scales; returns (w8, scale_inv, dequantized)."""
    R, C = w.shape
    br, bc = (R + 127) // 128, (C + 127) // 128
    s = torch.zeros(br, bc)
    for i in range(br):
        for j in range(bc):
            blk = w[i*128:(i+1)*128, j*128:(j+1)*128]
            s[i, j] = blk.abs().max().clamp(min=1e-12) / 448.0
    full = s.repeat_interleave(128, 0)[:R].repeat_interleave(128, 1)[:, :C]
    w8 = (w / full).to(torch.float8_e4m3fn)
    return w8, s, w8.float() * full

P = "model.language_model."
sd, out_t = model.state_dict(), {}
dk = cfg.linear_head_dim * cfg.linear_num_heads

def put(name, t, fp8=False):
    if fp8:
        w8, s, deq = fp8_blocks(t.float())
        out_t[P + name] = w8
        out_t[P + name + "_scale_inv"] = s
        return deq
    out_t[P + name] = t.to(torch.bfloat16).contiguous()
    return out_t[P + name].float()

new_sd = {}
for k, v in sd.items():
    nk = k.replace("self_attn.forget_gate.", "self_attn.")
    nk = nk.replace("attn_hc.fn", "hc_attn_fn").replace("attn_hc.base", "hc_attn_base").replace("attn_hc.scale", "hc_attn_scale")
    nk = nk.replace("ffn_hc.fn", "hc_ffn_fn").replace("ffn_hc.base", "hc_ffn_base").replace("ffn_hc.scale", "hc_ffn_scale")
    if nk.endswith("self_attn.conv1d.weight"):
        base = nk[: -len("conv1d.weight")]
        q, kk, vv = v.split(dk, 0)
        new_sd[k] = torch.cat([put(base + "q_conv1d.weight", q), put(base + "k_conv1d.weight", kk), put(base + "v_conv1d.weight", vv)])
    elif nk.endswith("mlp.experts.gate_up_proj"):
        base = nk[: -len("gate_up_proj")]
        rows = []
        for e in range(v.shape[0]):
            g, u = v[e].chunk(2, 0)
            rows.append(torch.cat([put(f"{base}{e}.gate_proj.weight", g, True), put(f"{base}{e}.up_proj.weight", u, True)]))
        new_sd[k] = torch.stack(rows)
    elif nk.endswith("mlp.experts.down_proj"):
        base = nk[: -len("down_proj")]
        new_sd[k] = torch.stack([put(f"{base}{e}.down_proj.weight", v[e], True) for e in range(v.shape[0])])
    elif any(s in nk for s in ["base", "scale", "A_log", "dt_bias", "e_score_correction_bias"]):
        out_t[P + nk] = v.float().contiguous()
        new_sd[k] = v.float()
    else:
        # Mirror the real checkpoint: these are FP8, the rest (KDA, kv_b, router, norms) BF16.
        is_mla = nk.startswith("layers.") and layer_types[int(nk.split(".")[1])] != "linear_attention"
        fp8 = v.dim() == 2 and (
            any(s in nk for s in ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "shared_experts",
                                  "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa"])
            or ("self_attn.o_proj" in nk and is_mla))
        new_sd[k] = put(nk, v, fp8)
model.load_state_dict(new_sd)

lm_head = torch.randn(cfg.vocab_size, cfg.hidden_size) / cfg.hidden_size ** 0.5
out_t["lm_head.weight"] = lm_head.to(torch.bfloat16)
lm_head = out_t["lm_head.weight"].float()
save_file(out_t, os.path.join(out, "model.safetensors"))

text_cfg = cfg.to_dict()
text_cfg["linear_attn_config"] = {"num_heads": 4, "head_dim": 32, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0}
json.dump({"architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next", "text_config": text_cfg},
          open(os.path.join(out, "config.json"), "w"), indent=1, default=str)
shutil.copy(tok_json, os.path.join(out, "tokenizer.json"))

ids = [154822, 154824, 154827, 9703, 11, 1246, 525, 498, 30, 154828, 154841, 151, 3016, 7843, 0, 42]
with torch.no_grad():
    h = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
    logits = h.float() @ lm_head.T
json.dump({"ids": ids, "logits_top": [torch.topk(l, 5).indices.tolist() for l in logits],
           "logits": [l[:4096].tolist() for l in logits]}, open(os.path.join(out, "reference.json"), "w"))
print("wrote", out, "tensors:", len(out_t))
