"""Reference for LittleBit checkpoints (book 17.36): Hugging Face's Qwen3 with every linear
replaced by SamsungLabs/LittleBit's fp32 forward,
    y = ((((x * v2) @ sign(V)^T) * (v1 * u2)) @ sign(U)^T) * u1   (+ the same with the _R factors),
signs unpacked from 32-bit words, lsb first, bit 1 = -1, bit 0 = +1.

    python tests/littlebit_ref.py MODEL_DIR OUT.json [--gen N] [--ids 1,2,3]

Writes {"ids": [...], "logits": [[...last rows...]], "text": greedy continuation}.
"""
import json, sys, time
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

model_dir, out_path = sys.argv[1], sys.argv[2]
gen = int(sys.argv[sys.argv.index("--gen") + 1]) if "--gen" in sys.argv else 0
torch.set_grad_enabled(False)


def unpack(packed, rows, cols):  # int32 [rows, ceil(cols/32)] -> int8 {-1,+1} [rows, cols]
    shifts = torch.arange(32, dtype=torch.int32)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).to(torch.int8).reshape(rows, -1)[:, :cols]
    return (1 - 2 * bits).contiguous()


class LBLinear(torch.nn.Module):
    def __init__(self, f, prefix, out_f, in_f):
        super().__init__()
        self.paths = []
        for suf in ("", "_R"):
            if prefix + ".U" + suf + "_packed" not in f.keys():
                continue
            us = f.get_tensor(prefix + ".U" + suf + "_shape").tolist()
            vs = f.get_tensor(prefix + ".V" + suf + "_shape").tolist()
            U = unpack(f.get_tensor(prefix + ".U" + suf + "_packed"), us[0], us[1])
            V = unpack(f.get_tensor(prefix + ".V" + suf + "_packed"), vs[0], vs[1])
            g = lambda n: f.get_tensor(prefix + "." + n + suf).float().reshape(-1)
            u1, u2, v1, v2 = g("u1"), g("u2"), g("v1"), g("v2")
            assert U.shape == (out_f, us[1]) and V.shape == (vs[0], in_f), (prefix, U.shape, V.shape)
            self.paths.append((U, V, u1, v1 * u2, v2))

    def forward(self, x):
        sh = x.shape
        x = x.reshape(-1, sh[-1]).float()
        y = 0
        for U, V, u1, v1u2, v2 in self.paths:
            y = y + ((((x * v2) @ V.float().t()) * v1u2) @ U.float().t()) * u1
        return y.reshape(*sh[:-1], -1)


cfg = Qwen3Config.from_pretrained(model_dir)
cfg.torch_dtype = torch.float32
t0 = time.time()
with torch.device("meta"):
    model = Qwen3ForCausalLM(cfg)
f = safe_open(model_dir + "/model.safetensors", "pt")
dense = {}
for k in f.keys():
    if k.endswith(("weight",)) and "_packed" not in k:
        dense[k] = f.get_tensor(k).float()
model.load_state_dict(dense, strict=False, assign=True)
H, I = cfg.hidden_size, cfg.intermediate_size
QD, KD = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
dims = {"q_proj": (QD, H), "k_proj": (KD, H), "v_proj": (KD, H), "o_proj": (H, QD),
        "gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}
for l, layer in enumerate(model.model.layers):
    for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                          (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
        for n in names:
            pfx = f"model.layers.{l}.{'self_attn' if parent is layer.self_attn else 'mlp'}.{n}"
            setattr(parent, n, LBLinear(f, pfx, *dims[n]))
model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg)  # real buffers (not meta)
model.eval()
print(f"loaded in {time.time() - t0:.1f}s", file=sys.stderr)

tok = AutoTokenizer.from_pretrained(model_dir)
if "--ppl" in sys.argv:  # perplexity of the first N tokens of a text file (one window, as lm-eval's wikitext)
    path, n = sys.argv[sys.argv.index("--ppl") + 1], int(sys.argv[sys.argv.index("--ppl") + 2])
    ids = tok(open(path).read())["input_ids"][:n]
    logits = model(torch.tensor([ids])).logits[0].float()
    nll = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(ids[1:]))
    print(f"ppl over {len(ids)} tokens: {float(torch.exp(nll)):.3f}", file=sys.stderr)
    json.dump({"ids": ids, "nll": float(nll), "ppl": float(torch.exp(nll))}, open(out_path, "w"))
    sys.exit(0)
if "--ids" in sys.argv:
    ids = [int(x) for x in sys.argv[sys.argv.index("--ids") + 1].split(",")]
else:
    msgs = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
out = model(torch.tensor([ids]))
logits = out.logits[0].float()
res = {"ids": ids, "logits": logits[-4:].tolist(), "argmax": logits.argmax(-1).tolist()}
if gen:
    seq = list(ids)
    for _ in range(gen):
        nxt = int(model(torch.tensor([seq])).logits[0, -1].argmax())
        seq.append(nxt)
        if nxt in (cfg.eos_token_id, 151645, 151643):
            break
    res["gen_ids"] = seq[len(ids):]
    res["text"] = tok.decode(seq[len(ids):])
    print(res["text"], file=sys.stderr)
json.dump(res, open(out_path, "w"))
print(f"done in {time.time() - t0:.1f}s", file=sys.stderr)
