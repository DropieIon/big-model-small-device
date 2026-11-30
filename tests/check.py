"""Compare engine logits (glmcli --dump-logits) against the transformers reference.

    python tests/check.py reference.json engine_out.json [label]
"""
import json, sys, math

ref = json.load(open(sys.argv[1]))
out = json.load(open(sys.argv[2]))
label = sys.argv[3] if len(sys.argv) > 3 else ""
# Engine emits the last position of the prefill batch, then one per decoded token.
ref_l = ref["logits"][len(ref["logits"]) - len(out):]
worst_cos, top1 = 1.0, 0
for i, (a, b) in enumerate(zip(ref_l, out)):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    cos = dot / (na * nb)
    worst_cos = min(worst_cos, cos)
    ra, rb = max(range(len(a)), key=a.__getitem__), max(range(len(b)), key=b.__getitem__)
    top1 += ra == rb
    print(f"  pos {i:2d}: cosine {cos:.5f}  argmax ref={ra} engine={rb}")
print(f"{label}: worst cosine {worst_cos:.5f}, argmax agreement {top1}/{len(out)}")
sys.exit(0 if worst_cos > float(sys.argv[4] if len(sys.argv) > 4 else 0.98) else 1)
