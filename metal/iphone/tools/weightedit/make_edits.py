#!/usr/bin/env python3
"""Build forward-only edits from `glmedit score` profiles.

  make_edits.py bias  POS.bin NEG.bin [NEG2.bin...] OUT.f32 [--clip 2] [--min -clip] [--layers a-b]
      router bias [L][E] = clip(log p_pos(e) - log p_neg(e)) per layer, where p is the share
      of routed (token, expert) pairs; several NEG files are pooled. --layers keeps only those
      layers (others 0).
  make_edits.py steer POS.bin NEG.bin [NEG2.bin...] OUT.f32 --layer l [--norm 1]
      steering [L][D]: zeros except row l = mean_pos[l] - mean_neg[l], scaled so its length
      is --norm times the mean residual length difference (1 = the raw difference).
  make_edits.py info A.bin [B.bin]        loss, and the experts most over-used in A vs B
"""
import sys
import numpy as np


def load(path):
    with open(path, "rb") as f:
        L, E, D = np.frombuffer(f.read(12), np.int32)
        ntok, nll = np.frombuffer(f.read(16), np.float64)
        counts = np.frombuffer(f.read(4 * L * E), np.float32).reshape(L, E).astype(np.float64)
        mean = np.frombuffer(f.read(4 * L * D), np.float32).reshape(L, D).astype(np.float64)
    return dict(L=int(L), E=int(E), D=int(D), ntok=ntok, loss=nll / max(1, ntok), counts=counts, mean=mean)


def pool(paths):
    ps = [load(p) for p in paths]
    out = dict(ps[0])
    out["counts"] = sum(p["counts"] for p in ps)
    tok = np.array([p["counts"][0].sum() for p in ps])
    out["mean"] = sum(p["mean"] * t for p, t in zip(ps, tok)) / tok.sum()
    return out


def opt(args, name, default):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


def main():
    a = sys.argv[1:]
    cmd = a.pop(0)
    if cmd == "info":
        A = load(a[0])
        print(f"{a[0]}: {A['ntok']:.0f} tokens, loss {A['loss']:.4f}")
        if len(a) > 1:
            B = load(a[1])
            pa = (A["counts"] + 1) / (A["counts"] + 1).sum(1, keepdims=True)
            pb = (B["counts"] + 1) / (B["counts"] + 1).sum(1, keepdims=True)
            lr = np.log(pa / pb)
            for l in range(0, A["L"], 4):
                top = np.argsort(-lr[l])[:5]
                print(f"L{l:2d} " + " ".join(f"e{e}:{lr[l, e]:+.2f}({100 * pa[l, e]:.1f}%)" for e in top))
            # how separable are the two at each layer: total variation distance of expert use
            tv = 0.5 * np.abs(pa - pb).sum(1)
            print("TV distance per layer:", " ".join(f"{x:.2f}" for x in tv))
        return
    clip = float(opt(a, "--clip", "2"))
    layers = opt(a, "--layers", None)
    layer = int(opt(a, "--layer", "-1"))
    lo_clip = float(opt(a, "--min", str(-clip)))  # --min 0: only boost, never suppress
    norm = float(opt(a, "--norm", "1"))
    pos, negs, out = a[0], a[1:-1], a[-1]
    P, N = load(pos), pool(negs)
    if cmd == "bias":
        pp = (P["counts"] + 1) / (P["counts"] + 1).sum(1, keepdims=True)  # +1: unseen experts
        pn = (N["counts"] + 1) / (N["counts"] + 1).sum(1, keepdims=True)
        b = np.clip(np.log(pp / pn), lo_clip, clip)
        if layers:
            lo, hi = map(int, layers.split("-"))
            keep = np.zeros(P["L"], bool)
            keep[lo:hi + 1] = True
            b[~keep] = 0
        b.astype(np.float32).tofile(out)
        print(f"bias {out}: mean |b| {np.abs(b).mean():.3f}, max {np.abs(b).max():.2f}")
    elif cmd == "steer":
        s = np.zeros((P["L"], P["D"]))
        diff = P["mean"][layer] - N["mean"][layer]
        s[layer] = diff * norm
        s.astype(np.float32).tofile(out)
        print(f"steer {out}: layer {layer}, |diff| {np.linalg.norm(diff):.2f}, "
              f"|mean_pos| {np.linalg.norm(P['mean'][layer]):.2f}, scale {norm}")


if __name__ == "__main__":
    main()
