#!/usr/bin/env python3
"""Text sets for `glmedit score`: real source files, one per package or folder, split in halves.

  corpus.py KIND OUT_DIR ROOT [ROOT...] [--n 80] [--ext .js] [--seed 7]

Picks up to --n readable, hand-written files (3-60 KB, >= 60 lines, no line over 200
characters, no minified or test files) under the ROOT folders, at most one per package or
folder, and writes OUT_DIR/KIND/NNN.txt plus OUT_DIR/KIND.prof.list (first half: profiling)
and OUT_DIR/KIND.held.list (second half: held-out loss). Examples:

  corpus.py js  $JSBENCH_DIR/corpus "$(npm root -g)" --ext .js
  corpus.py py  $JSBENCH_DIR/corpus "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])')" --ext .py
"""
import argparse, glob, hashlib, os, random

ap = argparse.ArgumentParser()
ap.add_argument("kind")
ap.add_argument("out")
ap.add_argument("roots", nargs="+")
ap.add_argument("--n", type=int, default=80)
ap.add_argument("--ext", default=".js")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()


def readable(p):
    try:
        if not 3000 <= os.path.getsize(p) <= 60000:
            return None
        t = open(p, encoding="utf-8").read()
    except (OSError, UnicodeDecodeError):
        return None
    lines = t.split("\n")
    if len(lines) < 60 or max(len(l) for l in lines) > 200 or sum(map(len, lines)) / len(lines) > 60:
        return None
    return t


paths = []
for r in a.roots:
    paths += [p for p in glob.glob(os.path.join(r, "**", "*" + a.ext), recursive=True)
              if "/test" not in p and ".min." not in p and "/dist/" not in p and "site-packages" not in p]
random.seed(a.seed)
random.shuffle(paths)
items, seen, keys = [], set(), set()
for p in paths:
    key = p.split("node_modules/")[-1].split("/")[0] if "node_modules" in p else os.path.dirname(p)
    if key in keys:
        continue
    t = readable(p)
    if not t or hashlib.md5(t.encode()).hexdigest() in seen:
        continue
    seen.add(hashlib.md5(t.encode()).hexdigest())
    keys.add(key)
    items.append(t)
    if len(items) >= a.n:
        break
os.makedirs(os.path.join(a.out, a.kind), exist_ok=True)
half = len(items) // 2
with open(os.path.join(a.out, a.kind + ".prof.list"), "w") as pf, open(os.path.join(a.out, a.kind + ".held.list"), "w") as hf:
    for i, t in enumerate(items):
        p = os.path.abspath(os.path.join(a.out, a.kind, f"{i:03d}.txt"))
        open(p, "w").write(t)
        (pf if i < half else hf).write(p + "\n")
print(f"{a.kind}: {len(items)} files ({half} profiling, {len(items) - half} held out)")
