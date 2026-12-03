#!/usr/bin/env python3
"""Evolution strategies over a few edit knobs, fitness = MBPP-JS pass rate (forward passes only).

  es.py BIAS.f32 STEER.f32 TAG [--gens 3] [--pairs 3] [--sigma 0.3] [--lr 0.6] [--n 50]

theta = [bias multiplier for layers 0-9, 10-19, 20-29, 30-39, steering multiplier]. Each
candidate's edit files are BIAS * per-layer multiplier and STEER * multiplier. Antithetic
pairs (theta +- sigma*eps), rank-normalized fitness, theta += lr * sigma * mean(f*eps), as in
Salimans et al. 2017 / Qiu et al. 2025, but on 5 knobs instead of all weights.
Fitness uses the first --n MBPP-JS problems (the held-out test, HumanEval-JS, is never seen).
State and every evaluation are appended to $JSBENCH_DIR/es/TAG/log.jsonl.
"""
import json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import bench

L = 40


def arg(name, default, cast):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


bias0 = np.fromfile(sys.argv[1], np.float32).reshape(L, -1)
steer0 = np.fromfile(sys.argv[2], np.float32).reshape(L, -1)
tag = sys.argv[3]
gens, pairs = arg("--gens", 3, int), arg("--pairs", 3, int)
sigma, lr, n = arg("--sigma", 0.3, float), arg("--lr", 0.6, float), arg("--n", 50, int)
theta = np.array([float(x) for x in arg("--theta", "1,1,1,1,0", str).split(",")])
out = os.path.join(bench.D, "es", tag)
os.makedirs(out, exist_ok=True)
lst = os.path.join(out, "mbpp.list")
with open(os.path.join(bench.D, "mbpp_js.list")) as f, open(lst, "w") as g:
    g.writelines(f.readlines()[:n])
tests = json.load(open(os.path.join(bench.D, "mbpp_js.tests.json")))
cache = {}


def fitness(th, name):
    key = tuple(np.round(th, 3))
    if key in cache:
        return cache[key]
    mult = np.repeat(th[:4], L // 4)[:, None]
    bp, sp = os.path.join(out, name + ".bias"), os.path.join(out, name + ".steer")
    (bias0 * mult).astype(np.float32).tofile(bp)
    (steer0 * th[4]).astype(np.float32).tofile(sp)
    gd = os.path.join(out, "gen_" + name)
    bench.cool()
    cmd = [bench.GLMEDIT, bench.MODEL, "--bias", bp, "--steer", sp, "gen", lst, gd, "-n", "384"]
    for s in bench.JS_STOPS:
        cmd += ["--stop", s]
    with open(os.path.join(out, "gen.log"), "a") as log:
        subprocess.run(cmd, stderr=log, check=True)
    ok = 0
    for line in open(lst):
        id_ = line.split("\t")[0]
        t = tests[id_]
        ok += bench.check_one("js", t["prompt"] + open(os.path.join(gd, id_ + ".txt")).read() + "\n\n" + t["tests"])
    f = ok / n
    cache[key] = f
    with open(os.path.join(out, "log.jsonl"), "a") as log:
        log.write(json.dumps({"name": name, "theta": th.round(3).tolist(), "pass": ok, "n": n}) + "\n")
    print(f"{name}: theta {np.round(th, 2).tolist()} -> {ok}/{n}", flush=True)
    return f


rng = np.random.default_rng(0)
best = (fitness(theta, "g0_center"), theta.copy())
for g in range(gens):
    eps = rng.standard_normal((pairs, len(theta)))
    fs = []
    for i in range(pairs):
        fp = fitness(theta + sigma * eps[i], f"g{g}_p{i}+")
        fm = fitness(theta - sigma * eps[i], f"g{g}_p{i}-")
        fs += [fp, fm]
        for f_, th_ in ((fp, theta + sigma * eps[i]), (fm, theta - sigma * eps[i])):
            if f_ > best[0]:
                best = (f_, th_.copy())
    # centered ranks over the 2*pairs results; antithetic difference per pair
    r = np.argsort(np.argsort(fs)).astype(float)
    r = r / (len(r) - 1) - 0.5
    grad = sum((r[2 * i] - r[2 * i + 1]) * eps[i] for i in range(pairs)) / (2 * pairs)
    theta = theta + lr * grad  # grad is in units of eps (rank-weighted mean direction)
    fc = fitness(theta, f"g{g + 1}_center")
    if fc > best[0]:
        best = (fc, theta.copy())
    print(f"gen {g}: theta {np.round(theta, 2).tolist()}, best {best[0]:.2f} at {np.round(best[1], 2).tolist()}", flush=True)
json.dump({"best_pass": best[0], "best_theta": best[1].tolist(), "theta": theta.tolist()},
          open(os.path.join(out, "result.json"), "w"))
mult = np.repeat(best[1][:4], L // 4)[:, None]
(bias0 * mult).astype(np.float32).tofile(os.path.join(out, "best.bias"))
(steer0 * best[1][4]).astype(np.float32).tofile(os.path.join(out, "best.steer"))
print("best", best)
