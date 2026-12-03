#!/usr/bin/env python3
"""Code benchmarks for the forward-only edit study (tools/glmedit.cpp).

  bench.py download                     benchmark rows from the Hugging Face datasets server into $JSBENCH_DIR/raw
  bench.py prepare                      prompts + lists from $JSBENCH_DIR/raw
  bench.py run SET TAG [glmedit edit args...]
                                        generate (resumable) and score; SET: he_js, mbpp_js, he_py
  bench.py score SET TAG                only score existing completions

Sets: he_js = MultiPL-E HumanEval-JS (161, the held-out test), mbpp_js = the first 100 of
MultiPL-E MBPP-JS (tuning), mbpp2_js = MBPP-JS 101-200 (tuning
edits built from mbpp_js answers), he_py = OpenAI HumanEval (164, Python: damage check).
Greedy, raw completion (no chat template), pass@1 by running the tests in node / python3
in a sandbox (no network, writes only to temp dirs), 10 s timeout each.
Results go to $JSBENCH_DIR/runs/TAG/SET/ and a line in $JSBENCH_DIR/results.tsv.

Environment: MODEL (the .glms file), GLMEDIT (the glmedit binary), JSBENCH_DIR (data and
results), COOL (optional command run before each generation, e.g. a wait-until-cool script).
"""
import json, os, subprocess, sys, tempfile, glob, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
D = os.environ.get("JSBENCH_DIR", os.path.join(ROOT, "models/testdata/jsbench"))
MODEL = os.environ.get("MODEL", os.path.join(ROOT, "models/Qwen3.6-35B-A3B-q4.glms"))
GLMEDIT = os.environ.get("GLMEDIT", os.path.join(ROOT, "build_edit/glmedit"))
_cool = os.path.join(ROOT, "models/testdata/scripts/cool.sh")
COOL = os.environ.get("COOL", _cool if os.path.exists(_cool) else "")
SOURCES = [  # (file prefix, dataset, config, rows)
    ("humaneval-js", "nuprl/MultiPL-E", "humaneval-js", 161),
    ("mbpp-js", "nuprl/MultiPL-E", "mbpp-js", 397),
    ("humaneval-py", "openai/openai_humaneval", "openai_humaneval", 164),
]
JS_STOPS = ["\\nfunction ", "\\n/*", "\\n//", "\\nconsole.log"]
PY_STOPS = ["\\ndef ", "\\nclass ", "\\nif __name__", "\\nprint(", "\\n#", "\\nassert"]
SANDBOX = ('(version 1)(allow default)(deny network*)(deny file-write*)'
           '(allow file-write* (subpath "/private/tmp") (subpath "/private/var/folders") (literal "/dev/null"))')
N_MBPP = 100


def rows(prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(D, "raw", prefix + ".*.json")), key=lambda p: int(p.split(".")[-2])):
        out += [r["row"] for r in json.load(open(f)).get("rows", [])]
    return out


def download():
    import urllib.request
    os.makedirs(os.path.join(D, "raw"), exist_ok=True)
    for prefix, ds, cfg, n in SOURCES:
        for off in range(0, n, 100):
            url = (f"https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}"
                   f"&split=test&offset={off}&length=100")
            urllib.request.urlretrieve(url, os.path.join(D, "raw", f"{prefix}.{off}.json"))
        print(prefix, "downloaded")


def cool():
    if COOL:
        subprocess.run(COOL, shell=True)


def prepare():
    sets = {
        "he_js": [(r["name"], r["prompt"], r["tests"]) for r in rows("humaneval-js")],
        "mbpp_js": [(r["name"], r["prompt"], r["tests"]) for r in rows("mbpp-js")][:N_MBPP],
        "mbpp2_js": [(r["name"], r["prompt"], r["tests"]) for r in rows("mbpp-js")][N_MBPP:2 * N_MBPP],
        "he_py": [(r["task_id"].replace("/", "_"), r["prompt"], r["test"] + f"\n\ncheck({r['entry_point']})\n")
                  for r in rows("humaneval-py")],
    }
    for name, items in sets.items():
        pd = os.path.join(D, "prompts", name)
        os.makedirs(pd, exist_ok=True)
        with open(os.path.join(D, name + ".list"), "w") as lf, open(os.path.join(D, name + ".tests.json"), "w") as tf:
            tests = {}
            for id_, prompt, test in items:
                p = os.path.join(pd, id_ + ".txt")
                open(p, "w").write(prompt)
                lf.write(f"{id_}\t{p}\n")
                tests[id_] = {"prompt": prompt, "tests": test}
            json.dump(tests, tf)
        print(name, len(items))


def check_one(lang, program):
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "p.js" if lang == "js" else "p.py")
        open(f, "w").write(program)
        cmd = ["node", f] if lang == "js" else ["python3", "-I", f]
        try:
            r = subprocess.run(["sandbox-exec", "-p", SANDBOX] + cmd, cwd=td, capture_output=True, timeout=10)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def score(set_name, tag):
    lang = "py" if set_name.endswith("_py") else "js"
    tests = json.load(open(os.path.join(D, set_name + ".tests.json")))
    out = os.path.join(D, "runs", tag, set_name)
    jobs = []
    for id_, t in tests.items():
        p = os.path.join(out, id_ + ".txt")
        if not os.path.exists(p):
            continue
        jobs.append((id_, t["prompt"] + open(p).read() + "\n\n" + t["tests"]))
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda j: (j[0], check_one(lang, j[1])), jobs))
    passed = sorted(i for i, ok in res if ok)
    json.dump({"passed": passed, "n": len(res)}, open(os.path.join(out, "_score.json"), "w"))
    rate = len(passed) / max(1, len(res))
    print(f"{tag}\t{set_name}\t{len(passed)}/{len(res)}\t{100 * rate:.1f}%")
    return len(passed), len(res)


def run(set_name, tag, edit_args):
    out = os.path.join(D, "runs", tag, set_name)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(D, "runs", tag, "args.txt"), "w").write(" ".join(edit_args) + "\n")
    stops = PY_STOPS if set_name.endswith("_py") else JS_STOPS
    cmd = [GLMEDIT, MODEL] + edit_args + ["gen", os.path.join(D, set_name + ".list"), out, "-n", "384"]
    for s in stops:
        cmd += ["--stop", s]
    cool()
    t0 = time.time()
    with open(os.path.join(out, "_gen.log"), "a") as log:
        subprocess.run(cmd, stderr=log, check=True)
    p, n = score(set_name, tag)
    with open(os.path.join(D, "results.tsv"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{tag}\t{set_name}\t{p}\t{n}\t{100 * p / max(1, n):.1f}\t{time.time() - t0:.0f}s\t{' '.join(edit_args)}\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
    elif a[0] == "download":
        download()
    elif a[0] == "prepare":
        prepare()
    elif a[0] == "score":
        score(a[1], a[2])
    elif a[0] == "run":
        run(a[1], a[2], a[3:])
