# Forward-only model edits (no backpropagation)

Can a mixture-of-experts model get better at one skill, here writing JavaScript, by editing it
with forward passes only? These tools try a few ways on Qwen3.6-35B-A3B (40 layers, 256 experts,
8 per token) running on this engine.

The edits, all off by default:

| edit | where | how to turn it on |
|---|---|---|
| router bias `[layer][expert]` | added to each MoE layer's router logits before softmax and top-k | `glmedit --bias FILE --bias-scale A` |
| steering vector `[layer][hidden]` | added to every token's residual after a layer | `glmedit --steer FILE --steer-scale B` |
| experts per token | overrides the model's top-k | `GLM_TOPK=10` |
| router temperature | divides router logits (<1 sharper, >1 flatter) | `GLM_ROUTER_TEMP=1.25` |

With none of them set, the engine's output is bit-identical to before.

## Tools

- `glmedit` (`tools/glmedit.cpp`): loads the model once. `gen` writes greedy completions for a
  list of prompts. `score` runs text files and writes the loss, how often each expert is routed
  to at each layer, and the mean residual after each layer.
- `bench.py`: `download`, `prepare`, then `run SET TAG [edits]`. Code runs in `node` / `python3`
  under `sandbox-exec` (no network, writes only to temp folders), 10 s each. Sets: `he_js`
  (MultiPL-E HumanEval-JS, 161, the held-out test), `mbpp_js` and `mbpp2_js` (MBPP-JS 1-100 and
  101-200, for tuning), `he_py` (OpenAI HumanEval, 164, to see damage to Python).
- `corpus.py`: real source files for profiling and held-out loss (one per package).
- `make_edits.py`: builds a router bias from two expert-use profiles (log ratio, clipped) or a
  steering vector from two mean residuals (difference at one layer). `info` prints the experts
  most over-used in one profile vs another.
- `screen.sh`: quick held-out loss (10 JS + 10 Python files) for a list of edits.
- `es.py`: evolution strategies over 5 knobs (bias strength for 4 layer groups, steering
  strength), fitness = MBPP-JS pass rate.

```sh
cmake -S . -B build && cmake --build build --target glmedit
export MODEL=/path/to/Qwen3.6-35B-A3B-q4.glms GLMEDIT=build/glmedit JSBENCH_DIR=$PWD/jsbench
python3 tools/weightedit/bench.py download && python3 tools/weightedit/bench.py prepare
python3 tools/weightedit/bench.py run he_js base
python3 tools/weightedit/corpus.py js $JSBENCH_DIR/corpus "$(npm root -g)" --ext .js
build/glmedit $MODEL score $JSBENCH_DIR/corpus/js.prof.list js.bin
```

## Results so far (Qwen3.6-35B-A3B, Q4, greedy)

Baseline pass@1: HumanEval-JS 74.5% (120/161), MBPP-JS 1-100 70%, MBPP-JS 101-200 58%,
HumanEval (Python) 60.4%.

**The model has JavaScript experts.** Over 40k tokens of JavaScript and 40k of Python, expert
use differs by 10-34% per layer (total variation distance). One expert in layer 36 takes 3.6% of
all JavaScript routing and is picked about 670 times more often on JavaScript than on Python.

**Turning them up makes JavaScript worse.** Held-out loss (nats/token, lower is better), baseline
JS 0.383, Python 0.820:

| edit | JS | Python |
|---|---|---|
| router bias JS vs Python, ×1 | 1.043 | 1.417 |
| same, ×0.5 / ×0.2 / ×0.1 | 0.542 / 0.400 / 0.388 | 0.976 / 0.849 / 0.828 |
| same, boost only (never suppress), ×1 / ×0.2 | 0.939 / 0.395 | 1.103 / 0.823 |
| steering JS − Python at layer 20, ×1 / ×4 | 0.416 / 0.777 | 0.910 / 1.930 |
| 10 / 12 / 16 experts per token | 0.379 / 0.390 / 0.426 | 0.823 / 0.840 / 0.882 |

"JavaScript minus Python" only tells the model which language it is reading, and the prompt
already does that.

**Contrasting the model's own right and wrong answers does nothing measurable.** Edits built
from its passing vs failing answers on MBPP-JS 1-100, scored on MBPP-JS 101-200 (baseline 58%):

| edit | pass@1 | answers changed | newly pass / newly fail |
|---|---|---|---|
| router bias ×0.2 / ×0.5 | 59% / 58% | 30 / 46 | +2 −1 / +4 −4 |
| steering layer 20 ×0.5 / ×1 | 59% / 57% | 31 / 35 | +2 −1 / +2 −3 |
| steering layer 10 ×1 | 60% | 35 | +3 −1 |

The edits rewrite a third of the answers but break about as many as they fix: noise, not skill.
With 100 problems, a difference under about 5 points means nothing.

**Router knobs.** Held-out loss JS / Python: router temperature 0.8 gives 0.419 / 0.854, 1.25 gives
0.393 / 0.827. Only 10 experts per token lowered the JS loss (0.379), and it scored 61% on
MBPP-JS 101-200 (+5 −2).

**On the held-out test, nothing survives.**

| edit | HumanEval-JS | newly pass / newly fail | HumanEval (Python) |
|---|---|---|---|
| none | 74.5% | | 60.4% |
| steering layer 10 ×1 (best on MBPP-JS 101-200) | 70.2% | +0 −7 | |
| 10 experts per token | 73.3% | +3 −5 | 59.8% (+7 −8) |

Steering and routing edits change what the model does, not what it can do. On a model that is
already good at JavaScript we found nothing to unlock with forward passes alone.
