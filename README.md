# big-model-small-device

**Run language models that are much bigger than your device's memory, by reading the weights from flash
storage as they are needed.**

| Device | Model | Model file | RAM | Speed |
|---|---|---|---|---|
| MacBook Air M5 (fanless) | DeepSeek-V4.1-Flash (763B MoE, 1-bit), our llama.cpp fork | 233 GB | 32 GB | **6.5 tok/s** cool, ~4.4 over 30 minutes |
| MacBook Air M5 (fanless) | Mistral 5 Flash Preview (422B MoE, 1-bit), our llama.cpp fork | 92 GB | 32 GB | **2.0–2.8 tok/s** writing in chat, 37 tok/s prompts |

- **Mac:** a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with expert prefetch. **Flash Engine**
  is a menu bar app that runs it in-process and serves an OpenAI-compatible API plus a browser chat.
  The same fork also runs Mistral 5 Flash Preview at 1 bit (see [below](#mistral-5-flash-preview-on-the-mac)).
- **CUDA (experimental):** the same fork on one rented A100 80GB runs Kimi K3.1 Pro (2.8T parameters, 593 GB at
  1 bit) at ~0.8 tok/s, with the experts streamed from a local NVMe disk to the GPU. See [cuda/README.md](cuda/README.md).

---

## What's in the repo

Folders are grouped by the GPU API each part runs on. There is no MLX code: both engines are llama.cpp.

```
setup-mac.sh        one command: model download, build and install of the Mac app
setup-cuda.sh       one command, on a Linux GPU machine: Kimi K3.1 Pro on one 80 GB NVIDIA GPU (experimental)

metal/              Apple GPUs
  mac/              Flash Engine, the menu bar app for DeepSeek-V4.1 (llama.cpp on Metal)
cuda/               NVIDIA GPUs: Kimi K3.1 Pro (2.8T) on one A100 80GB, llama.cpp on CUDA (see cuda/README.md)
third_party/        llama.cpp (pruned: CPU, Metal, CUDA) with our changes: expert prefetch, faster 1-bit kernels,
                    in-process restarts, Mistral 5 (NemoChonk) support from upstream. Shared by metal/mac and cuda.
scripts/            helpers for the setup scripts
```

## The Mac engine

DeepSeek-V4.1-Flash-1017 has 763B parameters. Unsloth's 1-bit `UD-IQ1_S` file is 233 GB, about seven times the
Mac's RAM. Stock llama.cpp runs it at **0.8 tok/s**, because the expert weights come in through page faults,
16 KB at a time. With these changes it runs at **6.5 tok/s**:

- **Expert prefetch.** As soon as a layer's router picks its experts, 8 reader threads `pread()` the missing
  1 MB pieces into the page cache and touch the pages, so the matmuls neither wait for the SSD nor take the page
  faults themselves. For prompts, the next layer's experts are guessed and read ahead too.
- **The split.** The dense layers run on the GPU and the experts on the CPU (`-ngl 99 --cpu-moe`). GPU work the
  experts don't need runs during the CPU part.
- **Faster 1-bit kernels.** Rewritten ARM kernels for IQ1_S and IQ2_XXS (8-byte index loads): bit-identical
  output, 1.3–2.1× faster per core.
- **Fewer settings, better ones.** `--poll 0` (+19%: spinning threads were starving the thread that drives the GPU),
  `-t 9`, and prompt batches of 8,192 (long prompts read 2.5× faster: ~80 tok/s).
- **Top-p over experts (on by default, lossy).** Within a token, experts whose router weights come after the first
  70% are skipped. That gives +28% speed (5.1 → 6.5 tok/s) for +9.5% perplexity. Exact mode is one switch away.

What the numbers mean in practice: 6.5 tok/s is a cool Mac. The Air has no fan, and after half an hour of writing
it settles at ~4.4 tok/s. Two requests at once give 7.8 tok/s in total.

## Mistral 5 Flash Preview on the Mac

Mistral 5 Flash Preview (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) is a 422B mixture-of-experts model with
24B parameters active per token: Gated DeltaNet layers, sparse attention picked by an indexer, and experts that
work in a smaller latent space. Mistral lists 8×H100 as its hardware. Xylolabs' 1-bit `IQ1_S` GGUF is 92 GB, about
three times the Mac's RAM, and it runs on the same fork: the architecture comes from upstream llama.cpp
(PR #35028), and the expert prefetch above works for its MoE layers unchanged.

Measured on the 32 GB MacBook Air M5, through `llama-server` with Mistral's chat template, the same three
questions at temperature 0 (a short explanation, a Python function, three tips; reasoning effort low):

| mode | written | writing speed |
|---|---|---|
| expert top-p 0.7 (default) | 1,362 tokens | **2.16 tok/s** (2.0–2.8 per answer) |
| exact (`LLAMA_EXPERT_TOP_P=0`) | 1,247 tokens | 1.73 tok/s (1.6–2.0 per answer) |

Prompts read at 37.5 tok/s (2,947 tokens). Each token needs about 1.4 GB of experts at 1 bit, and the SSD supplies
whatever isn't already in memory. **Expert top-p**, on by default as for DeepSeek, drops a token's weakest experts
once the stronger ones hold 70% of the routing weight: 38% fewer experts are read. Measured against exact mode on
WikiText-2, it gives KL divergence 0.20 and the same top token 80% of the time (0.8: KL 0.11, 86%, and 27% fewer
experts), with no rise in perplexity. That is small next to what 1-bit costs already: Xylolabs measures this `IQ1_S`
at 62% top-token agreement with the 4-bit model. On repetitive text the gain is bigger (3.7 vs 2.2 tok/s), because the
smaller set of experts it keeps using stays in memory.

What didn't help: prompt batches of 8,192 (prompts +13%, but the larger buffers take memory from the experts and
writing slows down by a quarter), and removing the 128 least used experts of each layer (97.6% of the picks on a
mixed calibration text stay covered and the file shrinks to 72 GB, but the dropped experts were rarely read
anyway: SSD reads fell only 9%, and the pruned model was not faster).

```bash
# the model: 3 files, 92 GB
huggingface-cli download Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF --include "IQ1_S/*" --local-dir models/mistral5-flash

cmake -S . -B build_llama -DBIGLLM_LLAMACPP=ON && cmake --build build_llama -j --target llama-server
LLAMA_EXPERT_PREFETCH=1 build_llama/llama/server/llama-server \
    -m models/mistral5-flash/IQ1_S/NemoChonk-Flash-422B-A24B-Preview-IQ1_S-00001-of-00003.gguf \
    --alias mistral-5-flash --port 8096 -ngl 99 --cpu-moe -t 9 --poll 0 -c 8192 -b 2048 -ub 2048 \
    --jinja --chat-template-file third_party/llama.cpp/models/templates/mistralai-NemoChonk.jinja --special
```

The GGUF has no chat template of its own, so pass the file above, or the server falls back to a generic one and
the model never stops. Set the reasoning effort per request with
`"chat_template_kwargs": {"reasoning_effort": "low"}` (`low`, `high` or `max`), and use Mistral's sampling:
temperature 1.0, top-p 1.0, min-p 0.005. Add `LLAMA_EXPERT_TOP_P=0` for exact output. The model is under the
Mistral 5 Ecosystem Open-Weight License.

## The apps

### Flash Engine (Mac)

<img src="docs/images/flash-engine-icon.png" width="64" align="right" alt="Flash Engine icon">

A menu bar app that loads DeepSeek-V4.1 when it opens and serves `http://127.0.0.1:8095/v1` (OpenAI-compatible:
chat completions, streaming, tool calls, with thinking in `reasoning_content`) plus llama.cpp's browser chat.

- **Left click:** state, live tok/s with a 2-minute graph, prompt speed, RAM, swap, heat and SSD reads. Settings:
  context size, exact mode, launch at login.
- **Right click:** Stop / Start, Restart, Open Chat in Browser, Copy API URL, Show Server Log, Choose Model File…,
  Quit.
- **The icon** fills up while the model loads, goes grey when stopped, and turns yellow, orange or red as the Mac
  heats up. At critical heat, macOS shows a notification.

<p align="center"><img src="docs/images/flash-engine-panel.png" width="320" alt="Flash Engine stats panel"></p>

## Getting started

### The easy way: one script each

Open **Terminal**, go to this folder and run the script. It checks what your Mac is missing and explains it, asks
before it downloads or installs anything, then builds and installs the app. Running it again is safe: downloads
resume and finished steps are skipped. Tools the Mac lacks (cmake) go into `.tools/` inside this folder, never
system-wide.

```bash
git clone https://github.com/DropieIon/big-model-small-device.git
cd big-model-small-device

./setup-mac.sh        # Mac: downloads DeepSeek-V4.1 (233 GB), builds Flash Engine, puts it in the menu bar
```

On a Linux machine with an 80 GB NVIDIA GPU (e.g. a rented A100), `./setup-cuda.sh` does the same for Kimi K3.1
Pro: see [cuda/README.md](cuda/README.md).

| `./setup-mac.sh` | |
|---|---|
| You need | Apple Silicon Mac, 32 GB RAM, ~240 GB free |
| It installs | Apple's command line tools if missing (asks first), cmake |
| Takes | the download (233 GB: ~1.5 h at 50 MB/s) + ~5 min |
| Options | `--model FILE` a model you already have, `-y` yes to everything |

### By hand

<details>
<summary>Mac: the same steps as <code>setup-mac.sh</code></summary>

You need an Apple Silicon Mac with 32 GB of RAM, ~240 GB free on the SSD, Xcode's command line tools and cmake.

```bash
# the model: 5 files, 233 GB
pip install -U "huggingface_hub[cli]"
huggingface-cli download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-IQ1_S/*" --local-dir models/dsv41

# build Flash Engine and install it in /Applications (the first build takes a few minutes)
metal/mac/build-app.sh
open "/Applications/Flash Engine.app"
```

If the model is somewhere else, set `MODEL=/path/to/…-00001-of-00005.gguf metal/mac/build-app.sh`, or choose the file
from the app's right-click menu. Details: [metal/mac/README.md](metal/mac/README.md).

Without the app (llama.cpp's own tools, same settings):

```bash
cmake -S . -B build_llama -DBIGLLM_LLAMACPP=ON && cmake --build build_llama -j --target llama-server
build_llama/llama/server/llama-server -m models/dsv41/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf \
    --alias deepseek-v4.1-flash --port 8095 -ngl 99 --cpu-moe -t 9 --poll 0 -c 32768 -b 8192 -ub 8192 \
    --jinja --reasoning-format deepseek
```
</details>

## How to run

### Flash Engine (Mac)

1. Open **Flash Engine** from /Applications (or Spotlight). Its icon appears in the menu bar and the model starts
   loading. That takes about 45 s, longer the first time after a restart while macOS reads the files. The icon
   fills up as it loads, and the panel (left click) shows **Ready** when it's done.
2. **Chat in the browser:** right-click the icon → *Open Chat in Browser*, or go to <http://127.0.0.1:8095>.
3. **Use it from code:** any OpenAI client works. Point it at `http://127.0.0.1:8095/v1`, use the model
   `deepseek-v4.1-flash`, and any API key:

   ```bash
   curl http://127.0.0.1:8095/v1/chat/completions -H "Content-Type: application/json" -d '{
     "model": "deepseek-v4.1-flash",
     "messages": [{"role": "user", "content": "Explain flash storage in two sentences."}]
   }'
   ```

   ```python
   from openai import OpenAI
   client = OpenAI(base_url="http://127.0.0.1:8095/v1", api_key="none")
   r = client.chat.completions.create(model="deepseek-v4.1-flash",
                                      messages=[{"role": "user", "content": "Hello!"}])
   print(r.choices[0].message.content)            # the answer
   print(r.choices[0].message.reasoning_content)  # the model's thinking
   ```

   Streaming (`stream=True`) and tool calls (`tools=[…]`) work too. One request runs at a time; a second one waits.
4. **Watch it work:** left-click the icon to see the writing speed live, memory, heat and SSD reads. The icon turns
   yellow, orange or red as the Mac heats up, and a cool Mac is ~30% faster than a warm one.
5. **Stop it** to free the memory: right-click → *Stop* (the icon goes grey; *Start* loads the model again), or
   *Quit Flash Engine*. The log is at `~/Library/Logs/FlashEngine/server.log` (right-click → *Show Server Log*).

## Caveats

- **The speeds are from our own machines** and depend on heat: a warm fanless Air writes ~30% slower than a cool
  one.
- **1-bit is lossy.** DeepSeek's `UD-IQ1_S` and Mistral 5 Flash's `IQ1_S` answer coherently in our tests, but they
  are not the full-precision models (Xylolabs measures 62% top-1 agreement with the 4-bit reference for that
  `IQ1_S`). Expert top-p, on by default for both, adds to that; `LLAMA_EXPERT_TOP_P=0` is exact.
  Expert top-p adds +9.5% perplexity on top; turn on exact mode if that matters.
- **Flash Engine:** Stop during the first ~40 s of a load (one long read-ahead call over the 233 GB) takes effect
  only when that call returns.

## License

MIT, see [LICENSE](LICENSE). llama.cpp in `third_party/llama.cpp` is MIT too (its own
[LICENSE](third_party/llama.cpp/LICENSE)).

Earlier versions of this repository also held our own iPhone engine and app (`metal/iphone`). They are no longer
part of it; the commits before the removal keep them, under the licenses stated there.

## Special thanks

This builds on the work of many people:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml** (Georgi Gerganov and contributors): the Mac
  engine is their code with a few changes, and the Metal backend, GGUF and the IQ quantizations are theirs.
- **[Unsloth](https://huggingface.co/unsloth)** for the 1-bit dynamic GGUF of DeepSeek-V4.1-Flash, which makes a
  763B model fit on a laptop SSD at all, **[Xylolabs](https://huggingface.co/Xylolabs)** for the calibrated 1-bit
  GGUF of Mistral 5 Flash Preview, and **[KarLexAI](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF)** for
  the 1-bit GGUF of Kimi K3.1 Pro.
- **[Hugging Face](https://huggingface.co)** for hosting all of the models.
- **The model makers:** [DeepSeek](https://github.com/deepseek-ai) for DeepSeek-V4.1, [Moonshot AI](https://github.com/MoonshotAI)
  for Kimi K3.1 Pro and [Mistral AI](https://huggingface.co/mistralai) for Mistral 5 Flash, all with open weights.
- **The ideas:** Apple's ["LLM in a Flash"](https://arxiv.org/abs/2312.11514) paper (Alizadeh et al., 2023), the
  starting point for reading weights from flash; [flash-moe](https://github.com/danveloper/flash-moe), the
  closest project to ours, streaming Qwen3.5-397B experts on a MacBook.

## Author

Ion Ciubotaru ([@DropieIon](https://github.com/DropieIon))
