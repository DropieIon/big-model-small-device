# big-model-small-device

**Run language models that are much bigger than your device's memory, by reading the weights from flash
storage as they are needed.**

| Device | Model | Model file | RAM | Speed |
|---|---|---|---|---|
| iPhone 17 Pro | Qwen3.6-35B-A3B (MoE, 4-bit), our own engine | 20 GB | 12 GB | **10–16 tok/s** writing |
| MacBook Air M5 (fanless) | DeepSeek-V4.1-Flash (763B MoE, 1-bit), our llama.cpp fork | 233 GB | 32 GB | **6.5 tok/s** cool, ~4.4 over 30 minutes |

Two engines and two apps:

- **iPhone:** a C++ inference engine written from scratch. It streams one attention head, MLP slice or expert at
  a time from the phone's SSD, and keeps the most valuable parts pinned in RAM. **Big Model Small Phone** is a
  SwiftUI chat app with an agent mode: web search, a JavaScript sandbox, files and a real Alpine Linux shell.
- **Mac:** a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with expert prefetch. **Flash Engine**
  is a menu bar app that runs it in-process and serves an OpenAI-compatible API plus a browser chat.
- **CUDA (experimental):** the same fork on one rented A100 80GB runs Kimi K3.1 Pro (2.8T parameters, 593 GB at
  1 bit) at ~0.8 tok/s, with the experts streamed from a local NVMe disk to the GPU. See [cuda/README.md](cuda/README.md).

---

## What's in the repo

Folders are grouped by the GPU API each part runs on. There is no MLX code: the iPhone engine talks to Metal
directly, and the Mac and CUDA engines are llama.cpp.

```
setup-mac.sh        one command: model download, build and install of the Mac app
setup-iphone.sh     one command: model conversion, build and install of the iPhone app (or a simulator)
setup-cuda.sh       one command, on a Linux GPU machine: Kimi K3.1 Pro on one 80 GB NVIDIA GPU (experimental)

metal/              Apple GPUs
  iphone/           our own engine and the iPhone app
    engine/         C++17, NEON, Metal: Qwen3.5/3.6 hybrid models (Gated DeltaNet + gated attention), Qwen MoE,
                    MTP speculative decoding, an experimental GLM-5.3 path, BPE tokenizer, flash streaming
    tools/          glmconvert: Hugging Face safetensors → .glms (local folder or straight from huggingface.co)
                    glmcli: runs a .glms model on the Mac, with the phone's memory limits if you want
    tests/          reference-logit checks against transformers, plus kernel, tokenizer, speculation, state and GPU tests
    ios/            the iPhone app (SwiftUI + an Obj-C++ bridge to the engine), its UI tests, the Linux sandbox
  mac/              Flash Engine, the menu bar app for DeepSeek-V4.1 (llama.cpp on Metal)
cuda/               NVIDIA GPUs: Kimi K3.1 Pro (2.8T) on one A100 80GB, llama.cpp on CUDA (see cuda/README.md)
third_party/        llama.cpp (pruned: CPU, Metal, CUDA) with our changes: expert prefetch, faster 1-bit kernels,
                    in-process restarts. Shared by metal/mac and cuda.
scripts/            helpers for the setup scripts
```

## The iPhone engine

A 35B model in 4-bit is 20 GB, and the phone has 12 GB of RAM, of which an app gets well under 8. So the
model can't be loaded. Instead it is **read**, piece by piece, for every token.

- **A file laid out for streaming.** `glmconvert` rewrites a Hugging Face checkpoint into a `.glms` file of 4 KiB-aligned
  groups. A group is one attention head (with its slice of the output projection), one MLP slice, one expert or one
  chunk of the output head. Every token reads the same groups in the same order, so a read-ahead plan keeps the
  SSD busy up to 256 MB ahead of the computation.
- **Pinning.** What fits is kept in RAM, most valuable first: the output head, the MTP head, attention, and the
  experts that are used most. Everything else is read with `F_NOCACHE` each time it is needed, so iOS's page
  cache doesn't compete with the pinned set.
- **MoE experts.** Only 8 of the 256 experts in a layer (plus one shared expert) run for each token. While a layer runs, the engine guesses
  the next layer's experts and starts reading them early.
- **MTP speculative decoding.** The model's own multi-token-prediction head guesses the next few tokens, and the main
  model checks up to 4 guesses in one pass, so a pass that reads the weights once can produce several tokens. The
  output is identical to plain decoding. Its guesses come from a frequency-ranked token list that learns the
  conversation's words.
- **Kernels.** Q4/Q8 weights with int8 activations and ARM `SDOT`, SME on the A19 Pro for attention, and Metal
  (MPS, bit-identical to the CPU) to read long prompts.

**Measured on an iPhone 17 Pro** with Qwen3.6-35B-A3B in 4-bit:

| run | prompt | written | speed | energy |
|---|---|---|---|---|
| story | short | 4,096 tokens (7.5 min) | 9.1 tok/s (held at 2.1 W by iOS) | 0.23 J/token |
| story, cool phone | short | – | 15.7–16.5 tok/s | 0.23–0.25 J/token |
| long document | 12,819 tokens | 2,599 tokens | 10.5 tok/s | 0.27 J/token |

Over a long run the phone's power limit sets the speed (tok/s ≈ watts ÷ joules per token), so energy per token
matters as much as raw speed. The dense Qwen3.8-27B (15.4 GB) also runs, but it reads ~7 GB from flash for every
token, so it is much slower: 0.40 s/token on a Mac set up with the phone's limits. It hasn't been benchmarked on
the phone.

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

## The apps

### Big Model Small Phone (iPhone)

A chat app around the engine: pick a `.glms` file from Files, or copy one in through Finder. Chats are saved and
the conversation state is restored instantly. Replies keep going in the background (iOS 26). Live stats show
tok/s, flash reads, guesses, heat and energy per token. **Agent mode** gives the model tools:

- `web_search` (Brave Search with your own API key, or DuckDuckGo and Wikipedia without one) and `fetch_url`
- `run_javascript`
- `read_file`, `write_file`, `list_files`
- `run_shell`: Alpine Linux 3.24 (ARM64) running inside the app through
  [ios-linuxkit](https://github.com/rcarmo/ios-linuxkit), an AArch64 fork of [iSH](https://github.com/ish-app/ish).
  It has `apk`, Python and the rest, and no JIT or VM is needed.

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

Open **Terminal**, go to this folder and run the script for the device you want. Each script checks what your Mac
is missing and explains it, asks before it downloads or installs anything, then builds and installs the app.
Running it again is safe: downloads resume and finished steps are skipped. Tools the Mac lacks (cmake, XcodeGen)
go into `.tools/` inside this folder, never system-wide.

```bash
git clone https://github.com/DropieIon/big-model-small-device.git
cd big-model-small-device

./setup-mac.sh        # Mac: downloads DeepSeek-V4.1 (233 GB), builds Flash Engine, puts it in the menu bar
./setup-iphone.sh     # iPhone: makes the 35B model (~20 GB), builds the app, installs it and the model on your iPhone
```

On a Linux machine with an 80 GB NVIDIA GPU (e.g. a rented A100), `./setup-cuda.sh` does the same for Kimi K3.1
Pro: see [cuda/README.md](cuda/README.md).

| | `./setup-mac.sh` | `./setup-iphone.sh` |
|---|---|---|
| You need | Apple Silicon Mac, 32 GB RAM, ~240 GB free | Apple Silicon Mac with [Xcode](https://apps.apple.com/app/xcode/id497799835) (free) signed in to your Apple ID (*Xcode → Settings → Accounts*; a free Apple ID works), ~25 GB free; an iPhone with 12 GB RAM (iPhone 17 Pro) and ~25 GB free, connected by cable |
| It installs | Apple's command line tools if missing (asks first), cmake | cmake, XcodeGen, Xcode's iOS platform if missing (asks first) |
| Takes | the download (233 GB: ~1.5 h at 50 MB/s) + ~5 min | the conversion (1–3 h: ~70 GB downloaded, ~20 GB written) + ~15 min |
| Options | `--model FILE` a model you already have, `-y` yes to everything | `--model FILE.glms`, `--hf ORG/REPO` another model, `--team ID`, `--simulator` try it in a simulator, `-y` |

On the iPhone, the first time: turn on *Settings → Privacy & Security → Developer Mode* if the script asks, and if
the app doesn't open, trust it in *Settings → General → VPN & Device Management*. With a free Apple ID the app
works for 7 days; then run `./setup-iphone.sh` again (the model stays on the phone).

Web search on the iPhone works without a key (DuckDuckGo, then Wikipedia). To use Brave Search instead, put your
API key in `metal/iphone/ios/GLMPhone/BraveKey.txt` before running the script (git-ignored, bundled into the app).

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

<details>
<summary>iPhone: the same steps as <code>setup-iphone.sh</code></summary>

You need a Mac with Xcode, cmake and [XcodeGen](https://github.com/yonaskolb/XcodeGen), and an iPhone with 12 GB
of RAM (we use an iPhone 17 Pro).

```bash
# 1. build the converter and the desktop runner
cmake -S . -B build && cmake --build build -j

# 2. convert (downloads from huggingface.co as it goes and can resume; ~20 GB out)
./build/glmconvert --hf Qwen/Qwen3.6-35B-A3B --out models/Qwen3.6-35B-A3B-q4.glms

# 3. try it on the Mac first: --pin limits RAM like the phone does
./build/glmcli models/Qwen3.6-35B-A3B-q4.glms -p "What is the capital of France?" -n 64 --pin 6

# 4. the app: set DEVELOPMENT_TEAM (and a bundle ID of your own) in metal/iphone/ios/project.yml, then
cd metal/iphone/ios && xcodegen generate && open BigModelSmallPhone.xcodeproj
```

The first Xcode build runs `metal/iphone/ios/Linux/build.sh`, which downloads and builds ios-linuxkit and an Alpine root
filesystem (both pinned and checksummed). Copy the `.glms` file to the app with Finder (the iPhone's *Files*
tab), or open it from the Files app.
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

### Big Model Small Phone (iPhone)

If you ran `./setup-iphone.sh`, the app and the model are already on the phone: skip to step 3.

1. **Install:** open `metal/iphone/ios/BigModelSmallPhone.xcodeproj`, choose your iPhone as the run destination and press **Run**
   (⌘R). The first time, the iPhone asks you to trust the developer: *Settings → General → VPN & Device
   Management*.
2. **Copy the model in:** connect the phone and open it in Finder → *Files* tab → drag the `.glms` file onto
   **Big Model Small Phone**. A 20 GB copy takes several minutes. You can also keep the file anywhere in the Files
   app.
3. **Load it:** models in the app's folder are listed on the start screen; tap one (e.g. **Qwen3.6-35B-A3B**).
   A model kept elsewhere in Files opens with **Open file**. The app shows its progress while it reads the part of
   the model it keeps in memory.
4. **Chat:** type in *Message*. Past conversations are under *Chats* and the model's thinking can be expanded under
   each answer. Turn **Tools** on or off in *Info* (the ring in the top-right corner, which also
   shows how full the context is): on, the model can search the web, read pages,
   run JavaScript, use the workspace files and an Alpine Linux shell. Off is a plain chat with faster replies.
5. **Watch it work:** *Info → All stats & graphs* shows tok/s, flash reads, guesses, heat and energy per token
   for each reply. Long answers keep going with the screen off if *Keep writing with screen off* is on.

### The iPhone engine on the Mac (`glmcli`)

Useful for trying a converted model, or for measuring before copying it to the phone:

```bash
./build/glmcli models/Qwen3.6-35B-A3B-q4.glms -p "Write a haiku about flash memory." -n 200
#   -n N         tokens to write                -t TEMP     temperature (0 = greedy)
#   --pin GB     RAM to keep weights in (the rest is read from the SSD every token, like the phone)
#   --gpu        read prompts on the GPU        --threads N CPU threads
#   --no-spec    turn off MTP speculation       --raw       no chat template
```

It prints the answer, then s/token, energy per token, how long it waited for flash, and where the time went.

## Tests

```bash
cmake -S . -B build && cmake --build build -j
./build/test_kernels && ./build/test_tokenizer

# exactness against Hugging Face transformers on tiny random models with the real architecture
python3 -m venv venv && venv/bin/pip install torch safetensors transformers
venv/bin/python metal/iphone/tests/make_tiny_qwen.py /tmp/tq path/to/qwen/tokenizer.json
venv/bin/python metal/iphone/tests/add_tiny_mtp.py /tmp/tq /tmp/tq-mtp
./build/glmconvert --model /tmp/tq-mtp --out /tmp/tq.glms --attn bf16 --ffn bf16 --lm bf16
./build/glmcli /tmp/tq.glms --dump-logits $(python3 -c "import json;print(','.join(map(str,json.load(open('/tmp/tq/reference.json'))['ids'])))") --prefill 9 > /tmp/out.json
python3 metal/iphone/tests/check.py /tmp/tq/reference.json /tmp/out.json bf16
./build/test_spec /tmp/tq.glms            # speculative decoding gives exactly the greedy output
./build/test_state /tmp/tq.glms /tmp/tq.state
```

The same checks exist for the MoE (`make_tiny_qwen_moe.py`) and GLM (`make_tiny.py`) architectures. The iPhone UI
tests (`metal/iphone/ios/UITests`) run in the simulator against the models named in `metal/iphone/ios/project.yml`.

## Caveats

- **The speeds are from our own two devices** and depend on heat: a warm fanless Air writes ~30% slower than a cool
  one, and a warm phone is capped by its power limit.
- **1-bit is lossy.** DeepSeek's `UD-IQ1_S` answers coherently in our tests, but it's not the full-precision model.
  Expert top-p adds +9.5% perplexity on top; turn on exact mode if that matters.
- **The GLM-5.3 path** (mHC, Kimi Delta Attention, absorbed MLA) only ever ran on a tiny random model with the
  real architecture.
- **iPhone:** 4-bit quality on the full 27B and 35B wasn't measured with benchmarks, only spot-checked.
- **Flash Engine:** Stop during the first ~40 s of a load (one long read-ahead call over the 233 GB) takes effect
  only when that call returns.

## License

MIT, see [LICENSE](LICENSE), for everything except `metal/iphone/ios/Linux/`. llama.cpp in `third_party/llama.cpp` is
MIT too (its own [LICENSE](third_party/llama.cpp/LICENSE)).

**The iPhone app's Linux sandbox is GPLv3.** `metal/iphone/ios/Linux/build.sh` downloads [ios-linuxkit](https://github.com/rcarmo/ios-linuxkit)
(GPLv3 plus an App Store permission, derived from iSH) and links it into the app. Our glue code in `metal/iphone/ios/Linux/`
compiles against its internals, so it is GPLv3 too ([metal/iphone/ios/Linux/COPYING](metal/iphone/ios/Linux/COPYING)). As a result,
**an iPhone app built with the sandbox is a GPLv3 work**: if you distribute it, you must offer its source under
the GPL. The engines, the converter, the tests and the Mac app don't use it.

## Special thanks

This builds on the work of many people:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml** (Georgi Gerganov and contributors): the Mac
  engine is their code with a few changes, and the Metal backend, GGUF and the IQ quantizations are theirs.
- **[Unsloth](https://huggingface.co/unsloth)** for the 1-bit dynamic GGUF of DeepSeek-V4.1-Flash, which makes a
  763B model fit on a laptop SSD at all, and **[KarLexAI](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF)** for
  the 1-bit GGUF of Kimi K3.1 Pro.
- **[iSH](https://github.com/ish-app/ish)** (Theodore Dubois and contributors) for the idea of a userspace Linux on
  iOS without JIT, and **[ios-linuxkit](https://github.com/rcarmo/ios-linuxkit)** (Rui Carmo) for the AArch64 fork
  the app uses. **[Alpine Linux](https://alpinelinux.org)** for the root filesystem.
- **[Hugging Face](https://huggingface.co)**: [transformers](https://github.com/huggingface/transformers) is the
  reference every test compares against, and [safetensors](https://github.com/huggingface/safetensors) is the
  converter's input. Thanks also for hosting all of the models.
- **[XcodeGen](https://github.com/yonaskolb/XcodeGen)** for keeping the Xcode project out of git.
- **The model makers:** [DeepSeek](https://github.com/deepseek-ai) for DeepSeek-V4.1, [Moonshot AI](https://github.com/MoonshotAI)
  for Kimi K3.1 Pro, the
  [Qwen team](https://github.com/QwenLM) for Qwen3.5/3.6/3.8 and their MTP heads, and [Z.ai](https://github.com/zai-org)
  for GLM, all with open weights.
- **The ideas:** Apple's ["LLM in a Flash"](https://arxiv.org/abs/2312.11514) paper (Alizadeh et al., 2023), the
  starting point for reading weights from flash; [flash-moe](https://github.com/danveloper/flash-moe), the
  closest project to ours, streaming Qwen3.5-397B experts on a MacBook; and
  [PowerInfer-2](https://arxiv.org/abs/2406.06282) for showing what a phone can do with hot and cold weights.

## Author

Ion Ciubotaru ([@DropieIon](https://github.com/DropieIon))
