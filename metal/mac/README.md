# Flash Engine (menu bar app)

DeepSeek-V4.1 Flash (1-bit, `models/dsv41`) as a macOS menu bar app. The vendored llama.cpp server runs
**in the app's own process** and serves an OpenAI-compatible API plus llama.cpp's browser chat:
`http://127.0.0.1:8095/v1`, model `deepseek-v4.1-flash`. It uses the fastest settings we measured: dense layers
on the GPU, experts on the CPU, `-t 9 --poll 0 -b/-ub 8192`, one slot, and expert top-p 0.7 unless exact mode
is on.

```sh
metal/mac/build-app.sh                 # build + install to /Applications (quits a running copy first)
NO_INSTALL=1 metal/mac/build-app.sh    # build only: build_app/Flash Engine.app
MODEL=/path/to/…-00001-of-00005.gguf metal/mac/build-app.sh   # default model (else models/dsv41/UD-IQ1_S/… in the repo)
```

- **Left click**: the stats panel. It shows the state (loading / ready / reading prompt / writing), writing tok/s
  (live, last answer, average) with a 2-minute graph, prompt tok/s, the Mac's RAM, swap and the engine's own
  memory, heat (macOS thermal state) and SSD read rate. Settings: context (8K–64K), exact model, launch at
  login. Changing the context or exact mode reloads the model.
- **Right click**: Stop / Start, Restart, Open Chat in Browser, Copy API URL, Show Server Log,
  Choose Model File…, Quit.
- **Icon**: a brain in a chip. It fills up while the model loads, turns grey when stopped and red on an error.
  It's tinted by heat: yellow when warm, orange when hot, red when critical. At critical, macOS also shows a
  notification.
- The model starts loading when the app opens (about 40–50 s, longer when its pages have left the cache). If
  port 8095 is already taken (e.g. by a `llama-server` you started yourself), the app shows an error and does not load.
- Log: `~/Library/Logs/FlashEngine/server.log`, plus the previous run's log in `server.old.log`.
- Settings are stored in UserDefaults (`local.bigllm.flashengine`). The model is the one chosen with
  *Choose Model File…*, otherwise the default set at build time.

## How it's built

- `FlashEngine/Engine/flash_engine.{h,cpp}`: a small C interface (start / stop / status) around
  `llama_server(params, …)` from `third_party/llama.cpp/tools/server`. CMake target `flashengine`
  (`-DBIGLLM_APP=ON`). It's built as one dylib with llama.cpp and ggml linked in statically, the Metal shaders
  embedded, and the llama.cpp web chat embedded (prebuilt UI `b12431`, which matches our llama.cpp commit
  `a946eb5`).
- `FlashEngine/App/*.swift`: the AppKit/SwiftUI app (`swiftc`, no Xcode project). The icons are drawn in code
  (`Icons.swift`). The build script runs `FlashEngine --make-icon` to write the app icon, and
  `--make-glyphs DIR` renders the menu bar icon in each state for checking.
- The app is ad-hoc signed. Its bundle id is `local.bigllm.flashengine`.

Changes to llama.cpp that the in-process engine needed (the command-line tools never run into these, since
they load one model per process):

- `tools/server/flash-stats.h`: live counters the app reads (tokens written, prompt tokens, busy slots,
  last speeds, ready flag, load progress), plus a cancel flag that makes Stop abort a load in progress.
- `server.cpp`: the stop handler is guarded by a mutex and cleared when the server returns, so it can be
  stopped from another thread and started again in the same process.
- `llama-prefetch`: a freed model now unregisters its file mappings from the expert prefetcher. Before
  this, an in-process restart kept the stale address ranges, and writing dropped from ~4.8 to ~2.0 tok/s.
- `LLAMA_EXPERT_TOP_P` is read on every graph build instead of once per process, so exact mode applies
  after a reload.

Limits: Stop during the first ~40 s of a load only takes effect when the read-ahead call (`madvise`
over the 233 GB of model files) returns. Until then the load progress is an estimate based on the
previous load's duration.
