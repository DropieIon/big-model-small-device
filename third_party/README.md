# third_party/llama.cpp: the Mac engine

A pruned copy of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, © the ggml authors) at upstream commit
`a946eb541a6d3051496bdcc451a0fa85772b8dfd` (2026-11-16), which already supports DeepSeek-V4.1-Flash-1017
(`deepseek41`). It runs Unsloth's 1-bit GGUF (`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, `UD-IQ1_S`, 233 GB) on a
32 GB Mac by streaming the experts from the SSD.

**Kept:**
- `ggml` (CPU, Metal, CUDA, BLAS and RPC backends only; CUDA for `cuda/`), `src`, `include`, `common`, `vendor`, `cmake`
- `tools/completion`, `tools/llama-bench`, `tools/quantize`, `tools/perplexity`, `tools/server` (+ `tools/mtmd`)
- from `tools/ui`, only the CMake file and templates. The web chat itself is downloaded at build time, only for
  the Flash Engine app.
- `examples/speculative-simple`

**Removed:** docs, tests, the vocab test models and the other GPU backends.

Build it from the repository root:

```bash
cmake -S . -B build_llama -DBIGLLM_LLAMACPP=ON
cmake --build build_llama -j --target llama-server llama-completion llama-bench
```

## Our changes

**Expert prefetch** (`src/llama-prefetch.{h,cpp}`). It hooks into `src/llama-model-loader.cpp`, which registers
each mmap'd file, and `src/llama-graph.cpp`, where `build_moe_ffn` adds a CPU op after each layer's router.
`src/models/deepseek41.cpp` has the next-layer guess for prompts.

How it works: as soon as a layer's experts are chosen, reader threads `pread()` the missing 1 MB pieces of their
gate/up/down slices into the page cache and touch every page. The expert matmuls then neither wait on the SSD
16 KB at a time nor take the page faults themselves. Values don't change: the same text comes out with it on and
off.

| setting (env) | default | |
|---|---|---|
| `LLAMA_EXPERT_PREFETCH` | 1 | 0 turns it off |
| `LLAMA_EXPERT_PREFETCH_THREADS` | 8 | reader threads; with `-t 9`, 8 is 3% faster than 16, and 32 is worse |
| `LLAMA_EXPERT_PREFETCH_CHUNK_KB` | 1024 | read size; 256 is the same, 4096 is worse |
| `LLAMA_EXPERT_PREFETCH_TOUCH` | 1 | map the pages from the reader threads |
| `LLAMA_EXPERT_PREFETCH_SAMPLE` | 1 | check only a chunk's first and last page for residency (0: every page) |
| `LLAMA_EXPERT_PREFETCH_AHEAD` | 2 | guess the next layer's experts with its router: 0 off, 1 always, 2 prompts only |
| `LLAMA_EXPERT_PREFETCH_K` | 4 | experts guessed for the next layer |
| `LLAMA_EXPERT_PREFETCH_ROWS` | 1 | read the Engram table rows (103 GB, scattered) with the reader threads before the gather; long prompts +18% |
| `GGML_METAL_DIRECT_UPLOAD` | 1 | uploads ≥ 1 MB into a shared Metal buffer are copied straight in by several threads (long prompts +20%) |
| `GGML_SCHED_SPLIT_TAIL` | 1 | GPU work the CPU split doesn't need (shared expert, KV compression, mixes) runs while the CPU computes the experts |
| `LLAMA_EXPERT_TOP_P` | 0.7 | **lossy:** keep the strongest expert, drop the rest once the weights before them reach p (+28% writing, +9.5% perplexity); 0 = exact |

**Faster 1-bit kernels.** The ARM `ggml_vec_dot_iq1_s_q8_K` and `ggml_vec_dot_iq2_xxs_q8_K` read their index bytes
with 8-byte loads and vectorize the per-block scales. The output is bit-identical, and they're 1.3–1.4× faster on
a P core and 1.8–2.1× on an E core.

**For the in-process app (Flash Engine).** The command-line tools never hit these, because they load one model
per process:

- `tools/server/flash-stats.h`: live counters the app reads, plus a flag that cancels a load in progress.
- `tools/server/server.cpp`: the stop handler is guarded by a mutex and cleared when the server returns, so the
  server can be stopped from another thread and started again in the same process.
- The prefetcher forgets a model's file mappings when the model is freed. Without this, an in-process restart
  wrote at ~2.0 instead of ~4.8 tok/s.
- `LLAMA_EXPERT_TOP_P` is read on every graph build, so switching exact mode on or off takes effect after a
  reload.

## Measured progress (MacBook Air M5, 32 GB, cooled before each run)

| step | writing tok/s |
|---|---|
| upstream, CPU, plain mmap | 0.80 |
| + expert prefetch, reader threads touch the pages | 1.58 |
| dense layers on the GPU, experts on the CPU (`-ngl 99 --cpu-moe`) | 2.94 |
| + `--poll 0` (spinning threads were starving the thread that drives the GPU) | 4.12 |
| + faster IQ1_S / IQ2_XXS kernels | 4.53 |
| + GPU work overlapped with the CPU experts | 4.97 |
| + `-t 9`, 8 reader threads (exact model) | **5.12** |
| + expert top-p 0.7 (lossy) | **6.55–6.62** |

Some ideas were tried and dropped because they didn't help:

- upstream's MoE cache
- locking the dense or hot weights in RAM
- experts on the GPU
- requantizing the dense layers to Q4_K
- speculative decoding with a draft model: verifying k tokens reads the experts of all k
