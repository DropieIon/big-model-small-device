# cuda/: Kimi K3.1 Pro on one NVIDIA GPU

Goal: run [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (2.8T parameters, 104B active per token)
on **one A100 80GB**, rented by the hour. This is the same idea as the Mac: the model is several times bigger than the
machine's memory, so the routed experts stay on the NVMe disk and each token reads only the ones it picks.

**Status: runs at ~0.8 tok/s on one A100 80GB** (exact, experts computed on the GPU), measured 2026-11-30. See
"Measured" below.

## The model in numbers

From the GGUF header of `KarLexAI/Kimi-K3.1-Pro-GGUF`, `KLX-IQ1_S` (14 files, 592.7 GB), read over HTTP:

| | |
|---|---|
| architecture | `kimi-k31`: 93 layers, KDA linear attention with DSA (MLA + lightning indexer) every 4th layer |
| experts | 896 routed (16 per token) + 2 shared, latent MoE (`expert_latent_length` 3584) |
| routed experts | **543.5 GB** (IQ1_S gate/up, IQ1_S + IQ2_XXS down): ~6.6 MB per expert per layer |
| everything else | **49.2 GB** (attention, shared experts, embeddings) |
| read per token | 16 experts × 92 MoE layers × 6.6 MB ≈ **9.7 GB** of experts |

The vendored llama.cpp (`third_party/llama.cpp`, upstream `a946eb5`) already has `kimi-k31`
([#31779](https://github.com/ggml-org/llama.cpp/pull/31779), merged 2026-11-06), and its CUDA backend has every op
the graph uses (gated delta net, ssm_conv, lightning indexer).

## How it runs

```
GPU (80 GB)      attention, shared experts, embeddings: 49 GB, plus the KV cache and compute buffers
RAM (≥117 GB)    page cache: the experts used recently
NVMe             all 544 GB of routed experts, read by the expert prefetcher as soon as a layer's router picks them
```

`llama-server -ngl 99 --n-cpu-moe 93 --moe-cache-mib 20480 --moe-cache-cpu-share 0`: the routed experts live in the
memory-mapped files, and llama.cpp's MoE cache keeps the most used ones in the VRAM the other weights leave free
(~20 GB on an 80 GB card). Every other expert a token picks is uploaded to the GPU and computed there. Our expert
prefetcher (see [third_party/README.md](../third_party/README.md)) works on Linux too: reader threads `pread()` the
chosen experts into the page cache as soon as the router picks them.

Computing the experts on the CPU instead (`--moe-cache-mib 0`) is 2–6× slower: x86 has none of our faster ARM 1-bit
kernels, so ~9.7 GB of IQ1_S math per token keeps every core busy. Expert top-p (`LLAMA_EXPERT_TOP_P`) only works on
the CPU path for now; with the MoE cache it has no effect.

## Running it on RunPod

1. Create a pod: **1× A100 SXM 80GB**, a CUDA *devel* image (e.g. `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`),
   a **container disk of 700 GB and no volume**, and **HTTP port 8095** exposed. The container disk is local NVMe
   (6.9 GB/s measured). The pod volume at `/workspace` was a network filesystem on the host we tried, and reading the
   model from it was many times slower. If you can, pick a machine with more RAM (`minRamPerGpu`).
2. In the pod's terminal:
   ```bash
   git clone https://github.com/DropieIon/big-model-small-device && cd big-model-small-device
   ./setup-cuda.sh
   ```
   It checks the GPU and the CUDA compiler, downloads the model (593 GB; resumes if stopped), builds llama.cpp for
   your GPU and starts the server.
3. Use it at `https://<pod id>-8095.proxy.runpod.net`: the browser chat, or any OpenAI client with base URL
   `…/v1` and model `kimi-k3.1-pro`. `cuda/run-server.sh` starts it again later.

**Terminate the pod when you're done**: an A100 bills by the hour (in November 2026, $1.39/h community and $2.19/h
secure for the SXM). Stopping wipes a container disk anyway, and the model downloads again in 4–30 minutes depending
on the data center.

## Other engines we looked at (November 2026)

| | K3.1 Pro | one GPU, experts streamed from disk |
|---|---|---|
| **vLLM** | supported on multi-GPU nodes ([recipes](https://recipes.vllm.ai/moonshotai/Kimi-K3)) | no. Expert offload is an open RFC ([#38256](https://github.com/vllm-project/vllm/issues/38256)): host RAM only, the disk tier is planned. Another RFC ([#63666](https://github.com/vllm-project/vllm/issues/63666)) is Intel XPU only |
| **SGLang + KTransformers** | no K3/K3.1 recipe (kt-kernel names Kimi-K2) | CPU experts are loaded into RAM: 544 GB of experts don't fit in a 117 GB pod |
| **[Argodrive DS4](https://argonautlabs.ai/research/kimi-k31-single-gpu.html)** (a ds4 derivative) | yes, experimental | yes: MXFP4 experts (1.45 TB) streamed with `O_DIRECT` from 4–5 NVMe drives into a GPU and pinned-RAM cache. ~1.9–2 tok/s on one 96 GB RTX PRO 6000 |
| **llama.cpp (this folder)** | yes | yes, through mmap + our prefetcher; the 1-bit GGUF reads ~3× fewer bytes per token than MXFP4 |

Ideas worth borrowing from Argodrive ([source](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1), MIT) if
the disk turns out to be the limit: a GPU-side expert cache in the spare VRAM, a pinned host pool, and `O_DIRECT`
reads instead of going through the page cache.

## Measured

RunPod, 1× A100 SXM 80GB (secure cloud), 250 GB RAM. Exact mode, 3 prompts of 8–18 tokens, 96 tokens written each,
greedy (2026-11-30). Repeat with `cuda/bench.sh`.

| where the experts are computed | model on | CPUs | load | writing tok/s | prompt tok/s |
|---|---|---|---|---|---|
| CPU, stock (`LLAMA_EXPERT_PREFETCH=0`) | network volume | 28 | 1,311 s | 0.24 / 0.27 / 0.28 | 0.1–0.2 |
| CPU + expert prefetch | network volume | 28 | 1,421 s | 0.33 / 0.36 / 0.42 | 0.2–0.4 |
| CPU, stock | local NVMe | 14 | 418 s | 0.14 / 0.14 / 0.14 | 0.1 |
| CPU + expert prefetch | local NVMe | 14 | 406 s | 0.14 | 0.1 |
| **GPU, 20 GB MoE cache in VRAM** (+ prefetch) | local NVMe | 14 | 370 s | **0.79 / 0.80 / 0.79** | 0.8–1.4 |
| GPU, 25% of misses on the CPU | local NVMe | 14 | 361 s | 0.48 / 0.47 / 0.48 | 0.4–0.5 |

All the answers are coherent ("…the 15th century with Johannes Gutenberg's invention of movable type…"). The CPU runs
wrote the same text word for word. The GPU runs differ from them after a few words, because the GPU kernels round
differently. The GPU path uses 73.9 GB of VRAM: 53.8 GB of weights plus the cache.

What limited each setup:

- **Network volume (`/workspace` here was MooseFS over FUSE):** the read path. Direct reads did 3.3 GB/s, but the
  page cache path that llama.cpp and the prefetcher use did 0.16 GB/s with `mmap` and stalled with buffered `pread`.
  The ~1.4 GB per token that wasn't in RAM came in at ~0.5 GB/s. Every load also read all 593 GB through that path.
- **Local NVMe, experts on the CPU:** the CPU. llama-server used all 14 cores while I/O pressure stayed under 1%.
  x86 has none of our faster ARM 1-bit kernels, so 9.7 GB of IQ1_S math per token takes ~7 s.
- **Local NVMe, experts on the GPU:** the GPU was only ~16% busy. Most of the time goes to bringing ~1.3 GB per
  token of missed experts from the disk into the page cache and over to the GPU.

Next ideas: `O_DIRECT` reads into a pinned buffer that uploads straight to the GPU (no page cache, as Argodrive does);
expert top-p on the MoE cache path; and skipping the full read of the model at load.
