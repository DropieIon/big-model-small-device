// Hugging Face checkpoint -> .glms converter, usable from the CLI and on-device.
//
// The checkpoint is read through a `Source`: a local directory, or HTTP range
// requests against huggingface.co. With HTTP the raw safetensors never touch
// disk — each tensor is fetched once (LRU-cached in RAM), quantized, and
// appended to the .glms. Output is checkpointed after every layer, so an
// interrupted conversion resumes where it stopped.
#pragma once
#include "format.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace glm {

struct Source {
    virtual ~Source() = default;
    // Whole small file (config.json, tokenizer.json, ...). Throws if missing.
    virtual std::string read_file(const std::string& name) = 0;
    // Byte range of a (large) file.
    virtual void read(const std::string& file, uint64_t off, uint64_t n, void* dst) = 0;
    // Names of the safetensors shards.
    virtual std::vector<std::string> safetensors_files() = 0;
    std::atomic<uint64_t> bytes_read{0};
};

std::unique_ptr<Source> make_dir_source(const std::string& dir);

// `fetch(url, off, n, dst)` must fill dst with bytes [off, off+n) of url;
// `fetch_all(url)` returns the whole body. Both throw on failure (after retries).
struct HttpFetcher {
    std::function<void(const std::string& url, uint64_t off, uint64_t n, void* dst)> fetch;
    std::function<std::string(const std::string& url)> fetch_all;
};
// repo like "Qwen/Qwen3.8-27B"; files resolve to https://huggingface.co/<repo>/resolve/<rev>/<file>
std::unique_ptr<Source> make_hf_source(const std::string& repo, HttpFetcher f, const std::string& revision = "main");

struct ConvertProgress {
    int stage = 0, stages = 1;    // stage = layers done (+ embed / head stages)
    uint64_t bytes_read = 0;       // fetched by this run
    uint64_t bytes_total = 0;      // estimate of checkpoint bytes needed (whole run)
    uint64_t bytes_written = 0;
    std::string message;
};

struct ConvertOptions {
    DType attn = DType::Q4_0, ffn = DType::Q4_0, experts = DType::Q4_0, lm = DType::Q4_0;
    DType embed = DType::BF16;     // token embedding table (only one row is read per token)
    int max_layers = -1;           // debugging: convert only the first N layers
    int max_context = 8192;        // Qwen KV-cache cap
    size_t cache_bytes = 768u << 20;
    bool resume = true;
    int stop_after_stage = -1;     // testing: simulate an interruption after this checkpoint
    bool append_mtp = false;       // only add the MTP draft head to an existing .glms (out_path)
    std::function<void(const ConvertProgress&)> progress;
    const std::atomic<bool>* cancel = nullptr;
};

struct ConvertCancelled : std::exception {
    const char* what() const noexcept override { return "conversion cancelled"; }
};

// Converts and writes `out_path` (+ `out_path.partial` state while running).
void convert_model(Source& src, const std::string& out_path, const ConvertOptions& opt);

// Reads only config + safetensors headers and checks every tensor the converter
// needs exists with the expected shape. Returns a summary; throws on mismatch.
std::string verify_model(Source& src, const ConvertOptions& opt);

DType parse_quant(const std::string& s);  // "q1" | "q4" | "q8" | "bf16"

}  // namespace glm
