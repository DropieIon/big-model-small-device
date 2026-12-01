// Optional Metal backend for batched matmuls (prompt reading, MTP verify passes).
//
// The CPU path stays the reference. When enabled, matmul() hands calls with at
// least `min_tokens` activation rows to the GPU; anything the GPU path does not
// support (dtype, size) falls back to the CPU. Apple platforms only; elsewhere
// every function is a no-op that reports "not handled".
#pragma once
#include "kernels.h"
#include <cstdlib>
#include <string>
#include <vector>

namespace glm {
namespace gpu {

// Creates the device, queue and pipelines (shader compiled at runtime). Safe to
// call more than once. Returns false if Metal is unavailable.
bool init();
bool available();

// Global switch read by matmul(); off by default.
extern bool enabled;
// Book 17.30: matmuls of >= 16 tokens as MPS fp32 products of unpacked weights (faster),
// used only if init() finds them bit-identical to the own kernel on this device.
// GLM_GPU_MPS=0 turns it off.
extern bool mps_matmul;
// MPS passed the bit-identity self-test on this device (mps_matmul has effect only then).
bool mps_ok();
// Book 17.32: matmuls of >= 16 tokens as Metal 4 tensor products in half precision (the
// GPU's matrix units; not exact: rounding-level drift). Off unless GLM_GPU_TENSOR=1 or set
// before a prompt; used only if init() found the kernels within tolerance (tensor_ok()).
extern bool tensor_matmul;
bool tensor_ok();
// Book 17.33 (benchmarks only): use matmul tile variant v (0..3) without its self-test.
void set_tile_for_test(int v);
// The tile variant in use (0 = matmul_tiled, -1 = no GPU), and how init() chose it: each
// candidate's GPU time on a prompt-like batch ("0:4.10 5:3.20 ms -> 5 (210 ms)"), empty if forced.
int tile_variant();
std::string tile_report();
// Speed test: every tile variant's GPU time on expert and projection shapes (3-bit, 4-bit, fp32).
std::string tile_bench();
// Smallest T (activation rows) worth a GPU dispatch. Decode (T = 1..k+1) stays
// on the CPU, where it is flash-bound anyway.
extern int min_tokens;
// Weight matrices larger than this stay on the CPU (keeps the copy buffer small;
// the 700 MB lm_head is only ever needed for a few rows).
extern size_t max_weight_bytes;

// Y[t][r] (+)= dot(W.row(r), X[t]). Returns false if not handled (caller falls back).
bool matmul(const Mat& W, const float* X, int T, float* Y, bool accumulate);
// Several matmuls in one command buffer: each distinct input copied once, one wait, the
// same kernel per job as matmul() (same results). With `accumulate`, jobs that share a Y
// add into it in job order (book 17.19). Returns how many jobs, from the first, are done:
// 0 if any job is unsupported (nothing done), fewer than n if the GPU failed midway.
int matmul_batch(const MatJob* jobs, int n, bool accumulate);

// Book 17.32: matmul_batch's jobs committed without waiting, each piece
// with its own staging, so the CPU can work meanwhile. Returns a ticket (> 0), or 0 if not
// handled (nothing done). matmul_batch_wait(ticket) blocks until done and copies staged
// outputs back; false if the GPU failed (the caller computes the jobs again on the CPU).
int matmul_batch_start(const MatJob* jobs, int n, bool accumulate = false);
bool matmul_batch_wait(int ticket);

// Causal attention while reading a prompt (book 17.28): T tokens x G query heads (q, o:
// [T * G][hd] fp32, row = token * G + head) against KV head j of an fp16 cache laid out
// [position][KVH][K | V][hd]; token t sees positions <= base + t. o = softmax(q.k * scale).v
// (no gate). fp32 math in another order than the CPU kernels: rounding-level differences.
// hd must be 256. Returns false if not handled (caller uses the CPU).
bool attention(const float* q, int T, int G, const uint16_t* cache, int KVH, int j, int hd, int base, float scale,
               float* o);

// Book 17.32: CPU memory that lives inside GPU buffers (unified memory). A matmul input or
// output that lies in it is used in place instead of being copied in and out; the bytes and
// the kernel are the same, so are the results. Pooled; trim() frees the unused ones.
// host_alloc returns nullptr without a GPU; host_free returns false for memory it does
// not own.
void* host_alloc(size_t bytes);
bool host_free(void* p);
// Smallest block HostAlloc puts there: 256 KB (GLM_GPU_HOST_MIN bytes overrides, for tests).
size_t host_min_bytes();

// std::allocator for the engine's prompt-sized activation buffers: blocks of at least
// host_min_bytes() come from host_alloc while the GPU path is on, the rest from the heap.
template <class T>
struct HostAlloc {
    using value_type = T;
    HostAlloc() = default;
    template <class U> HostAlloc(const HostAlloc<U>&) {}
    T* allocate(size_t n) {
        const size_t b = n * sizeof(T);
        if (enabled && b >= host_min_bytes())
            if (void* p = host_alloc(b)) return static_cast<T*>(p);
        return static_cast<T*>(::operator new(b));
    }
    void deallocate(T* p, size_t) {
        if (!host_free(p)) ::operator delete(p);
    }
    template <class U> bool operator==(const HostAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const HostAlloc<U>&) const { return false; }
};
using fvec = std::vector<float, HostAlloc<float>>;

// Releases the reusable GPU buffers (weights / activations staging, attention, MPS
// scratch): after reading a prompt, so the memory is free while writing (book 17.30).
void trim();

// Counters for tests / stats.
struct Stats {
    long calls = 0;
    double seconds = 0;  // wall time inside gpu::matmul
    double copy_seconds = 0;  // of which: copying weights / inputs / outputs to and from GPU buffers
    double busy_seconds = 0;  // of which: the GPU running the kernel (GPUStartTime..GPUEndTime)
    long batches = 0;  // command buffers (one per matmul(), one per matmul_batch() piece)
    long wrapped = 0, wrap_failed = 0;
    long mps_calls = 0;  // matmuls done by MPS (book 17.30)
    long tensor_calls = 0;  // matmuls done as Metal 4 tensor products (book 17.32)
    long attn_calls = 0;  // attention() dispatches
    double attn_seconds = 0;  // GPU time of those
    long inplace = 0;
    long host_new = 0, host_reused = 0; double host_new_seconds = 0;
    double host_peak_bytes = 0;  // most host_alloc buffer memory at once (in use, carved chunks, pool)  // host_alloc: new Metal buffers, pool hits  // inputs / outputs found in host_alloc memory (not copied)
    double copied_w = 0, copied_x = 0, copied_y = 0;  // bytes memcpy'd: weights, inputs, outputs (in + out)
};
Stats stats();

}  // namespace gpu
}  // namespace glm
