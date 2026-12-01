// CPU kernels (NEON on arm64, scalar fallback elsewhere).
#pragma once
#include <string>
#include <vector>
#include "format.h"
#include <cstdint>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace glm {

// A non-owning view of a 2-D weight matrix [rows x cols], row-major.
struct Mat {
    DType dt = DType::F32;
    int rows = 0, cols = 0;
    const uint8_t* data = nullptr;
    const uint8_t* row(int r) const { return data + (size_t)r * row_bytes(dt, cols); }
    const float* f32() const { return reinterpret_cast<const float*>(data); }
};

float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

void quantize_row_q8(const float* x, BlockQ8* y, int n);
void quantize_row_q4(const float* x, BlockQ4* y, int n);
void quantize_row_q1(const float* x, BlockQ1* y, int n);
void dequantize_row(DType dt, const uint8_t* src, float* dst, int n);

// Y[t][r] = dot(W.row(r), X[t])  for t < T, r < W.rows   (X: [T x W.cols], Y: [T x W.rows])
// If accumulate, Y += instead of Y =.
void matmul(const Mat& W, const float* X, int T, float* Y, bool accumulate = false);
// n matmuls sharing one input X (all W.cols equal): X is quantized once and all rows
// run in one parallel job, which saves a thread dispatch per matrix. Ys[i] = Ws[i] . X.
void matmul_n(const Mat* Ws, float* const* Ys, int n, const float* X, int T);
// Independent matmuls, each with its own input, in one parallel job (e.g. all of a
// layer's experts): one wake-up of the cores instead of one per matrix. Each input is
// quantized once (jobs that share an X pointer share it). Bit-identical to calling
// matmul() per job.
struct MatJob { Mat W; const float* X; int T; float* Y; };
void matmul_jobs(const MatJob* jobs, int n);
// Book 17.32: matmul_jobs in two halves. start() hands the GPU's share to the GPU without
// waiting; finish() runs the rest (few tokens, or what the GPU declined) and waits. Same
// kernels per job as matmul_jobs: same results. The inputs must stay unchanged and the
// outputs untouched until finish().
// With `accumulate`, every job adds into its Y in job order (as matmul_acc_seq).
struct PendingJobs { int ticket = 0; bool accumulate = false; std::vector<MatJob> gpu, rest; };
void matmul_jobs_start(const MatJob* jobs, int n, PendingJobs& p, bool accumulate = false);
void matmul_jobs_finish(PendingJobs& p);
// Y += Ws[0].Xs[0] + Ws[1].Xs[1] + ... added in that order (all Ws have the same rows),
// in one parallel job. Bit-identical to n accumulating matmul() calls.
void matmul_acc_seq(const Mat* Ws, const float* const* Xs, int n, int T, float* Y);

// One gated delta-rule step on the state S [dk x dv], row-major:
//   S *= decay;  kv = S^T k;  kv = (v - kv) * beta;  S += k kv^T;  o = S^T q (if o)
// The same per-element operations in the same order as the row-by-row axpy form, so
// results are bit-identical, but S is swept twice instead of five times.
void gdn_step(float* S, const float* k, const float* v, const float* q, float beta, float decay, int dk, int dv,
              float* o);

// Runs fn(i) for i in [0, n) across cores.
// At most compute_threads() threads take part (0 = every core). Each index does the
// same work whichever thread runs it, so results never depend on the cap.
void set_compute_threads(int n);
bool nested_inline();
// Faster math (book 17.24): Q4 dot products summed as integers per block. Output differs
// from the reference by rounding. Off by default.
void set_q4_fast(bool on);
bool q4_fast();  // nested parallel_for runs inline (default on; GLM_NESTED_INLINE=0 off)
// The spinning worker pool (book 17.11): workers wait up to `us` microseconds between
// parallel sections before sleeping. 0 (default) keeps dispatch_apply. Can change at any
// time (between parallel sections); GLM_SPIN_US overrides it.
void set_pool_spin_us(int us);
extern std::atomic<uint64_t> g_parallel_sections;  // research: parallel sections run
int compute_threads();
void parallel_for(int n, void (*fn)(void* ctx, int i), void* ctx);
void print_section_sites(FILE* f);  // research: GLM_SECTION_TRACE=1
template <class F>
void parallel_for(int n, F&& f) {
    parallel_for(
        n, [](void* c, int i) { (*static_cast<F*>(c))(i); }, &f);
}

void rmsnorm(float* x, const float* w, int n, float eps);  // in place; w may be null
float dot_f32(const float* a, const float* b, int n);
void axpy(float a, const float* x, float* y, int n);  // y += a*x
// Same with an fp16 operand (the attention KV cache is stored as fp16).
float dot_f32_f16(const float* a, const uint16_t* b, int n);
void axpy_f16(float a, const uint16_t* x, float* y, int n);
void to_fp16(const float* x, uint16_t* y, int n);

inline float sigmoidf_(float x) { return 1.f / (1.f + __builtin_expf(-x)); }
// Book 17.36 (LittleBit): Y[t][r] = sum_c sign(B[r][c]) * X[t][c] for a BIN1 matrix B (rows x
// cols, sign bits packed lsb first, bit 1 = -1). X rows have `cols` floats; Y rows `rows`.
void binmat(const Mat& B, const float* X, int T, float* Y);
// The same with B in BIN1T layout: rows in blocks of 16 (B.rows a multiple of 16), and for
// block rb, word w (32 columns) and byte k, 16 bytes: byte k of word w of each of the block's
// rows. X is quantized to int8 per 32 columns (fp32 scale); each 4-column group's 16 signed sums
// are looked up for 16 rows at once. Writes Y's first R rows (R <= B.rows) per token.
void binmat_t(const Mat& B, const float* X, int T, float* Y, int R);
// Several binmat_t products in one parallel section each for the tables and the lookups.
struct BinJob { Mat B; const float* X; int T; float* Y; int R; };
void binmat_t_jobs(const BinJob* jobs, int n);
// BIN1 rows (packed words, row-major) -> BIN1T bytes, rows padded to 16.
std::vector<uint8_t> bin1_to_t(const uint8_t* packed, int rows, int cols);
inline float siluf_(float x) { return x / (1.f + __builtin_expf(-x)); }

// Speed test of the MoE's hot kernels for each thread count (0 = all cores); a text report.
std::string kernel_bench(const std::vector<int>& thread_counts);

}  // namespace glm
