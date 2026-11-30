// Metal backend for batched matmuls. See gpu.h. Compiled with ARC.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "gpu.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <map>
#include <mutex>
#include <vector>
#include <unistd.h>

namespace glm {
namespace gpu {

bool enabled = false;
// On unless GLM_GPU_MPS=0; init() turns it off if MPS does not match matmul_tiled bit for bit.
bool mps_matmul = !(getenv("GLM_GPU_MPS") && getenv("GLM_GPU_MPS")[0] == '0');
static bool g_force_tiled = false;  // the self-test's reference runs
static bool g_mps_ok = false;        // MPS passed the bit-identity self-test here
static bool g_in_mps_test = false;
bool tensor_matmul = getenv("GLM_GPU_TENSOR") && getenv("GLM_GPU_TENSOR")[0] == '1';
static bool g_tensor_ok = false;  // compiled and within tolerance of matmul_tiled here
int min_tokens = 16;
size_t max_weight_bytes = 256u << 20;

// Y[T x N] (+)= X[T x K] · W[N x K]^T, W in its on-disk quant format.
//
// One threadgroup (4 simdgroups, 128 threads) owns a tile of 32 tokens x 64 rows.
// For each 32-wide quant block along K it unpacks the 64 weight rows into
// threadgroup memory as floats, loads the 32x32 activation tile, and lets every
// simdgroup multiply 8x8 fragments (32 tokens x 16 rows each) with the hardware
// matrix units. Accumulation is fp32 throughout.
static const char* kSource = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params { uint T, N, K, row_bytes, dtype, accumulate; };

constant uint TM = 32, TN = 64, TK = 32;

// 16 weights (half `h` of quant block `kb`) of one row, as floats, into threadgroup or
// device memory (two copies of one body: the simulator's compiler rejects a template over
// the address space).
#define UNPACK16_BODY \
    if (dtype == 3) { /*Q4_0: fp16 d, 16 bytes; lo nibble = w[j], hi = w[j+16] */ \
        device const uchar* b = wrow + kb * 18; \
        const float d = float(*(device const half*)b); \
        device const uchar* qs = b + 2; \
        for (uint j = 0; j < 16; j++) { \
            const uint q = qs[j]; \
            dst[j] = d * float(int(h ? (q >> 4) : (q & 15)) - 8); \
        } \
    } else if (dtype == 2) { /*Q8_0: fp16 d, 32 int8 */ \
        device const uchar* b = wrow + kb * 34; \
        const float d = float(*(device const half*)b); \
        device const char* qs = (device const char*)(b + 2) + h * 16; \
        for (uint j = 0; j < 16; j++) dst[j] = d * float(qs[j]); \
    } else if (dtype == 6) { /*Q3K: 114-byte blocks of 256 (format.h) */ \
        device const uchar* b = wrow + (kb / 8) * 114; \
        const uint s = kb % 8; \
        const float d = float(*(device const half*)b) * float(((device const char*)b)[2 + 2 * s + h]); \
        device const uchar* ql = b + 18 + 8 * s; \
        device const uchar* qh = b + 82 + 4 * s; \
        for (uint j = 0; j < 16; j++) { \
            const uint jj = h * 16 + j; \
            const uint lo = (ql[jj % 8] >> (2 * (jj / 8))) & 3, hi = (qh[jj / 8] >> (jj % 8)) & 1; \
            dst[j] = d * float(int(lo | (hi << 2)) - 4); \
        } \
    } else if (dtype == 1) { /*BF16 */ \
        device const ushort* s = (device const ushort*)wrow + kb * 32 + h * 16; \
        for (uint j = 0; j < 16; j++) dst[j] = as_type<float>(uint(s[j]) << 16); \
    } else { /*F32 */ \
        device const float* s = (device const float*)wrow + kb * 32 + h * 16; \
        for (uint j = 0; j < 16; j++) dst[j] = s[j]; \
    }
inline void unpack16(device const uchar* W0, uint n, uint rbytes, uint kb, uint h, uint dtype, threadgroup float* dst) {
    device const uchar* wrow = W0 + (ulong)n * rbytes;
    UNPACK16_BODY
}
inline void unpack16(device const uchar* W0, uint n, uint rbytes, uint kb, uint h, uint dtype, device float* dst) {
    device const uchar* wrow = W0 + (ulong)n * rbytes;
    UNPACK16_BODY
}
inline void unpack16(device const uchar* W0, uint n, uint rbytes, uint kb, uint h, uint dtype, thread float* dst) {
    device const uchar* wrow = W0 + (ulong)n * rbytes;
    UNPACK16_BODY
}

kernel void matmul_tiled(device const uchar* W [[buffer(0)]],
                         device const float* X [[buffer(1)]],
                         device float* Y [[buffer(2)]],
                         constant Params& p [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[TM * TK];   // [token][k]
    threadgroup float ws[TN * TK];   // [row][k]
    threadgroup float cs[TM * TN];   // [token][row]
    const uint n0 = tg.x * TN, t0 = tg.y * TM;

    simdgroup_float8x8 acc[4][2];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    const uint nb = p.K / 32;
    for (uint kb = 0; kb < nb; kb++) {
        {   // weights: thread -> (row, half block)
            const uint row = tid >> 1, h = tid & 1, n = n0 + row;
            threadgroup float* dst = ws + row * TK + h * 16;
            if (n < p.N) unpack16(W, n, p.row_bytes, kb, h, p.dtype, dst);
            else for (uint j = 0; j < 16; j++) dst[j] = 0.f;
        }
        for (uint i = tid; i < TM * TK; i += 128) {  // activations, coalesced along k
            const uint tt = i / TK, kk = i % TK, t = t0 + tt;
            xs[i] = t < p.T ? X[(ulong)t * p.K + kb * 32 + kk] : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 a[4], b[2];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], xs + (i * 8) * TK + kk, TK);
            // ws holds [row][k]; transpose so b is [k][row].
            for (uint j = 0; j < 2; j++) simdgroup_load(b[j], ws + (sg * 16 + j * 8) * TK + kk, TK, ulong2(0, 0), true);
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++) simdgroup_store(acc[i][j], cs + (i * 8) * TN + sg * 16 + j * 8, TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TM * TN; i += 128) {
        const uint tt = i / TN, nn = i % TN, t = t0 + tt, n = n0 + nn;
        if (t < p.T && n < p.N) {
            device float* y = Y + (ulong)t * p.N + n;
            *y = p.accumulate ? *y + cs[i] : cs[i];
        }
    }
}

// Book 17.30: W (on-disk format) -> fp32 [N][K], 16 weights per thread, for MPS.
// Book 17.33: the same product with other tile shapes. TG x RG simdgroups; simdgroup sg owns
// rows (sg % RG) * 16 .. +16 and tokens (sg / RG) * 32 .. +32 of a (32 TG) x (16 RG) tile, TK_
// weights along K per step. Every output still adds its 8-wide simdgroup products in K order,
// so the results are bit-identical to matmul_tiled (init() checks it). More token groups:
// each weight block unpacked once for more tokens; more row groups: each activation tile
// loaded once for more rows.
template <uint TG, uint RG, uint TK_>
inline void mm_body(device const uchar* W, device const float* X, device float* Y, constant Params& p, uint2 tg,
                    uint tid, uint sg, threadgroup float* xs, threadgroup float* ws, threadgroup float* cs) {
    constexpr uint TM_ = 32 * TG, TN_ = 16 * RG, NT = 32 * TG * RG, HP = TK_ / 16;
    const uint n0 = tg.x * TN_, t0 = tg.y * TM_;
    const uint rs = (sg % RG) * 16, ts = (sg / RG) * 32;
    simdgroup_float8x8 acc[4][2];  // 8 tiles per simdgroup: 16 spilled registers (10x slower)
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const uint ns = p.K / TK_;
    for (uint ks = 0; ks < ns; ks++) {
        for (uint u = tid; u < TN_ * HP; u += NT) {  // weights: (row, 16-weight part)
            const uint row = u / HP, part = u % HP, n = n0 + row;
            threadgroup float* dst = ws + row * TK_ + part * 16;
            if (n < p.N) unpack16(W, n, p.row_bytes, ks * (TK_ / 32) + part / 2, part % 2, p.dtype, dst);
            else for (uint j = 0; j < 16; j++) dst[j] = 0.f;
        }
        for (uint i = tid; i < TM_ * TK_; i += NT) {  // activations, coalesced along k
            const uint tt = i / TK_, kk = i % TK_, t = t0 + tt;
            xs[i] = t < p.T ? X[(ulong)t * p.K + ks * TK_ + kk] : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < TK_; kk += 8) {
            simdgroup_float8x8 a[4], b[2];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], xs + (ts + i * 8) * TK_ + kk, TK_);
            for (uint j = 0; j < 2; j++) simdgroup_load(b[j], ws + (rs + j * 8) * TK_ + kk, TK_, ulong2(0, 0), true);
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++) simdgroup_store(acc[i][j], cs + (ts + i * 8) * TN_ + rs + j * 8, TN_);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TM_ * TN_; i += NT) {
        const uint tt = i / TN_, nn = i % TN_, t = t0 + tt, n = n0 + nn;
        if (t < p.T && n < p.N) {
            device float* y = Y + (ulong)t * p.N + n;
            *y = p.accumulate ? *y + cs[i] : cs[i];
        }
    }
}
#define MM_VARIANT(NAME, TG, RG, TK_) \
kernel void NAME(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], \
                 constant Params& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    constexpr uint TM_ = 32 * TG, TN_ = 16 * RG; \
    threadgroup float mem[(TM_ * TK_ + TN_ * TK_) > (TM_ * TN_) ? (TM_ * TK_ + TN_ * TK_) : (TM_ * TN_)]; \
    mm_body<TG, RG, TK_>(W, X, Y, p, tg, tid, sg, mem, mem + TM_ * TK_, mem); \
}
MM_VARIANT(matmul_t64k32, 2, 4, 32)
MM_VARIANT(matmul_t32k64, 1, 4, 64)
MM_VARIANT(matmul_t64k64, 2, 4, 64)
MM_VARIANT(matmul_t128k32, 4, 4, 32)
MM_VARIANT(matmul_t32r128, 1, 8, 32)
MM_VARIANT(matmul_t64r128, 2, 8, 32)

kernel void dequant_f32(device const uchar* W [[buffer(0)]], device float* out [[buffer(1)]],
                        constant Params& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint per = p.K / 16, row = i / per, hb = i % per;
    if (row >= p.N) return;
    unpack16(W, row, p.row_bytes, hb / 2, hb % 2, p.dtype, out + (ulong)row * p.K + hb * 16);
}
)METAL";

// Book 17.32: Metal 4 tensor matmuls (the GPU's matrix units, "neural accelerators" on
// M5 / A19) in half precision: weights unpacked to fp16, inputs rounded to fp16, fp32
// results. Appended to kSource, compiled as Metal 4.0. Not exact: rounding-level drift.
static const char* kTensorKernels = R"METAL(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
kernel void dequant_f16(device const uchar* W [[buffer(0)]], device half* out [[buffer(1)]],
                        constant Params& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint per = p.K / 16, row = i / per, hb = i % per;
    if (row >= p.N) return;
    float t[16];
    unpack16(W, row, p.row_bytes, hb / 2, hb % 2, p.dtype, t);
    device half* o = out + (ulong)row * p.K + hb * 16;
    for (uint j = 0; j < 16; j++) o[j] = half(t[j]);
}
kernel void to_f16(device const float* X [[buffer(0)]], device half* Xh [[buffer(1)]], constant uint& n [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < n) Xh[i] = half(X[i]);
}
struct TP { int T, N, K; };
// Y[T x N] (+)= X[T x K] . W[N x K]^T; one threadgroup (4 simdgroups) per 64 x 64 tile.
template <bool ACC>
inline void mmt(device half* X, device half* W, device float* Y, constant TP& p, uint2 tg) {
    constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false,
                                           ACC ? matmul2d_descriptor::mode::multiply_accumulate : matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(X, dextents<int32_t, 2>(p.K, p.T));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(W, dextents<int32_t, 2>(p.K, p.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(Y, dextents<int32_t, 2>(p.N, p.T));
    auto mA = A.slice(0, tg.y * 64);
    auto mB = B.slice(0, tg.x * 64);
    auto mC = C.slice(tg.x * 64, tg.y * 64);
    op.run(mA, mB, mC);
}
kernel void mm_tensor(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device float* Y [[buffer(2)]],
                      constant TP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) { mmt<false>(X, W, Y, p, tg); }
kernel void mm_tensor_acc(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device float* Y [[buffer(2)]],
                          constant TP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) { mmt<true>(X, W, Y, p, tg); }
)METAL";

// Book 17.28: helpers for the MPS attention path. kv_unpack: KV head j's keys and values
// (fp16, cache layout) into contiguous fp32 [N][256] each. attn_softmax: one row of scores
// per threadgroup: scale, causal mask (row r sees positions <= base + (r0 + r) / G), softmax.
static const char* kAttnHelpers = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct UnpackParams { uint N, kvstride; };
kernel void kv_unpack(device const half* KV [[buffer(0)]], device float4* Kc [[buffer(1)]], device float4* Vc [[buffer(2)]],
                      constant UnpackParams& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint pos = i / 64, d4 = i % 64;
    if (pos >= p.N) return;
    device const half4* k = (device const half4*)(KV + (ulong)pos * p.kvstride);
    Kc[i] = float4(k[d4]);
    Vc[i] = float4(k[64 + d4]);
}
// Book 17.33: for the tiled-kernel attention: K as rows [Np][256] and V transposed [256][Np],
// both zero past N (Np = N rounded up to 32, so every product's K is a multiple of 32).
struct UnpackTParams { uint N, Np, kvstride; };
kernel void kv_unpack_t(device const half* KV [[buffer(0)]], device float4* Kc [[buffer(1)]], device float* Vt [[buffer(2)]],
                        constant UnpackTParams& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint pos = i / 64, d4 = i % 64;
    if (pos >= p.Np) return;
    float4 kk = 0.f, vv = 0.f;
    if (pos < p.N) {
        device const half4* k = (device const half4*)(KV + (ulong)pos * p.kvstride);
        kk = float4(k[d4]);
        vv = float4(k[64 + d4]);
    }
    Kc[i] = kk;
    for (uint c = 0; c < 4; c++) Vt[(ulong)(d4 * 4 + c) * p.Np + pos] = vv[c];
}
struct SoftParams { uint N, G, base, r0; float scale; };
kernel void attn_softmax(device float* S [[buffer(0)]], constant SoftParams& p [[buffer(1)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    device float* s = S + (ulong)row * p.N;
    const uint n = min(p.N, p.base + (p.r0 + row) / p.G + 1);  // visible positions
    float m = -INFINITY;
    for (uint i = tid; i < n; i += 256) m = max(m, s[i] * p.scale);
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint k = 1; k < 8; k++) m = max(m, red[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.f;
    for (uint i = tid; i < n; i += 256) { const float e = exp(s[i] * p.scale - m); s[i] = e; sum += e; }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.f;
    for (uint k = 0; k < 8; k++) sum += red[k];
    const float inv = 1.f / sum;
    for (uint i = tid; i < p.N; i += 256) s[i] = i < n ? s[i] * inv : 0.f;
}
)METAL";

// Book 17.28: causal attention for prompt reading (see attention() in gpu.h).
static const char* kAttnSource = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// Variant 2: every simdgroup works on its own 8 query rows and reads key / value fragments
// straight from device memory (the 4 simdgroups of a threadgroup share them through the
// cache), so there are no threadgroup barriers in the loop. The last, partial block of
// keys goes through threadgroup memory, zero padded (garbage past the end could be NaN,
// and a zero weight times NaN is NaN).
// QH: 1 = queries held as half fragments (fewer registers, half precision queries).
#ifndef QH
#define QH 0
#endif
#ifndef PH
#define PH 0
#endif
struct AttnParams { uint NQ, G, base, kvstride; float scale; };
constant uint BK = 32, HD = 256;
#if QH
typedef simdgroup_half8x8 qmat;
#else
typedef simdgroup_float8x8 qmat;
#endif
#if PH
typedef half ptype; typedef simdgroup_half8x8 pmat;
#else
typedef float ptype; typedef simdgroup_float8x8 pmat;
#endif
kernel void attn_prompt(device const float* Q [[buffer(0)]], device const half* KV [[buffer(1)]],
                        device float* O [[buffer(2)]], constant AttnParams& p [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half tail[BK * HD];     // the last partial block (keys, then values)
    threadgroup float ss[4][8 * BK];
    threadgroup ptype ps_[4][8 * BK];
    threadgroup float dg[4][64];
    threadgroup half qs[4][8 * HD];
    const uint r0 = tg * 32 + sg * 8;
    for (uint i = lane; i < 64; i += 32) dg[sg][i] = 0.f;
    qmat qf[32];
    simdgroup_float8x8 of[32];
#if QH
    for (uint i = lane; i < 8 * HD; i += 32) qs[sg][i] = half(Q[(ulong)r0 * HD + i]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 32; k++) simdgroup_load(qf[k], qs[sg] + k * 8, HD);
#else
    for (uint k = 0; k < 32; k++) simdgroup_load(qf[k], Q + (ulong)r0 * HD + k * 8, HD);
#endif
    for (uint k = 0; k < 32; k++) of[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const uint myrow = lane / 4, c0 = (lane % 4) * 8;
    const int limit = int(p.base + min(r0 + myrow, p.NQ - 1) / p.G);
    float m = -INFINITY, l = 0.f;
    const uint kend = p.base + min(tg * 32 + 31, p.NQ - 1) / p.G + 1;
    const uint full_end = kend / BK * BK;
    for (uint k0 = 0; k0 < kend; k0 += BK) {
        const bool staged = k0 >= full_end;  // same for the whole threadgroup
        device const half* kb = KV + (ulong)k0 * p.kvstride;
        if (staged) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < BK * HD / 8; i += 128) {
                const uint key = i / (HD / 8), d8 = i % (HD / 8), pp = k0 + key;
                half4 a = half4(0), b = half4(0);
                if (pp < kend) { device const half4* src = (device const half4*)(KV + (ulong)pp * p.kvstride + d8 * 8); a = src[0]; b = src[1]; }
                threadgroup half4* dst = (threadgroup half4*)(tail + key * HD + d8 * 8); dst[0] = a; dst[1] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_float8x8 sf[4];
        for (uint j = 0; j < 4; j++) sf[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint k = 0; k < 32; k++)
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 kt;
                if (staged) simdgroup_load(kt, tail + (j * 8) * HD + k * 8, HD, ulong2(0, 0), true);
                else simdgroup_load(kt, kb + (ulong)(j * 8) * p.kvstride + k * 8, p.kvstride, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sf[j], qf[k], kt, sf[j]);
            }
        for (uint j = 0; j < 4; j++) simdgroup_store(sf[j], ss[sg] + j * 8, BK);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* srow = ss[sg] + myrow * BK + c0;
        threadgroup ptype* prow = ps_[sg] + myrow * BK + c0;
        float s[8], bm = -INFINITY;
        for (uint i = 0; i < 8; i++) { s[i] = int(k0 + c0 + i) <= limit ? srow[i] * p.scale : -INFINITY; bm = max(bm, s[i]); }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 2));
        const float mn = max(m, bm), alpha = exp(m - mn);
        float psum = 0.f;
        for (uint i = 0; i < 8; i++) { const float e = exp(s[i] - mn); prow[i] = ptype(e); psum += e; }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 2);
        l = l * alpha + psum;
        m = mn;
        if (lane % 4 == 0) dg[sg][myrow * 9] = alpha;
        if (staged) {  // values of the partial block replace its keys
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < BK * HD / 8; i += 128) {
                const uint key = i / (HD / 8), d8 = i % (HD / 8), pp = k0 + key;
                half4 a = half4(0), b = half4(0);
                if (pp < kend) { device const half4* src = (device const half4*)(KV + (ulong)pp * p.kvstride + HD + d8 * 8); a = src[0]; b = src[1]; }
                threadgroup half4* dst = (threadgroup half4*)(tail + key * HD + d8 * 8); dst[0] = a; dst[1] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 D;
        simdgroup_load(D, dg[sg], 8);
        for (uint k = 0; k < 32; k++) simdgroup_multiply(of[k], D, of[k]);
        pmat pf[4];
        for (uint j = 0; j < 4; j++) simdgroup_load(pf[j], ps_[sg] + j * 8, BK);
        for (uint k = 0; k < 32; k++)
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 vf;
                if (staged) simdgroup_load(vf, tail + (j * 8) * HD + k * 8, HD);
                else simdgroup_load(vf, kb + (ulong)(j * 8) * p.kvstride + HD + k * 8, p.kvstride);
                simdgroup_multiply_accumulate(of[k], pf[j], vf, of[k]);
            }
    }
    if (lane % 4 == 0) dg[sg][myrow * 9] = 1.f / l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 D;
    simdgroup_load(D, dg[sg], 8);
    for (uint k = 0; k < 32; k++) {
        simdgroup_multiply(of[k], D, of[k]);
        simdgroup_store(of[k], O + (ulong)r0 * HD + k * 8, HD);
    }
}
)METAL";

struct Params {
    uint32_t T, N, K, row_bytes, dtype, accumulate;
};

// Bytes a matrix occupies.
static size_t mat_bytes(const Mat& W) {
    return row_bytes(W.dt, W.cols) * (size_t)W.rows;
}
static std::mutex g_mu;
static bool g_tried = false, g_ok = false;
static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pso, g_deq_pso;
// Book 17.33: tile variants (tokens x rows, K step): 0 = matmul_tiled 32x64, 1 = 64x64, 2 = 32x64 K64,
// 3 = 64x64 K64, 4 = 128x64, 5 = 32x128 (default), 6 = 64x128. (A 128x16 tile for 1-2 row
// matrices was slower: those jobs cost their input reads, not their multiplies.) (32x256 needs 36 KB of
// threadgroup memory, over the 32 KB limit: its self-test failed. 32 rows per simdgroup,
// 16 accumulator tiles, ran 10x slower: register spills. Weights stored [k][row] to skip
// the transposed loads: no faster.)
constexpr int kVars = 7;
static id<MTLComputePipelineState> g_var_pso[kVars];
static int g_tile = -1;  // chosen variant; GLM_GPU_TILE overrides, -1 until init
static const uint32_t kVarTM[kVars] = {32, 64, 32, 64, 128, 32, 64}, kVarTK[kVars] = {32, 32, 64, 64, 32, 32, 32},
                      kVarNT[kVars] = {128, 256, 128, 256, 512, 256, 512}, kVarTN[kVars] = {64, 64, 64, 64, 64, 128, 128};
// The pipeline and tokens per threadgroup for a job: the chosen variant where its K step fits.
static id<MTLComputePipelineState> mm_pso(const MatJob& j, uint32_t* tm, uint32_t* nt, uint32_t* tn) {
    int v = g_force_tiled ? 0 : std::max(0, g_tile);
    if (kVarTK[v] == 64 && j.W.cols % 64) v = (v == 3) ? 1 : 0;
    if (kVarTM[v] > 32 && j.T <= 32) v = 0;  // one 32-token tile is enough (and was faster)
    *tm = kVarTM[v];
    *nt = kVarNT[v];
    *tn = kVarTN[v];
    return g_var_pso[v];
}

static id<MTLBuffer> g_scr[2];  // fp32 weights for MPS (book 17.30), used in turn
static id<MTLBuffer> g_w, g_x, g_y;  // reusable shared (unified-memory) buffers
static Stats g_stats;

static bool run_locked(const Mat& W, const float* X, int T, float* Y, bool accumulate);
static bool run_batch_locked(const MatJob* jobs, int n, bool accumulate);
static bool use_mps(const MatJob& j);
static bool use_tensor(const MatJob& j);
static id<MTLComputePipelineState> g_t_deq, g_t_cvt, g_t_mm, g_t_mma;  // book 17.32

// One small Q4 matmul against a CPU dot product in fp32: catches devices or simulators
// where the kernel compiles but computes nonsense.
static bool self_test_locked() {
    const int R = 70, C = 64, T = 33;
    std::vector<float> w((size_t)R * C), x((size_t)T * C), y((size_t)T * R), deq(C);
    for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37f * i) * 0.5f;
    for (size_t i = 0; i < x.size(); i++) x[i] = std::cos(0.11f * i);
    std::vector<BlockQ4> q((size_t)R * C / QK);
    for (int r = 0; r < R; r++) quantize_row_q4(&w[(size_t)r * C], &q[(size_t)r * C / QK], C);
    Mat W{DType::Q4_0, R, C, (const uint8_t*)q.data()};
    if (!run_locked(W, x.data(), T, y.data(), false)) return false;
    for (int r = 0; r < R; r++) {
        dequantize_row(DType::Q4_0, (const uint8_t*)&q[(size_t)r * C / QK], deq.data(), C);
        for (int t = 0; t < T; t++) {
            double ref = 0;
            for (int c = 0; c < C; c++) ref += (double)deq[c] * x[(size_t)t * C + c];
            if (std::fabs(ref - y[(size_t)t * R + r]) > 1e-3 * (1 + std::fabs(ref))) return false;
        }
    }
    return true;
}

// MPS against matmul_tiled on the engine's shapes (tokens x rows x cols): every output bit
// the same, or MPS stays off.
// Book 17.33: tile variant v against matmul_tiled, bit for bit, plain and accumulating.
static bool tile_self_test_locked(int v) {
    const int shapes[][3] = {{256, 512, 2048}, {77, 2048, 512}, {64, 136, 1024}, {20, 512, 2048}, {130, 70, 1056}, {2048, 256, 2048},
                             {2048, 2, 2048}, {77, 1, 512}, {300, 16, 1024}};
    const bool mps = mps_matmul, ten = tensor_matmul;
    mps_matmul = tensor_matmul = false;
    bool ok = true;
    for (const auto& sh : shapes) {
        const int T = sh[0], R = sh[1], C = sh[2];
        std::vector<float> w((size_t)R * C), x((size_t)T * C), y0((size_t)T * R), y1((size_t)T * R);
        for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37f * i + R) * 0.5f;
        for (size_t i = 0; i < x.size(); i++) x[i] = std::cos(0.11f * i + T);
        std::vector<BlockQ4> q((size_t)R * C / QK);
        for (int r = 0; r < R; r++) quantize_row_q4(&w[(size_t)r * C], &q[(size_t)r * C / QK], C);
        const MatJob j{Mat{DType::Q4_0, R, C, (const uint8_t*)q.data()}, x.data(), T, y0.data()};
        for (int acc = 0; acc < 2 && ok; acc++) {
            std::fill(y0.begin(), y0.end(), 0.25f);
            std::fill(y1.begin(), y1.end(), 0.25f);
            g_force_tiled = true;
            const bool a = run_batch_locked(&j, 1, acc);
            g_force_tiled = false;
            const int keep = g_tile;
            g_tile = v;
            MatJob j1 = j;
            j1.Y = y1.data();
            const bool b = run_batch_locked(&j1, 1, acc);
            g_tile = keep;
            ok = a && b && std::memcmp(y0.data(), y1.data(), y0.size() * 4) == 0;
            if (!ok && getenv("GLM_GPU_DEBUG")) NSLog(@"glm gpu: tile %d differs at %dx%dx%d acc %d", v, T, R, C, acc);
        }
        if (!ok) break;
    }
    mps_matmul = mps;
    tensor_matmul = ten;
    return ok;
}

// Book 17.33: GPU time of each candidate tile variant on a prompt-like batch (3-bit expert
// gate|up and down jobs of mixed token counts, one 4-bit projection), interleaved rounds after
// a warm-up, the fastest round kept. Speed only: every candidate already passed the bit test.
static std::string g_tile_report;
static int tile_pick_locked(const std::vector<int>& cands) {
    if (cands.size() < 2) return cands.empty() ? 0 : cands[0];
    const auto t0 = std::chrono::steady_clock::now();
    auto fill = [](std::vector<uint8_t>& b, size_t n) {
        b.resize(n);
        for (size_t i = 0; i < n; i++) b[i] = (uint8_t)((i * 37 + (i >> 9)) & 0x3f);  // finite fp16 scales
    };
    std::vector<uint8_t> wgu, wdn, wpr;
    fill(wgu, row_bytes(DType::Q3K, 2048) * 1024);
    fill(wdn, row_bytes(DType::Q3K, 512) * 2048);
    fill(wpr, row_bytes(DType::Q4_0, 2048) * 2048);
    const int toks[] = {57, 130, 260, 400, 700};
    std::vector<std::vector<float>> xs, ys;
    std::vector<MatJob> jobs;
    auto add = [&](const uint8_t* w, DType dt, int R, int C, int T) {
        xs.emplace_back((size_t)T * C);
        ys.emplace_back((size_t)T * R);
        for (size_t i = 0; i < xs.back().size(); i++) xs.back()[i] = std::cos(0.11f * i);
        jobs.push_back(MatJob{Mat{dt, R, C, w}, xs.back().data(), T, ys.back().data()});
    };
    xs.reserve(16); ys.reserve(16);
    for (int T : toks) { add(wgu.data(), DType::Q3K, 1024, 2048, T); add(wdn.data(), DType::Q3K, 2048, 512, T); }
    add(wpr.data(), DType::Q4_0, 2048, 2048, 1024);
    const bool mps = mps_matmul, ten = tensor_matmul;
    mps_matmul = tensor_matmul = false;
    const int keep = g_tile;
    std::vector<double> best(cands.size(), 1e9);
    for (int round = 0; round < 4; round++)
        for (size_t c = 0; c < cands.size(); c++) {
            g_tile = cands[c];
            const double b0 = g_stats.busy_seconds;
            if (!run_batch_locked(jobs.data(), (int)jobs.size(), false)) { best[c] = 1e9; continue; }
            if (round > 0) best[c] = std::min(best[c], g_stats.busy_seconds - b0);  // round 0 warms the GPU up
        }
    g_tile = keep;
    mps_matmul = mps;
    tensor_matmul = ten;
    size_t pick = 0;
    for (size_t c = 1; c < cands.size(); c++)
        if (best[c] < best[pick]) pick = c;
    char buf[64];
    g_tile_report.clear();
    for (size_t c = 0; c < cands.size(); c++) {
        snprintf(buf, sizeof buf, "%s%d:%.2f", c ? " " : "", cands[c], best[c] * 1e3);
        g_tile_report += buf;
    }
    snprintf(buf, sizeof buf, " ms -> %d (%.0f ms)", cands[pick],
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
    g_tile_report += buf;
    return cands[pick];
}

// Book 17.32: compiles the tensor kernels (Metal 4) and checks them against matmul_tiled on
// the engine's shapes: half precision, so within a tolerance, plain and accumulating.
static bool tensor_init_locked() {
    if (@available(macOS 26.0, iOS 26.0, *)) {
        NSError* err = nil;
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        NSString* src = [@(kSource) stringByAppendingString:@(kTensorKernels)];
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:o error:&err];
        if (!lib) { if (getenv("GLM_GPU_DEBUG")) NSLog(@"glm gpu: tensor kernels: %@", err); return false; }
        auto pso = [&](const char* n) { return [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:nil]; };
        g_t_deq = pso("dequant_f16"); g_t_cvt = pso("to_f16"); g_t_mm = pso("mm_tensor"); g_t_mma = pso("mm_tensor_acc");
        if (!g_t_deq || !g_t_cvt || !g_t_mm || !g_t_mma) return false;
    } else return false;
    const int shapes[][3] = {{256, 512, 2048}, {77, 2048, 512}, {20, 512, 2048}, {130, 136, 1024}};
    for (const auto& sh : shapes) {
        const int T = sh[0], R = sh[1], C = sh[2];
        std::vector<float> w((size_t)R * C), x((size_t)T * C), y0((size_t)T * R), y1((size_t)T * R);
        for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37f * i + R) * 0.5f;
        for (size_t i = 0; i < x.size(); i++) x[i] = std::cos(0.11f * i + T);
        std::vector<BlockQ4> q((size_t)R * C / QK);
        for (int r = 0; r < R; r++) quantize_row_q4(&w[(size_t)r * C], &q[(size_t)r * C / QK], C);
        const MatJob j{Mat{DType::Q4_0, R, C, (const uint8_t*)q.data()}, x.data(), T, y0.data()};
        for (int acc = 0; acc < 2; acc++) {
            std::fill(y0.begin(), y0.end(), 0.25f);
            std::fill(y1.begin(), y1.end(), 0.25f);
            g_force_tiled = true;
            const bool a = run_batch_locked(&j, 1, acc);
            g_force_tiled = false;
            MatJob j1 = j;
            j1.Y = y1.data();
            const bool b = use_tensor(j1) && run_batch_locked(&j1, 1, acc);
            double num = 0, den = 0;
            for (size_t i = 0; i < y0.size(); i++) { num += (double)(y0[i] - y1[i]) * (y0[i] - y1[i]); den += (double)y0[i] * y0[i]; }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            if (getenv("GLM_GPU_DEBUG")) NSLog(@"glm gpu: tensor self-test %dx%dx%d acc %d: ran %d %d, rel. error %.2e", T, R, C, acc, a, b, rel);
            if (!a || !b || !(rel < 3e-3)) return false;
        }
    }
    return true;
}

static bool mps_self_test_locked() {
    if (!g_deq_pso) { if (getenv("GLM_GPU_DEBUG")) NSLog(@"glm gpu: no dequant pipeline"); return false; }
    const int shapes[][3] = {{256, 512, 2048}, {77, 2048, 512}, {2048, 256, 2048}, {1024, 1024, 4096}, {64, 136, 1024}, {20, 512, 2048}};
    for (const auto& sh : shapes) {
        const int T = sh[0], R = sh[1], C = sh[2];
        std::vector<float> w((size_t)R * C), x((size_t)T * C), y0((size_t)T * R), y1((size_t)T * R);
        for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37f * i + R) * 0.5f;
        for (size_t i = 0; i < x.size(); i++) x[i] = std::cos(0.11f * i + T);
        std::vector<BlockQ4> q((size_t)R * C / QK);
        for (int r = 0; r < R; r++) quantize_row_q4(&w[(size_t)r * C], &q[(size_t)r * C / QK], C);
        const MatJob j{Mat{DType::Q4_0, R, C, (const uint8_t*)q.data()}, x.data(), T, y0.data()};
        for (int acc = 0; acc < 2; acc++) {
            std::fill(y0.begin(), y0.end(), 0.25f);
            std::fill(y1.begin(), y1.end(), 0.25f);
            g_force_tiled = true;
            const bool a = run_batch_locked(&j, 1, acc);
            g_force_tiled = false;
            MatJob j1 = j;
            j1.Y = y1.data();
            if (!use_mps(j1)) { if (getenv("GLM_GPU_DEBUG")) NSLog(@"glm gpu: self-test job %dx%dx%d not eligible (mps %d, tiled %d, deq %d)", T, R, C, mps_matmul, g_force_tiled, g_deq_pso != nil); return false; }
            const bool b = run_batch_locked(&j1, 1, acc);
            if (!a || !b || std::memcmp(y0.data(), y1.data(), y0.size() * 4) != 0) {
                if (getenv("GLM_GPU_DEBUG")) {
                    size_t nd = 0; float md = 0;
                    for (size_t i = 0; i < y0.size(); i++) if (y0[i] != y1[i]) { nd++; md = std::max(md, std::fabs(y0[i] - y1[i])); }
                    NSLog(@"glm gpu: MPS self-test %dx%dx%d acc %d: ran %d %d, %zu of %zu differ, max %g", T, R, C, acc, a, b, nd, y0.size(), md);
                }
                return false;
            }
        }
    }
    return true;
}

static bool init_locked() {
    if (g_tried) return g_ok;
    g_tried = true;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return false;
        // No family check: the shader (simdgroup matrices) either compiles and passes the
        // self-test below, or the GPU path stays off.
        NSError* err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:@(kSource) options:[MTLCompileOptions new] error:&err];
        if (!lib) { NSLog(@"glm gpu: shader compile failed: %@", err); return false; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"matmul_tiled"];
        g_pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_pso) { NSLog(@"glm gpu: pipeline failed: %@", err); return false; }
        g_var_pso[0] = g_pso;
        const char* vn[kVars] = {"matmul_tiled", "matmul_t64k32", "matmul_t32k64", "matmul_t64k64", "matmul_t128k32",
                                 "matmul_t32r128", "matmul_t64r128"};
        for (int v = 1; v < kVars; v++) {
            g_var_pso[v] = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(vn[v])] error:&err];
            if (!g_var_pso[v]) g_var_pso[v] = g_pso;
        }
        g_deq_pso = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dequant_f32"] error:&err];
        g_queue = [g_dev newCommandQueue];
        g_ok = g_queue != nil;
    }
    if (g_ok && !self_test_locked()) {
        NSLog(@"glm gpu: self-test failed, GPU path disabled");
        g_ok = false;
    }
    if (g_ok) {
        const bool want = mps_matmul;
        mps_matmul = g_in_mps_test = true;  // for the test itself
        g_mps_ok = mps_self_test_locked();
        mps_matmul = want;
        g_in_mps_test = false;
        if (!g_mps_ok) NSLog(@"glm gpu: MPS matmuls differ from matmul_tiled here, kept off");
        // Book 17.33: the tile variant, kept only if bit-identical to matmul_tiled on this device.
        {
            // GLM_GPU_TILE=v forces variant v (0 = matmul_tiled); unset or "auto": the fastest
            // bit-identical one on this device's GPU, timed here (32x128 on an M5).
            const char* env = getenv("GLM_GPU_TILE");
            const bool autotile = !env || !strcmp(env, "auto");
            g_tile = 0;
            g_tile_report.clear();
            if (autotile) {
                std::vector<int> cands{0};
                for (int v : {1, 4, 5, 6})  // 2, 3 (K step 64) were slower on every shape on the M5
                    if (tile_self_test_locked(v)) cands.push_back(v);
                g_tile = tile_pick_locked(cands);
                if (getenv("GLM_GPU_DEBUG")) NSLog(@"glm gpu: tiles %s", g_tile_report.c_str());
            } else {
                const int want = atoi(env);
                if (want > 0 && want < kVars) {
                    if (tile_self_test_locked(want)) g_tile = want;
                    else NSLog(@"glm gpu: tile variant %d differs from matmul_tiled here, kept 0", want);
                }
            }
        }
        const bool want_t = tensor_matmul;
        tensor_matmul = true;  // for its test: g_tensor_ok gates use_tensor afterwards
        g_tensor_ok = true;
        g_tensor_ok = tensor_init_locked();
        tensor_matmul = want_t;
        if (!g_tensor_ok && want_t) NSLog(@"glm gpu: tensor matmuls unavailable or off tolerance here, kept off");
    }
    g_stats = Stats{};  // the self-tests are not the caller's work
    return g_ok;
}

bool init() {
    std::lock_guard<std::mutex> l(g_mu);
    return init_locked();
}

bool available() { return init(); }

Stats stats() {
    std::lock_guard<std::mutex> l(g_mu);
    return g_stats;
}

static void ensure(id<MTLBuffer> __strong& b, size_t n) {
    if (b && b.length >= n) return;
    size_t cap = b ? std::max(n, (size_t)b.length * 2) : std::max(n, (size_t)1 << 20);
    b = [g_dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
}
// The same without doubling (the attention and MPS buffers: their sizes are known).
static void ensure_exact(id<MTLBuffer> __strong& b, size_t n) {
    if (b && b.length >= n) return;
    b = nil;  // release the old one first
    b = [g_dev newBufferWithLength:std::max(n, (size_t)1 << 16) options:MTLResourceStorageModeShared];
}

bool matmul(const Mat& W, const float* X, int T, float* Y, bool accumulate) {
    if (W.dt != DType::Q4_0 && W.dt != DType::Q8_0 && W.dt != DType::BF16 && W.dt != DType::F32 && W.dt != DType::Q3K) return false;
    if (W.cols % QK != 0 || W.rows <= 0 || T <= 0) return false;
    if (W.dt == DType::Q3K && W.cols % QK3K != 0) return false;
    const size_t rb = row_bytes(W.dt, W.cols), wbytes = mat_bytes(W);
    if (wbytes > max_weight_bytes) return false;

    std::lock_guard<std::mutex> l(g_mu);
    if (!init_locked()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const MatJob job{W, X, T, Y};
    if (!(use_mps(job) || use_tensor(job) ? run_batch_locked(&job, 1, accumulate) : run_locked(W, X, T, Y, accumulate))) return false;
    g_stats.calls++;
    g_stats.batches++;
    g_stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// Book 17.26: Metal reads and writes the CPU's own memory (unified memory) through a
// no-copy buffer over the pages around [p, p + n), instead of a memcpy into a staging
// buffer and back. Same bytes, same kernel: same results. nil (memcpy instead) if
// GLM_GPU_NOCOPY=0 or Metal refuses the range.
// Wrapping has a fixed cost per range (Metal maps its pages for the GPU at each commit), so
// only ranges of at least GLM_GPU_NOCOPY_MIN bytes (default 4 MB) are wrapped.
// Measured (book 17.26): no gain on an M5 (the kernel runs ~2% slower on wrapped memory,
// which eats the saved copies), so it is off unless GLM_GPU_NOCOPY=1.
static const bool g_nocopy = getenv("GLM_GPU_NOCOPY") && getenv("GLM_GPU_NOCOPY")[0] == '1';
static const size_t g_nocopy_min = getenv("GLM_GPU_NOCOPY_MIN") ? (size_t)atoll(getenv("GLM_GPU_NOCOPY_MIN")) : (4u << 20);
// host_alloc memory (book 17.32). Small blocks (up to a quarter of a chunk) are carved from
// chunks of GLM_GPU_HOST_CHUNK MB (default 64), shared Metal buffers: a bump pointer per
// chunk, reset when its last block is freed, so the same few buffers (and pages) serve the
// whole prompt. Larger blocks get their own buffer, kept in a pool by size class (eighths
// of a power of two) of at most GLM_GPU_HOST_POOL MB (default 64). trim() frees the
// empty chunks and the pool.
static std::mutex g_host_mu;
struct HostBlock {
    id<MTLBuffer> buf;
    size_t cap;
    bool chunk;       // carved into small blocks
    size_t top = 0;   // chunk: bump pointer
    long live = 0;    // chunk: blocks in use
};
static std::map<uintptr_t, HostBlock> g_host;  // every buffer, by base address
static uintptr_t g_host_cur = 0;               // chunk being carved
static std::multimap<size_t, id<MTLBuffer>> g_host_free;
static size_t g_host_free_bytes = 0;
static size_t g_host_bytes = 0;  // buffers in g_host
static void host_peak() { g_stats.host_peak_bytes = std::max(g_stats.host_peak_bytes, (double)(g_host_bytes + g_host_free_bytes)); }
static size_t host_env_mb(const char* name, size_t def) { return (getenv(name) ? (size_t)atoll(getenv(name)) : def) << 20; }
static size_t host_class(size_t n) {
    size_t p = 4096;
    while (p < n) p <<= 1;
    const size_t step = std::max<size_t>(p / 8, 4096);
    return (n + step - 1) / step * step;
}
static id<MTLBuffer> host_new_locked(size_t cap) {
    const auto t0 = std::chrono::steady_clock::now();
    id<MTLBuffer> b = nil;
    @autoreleasepool { b = [g_dev newBufferWithLength:cap options:MTLResourceStorageModeShared]; }
    if (b) {
        g_stats.host_new++;
        g_stats.host_new_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return b;
}
static void* host_alloc_impl(size_t n) {
    if (!g_ok || n == 0) return nullptr;
    static const bool off = getenv("GLM_GPU_HOST") && getenv("GLM_GPU_HOST")[0] == '0';  // A/B: the copies of before
    if (off) return nullptr;
    static const size_t chunk = host_env_mb("GLM_GPU_HOST_CHUNK", 64);
    std::lock_guard<std::mutex> l(g_host_mu);
    const size_t need = (n + 255) & ~(size_t)255;
    if (need <= chunk / 4) {
        auto fits = [&](uintptr_t base) { return base && g_host[base].top + need <= g_host[base].cap; };
        if (!fits(g_host_cur)) {
            g_host_cur = 0;
            for (auto& kv : g_host)  // an empty chunk (reset), or one with room
                if (kv.second.chunk && kv.second.top + need <= kv.second.cap) { g_host_cur = kv.first; break; }
            if (!g_host_cur) {
                id<MTLBuffer> b = host_new_locked(chunk);
                if (!b) return nullptr;
                g_host_cur = (uintptr_t)b.contents;
                g_host[g_host_cur] = {b, chunk, true};
                g_host_bytes += chunk;
                host_peak();
            } else g_stats.host_reused++;
        }
        HostBlock& c = g_host[g_host_cur];
        void* p = (uint8_t*)c.buf.contents + c.top;
        c.top += need;
        c.live++;
        return p;
    }
    const size_t cap = host_class(n);
    id<MTLBuffer> b = nil;
    auto it = g_host_free.find(cap);
    if (it != g_host_free.end()) {
        b = it->second;
        g_host_free.erase(it);
        g_host_free_bytes -= cap;
        g_stats.host_reused++;
    } else if (!(b = host_new_locked(cap))) return nullptr;
    g_host[(uintptr_t)b.contents] = {b, cap, false};
    g_host_bytes += cap;
    host_peak();
    return b.contents;
}
// The buffer holding address a (caller holds g_host_mu), or end().
static std::map<uintptr_t, HostBlock>::iterator host_owner(uintptr_t a) {
    auto it = g_host.upper_bound(a);
    if (it == g_host.begin()) return g_host.end();
    --it;
    return a < it->first + it->second.cap ? it : g_host.end();
}
static bool host_free_impl(void* p) {
    if (!p) return false;
    static const size_t limit = host_env_mb("GLM_GPU_HOST_POOL", 64);
    std::lock_guard<std::mutex> l(g_host_mu);
    auto it = host_owner((uintptr_t)p);
    if (it == g_host.end()) return false;
    HostBlock& hb = it->second;
    if (hb.chunk) {
        if (--hb.live == 0) hb.top = 0;  // every block freed: carve it again from the start
        return true;
    }
    if (g_host_free_bytes + hb.cap <= limit) {
        g_host_free.emplace(hb.cap, hb.buf);
        g_host_free_bytes += hb.cap;
    }
    g_host_bytes -= hb.cap;
    g_host.erase(it);
    return true;
}
// Entry points in their own autorelease pools: they run on engine threads without one, where
// an autoreleased reference to a released buffer would keep its memory until the thread ends.
void* host_alloc(size_t n) { @autoreleasepool { return host_alloc_impl(n); } }
size_t host_min_bytes() {
    static const size_t n = getenv("GLM_GPU_HOST_MIN") ? (size_t)atoll(getenv("GLM_GPU_HOST_MIN")) : (256u << 10);
    return n;
}
bool host_free(void* p) { @autoreleasepool { return host_free_impl(p); } }
static void host_trim() {
    std::lock_guard<std::mutex> l(g_host_mu);
    g_host_free.clear();
    g_host_free_bytes = 0;
    for (auto it = g_host.begin(); it != g_host.end();)
        if (it->second.chunk && it->second.live == 0) { g_host_bytes -= it->second.cap; it = g_host.erase(it); }
        else ++it;
    if (!g_host.count(g_host_cur)) g_host_cur = 0;
}
// The host_alloc buffer holding [p, p + n), or nil.
static id<MTLBuffer> host_find(const void* p, size_t n, size_t* off) {
    if (!p) return nil;
    std::lock_guard<std::mutex> l(g_host_mu);
    auto it = host_owner((uintptr_t)p);
    if (it == g_host.end() || (uintptr_t)p + n > it->first + it->second.cap) return nil;
    *off = (uintptr_t)p - it->first;
    return it->second.buf;
}

static id<MTLBuffer> wrap(const void* p, size_t n, size_t* off) {
    if (id<MTLBuffer> b = host_find(p, n, off)) { g_stats.inplace++; return b; }
    if (!g_nocopy || !p || n < g_nocopy_min) return nil;
    static const uintptr_t pg = (uintptr_t)getpagesize();
    const uintptr_t a = (uintptr_t)p, b = a & ~(pg - 1), e = (a + n + pg - 1) & ~(pg - 1);
    id<MTLBuffer> buf = [g_dev newBufferWithBytesNoCopy:(void*)b length:e - b options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (buf) { *off = a - b; g_stats.wrapped++; }
    else g_stats.wrap_failed++;
    return buf;
}

static bool run_locked(const Mat& W, const float* X, int T, float* Y, bool accumulate) {
    const size_t rb = row_bytes(W.dt, W.cols), wbytes = mat_bytes(W);
    @autoreleasepool {
        const size_t xbytes = (size_t)T * W.cols * 4, ybytes = (size_t)T * W.rows * 4;
        size_t wo = 0, xo = 0, yo = 0;
        id<MTLBuffer> wb = wrap(W.data, wbytes, &wo), xb = wrap(X, xbytes, &xo), yb = accumulate ? nil : wrap(Y, ybytes, &yo);  // see encode_batch_locked
        if (!wb) ensure(g_w, wbytes);
        if (!xb) ensure(g_x, xbytes);
        if (!yb) ensure(g_y, ybytes);
        if ((!wb && !g_w) || (!xb && !g_x) || (!yb && !g_y)) return false;
        // Unified memory: one memcpy into a GPU-visible buffer where it could not be wrapped.
        const auto c0 = std::chrono::steady_clock::now();
        if (!wb) { std::memcpy(g_w.contents, W.data, wbytes); wb = g_w; g_stats.copied_w += wbytes; }
        if (!xb) { std::memcpy(g_x.contents, X, xbytes); xb = g_x; g_stats.copied_x += xbytes; }
        const bool ycopy = !yb;
        if (ycopy) { if (accumulate) { std::memcpy(g_y.contents, Y, ybytes); g_stats.copied_y += ybytes; } yb = g_y; }
        g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        Params p{(uint32_t)T, (uint32_t)W.rows, (uint32_t)W.cols, (uint32_t)rb, (uint32_t)W.dt, accumulate ? 1u : 0u};

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t tm = 32, nt = 128, tn = 64;
        const MatJob mj{W, X, T, Y};
        [enc setComputePipelineState:mm_pso(mj, &tm, &nt, &tn)];
        [enc setBuffer:wb offset:wo atIndex:0];
        [enc setBuffer:xb offset:xo atIndex:1];
        [enc setBuffer:yb offset:yo atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((W.rows + tn - 1) / tn, (T + tm - 1) / tm, 1)
            threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;  // e.g. GPU denied in background
        g_stats.busy_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
        const auto c1 = std::chrono::steady_clock::now();
        if (ycopy) { std::memcpy(Y, g_y.contents, ybytes); g_stats.copied_y += ybytes; }
        g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c1).count();
    }
    return true;
}

static bool supported(const Mat& W, int T) {
    if (W.dt != DType::Q4_0 && W.dt != DType::Q8_0 && W.dt != DType::BF16 && W.dt != DType::F32 && W.dt != DType::Q3K) return false;
    if (W.cols % QK != 0 || W.rows <= 0 || T <= 0) return false;
    if (W.dt == DType::Q3K && W.cols % QK3K != 0) return false;
    return mat_bytes(W) <= max_weight_bytes;
}

static size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

// Book 17.30: jobs of >= 16 tokens (GLM_GPU_MPS_MIN) and >= 64 rows go to MPS (fp32 weights unpacked first,
// ~3.5 TFLOP/s on an M5 against ~1.9 for matmul_tiled). On the M5 MPS sums in the same
// order as matmul_tiled (simdgroup 8x8 products along K): bit-identical results, which
// init() checks on this device (mps_self_test_locked). Weights up to 16 MB as fp32.
static bool use_tensor(const MatJob& j) {
    return tensor_matmul && g_tensor_ok && !g_force_tiled && j.T >= 16 && j.W.rows >= 64 && j.W.cols % 16 == 0 &&
           (size_t)j.W.rows * j.W.cols * 2 <= (32u << 20);
}
static int mps_min_tokens() {
    static const int n = getenv("GLM_GPU_MPS_MIN") ? atoi(getenv("GLM_GPU_MPS_MIN")) : 16;
    return n;
}
static bool use_mps(const MatJob& j) {
    return mps_matmul && (g_mps_ok || g_in_mps_test) && !g_force_tiled && g_deq_pso && j.T >= mps_min_tokens() && j.W.rows >= 64 &&
           j.W.cols % 16 == 0 && (size_t)j.W.rows * j.W.cols * 4 <= (16u << 20);
}

// Jobs [0, n) in one command buffer. Inputs with the same pointer and shape are copied
// once; outputs with the same pointer share one region (with `accumulate`, each job adds
// to it after the one before: serial dispatches with a barrier between them).
// A command buffer in flight and what to do when it is done (book 17.32).
struct Pending {
    id<MTLCommandBuffer> cmd;
    struct Out { float* dst; const uint8_t* src; size_t bytes; };
    std::vector<Out> outs;      // staged outputs, copied back when done
    std::vector<void*> owned;   // host_alloc blocks of this batch (own staging)
};
// A region of a GPU buffer: the reusable staging buffer (shared by synchronous calls) or a
// host_alloc block owned by one batch in flight.
struct Region { id<MTLBuffer> buf; size_t off = 0; uint8_t* ptr = nullptr; size_t cap = 0; };
static bool region_locked(id<MTLBuffer> __strong& shared, size_t n, bool own, Pending& pd, Region& r) {
    if (!own) {
        ensure(shared, n);
        if (!shared) return false;
        r = {shared, 0, (uint8_t*)shared.contents, n};
        return true;
    }
    void* p = host_alloc(n);
    if (!p) return false;
    pd.owned.push_back(p);
    size_t off = 0;
    r = {host_find(p, n, &off), off, (uint8_t*)p, n};
    return r.buf != nil;
}

// Encodes and commits jobs [0, n) as one command buffer, without waiting. With `own`, its
// staging (weights, inputs or outputs not already in host_alloc memory, MPS scratch) is
// its own, so other batches can be encoded while it runs; otherwise it uses the reusable
// buffers and must be finished before the next call.
static bool encode_batch_locked(const MatJob* jobs, int n, bool accumulate, Pending& pd, bool own) {
    @autoreleasepool {
        // Each operand is used in place (host_alloc memory, or wrapped: book 17.26) or
        // staged: copied into a staging region at its offset. Inputs with the same pointer
        // and shape share one region, as do outputs with the same pointer.
        std::vector<size_t> woff(n), xoff(n), yoff(n);
        std::vector<id<MTLBuffer>> wbuf(n), xbuf(n), ybuf(n);
        std::vector<int> wfirst, xfirst, yfirst;  // job that owns each distinct weight / input / output region
        std::vector<bool> wdup(n, false), wst(n, false), xst(n, false), yst(n, false);
        size_t wtot = 0, xtot = 0, ytot = 0;
        for (int i = 0; i < n; i++) {
            const MatJob& j = jobs[i];
            const size_t wbytes = mat_bytes(j.W);
            int same = -1;
            for (int k : wfirst)  // the same weights in several jobs (one per prompt piece): copied once
                if (jobs[k].W.data == j.W.data && jobs[k].W.dt == j.W.dt && jobs[k].W.rows == j.W.rows && jobs[k].W.cols == j.W.cols) { same = k; break; }
            if (same >= 0) { woff[i] = woff[same]; wbuf[i] = wbuf[same]; wst[i] = wst[same]; wdup[i] = true; }
            else {
                if (!(wbuf[i] = wrap(j.W.data, wbytes, &woff[i]))) { woff[i] = wtot; wtot += align256(wbytes); wst[i] = true; }
                wfirst.push_back(i);
            }
            same = -1;
            for (int k : xfirst)
                if (jobs[k].X == j.X && jobs[k].T == j.T && jobs[k].W.cols == j.W.cols) { same = k; break; }
            if (same >= 0) { xoff[i] = xoff[same]; xbuf[i] = xbuf[same]; xst[i] = xst[same]; }
            else {
                const size_t xb = (size_t)j.T * j.W.cols * 4;
                if (!(xbuf[i] = wrap(j.X, xb, &xoff[i]))) { xoff[i] = xtot; xtot += align256(xb); xst[i] = true; }
                xfirst.push_back(i);
            }
            same = -1;
            for (int k : yfirst)
                if (jobs[k].Y == j.Y) { same = k; break; }
            if (same >= 0) {
                if (jobs[same].T != j.T || jobs[same].W.rows != j.W.rows) return false;  // overlapping outputs
                yoff[i] = yoff[same]; ybuf[i] = ybuf[same]; yst[i] = yst[same];
            } else {
                const size_t yb = (size_t)j.T * j.W.rows * 4;
                // Outputs added to are staged (copied in and out) even in host_alloc memory: if the
                // GPU fails midway, Y is untouched and the caller can add again on the CPU.
                if (!(ybuf[i] = accumulate ? nil : wrap(j.Y, yb, &yoff[i]))) { yoff[i] = ytot; ytot += align256(yb); yst[i] = true; }
                yfirst.push_back(i);
            }
        }
        Region wr, xr, yr;
        if (wtot && !region_locked(g_w, wtot, own, pd, wr)) return false;
        if (xtot && !region_locked(g_x, xtot, own, pd, xr)) return false;
        if (ytot && !region_locked(g_y, ytot, own, pd, yr)) return false;
        const auto c0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i++) {  // staged ones (and the jobs sharing them) point into their region
            if (wst[i]) { if (!wdup[i]) { const size_t wb = mat_bytes(jobs[i].W);
                                          std::memcpy(wr.ptr + woff[i], jobs[i].W.data, wb); g_stats.copied_w += wb; }
                          wbuf[i] = wr.buf; }
            if (xst[i]) xbuf[i] = xr.buf;
            if (yst[i]) ybuf[i] = yr.buf;
        }
        for (int k : xfirst)
            if (xst[k]) { const size_t xb = (size_t)jobs[k].T * jobs[k].W.cols * 4;
                          std::memcpy(xr.ptr + xoff[k], jobs[k].X, xb); g_stats.copied_x += xb; }
        for (int k : yfirst)
            if (yst[k]) {
                const size_t yb = (size_t)jobs[k].T * jobs[k].W.rows * 4;
                if (accumulate) { std::memcpy(yr.ptr + yoff[k], jobs[k].Y, yb); g_stats.copied_y += yb; }
                pd.outs.push_back({jobs[k].Y, yr.ptr + yoff[k], yb});
            }
        // offsets of staged operands are relative to their region
        for (int i = 0; i < n; i++) {
            if (wst[i]) woff[i] += wr.off;
            if (xst[i]) xoff[i] += xr.off;
            if (yst[i]) yoff[i] += yr.off;
        }
        g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = nil;  // open serial encoder for matmul_tiled jobs
        int in_enc = 0, scr = 0;
        Region own_scr[2];
        for (int i = 0; i < n; i++) {
            const MatJob& j = jobs[i];
            const size_t rb = row_bytes(j.W.dt, j.W.cols);
            Params p{(uint32_t)j.T, (uint32_t)j.W.rows, (uint32_t)j.W.cols, (uint32_t)rb, (uint32_t)j.W.dt,
                     accumulate ? 1u : 0u};
            if (use_tensor(j)) {  // book 17.32: half-precision tensor matmul, its own encoder
                if (enc) { [enc endEncoding]; enc = nil; in_enc = 0; }
                const size_t wb2 = align256((size_t)j.W.rows * j.W.cols * 2), need = wb2 + align256((size_t)j.T * j.W.cols * 2);
                Region& o = own_scr[scr];
                if (own) {  // exactly what this job needs (book 17.32: 16 MB blocks cost the phone memory)
                    if (!o.ptr || o.cap < need)
                        if (!region_locked(g_scr[scr], need, true, pd, o)) return false;
                } else {
                    ensure_exact(g_scr[scr], need);
                    if (!g_scr[scr]) return false;
                    o = {g_scr[scr], 0, nullptr, need};
                }
                const Region sr = o;
                scr ^= 1;
                struct { int T, N, K; } tp{j.T, j.W.rows, j.W.cols};
                const uint32_t nx = (uint32_t)((size_t)j.T * j.W.cols);
                id<MTLComputeCommandEncoder> te = [cmd computeCommandEncoder];
                [te setComputePipelineState:g_t_deq];
                [te setBuffer:wbuf[i] offset:woff[i] atIndex:0];
                [te setBuffer:sr.buf offset:sr.off atIndex:1];
                [te setBytes:&p length:sizeof p atIndex:2];
                [te dispatchThreads:MTLSizeMake((size_t)j.W.rows * (j.W.cols / 16), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [te setComputePipelineState:g_t_cvt];
                [te setBuffer:xbuf[i] offset:xoff[i] atIndex:0];
                [te setBuffer:sr.buf offset:sr.off + wb2 atIndex:1];
                [te setBytes:&nx length:sizeof nx atIndex:2];
                [te dispatchThreads:MTLSizeMake(nx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [te memoryBarrierWithScope:MTLBarrierScopeBuffers];
                id<MTLComputePipelineState> mm = accumulate ? g_t_mma : g_t_mm;
                [te setComputePipelineState:mm];
                [te setBuffer:sr.buf offset:sr.off + wb2 atIndex:0];
                [te setBuffer:sr.buf offset:sr.off atIndex:1];
                [te setBuffer:ybuf[i] offset:yoff[i] atIndex:2];
                [te setBytes:&tp length:sizeof tp atIndex:3];
                [te dispatchThreadgroups:MTLSizeMake((j.W.rows + 63) / 64, (j.T + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(mm.threadExecutionWidth * 4, 1, 1)];
                [te endEncoding];
                g_stats.tensor_calls++;
                continue;
            }
            if (use_mps(j)) {  // separate passes; Metal orders them by the buffers they share
                if (enc) { [enc endEncoding]; enc = nil; in_enc = 0; }
                const size_t sbytes = (size_t)j.W.rows * j.W.cols * 4;
                Region sr;
                if (own) {
                    Region& o = own_scr[scr];
                    if (!o.ptr || o.cap < sbytes) {  // a block of the largest size (16 MB)
                        if (!region_locked(g_scr[scr], 16u << 20, true, pd, o)) return false;
                    }
                    sr = o;
                } else {
                    ensure_exact(g_scr[scr], sbytes);
                    if (!g_scr[scr]) return false;
                    sr = {g_scr[scr], 0, nullptr};
                }
                scr ^= 1;
                id<MTLComputeCommandEncoder> de = [cmd computeCommandEncoder];
                [de setComputePipelineState:g_deq_pso];
                [de setBuffer:wbuf[i] offset:woff[i] atIndex:0];
                [de setBuffer:sr.buf offset:sr.off atIndex:1];
                [de setBytes:&p length:sizeof p atIndex:2];
                [de dispatchThreads:MTLSizeMake((size_t)j.W.rows * (j.W.cols / 16), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [de endEncoding];
                MPSMatrix* X = [[MPSMatrix alloc] initWithBuffer:xbuf[i] offset:xoff[i]
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:j.T columns:j.W.cols rowBytes:(size_t)j.W.cols * 4 dataType:MPSDataTypeFloat32]];
                MPSMatrix* Wm = [[MPSMatrix alloc] initWithBuffer:sr.buf offset:sr.off
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:j.W.rows columns:j.W.cols rowBytes:(size_t)j.W.cols * 4 dataType:MPSDataTypeFloat32]];
                MPSMatrix* Ym = [[MPSMatrix alloc] initWithBuffer:ybuf[i] offset:yoff[i]
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:j.T columns:j.W.rows rowBytes:(size_t)j.W.rows * 4 dataType:MPSDataTypeFloat32]];
                MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_dev transposeLeft:NO transposeRight:YES
                    resultRows:j.T resultColumns:j.W.rows interiorColumns:j.W.cols alpha:1 beta:accumulate ? 1 : 0];
                [mm encodeToCommandBuffer:cmd leftMatrix:X rightMatrix:Wm resultMatrix:Ym];
                g_stats.mps_calls++;
                continue;
            }
            if (!enc) enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            if (accumulate && in_enc > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            in_enc++;
            uint32_t tm = 32, nt = 128, tn = 64;
            [enc setComputePipelineState:mm_pso(j, &tm, &nt, &tn)];
            [enc setBuffer:wbuf[i] offset:woff[i] atIndex:0];
            [enc setBuffer:xbuf[i] offset:xoff[i] atIndex:1];
            [enc setBuffer:ybuf[i] offset:yoff[i] atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((j.W.rows + tn - 1) / tn, (j.T + tm - 1) / tm, 1)
                threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        }
        if (enc) [enc endEncoding];
        [cmd commit];
        pd.cmd = cmd;
    }
    return true;
}

// Waits for a committed batch, copies its staged outputs back and frees its own staging.
static bool finish_locked(Pending& pd) {
    bool ok = pd.cmd != nil;
    if (ok) {
        [pd.cmd waitUntilCompleted];
        ok = pd.cmd.status == MTLCommandBufferStatusCompleted;  // e.g. GPU denied in background
        if (ok) {
            g_stats.busy_seconds += pd.cmd.GPUEndTime - pd.cmd.GPUStartTime;
            const auto c1 = std::chrono::steady_clock::now();
            for (auto& o : pd.outs) { std::memcpy(o.dst, o.src, o.bytes); g_stats.copied_y += o.bytes; }
            g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c1).count();
        }
    }
    for (void* p : pd.owned) host_free(p);
    pd = Pending{};
    return ok;
}

static bool run_batch_locked(const MatJob* jobs, int n, bool accumulate) {
    Pending pd;
    if (!encode_batch_locked(jobs, n, accumulate, pd, false)) { finish_locked(pd); return false; }
    return finish_locked(pd);
}

int matmul_batch(const MatJob* jobs, int n, bool accumulate) {
    static const bool off = getenv("GLM_GPU_BATCH") && getenv("GLM_GPU_BATCH")[0] == '0';  // A/B: one call each
    if (off) return 0;
    for (int i = 0; i < n; i++)
        if (!supported(jobs[i].W, jobs[i].T)) return 0;
    std::lock_guard<std::mutex> l(g_mu);
    if (!init_locked()) return 0;
    // Pieces of at most ~48 MB of weights + inputs + outputs, so the reusable buffers stay
    // within the app's GPU allowance (a prompt's 96 linear-attention projections alone
    // write ~100 MB).
    constexpr size_t kPieceBytes = 48u << 20;
    int done = 0;
    while (done < n) {
        int end = done;
        size_t bytes = 0;
        std::vector<const float*> xs, ys;
        auto cost = [&](const MatJob& j) {  // bytes this job adds to the piece
            size_t b = align256(mat_bytes(j.W));
            if (std::find(xs.begin(), xs.end(), j.X) == xs.end()) b += align256((size_t)j.T * j.W.cols * 4);
            if (std::find(ys.begin(), ys.end(), j.Y) == ys.end()) b += align256((size_t)j.T * j.W.rows * 4);
            return b;
        };
        do {
            bytes += cost(jobs[end]);
            xs.push_back(jobs[end].X);
            ys.push_back(jobs[end].Y);
            end++;
        } while (end < n && bytes + cost(jobs[end]) <= kPieceBytes);
        const auto t0 = std::chrono::steady_clock::now();
        if (!run_batch_locked(jobs + done, end - done, accumulate)) return done;
        g_stats.calls += end - done;
        g_stats.batches++;
        g_stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        done = end;
    }
    return done;
}

// Book 17.32: matmul_batch without waiting. Each piece (as in matmul_batch) is its own
// command buffer with its own staging; matmul_batch_wait finishes them.
static std::mutex g_tk_mu;
static std::map<int, std::vector<Pending>> g_tickets;
static int g_next_ticket = 1;
int matmul_batch_start(const MatJob* jobs, int n, bool accumulate) {
    static const bool off = getenv("GLM_GPU_ASYNC") && getenv("GLM_GPU_ASYNC")[0] == '0';
    if (off || n <= 0) return 0;
    for (int i = 0; i < n; i++)
        if (!supported(jobs[i].W, jobs[i].T)) return 0;
    std::lock_guard<std::mutex> l(g_mu);
    if (!init_locked()) return 0;
    constexpr size_t kPieceBytes = 48u << 20;
    std::vector<Pending> pds;
    const auto t0 = std::chrono::steady_clock::now();
    int done = 0;
    while (done < n) {
        int end = done;
        size_t bytes = 0;
        do bytes += align256(mat_bytes(jobs[end].W)), end++;
        while (end < n && bytes + align256(mat_bytes(jobs[end].W)) <= kPieceBytes);
        if (accumulate && (done > 0 || end < n)) {  // each piece would stage Y before the one
            for (auto& q : pds) finish_locked(q);     // before has added to it: one piece only
            return 0;
        }
        Pending pd;
        if (!encode_batch_locked(jobs + done, end - done, accumulate, pd, true)) {
            finish_locked(pd);
            for (auto& q : pds) finish_locked(q);  // let what was committed finish; the caller redoes all
            return 0;
        }
        pds.push_back(std::move(pd));
        g_stats.calls += end - done;
        g_stats.batches++;
        done = end;
    }
    g_stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> tl(g_tk_mu);
    const int t = g_next_ticket++;
    g_tickets[t] = std::move(pds);
    return t;
}

bool matmul_batch_wait(int ticket) {
    std::vector<Pending> pds;
    {
        std::lock_guard<std::mutex> tl(g_tk_mu);
        auto it = g_tickets.find(ticket);
        if (it == g_tickets.end()) return false;
        pds = std::move(it->second);
        g_tickets.erase(it);
    }
    std::lock_guard<std::mutex> l(g_mu);
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    for (auto& pd : pds) ok = finish_locked(pd) && ok;
    g_stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return ok;
}

// ---- prompt attention (book 17.28)
struct AttnParams {
    uint32_t NQ, G, base, kvstride;
    float scale;
};
static id<MTLComputePipelineState> g_attn_pso;
static bool g_attn_tried = false;
static id<MTLBuffer> g_q, g_o;

static bool attn_init_locked() {
    if (g_attn_tried) return g_attn_pso != nil;
    g_attn_tried = true;
    @autoreleasepool {
        MTLCompileOptions* co = [MTLCompileOptions new];
        const int qh = getenv("GLM_GPU_ATTN_QH") ? atoi(getenv("GLM_GPU_ATTN_QH")) : 0;
        const int ph = getenv("GLM_GPU_ATTN_PH") ? atoi(getenv("GLM_GPU_ATTN_PH")) : 0;
        co.preprocessorMacros = @{@"QH": @(qh), @"PH": @(ph)};
        NSError* err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:@(kAttnSource) options:co error:&err];
        if (!lib) { NSLog(@"glm gpu: attention shader failed: %@", err); return false; }
        g_attn_pso = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"attn_prompt"] error:&err];
    }
    return g_attn_pso != nil;
}

static id<MTLComputePipelineState> g_unpack_pso, g_soft_pso;
static id<MTLComputePipelineState> g_unpack_t_pso;  // book 17.33
static id<MTLBuffer> g_kc, g_vc, g_s;

static bool helpers_init_locked() {
    static bool tried = false;
    if (tried) return g_soft_pso != nil;
    tried = true;
    @autoreleasepool {
        NSError* err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:@(kAttnHelpers) options:[MTLCompileOptions new] error:&err];
        if (!lib) { NSLog(@"glm gpu: attention helpers failed: %@", err); return false; }
        g_unpack_pso = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kv_unpack"] error:&err];
        g_soft_pso = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"attn_softmax"] error:&err];
        g_unpack_t_pso = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kv_unpack_t"] error:&err];
    }
    return g_unpack_pso != nil && g_soft_pso != nil;
}

// The flash kernel above (one pass, ~0.5 TFLOP/s on an M5): GLM_GPU_ATTN_KERNEL=flash.
static bool attention_flash_locked(const float* q, int T, int G, const uint16_t* cache, int KVH, int j, int hd,
                                   int base, float scale, float* o) {
    if (!attn_init_locked()) return false;
    const int NQ = T * G, NQp = (NQ + 31) / 32 * 32, N = base + T;
    @autoreleasepool {
        const size_t qbytes = (size_t)NQp * hd * 4, kvbytes = (size_t)N * KVH * 2 * hd * 2;
        ensure_exact(g_q, qbytes);
        ensure_exact(g_o, qbytes);
        size_t kvo = 0;
        id<MTLBuffer> kv = wrap(cache, kvbytes, &kvo);
        if (!kv) { ensure(g_w, kvbytes); if (!g_w) return false; std::memcpy(g_w.contents, cache, kvbytes); kv = g_w; }
        if (!g_q || !g_o) return false;
        std::memcpy(g_q.contents, q, (size_t)NQ * hd * 4);
        std::memset((uint8_t*)g_q.contents + (size_t)NQ * hd * 4, 0, (size_t)(NQp - NQ) * hd * 4);
        AttnParams p{(uint32_t)NQ, (uint32_t)G, (uint32_t)base, (uint32_t)(KVH * 2 * hd), scale};
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_attn_pso];
        [enc setBuffer:g_q offset:0 atIndex:0];
        [enc setBuffer:kv offset:kvo + (size_t)j * 2 * hd * 2 atIndex:1];
        [enc setBuffer:g_o offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(NQp / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        g_stats.busy_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
        g_stats.attn_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
        std::memcpy(o, g_o.contents, (size_t)NQ * hd * 4);
    }
    return true;
}

// Scores and outputs as MPS matrix products (~3.5 TFLOP/s in fp32 on an M5), over tiles
// of query rows: S = Q_tile . K^T, masked softmax, O_tile = P . V; keys past a tile's last
// token are left out of its products.
static bool attention_mps_locked(const float* q, int T, int G, const uint16_t* cache, int KVH, int j, int hd,
                                 int base, float scale, float* o) {
    if (!helpers_init_locked()) return false;
    const int NQ = T * G, N = base + T;
    // tile rows: whole tokens, scores tile at most ~32 MB
    int R = std::max(G, (int)((32u << 20) / ((size_t)N * 4)) / G * G);
    R = std::min(R, NQ);
    @autoreleasepool {
        const size_t qbytes = (size_t)NQ * hd * 4, kvbytes = (size_t)N * KVH * 2 * hd * 2, cbytes = (size_t)N * hd * 4;
        // q and o in place when they are host_alloc memory (book 17.32)
        size_t qo = 0, oo = 0;
        id<MTLBuffer> qb = host_find(q, qbytes, &qo), ob = host_find(o, qbytes, &oo);
        if (!qb) ensure_exact(g_q, qbytes);
        if (!ob) ensure_exact(g_o, qbytes);
        ensure(g_w, kvbytes);
        ensure_exact(g_kc, cbytes);
        ensure_exact(g_vc, cbytes);
        ensure_exact(g_s, (size_t)R * N * 4);
        if ((!qb && !g_q) || (!ob && !g_o) || !g_w || !g_kc || !g_vc || !g_s) return false;
        const auto c0 = std::chrono::steady_clock::now();
        std::memcpy(g_w.contents, cache, kvbytes);
        g_stats.copied_x += kvbytes;
        if (!qb) { std::memcpy(g_q.contents, q, qbytes); g_stats.copied_x += qbytes; qb = g_q; }
        else g_stats.inplace++;
        g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        {
            struct { uint32_t N, kvstride; } up{(uint32_t)N, (uint32_t)(KVH * 2 * hd)};
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_unpack_pso];
            [enc setBuffer:g_w offset:(size_t)j * 2 * hd * 2 atIndex:0];
            [enc setBuffer:g_kc offset:0 atIndex:1];
            [enc setBuffer:g_vc offset:0 atIndex:2];
            [enc setBytes:&up length:sizeof up atIndex:3];
            [enc dispatchThreads:MTLSizeMake((size_t)N * 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        for (int r0 = 0; r0 < NQ; r0 += R) {
            const int rows = std::min(R, NQ - r0);
            const int Nt = base + (r0 + rows - 1) / G + 1;  // keys the tile's last row sees
            MPSMatrix* Qm = [[MPSMatrix alloc] initWithBuffer:qb offset:qo + (size_t)r0 * hd * 4
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:hd rowBytes:hd * 4 dataType:MPSDataTypeFloat32]];
            MPSMatrix* Km = [[MPSMatrix alloc] initWithBuffer:g_kc
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:Nt columns:hd rowBytes:hd * 4 dataType:MPSDataTypeFloat32]];
            MPSMatrix* Vm = [[MPSMatrix alloc] initWithBuffer:g_vc
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:Nt columns:hd rowBytes:hd * 4 dataType:MPSDataTypeFloat32]];
            MPSMatrix* Sm = [[MPSMatrix alloc] initWithBuffer:g_s
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:Nt rowBytes:(size_t)Nt * 4 dataType:MPSDataTypeFloat32]];
            MPSMatrix* Om = [[MPSMatrix alloc] initWithBuffer:(ob ? ob : g_o) offset:(ob ? oo : 0) + (size_t)r0 * hd * 4
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:hd rowBytes:hd * 4 dataType:MPSDataTypeFloat32]];
            MPSMatrixMultiplication* qk = [[MPSMatrixMultiplication alloc] initWithDevice:g_dev transposeLeft:NO transposeRight:YES
                resultRows:rows resultColumns:Nt interiorColumns:hd alpha:1 beta:0];
            MPSMatrixMultiplication* pv = [[MPSMatrixMultiplication alloc] initWithDevice:g_dev transposeLeft:NO transposeRight:NO
                resultRows:rows resultColumns:hd interiorColumns:Nt alpha:1 beta:0];
            [qk encodeToCommandBuffer:cmd leftMatrix:Qm rightMatrix:Km resultMatrix:Sm];
            struct { uint32_t N, G, base, r0; float scale; } sp{(uint32_t)Nt, (uint32_t)G, (uint32_t)base, (uint32_t)r0, scale};
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_soft_pso];
            [enc setBuffer:g_s offset:0 atIndex:0];
            [enc setBytes:&sp length:sizeof sp atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [pv encodeToCommandBuffer:cmd leftMatrix:Sm rightMatrix:Vm resultMatrix:Om];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        g_stats.busy_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
        g_stats.attn_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
        const auto c1 = std::chrono::steady_clock::now();
        if (!ob) { std::memcpy(o, g_o.contents, qbytes); g_stats.copied_y += qbytes; }
        g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c1).count();
    }
    return true;
}

// Book 17.33: the same as attention_mps_locked with the two products on matmul_tiled (its chosen
// tile) instead of MPS: S = Q.K^T with fp32 key rows, O = P.V against V transposed. On the
// phone's GPU MPS matmuls were 39% slower than matmul_tiled (17.30). Rounding-level like the
// MPS path (another summation order), not the same floats.
static bool attention_tiled_locked(const float* q, int T, int G, const uint16_t* cache, int KVH, int j, int hd,
                                   int base, float scale, float* o) {
    if (!helpers_init_locked() || !g_unpack_t_pso) return false;
    const int NQ = T * G, N = base + T, Np = (N + 31) / 32 * 32;
    int R = std::max(G, (int)((32u << 20) / ((size_t)Np * 4)) / G * G);
    R = std::min(R, NQ);
    @autoreleasepool {
        const size_t qbytes = (size_t)NQ * hd * 4, kvbytes = (size_t)N * KVH * 2 * hd * 2, cbytes = (size_t)Np * hd * 4;
        size_t qo = 0, oo = 0;
        id<MTLBuffer> qb = host_find(q, qbytes, &qo), ob = host_find(o, qbytes, &oo);
        if (!qb) ensure_exact(g_q, qbytes);
        if (!ob) ensure_exact(g_o, qbytes);
        ensure(g_w, kvbytes);
        ensure_exact(g_kc, cbytes);
        ensure_exact(g_vc, cbytes);
        ensure_exact(g_s, (size_t)R * Np * 4);
        if ((!qb && !g_q) || (!ob && !g_o) || !g_w || !g_kc || !g_vc || !g_s) return false;
        const auto c0 = std::chrono::steady_clock::now();
        std::memcpy(g_w.contents, cache, kvbytes);
        g_stats.copied_x += kvbytes;
        if (!qb) { std::memcpy(g_q.contents, q, qbytes); g_stats.copied_x += qbytes; qb = g_q; qo = 0; }
        else g_stats.inplace++;
        if (!ob) { ob = g_o; oo = 0; }
        g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        {
            struct { uint32_t N, Np, kvstride; } up{(uint32_t)N, (uint32_t)Np, (uint32_t)(KVH * 2 * hd)};
            [enc setComputePipelineState:g_unpack_t_pso];
            [enc setBuffer:g_w offset:(size_t)j * 2 * hd * 2 atIndex:0];
            [enc setBuffer:g_kc offset:0 atIndex:1];
            [enc setBuffer:g_vc offset:0 atIndex:2];
            [enc setBytes:&up length:sizeof up atIndex:3];
            [enc dispatchThreads:MTLSizeMake((size_t)Np * 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        auto mm = [&](id<MTLBuffer> wb, size_t wo, uint32_t rows, uint32_t cols, uint32_t row_bytes, id<MTLBuffer> xb, size_t xo,
                      uint32_t T_, id<MTLBuffer> yb, size_t yo) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            Params p{T_, rows, cols, row_bytes, (uint32_t)DType::F32, 0u};
            uint32_t tm = 32, nt = 128, tn = 64;
            const MatJob mj{Mat{DType::F32, (int)rows, (int)cols, nullptr}, nullptr, (int)T_, nullptr};
            [enc setComputePipelineState:mm_pso(mj, &tm, &nt, &tn)];
            [enc setBuffer:wb offset:wo atIndex:0];
            [enc setBuffer:xb offset:xo atIndex:1];
            [enc setBuffer:yb offset:yo atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rows + tn - 1) / tn, (T_ + tm - 1) / tm, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        };
        for (int r0 = 0; r0 < NQ; r0 += R) {
            const int rows = std::min(R, NQ - r0);
            const int Nt = base + (r0 + rows - 1) / G + 1, Ntp = (Nt + 31) / 32 * 32;  // keys the tile's last row sees
            // S[rows][Ntp] = Q_tile . K^T
            mm(g_kc, 0, (uint32_t)Ntp, (uint32_t)hd, (uint32_t)hd * 4, qb, qo + (size_t)r0 * hd * 4, (uint32_t)rows, g_s, 0);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            struct { uint32_t N, G, base, r0; float scale; } sp{(uint32_t)Ntp, (uint32_t)G, (uint32_t)base, (uint32_t)r0, scale};
            [enc setComputePipelineState:g_soft_pso];
            [enc setBuffer:g_s offset:0 atIndex:0];
            [enc setBytes:&sp length:sizeof sp atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            // O_tile[rows][hd] = P . V  (W = V^T: hd rows of Ntp, row stride Np)
            mm(g_vc, 0, (uint32_t)hd, (uint32_t)Ntp, (uint32_t)Np * 4, g_s, 0, (uint32_t)rows, ob, oo + (size_t)r0 * hd * 4);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        g_stats.busy_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
        g_stats.attn_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
        if (ob == g_o) {
            const auto c1 = std::chrono::steady_clock::now();
            std::memcpy(o, g_o.contents, qbytes);
            g_stats.copied_y += qbytes;
            g_stats.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c1).count();
        }
    }
    return true;
}

bool attention(const float* q, int T, int G, const uint16_t* cache, int KVH, int j, int hd, int base, float scale,
               float* o) {
    if (hd != 256 || T <= 0 || G <= 0) return false;
    static const bool flash = getenv("GLM_GPU_ATTN_KERNEL") && !strcmp(getenv("GLM_GPU_ATTN_KERNEL"), "flash");
    std::lock_guard<std::mutex> l(g_mu);
    if (!init_locked()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    // Book 17.33: MPS by default; GLM_GPU_ATTN_KERNEL=tiled puts both products on matmul_tiled
    // (same drift; on the M5 2.70 s against 2.12 s of GPU time for an 8k prompt; on the phone,
    // where MPS matmuls were 39% slower, not measured yet), =flash the one-pass kernel.
    static const char* env = getenv("GLM_GPU_ATTN_KERNEL");
    const bool tiled = env && !strcmp(env, "tiled");
    const bool ok = flash ? attention_flash_locked(q, T, G, cache, KVH, j, hd, base, scale, o)
                  : tiled ? attention_tiled_locked(q, T, G, cache, KVH, j, hd, base, scale, o)
                          : attention_mps_locked(q, T, G, cache, KVH, j, hd, base, scale, o);
    if (!ok) return false;
    g_stats.attn_calls++;
    g_stats.batches++;
    g_stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool mps_ok() {
    std::lock_guard<std::mutex> l(g_mu);
    return init_locked() && g_mps_ok;
}
void set_tile_for_test(int v) {
    std::lock_guard<std::mutex> l(g_mu);
    if (init_locked() && v >= 0 && v < kVars) g_tile = v;
}
// Book 17.33: per tile variant and job kind, the fastest of 3 timed runs (after one warm-up)
// in GPU time, for the speed test: which shape wins on this GPU, and whether unpacking the
// weights (3-bit, 4-bit against fp32 of the same shape) or the multiply loop is the limit.
std::string tile_bench() {
    std::lock_guard<std::mutex> l(g_mu);
    if (!init_locked()) return "gpu tiles: no GPU\n";
    const Stats keep_stats = g_stats;  // the bench is not the caller's work
    struct Case { const char* name; DType dt; int R, C, T, n; };
    const Case cases[] = {{"gate|up 3-bit x64", DType::Q3K, 1024, 2048, 64, 8}, {"gate|up 3-bit x400", DType::Q3K, 1024, 2048, 400, 4},
                          {"down 3-bit x400", DType::Q3K, 2048, 512, 400, 4}, {"gate|up 4-bit x400", DType::Q4_0, 1024, 2048, 400, 4},
                          {"gate|up fp32 x400", DType::F32, 1024, 2048, 400, 4}, {"proj 4-bit x2048", DType::Q4_0, 2048, 2048, 2048, 1}};
    const bool mps = mps_matmul, ten = tensor_matmul;
    mps_matmul = tensor_matmul = false;
    const int keep = g_tile;
    bool same[kVars];
    same[0] = true;
    for (int v = 1; v < kVars; v++) same[v] = tile_self_test_locked(v);
    std::string out = "gpu tiles (ms of GPU time; picked " + std::to_string(keep) + ", " + g_tile_report + ")\n";
    out += "  variants: 0 32x64, 1 64x64, 2 32x64 K64, 3 64x64 K64, 4 128x64, 5 32x128, 6 64x128";
    for (int v = 1; v < kVars; v++)
        if (!same[v]) out += ", " + std::to_string(v) + " differs";
    out += "\n";
    char buf[160];
    for (const Case& cs : cases) {
        std::vector<uint8_t> w(row_bytes(cs.dt, cs.C) * cs.R);
        if (cs.dt == DType::F32) {
            float* f = (float*)w.data();
            for (size_t i = 0; i < (size_t)cs.R * cs.C; i++) f[i] = std::sin(0.37f * i) * 0.05f;
        } else
            for (size_t i = 0; i < w.size(); i++) w[i] = (uint8_t)((i * 37 + (i >> 9)) & 0x3f);
        std::vector<std::vector<float>> xs(cs.n, std::vector<float>((size_t)cs.T * cs.C)), ys(cs.n, std::vector<float>((size_t)cs.T * cs.R));
        std::vector<MatJob> jobs;
        for (int i = 0; i < cs.n; i++) {
            for (size_t k = 0; k < xs[i].size(); k++) xs[i][k] = std::cos(0.11f * k + i);
            jobs.push_back(MatJob{Mat{cs.dt, cs.R, cs.C, w.data()}, xs[i].data(), cs.T, ys[i].data()});
        }
        const double flop = 2.0 * cs.R * cs.C * cs.T * cs.n;
        snprintf(buf, sizeof buf, "  %-19s", cs.name);
        out += buf;
        double best_all = 1e9;
        for (int v = 0; v < kVars; v++) {
            double best = 1e9;
            g_tile = v;
            for (int r = 0; r < 4; r++) {
                const double b0 = g_stats.busy_seconds;
                if (!run_batch_locked(jobs.data(), (int)jobs.size(), false)) break;
                if (r > 0) best = std::min(best, g_stats.busy_seconds - b0);
            }
            best_all = std::min(best_all, best);
            snprintf(buf, sizeof buf, " %d:%.2f", v, best < 1e9 ? best * 1e3 : -1.0);
            out += buf;
        }
        snprintf(buf, sizeof buf, "  best %.0f GFLOP/s\n", flop / best_all / 1e9);
        out += buf;
    }
    g_tile = keep;
    mps_matmul = mps;
    tensor_matmul = ten;
    g_stats = keep_stats;
    return out;
}
int tile_variant() {
    std::lock_guard<std::mutex> l(g_mu);
    return init_locked() ? g_tile : -1;
}
std::string tile_report() {
    std::lock_guard<std::mutex> l(g_mu);
    return init_locked() ? g_tile_report : std::string();
}
bool tensor_ok() {
    std::lock_guard<std::mutex> l(g_mu);
    return init_locked() && g_tensor_ok;
}

void trim() {
    std::lock_guard<std::mutex> l(g_mu);
    g_w = g_x = g_y = nil;
    g_q = g_o = g_kc = g_vc = g_s = nil;
    g_scr[0] = g_scr[1] = nil;
    host_trim();
}

}  // namespace gpu
}  // namespace glm
