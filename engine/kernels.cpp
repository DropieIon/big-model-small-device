#include <execinfo.h>
#include <dlfcn.h>
#include <cxxabi.h>
#include <map>
#include <mutex>
#include "kernels.h"
#include "gpu.h"

#include <chrono>
#include <cmath>
#include <string>
#include <vector>
#include <cstring>
#include <thread>
#include <mutex>
#include <condition_variable>
#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif
#include <atomic>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace glm {

// ---------------------------------------------------------------- fp16
float fp16_to_f32(uint16_t h) {
#if defined(__ARM_NEON)
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return (float)v;
#else
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {  // subnormal
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; e--; }
            u = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

uint16_t f32_to_fp16(float f) {
#if defined(__ARM_NEON)
    __fp16 v = (__fp16)f;
    uint16_t h;
    std::memcpy(&h, &v, 2);
    return h;
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000, e = (x >> 23) & 0xff, m = x & 0x7fffff;
    if (e == 0xff) return s | 0x7c00 | (m ? 0x200 : 0);
    int ne = (int)e - 127 + 15;
    if (ne >= 31) return s | 0x7c00;
    if (ne <= 0) {
        if (ne < -10) return s;
        m |= 0x800000;
        uint32_t sh = 14 - ne, hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) hm++;
        return s | hm;
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint16_t h = s | (ne << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) h++;
    return h;
#endif
}

// ---------------------------------------------------------------- quantization
void quantize_row_q8(const float* x, BlockQ8* y, int n) {
    for (int b = 0; b < n / QK; b++) {
        const float* xb = x + b * QK;
        float amax = 0;
        for (int j = 0; j < QK; j++) amax = std::max(amax, std::fabs(xb[j]));
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        y[b].d = f32_to_fp16(d);
        for (int j = 0; j < QK; j++) y[b].qs[j] = (int8_t)std::lrintf(xb[j] * id);
    }
}

void quantize_row_q4(const float* x, BlockQ4* y, int n) {
    for (int b = 0; b < n / QK; b++) {
        const float* xb = x + b * QK;
        float amax = 0, maxv = 0;  // signed value with the largest magnitude maps to -8
        for (int j = 0; j < QK; j++)
            if (std::fabs(xb[j]) > amax) { amax = std::fabs(xb[j]); maxv = xb[j]; }
        float d = maxv / -8.f, id = d ? 1.f / d : 0.f;
        y[b].d = f32_to_fp16(d);
        for (int j = 0; j < QK / 2; j++) {
            int q0 = std::min(15, (int)(xb[j] * id + 8.5f));
            int q1 = std::min(15, (int)(xb[j + QK / 2] * id + 8.5f));
            y[b].qs[j] = (uint8_t)(std::max(0, q0) | (std::max(0, q1) << 4));
        }
    }
}

void quantize_row_q1(const float* x, BlockQ1* y, int n) {
    for (int b = 0; b < n / QK; b++) {
        const float* xb = x + b * QK;
        float s = 0;
        for (int j = 0; j < QK; j++) s += std::fabs(xb[j]);
        y[b].d = f32_to_fp16(s / QK);
        std::memset(y[b].qs, 0, sizeof y[b].qs);
        for (int j = 0; j < QK; j++)
            if (xb[j] >= 0) y[b].qs[j / 8] |= (uint8_t)(1u << (j % 8));
    }
}

void dequantize_row(DType dt, const uint8_t* src, float* dst, int n) {
    switch (dt) {
        case DType::Q1_0: {
            const BlockQ1* b = (const BlockQ1*)src;
            for (int i = 0; i < n / QK; i++) {
                float d = fp16_to_f32(b[i].d);
                for (int j = 0; j < QK; j++) dst[i * QK + j] = (b[i].qs[j / 8] >> (j % 8) & 1) ? d : -d;
            }
        } break;
        case DType::Q3K: {
            const BlockQ3K* b = (const BlockQ3K*)src;
            for (int i = 0; i < n / QK3K; i++) {
                const float d = fp16_to_f32(b[i].d);
                for (int s = 0; s < 8; s++)
                    for (int j = 0; j < 32; j++) {
                        const int lo = b[i].ql[8 * s + j % 8] >> (2 * (j / 8)) & 3, hi = b[i].qh[4 * s + j / 8] >> (j % 8) & 1;
                        dst[i * QK3K + 32 * s + j] = d * b[i].sc[2 * s + j / 16] * ((lo | hi << 2) - 4);
                    }
            }
        } break;
        case DType::RAW: break;
        case DType::F32: std::memcpy(dst, src, n * 4); break;
        case DType::BF16: {
            const uint16_t* s = (const uint16_t*)src;
            for (int i = 0; i < n; i++) dst[i] = bf16_to_f32(s[i]);
        } break;
        case DType::Q8_0: {
            const BlockQ8* b = (const BlockQ8*)src;
            for (int i = 0; i < n / QK; i++) {
                float d = fp16_to_f32(b[i].d);
                for (int j = 0; j < QK; j++) dst[i * QK + j] = d * b[i].qs[j];
            }
        } break;
        case DType::Q4_0: {
            const BlockQ4* b = (const BlockQ4*)src;
            for (int i = 0; i < n / QK; i++) {
                float d = fp16_to_f32(b[i].d);
                for (int j = 0; j < QK / 2; j++) {
                    dst[i * QK + j] = d * ((b[i].qs[j] & 15) - 8);
                    dst[i * QK + j + QK / 2] = d * ((b[i].qs[j] >> 4) - 8);
                }
            }
        } break;
    }
}

// ---------------------------------------------------------------- dot products
#if defined(__ARM_NEON)
static inline int32x4_t dot_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    int16x8_t lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddq_s32(acc, vaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)));
#endif
}
#endif

static float dot_q4_q8(const BlockQ4* w, const BlockQ8* x, int nb) {
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t s8 = vdupq_n_s8(8);
    for (int i = 0; i < nb; i++) {
        uint8x16_t v = vld1q_u8(w[i].qs);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);
        int32x4_t p = dot_s8(dot_s8(vdupq_n_s32(0), lo, vld1q_s8(x[i].qs)), hi, vld1q_s8(x[i].qs + 16));
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_f32(w[i].d) * fp16_to_f32(x[i].d));
    }
    return vaddvq_f32(acc);
#else
    float s = 0;
    for (int i = 0; i < nb; i++) {
        int sum = 0;
        for (int j = 0; j < QK / 2; j++) {
            sum += ((w[i].qs[j] & 15) - 8) * x[i].qs[j];
            sum += ((w[i].qs[j] >> 4) - 8) * x[i].qs[j + QK / 2];
        }
        s += sum * fp16_to_f32(w[i].d) * fp16_to_f32(x[i].d);
    }
    return s;
#endif
}

// sum_j (bit_j ? +x_j : -x_j). Q8 activations are in [-127, 127], so negation can't overflow.
// Q3K row against Q8 activations (nb = 32-weight blocks). Each 32-group's two 16-weight
// halves are dotted as integers, scaled by their 6-bit scales (still integers), then one
// convert and multiply-add per group (book 17.25).
static float dot_q3k_q8(const BlockQ3K* w, const BlockQ8* x, int nb) {
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    const uint8x16_t m3 = vdupq_n_u8(3), four = vdupq_n_u8(4);
    static const uint8_t ia[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t ib[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t idx_a = vld1q_u8(ia), idx_b = vld1q_u8(ib), mbits = vld1q_u8(bits);
    for (int i = 0; i < nb / 8; i++) {
        const BlockQ3K& b = w[i];
        const float d = fp16_to_f32(b.d);
        for (int s = 0; s < 8; s++) {
            const BlockQ8& xb = x[i * 8 + s];
            const uint8x8_t l = vld1_u8(b.ql + 8 * s);
            const uint8x16_t lo_a = vandq_u8(vcombine_u8(l, vshr_n_u8(l, 2)), m3);
            const uint8x16_t lo_b = vandq_u8(vcombine_u8(vshr_n_u8(l, 4), vshr_n_u8(l, 6)), m3);
            uint32_t hv;
            std::memcpy(&hv, b.qh + 4 * s, 4);
            const uint8x16_t h = vreinterpretq_u8_u32(vdupq_n_u32(hv));
            const uint8x16_t hi_a = vandq_u8(vtstq_u8(vqtbl1q_u8(h, idx_a), mbits), four);
            const uint8x16_t hi_b = vandq_u8(vtstq_u8(vqtbl1q_u8(h, idx_b), mbits), four);
            const int8x16_t qa = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo_a, hi_a)), vreinterpretq_s8_u8(four));
            const int8x16_t qb = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo_b, hi_b)), vreinterpretq_s8_u8(four));
            const int32x4_t pa = dot_s8(vdupq_n_s32(0), qa, vld1q_s8(xb.qs));
            const int32x4_t pb = dot_s8(vdupq_n_s32(0), qb, vld1q_s8(xb.qs + 16));
            const int32x4_t p = vmlaq_n_s32(vmulq_n_s32(pa, b.sc[2 * s]), pb, b.sc[2 * s + 1]);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), d * fp16_to_f32(xb.d));
        }
    }
    return vaddvq_f32(acc);
#else
    float s = 0;
    for (int i = 0; i < nb / 8; i++) {
        const float d = fp16_to_f32(w[i].d);
        for (int g = 0; g < 8; g++) {
            int sum = 0;
            for (int j = 0; j < 32; j++) {
                const int lo = w[i].ql[8 * g + j % 8] >> (2 * (j / 8)) & 3, hi = w[i].qh[4 * g + j / 8] >> (j % 8) & 1;
                sum += w[i].sc[2 * g + j / 16] * ((lo | hi << 2) - 4) * x[i * 8 + g].qs[j];
            }
            s += sum * d * fp16_to_f32(x[i * 8 + g].d);
        }
    }
    return s;
#endif
}

#if defined(__ARM_NEON)
// Four Q3K rows against one token: the activation group and its scale are loaded once for
// the four rows, the rows' integer sums are combined into one vector (pairwise adds), and
// one convert and multiply-add per group serve all four rows. Each row's result is the
// same integer sums as dot_q3k_q8, rounded in another order (book 17.25).
static void dot_q3k_q8_r4(const BlockQ3K* const w[4], const BlockQ8* x, int nb, float out[4]) {
    float32x4_t acc = vdupq_n_f32(0);
    const uint8x16_t m3 = vdupq_n_u8(3), four = vdupq_n_u8(4);
    static const uint8_t ia[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t ib[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t idx_a = vld1q_u8(ia), idx_b = vld1q_u8(ib), mbits = vld1q_u8(bits);
    for (int i = 0; i < nb / 8; i++) {
        const float32x4_t d = {fp16_to_f32(w[0][i].d), fp16_to_f32(w[1][i].d), fp16_to_f32(w[2][i].d), fp16_to_f32(w[3][i].d)};
        for (int s = 0; s < 8; s++) {
            const BlockQ8& xb = x[i * 8 + s];
            const int8x16_t x0 = vld1q_s8(xb.qs), x1 = vld1q_s8(xb.qs + 16);
            int32x4_t p[4];
            for (int r = 0; r < 4; r++) {
                const BlockQ3K& b = w[r][i];
                const uint8x8_t l = vld1_u8(b.ql + 8 * s);
                const uint8x16_t lo_a = vandq_u8(vcombine_u8(l, vshr_n_u8(l, 2)), m3);
                const uint8x16_t lo_b = vandq_u8(vcombine_u8(vshr_n_u8(l, 4), vshr_n_u8(l, 6)), m3);
                uint32_t hv;
                std::memcpy(&hv, b.qh + 4 * s, 4);
                const uint8x16_t h = vreinterpretq_u8_u32(vdupq_n_u32(hv));
                const uint8x16_t hi_a = vandq_u8(vtstq_u8(vqtbl1q_u8(h, idx_a), mbits), four);
                const uint8x16_t hi_b = vandq_u8(vtstq_u8(vqtbl1q_u8(h, idx_b), mbits), four);
                const int8x16_t qa = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo_a, hi_a)), vreinterpretq_s8_u8(four));
                const int8x16_t qb = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo_b, hi_b)), vreinterpretq_s8_u8(four));
                p[r] = vmlaq_n_s32(vmulq_n_s32(dot_s8(vdupq_n_s32(0), qa, x0), b.sc[2 * s]), dot_s8(vdupq_n_s32(0), qb, x1), b.sc[2 * s + 1]);
            }
            const int32x4_t sum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            acc = vmlaq_f32(acc, vcvtq_f32_s32(sum), vmulq_n_f32(d, fp16_to_f32(xb.d)));
        }
    }
    vst1q_f32(out, acc);
}

// Book 17.33: the same for NT tokens (1..4) at once: each group of the four rows is unpacked
// once and used for every token. Per row and token, the integer sums and the float steps
// (convert, multiply by d * x.d, add) are those of dot_q3k_q8_r4, in the same order: the
// same results, bit for bit.
template <int NT>
static void dot_q3k_q8_r4_t(const BlockQ3K* const w[4], const BlockQ8* const xs[NT], int nb, float out[NT][4]) {
    float32x4_t acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = vdupq_n_f32(0);
    const uint8x16_t m3 = vdupq_n_u8(3), four = vdupq_n_u8(4);
    static const uint8_t ia[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t ib[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t idx_a = vld1q_u8(ia), idx_b = vld1q_u8(ib), mbits = vld1q_u8(bits);
    for (int i = 0; i < nb / 8; i++) {
        const float32x4_t d = {fp16_to_f32(w[0][i].d), fp16_to_f32(w[1][i].d), fp16_to_f32(w[2][i].d), fp16_to_f32(w[3][i].d)};
        for (int s = 0; s < 8; s++) {
            int8x16_t qa[4], qb[4];
            int32_t sa[4], sb[4];
            for (int r = 0; r < 4; r++) {
                const BlockQ3K& b = w[r][i];
                const uint8x8_t l = vld1_u8(b.ql + 8 * s);
                const uint8x16_t lo_a = vandq_u8(vcombine_u8(l, vshr_n_u8(l, 2)), m3);
                const uint8x16_t lo_b = vandq_u8(vcombine_u8(vshr_n_u8(l, 4), vshr_n_u8(l, 6)), m3);
                uint32_t hv;
                std::memcpy(&hv, b.qh + 4 * s, 4);
                const uint8x16_t h = vreinterpretq_u8_u32(vdupq_n_u32(hv));
                const uint8x16_t hi_a = vandq_u8(vtstq_u8(vqtbl1q_u8(h, idx_a), mbits), four);
                const uint8x16_t hi_b = vandq_u8(vtstq_u8(vqtbl1q_u8(h, idx_b), mbits), four);
                qa[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo_a, hi_a)), vreinterpretq_s8_u8(four));
                qb[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo_b, hi_b)), vreinterpretq_s8_u8(four));
                sa[r] = b.sc[2 * s];
                sb[r] = b.sc[2 * s + 1];
            }
            for (int t = 0; t < NT; t++) {
                const BlockQ8& xb = xs[t][i * 8 + s];
                const int8x16_t x0 = vld1q_s8(xb.qs), x1 = vld1q_s8(xb.qs + 16);
                int32x4_t p[4];
                for (int r = 0; r < 4; r++)
                    p[r] = vmlaq_n_s32(vmulq_n_s32(dot_s8(vdupq_n_s32(0), qa[r], x0), sa[r]), dot_s8(vdupq_n_s32(0), qb[r], x1), sb[r]);
                const int32x4_t sum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
                acc[t] = vmlaq_f32(acc[t], vcvtq_f32_s32(sum), vmulq_n_f32(d, fp16_to_f32(xb.d)));
            }
        }
    }
    for (int t = 0; t < NT; t++) vst1q_f32(out[t], acc[t]);
}
#endif

#if defined(__ARM_NEON)
#endif

static float dot_q1_q8(const BlockQ1* w, const BlockQ8* x, int nb) {
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    static const uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bits = vld1q_u8(kBits);
    const int8x16_t ones = vdupq_n_s8(1);
    for (int i = 0; i < nb; i++) {
        const uint8_t* q = w[i].qs;
        // Broadcast byte k to 8 lanes, test one bit per lane -> 0xFF where the weight is +d.
        uint8x16_t b01 = vcombine_u8(vdup_n_u8(q[0]), vdup_n_u8(q[1]));
        uint8x16_t b23 = vcombine_u8(vdup_n_u8(q[2]), vdup_n_u8(q[3]));
        uint8x16_t m0 = vtstq_u8(b01, bits), m1 = vtstq_u8(b23, bits);
        int8x16_t x0 = vld1q_s8(x[i].qs), x1 = vld1q_s8(x[i].qs + 16);
        int8x16_t s0 = vbslq_s8(m0, x0, vnegq_s8(x0)), s1 = vbslq_s8(m1, x1, vnegq_s8(x1));
        int32x4_t p = dot_s8(dot_s8(vdupq_n_s32(0), s0, ones), s1, ones);
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_f32(w[i].d) * fp16_to_f32(x[i].d));
    }
    return vaddvq_f32(acc);
#else
    float s = 0;
    for (int i = 0; i < nb; i++) {
        int sum = 0;
        for (int j = 0; j < QK; j++) sum += (w[i].qs[j / 8] >> (j % 8) & 1) ? x[i].qs[j] : -x[i].qs[j];
        s += sum * fp16_to_f32(w[i].d) * fp16_to_f32(x[i].d);
    }
    return s;
#endif
}

// One Q4 weight row against 4 activation rows: each weight block is unpacked
// once and reused 4x (the prefill / batched path).
static void dot_q4_q8_x4(const BlockQ4* w, const BlockQ8* x0, const BlockQ8* x1, const BlockQ8* x2, const BlockQ8* x3,
                         int nb, float out[4]) {
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t s8 = vdupq_n_s8(8);
    for (int i = 0; i < nb; i++) {
        uint8x16_t v = vld1q_u8(w[i].qs);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);
        const float dw = fp16_to_f32(w[i].d);
#define GLM_ACC(acc, xb)                                                                                         \
    {                                                                                                            \
        int32x4_t p = dot_s8(dot_s8(vdupq_n_s32(0), lo, vld1q_s8((xb)[i].qs)), hi, vld1q_s8((xb)[i].qs + 16)); \
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), dw * fp16_to_f32((xb)[i].d));                                \
    }
        GLM_ACC(a0, x0) GLM_ACC(a1, x1) GLM_ACC(a2, x2) GLM_ACC(a3, x3)
#undef GLM_ACC
    }
    out[0] = vaddvq_f32(a0); out[1] = vaddvq_f32(a1); out[2] = vaddvq_f32(a2); out[3] = vaddvq_f32(a3);
#else
    out[0] = dot_q4_q8(w, x0, nb); out[1] = dot_q4_q8(w, x1, nb);
    out[2] = dot_q4_q8(w, x2, nb); out[3] = dot_q4_q8(w, x3, nb);
#endif
}

static float dot_q8_q8(const BlockQ8* w, const BlockQ8* x, int nb) {
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < nb; i++) {
        int32x4_t p = dot_s8(dot_s8(vdupq_n_s32(0), vld1q_s8(w[i].qs), vld1q_s8(x[i].qs)),
                             vld1q_s8(w[i].qs + 16), vld1q_s8(x[i].qs + 16));
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_f32(w[i].d) * fp16_to_f32(x[i].d));
    }
    return vaddvq_f32(acc);
#else
    float s = 0;
    for (int i = 0; i < nb; i++) {
        int sum = 0;
        for (int j = 0; j < QK; j++) sum += w[i].qs[j] * x[i].qs[j];
        s += sum * fp16_to_f32(w[i].d) * fp16_to_f32(x[i].d);
    }
    return s;
#endif
}

static float dot_bf16_f32(const uint16_t* w, const float* x, int n) {
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t v = vld1q_u16(w + i);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16));
        a0 = vfmaq_f32(a0, w0, vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, w1, vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; i++) s += bf16_to_f32(w[i]) * x[i];
    return s;
#else
    float s = 0;
    for (int i = 0; i < n; i++) s += bf16_to_f32(w[i]) * x[i];
    return s;
#endif
}

float dot_f32(const float* a, const float* b, int n) {
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

void axpy(float a, const float* x, float* y, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    float32x4_t va = vdupq_n_f32(a);
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
#endif
    for (; i < n; i++) y[i] += a * x[i];
}

float dot_f32_f16(const float* a, const uint16_t* b, int n) {
    int i = 0;
    float s = 0;
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(b + i));
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(h)));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vcvt_high_f32_f16(h));
    }
    s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; i < n; i++) s += a[i] * fp16_to_f32(b[i]);
    return s;
}

void axpy_f16(float a, const uint16_t* x, float* y, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    float32x4_t va = vdupq_n_f32(a);
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(x + i));
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vcvt_f32_f16(vget_low_f16(h))));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), va, vcvt_high_f32_f16(h)));
    }
#endif
    for (; i < n; i++) y[i] += a * fp16_to_f32(x[i]);
}

void to_fp16(const float* x, uint16_t* y, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    for (; i + 4 <= n; i += 4) vst1_u16(y + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x + i))));
#endif
    for (; i < n; i++) y[i] = f32_to_fp16(x[i]);
}

// ---------------------------------------------------------------- threading
static std::atomic<int> g_compute_threads{0};
static std::atomic<int> g_pool_spin_us{0};  // 0: no pool (dispatch_apply); can change at any time
void set_compute_threads(int n) { g_compute_threads = std::max(0, n); }
int compute_threads() { return g_compute_threads; }

// ---- the spinning pool (book 17.11). Writing a token is hundreds of short parallel
// sections per pass with single-threaded work between them. With dispatch_apply the
// workers park after each one, and waking them (and the cores slowing down while they
// are parked) cost about half the speed of the expert matmuls. These workers wait for
// the next section by spinning (with the CPU's yield hint) for up to spin_us, then sleep.
// Each index still runs exactly once, so results are the same as before.
namespace {
struct PoolJob {
    void (*fn)(void*, int);
    void* ctx;
    int n, workers;               // indices; how many pool workers may take part
    std::atomic<int> next{0}, finished{0};
};
struct Pool {
    std::vector<std::thread> threads;
    std::atomic<PoolJob*> job{nullptr};
    std::atomic<uint64_t> gen{0};
    std::atomic<int> active{0}, sleeping{0};
    std::atomic<bool> busy{false};
    std::mutex m;
    std::condition_variable cv;
};
thread_local bool t_in_pool = false;

Pool* pool() {
    static std::once_flag once;
    static Pool* p = nullptr;
    if (g_pool_spin_us.load() <= 0) return p;  // off: the threads (if any) stay asleep
    std::call_once(once, [] {
        auto* pl = new Pool;
        const int hw = (int)std::max(1u, std::thread::hardware_concurrency());
        for (int w = 0; w < hw - 1; w++)
            pl->threads.emplace_back([pl, w] {
#if defined(__APPLE__)
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
                t_in_pool = true;
                uint64_t seen = 0;
                for (;;) {
                    // wait for a new section: spin, then sleep
                    auto t0 = std::chrono::steady_clock::now();
                    // workers beyond the thread cap don't spin: they would take CPU from the others
                    const int cap = g_compute_threads.load(std::memory_order_relaxed);
                    const int spin_us = g_pool_spin_us.load(std::memory_order_relaxed);
                    const bool spin = spin_us > 0 && (cap <= 0 || w < cap - 1);
                    // WFE by default: the same wake-up speed as polling, at the energy of not
                    // having the pool (Mac, 35B: 0.50 vs 0.65 J/token polling with yield,
                    // which is a no-op on cores without SMT). GLM_SPIN_WFE=0: yield polling.
                    static const bool wfe = !(getenv("GLM_SPIN_WFE") && getenv("GLM_SPIN_WFE")[0] == '0');
                    for (int k = 0; pl->gen.load(std::memory_order_acquire) == seen; k++) {
#if defined(__aarch64__)
                        if (wfe) {
                            // arm the exclusive monitor on gen, then wait for an event: the
                            // caller's store to gen wakes this core (low power, no polling)
                            uint64_t v;
                            __asm__ __volatile__("ldaxr %0, [%1]" : "=r"(v) : "r"(&pl->gen) : "memory");
                            if (v == seen) __asm__ __volatile__("wfe" ::: "memory");
                        } else {
                            __asm__ __volatile__("yield");
                        }
#endif
                        if (!spin || ((k & 255) == 255 &&
                            std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us))) {
                            std::unique_lock<std::mutex> lk(pl->m);
                            pl->sleeping++;
                            pl->cv.wait(lk, [&] { return pl->gen.load() != seen; });
                            pl->sleeping--;
                            break;
                        }
                    }
                    seen = pl->gen.load(std::memory_order_acquire);
                    PoolJob* j = pl->job.load();
                    if (!j || w >= j->workers) continue;
                    pl->active++;
                    if (pl->job.load() == j) {  // still the same section: take indices
                        for (int i; (i = j->next.fetch_add(1)) < j->n;) {
                            j->fn(j->ctx, i);
                            j->finished++;
                        }
                    }
                    pl->active--;
                }
            });
        p = pl;
    });
    return p;
}

// true if the pool ran it
bool pool_run(int n, void (*fn)(void*, int), void* ctx, int cap) {
    static const bool env = [] {  // GLM_SPIN_US (glmcli A/B runs) applies once, at the start
        if (const char* e = getenv("GLM_SPIN_US")) g_pool_spin_us = atoi(e);
        return true;
    }();
    (void)env;
    if (t_in_pool || g_pool_spin_us.load(std::memory_order_relaxed) <= 0) return false;
    Pool* pl = pool();
    if (!pl) return false;
    bool expected = false;
    if (!pl->busy.compare_exchange_strong(expected, true)) return false;  // another thread uses it
    PoolJob j;
    j.fn = fn; j.ctx = ctx; j.n = n;
    const int hw = (int)pl->threads.size() + 1;
    j.workers = std::min(n, cap > 0 ? std::min(cap, hw) : hw) - 1;
    if (j.workers <= 0) { pl->busy.store(false); return false; }  // one thread: no pool needed
    pl->job.store(&j);
    pl->gen.fetch_add(1, std::memory_order_release);
    if (pl->sleeping.load() > 0) { std::lock_guard<std::mutex> lk(pl->m); pl->cv.notify_all(); }
    t_in_pool = true;  // a parallel_for inside fn runs inline
    for (int i; (i = j.next.fetch_add(1)) < n;) {
        fn(ctx, i);
        j.finished++;
    }
    t_in_pool = false;
    while (j.finished.load() < n) {
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
    }
    pl->job.store(nullptr);
    while (pl->active.load() > 0) {
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
    }
    pl->busy.store(false);
    return true;
}
}  // namespace

void set_pool_spin_us(int us) { g_pool_spin_us = us; }

std::atomic<uint64_t> g_parallel_sections{0};  // research: sections that used threads
// Research (GLM_SECTION_TRACE=1): count sections by call site (two frames up) and print
// them with print_section_sites(). Off: one relaxed load per section.
static const bool g_section_trace = getenv("GLM_SECTION_TRACE") != nullptr;
static std::mutex g_site_mu;
static std::map<std::pair<void*, void*>, uint64_t> g_sites;
void print_section_sites(FILE* f) {
    std::lock_guard<std::mutex> l(g_site_mu);
    std::vector<std::pair<uint64_t, std::pair<void*, void*>>> v;
    for (auto& kv : g_sites) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    auto name = [](void* a) {
        Dl_info di;
        if (!dladdr(a, &di) || !di.dli_sname) return std::string("?");
        int st = 0;
        char* d = abi::__cxa_demangle(di.dli_sname, nullptr, nullptr, &st);
        std::string s = d ? d : di.dli_sname;
        free(d);
        if (s.size() > 90) s = s.substr(0, 90);
        return s + "+" + std::to_string((char*)a - (char*)di.dli_saddr);
    };
    for (auto& e : v) fprintf(f, "%10llu  %s  <-  %s\n", (unsigned long long)e.first, name(e.second.first).c_str(), name(e.second.second).c_str());
}
// A parallel_for started from inside another one's task (e.g. an expert read from flash,
// book 17.13) runs inline on that thread instead of starting a nested section: half the
// sections, ~10% faster at 2 threads on the Mac (book 17.19). Each index still runs once:
// output unchanged. GLM_NESTED_INLINE=0 turns it off.
static const bool g_nested_inline = !(getenv("GLM_NESTED_INLINE") && getenv("GLM_NESTED_INLINE")[0] == '0');
bool nested_inline() { return g_nested_inline; }
static thread_local int t_in_apply = 0;
void parallel_for(int n, void (*fn)(void*, int), void* ctx) {
    if (n <= 0) return;
    if (n == 1) { fn(ctx, 0); return; }
    if (g_nested_inline && t_in_apply) { for (int i = 0; i < n; i++) fn(ctx, i); return; }
    if (!t_in_pool) g_parallel_sections.fetch_add(1, std::memory_order_relaxed);
    if (g_section_trace && !t_in_pool) {
        void* bt[4] = {};
        const int k = backtrace(bt, 4);
        std::lock_guard<std::mutex> l(g_site_mu);
        g_sites[{k > 2 ? bt[2] : nullptr, k > 3 ? bt[3] : nullptr}]++;
    }
    if (t_in_pool) { for (int i = 0; i < n; i++) fn(ctx, i); return; }  // nested: inline
    if (pool_run(n, fn, ctx, g_compute_threads.load(std::memory_order_relaxed))) return;
    const int cap = g_compute_threads.load(std::memory_order_relaxed);
#if defined(__APPLE__)
    if (cap > 0 && n > cap) {
        // `cap` workers pull indices; decode is memory/flash bound, so fewer, busier
        // cores do the same work for less energy than every core half-idle.
        struct Pull { void (*fn)(void*, int); void* ctx; int n; std::atomic<int> next{0}; } w{fn, ctx, n};
        dispatch_apply_f((size_t)cap, DISPATCH_APPLY_AUTO, &w, [](void* p, size_t) {
            auto* w = static_cast<Pull*>(p);
            t_in_apply++;
            for (int i; (i = w->next.fetch_add(1, std::memory_order_relaxed)) < w->n;) w->fn(w->ctx, i);
            t_in_apply--;
        });
        return;
    }
    struct Ctx { void (*fn)(void*, int); void* ctx; } c{fn, ctx};
    dispatch_apply_f((size_t)n, DISPATCH_APPLY_AUTO, &c, [](void* p, size_t i) {
        auto* c = static_cast<Ctx*>(p);
        t_in_apply++;
        c->fn(c->ctx, (int)i);
        t_in_apply--;
    });
#else
    static const int hw = std::max(1u, std::thread::hardware_concurrency());
    int nt = std::min(n, cap > 0 ? std::min(cap, hw) : hw);
    std::atomic<int> next{0};
    auto worker = [&] {
        for (int i; (i = next.fetch_add(1)) < n;) fn(ctx, i);
    };
    std::vector<std::thread> ts;
    for (int t = 1; t < nt; t++) ts.emplace_back(worker);
    worker();
    for (auto& t : ts) t.join();
#endif
}


// ---------------------------------------------------------------- i8mm (SMMLA) path
// SMMLA multiplies a 2x8 int8 tile by another 2x8 tile: two weight rows against two
// tokens in one instruction, twice the work of an SDOT. The 8 elements of group k are
// exactly what lane k of the SDOT kernels sums ({4k..4k+3} and {16+4k..16+4k+3}), and
// the float steps (scale, add per lane, final pairwise lane sum) are the same, so the
// results are bit-identical to dot_q4_q8.
struct XPairs {
    std::vector<int8_t> g;  // [T/2][nb][4 groups][token a 8 bytes, token b 8 bytes]
    std::vector<float> d;   // [T][nb] activation scales as float
};

static bool detect_i8mm() {
    if (getenv("GLM_NO_I8MM")) return false;
#if defined(__APPLE__) && defined(__aarch64__)
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &n, nullptr, 0) == 0 && v == 1;
#else
    return false;
#endif
}
static const bool g_i8mm = detect_i8mm();
// Faster math (book 17.24): Q4 block sums as integers, one float step per block. Off = the
// reference order (bit-identical outputs). GLM_Q4_FAST=1 or set_q4_fast(true).
static std::atomic<bool> g_q4_fast_flag{getenv("GLM_Q4_FAST") && getenv("GLM_Q4_FAST")[0] == '1'};
void set_q4_fast(bool on) { g_q4_fast_flag.store(on, std::memory_order_relaxed); }
bool q4_fast() { return g_q4_fast_flag.load(std::memory_order_relaxed); }

// Book 17.33: an odd T gets one more pair, its last token twice, so the odd token also goes
// through SMMLA instead of a second pass over the weights (its result is the same: the pair
// kernel's per-token float steps are dot_q4_q8's; the copy's outputs are not used).
static void make_pairs(const BlockQ8* xq, int T, int nb, XPairs& p) {
    const int np = (T + 1) / 2;
    p.d.resize((size_t)2 * np * nb);
    for (size_t i = 0; i < (size_t)T * nb; i++) p.d[i] = fp16_to_f32(xq[i].d);
    if (T & 1)
        for (int i = 0; i < nb; i++) p.d[(size_t)T * nb + i] = p.d[(size_t)(T - 1) * nb + i];
    p.g.resize((size_t)np * nb * 64);
    for (int pr = 0; pr < np; pr++)
        for (int i = 0; i < nb; i++) {
            const int8_t* a = xq[(size_t)(2 * pr) * nb + i].qs;
            const int8_t* b = xq[(size_t)std::min(2 * pr + 1, T - 1) * nb + i].qs;
            int8_t* g = &p.g[((size_t)pr * nb + i) * 64];
            for (int k = 0; k < 4; k++) {
                std::memcpy(g + 16 * k, a + 4 * k, 4);
                std::memcpy(g + 16 * k + 4, a + 16 + 4 * k, 4);
                std::memcpy(g + 16 * k + 8, b + 4 * k, 4);
                std::memcpy(g + 16 * k + 12, b + 16 + 4 * k, 4);
            }
        }
}

#if defined(__aarch64__) && defined(__APPLE__)
// Rows w0, w1 against NP token pairs starting at pair `p0`. out[p][0..3] =
// {row0.tokA, row0.tokB, row1.tokA, row1.tokB}.
template <int NP>
__attribute__((target("i8mm"))) static void q4_mm(const BlockQ4* w0, const BlockQ4* w1, const XPairs& xp, int p0,
                                                  int nb, float out[][4]) {
    const bool g_q4_fast = q4_fast();
    float32x4_t F[NP][4];
    for (int p = 0; p < NP; p++)
        for (int k = 0; k < 4; k++) F[p][k] = vdupq_n_f32(0);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t s8 = vdupq_n_s8(8);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int i = 0; i < nb; i++) {
        const uint8x16_t v0 = vld1q_u8(w0[i].qs), v1 = vld1q_u8(w1[i].qs);
        const int32x4_t lo0 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4)), s8));
        const int32x4_t hi0 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8));
        const int32x4_t lo1 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4)), s8));
        const int32x4_t hi1 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8));
        const int64x2_t a01 = vreinterpretq_s64_s32(vzip1q_s32(lo0, hi0)), a23 = vreinterpretq_s64_s32(vzip2q_s32(lo0, hi0));
        const int64x2_t b01 = vreinterpretq_s64_s32(vzip1q_s32(lo1, hi1)), b23 = vreinterpretq_s64_s32(vzip2q_s32(lo1, hi1));
        const int8x16_t A[4] = {vreinterpretq_s8_s64(vzip1q_s64(a01, b01)), vreinterpretq_s8_s64(vzip2q_s64(a01, b01)),
                                vreinterpretq_s8_s64(vzip1q_s64(a23, b23)), vreinterpretq_s8_s64(vzip2q_s64(a23, b23))};
        const float dw0 = fp16_to_f32(w0[i].d), dw1 = fp16_to_f32(w1[i].d);
        const float32x4_t dw = {dw0, dw0, dw1, dw1};
        for (int p = 0; p < NP; p++) {
            const int pr = p0 + p;
            const int8_t* g = &xp.g[((size_t)pr * nb + i) * 64];
            const float da = xp.d[(size_t)(2 * pr) * nb + i], db = xp.d[(size_t)(2 * pr + 1) * nb + i];
            const float32x4_t S = vmulq_f32(dw, (float32x4_t){da, db, da, db});
            if (g_q4_fast) {
                // Research (book 17.24): the block's four groups summed as integers (exact),
                // then one convert and one multiply-add. Not the reference order: outputs
                // differ by rounding.
                int32x4_t P = vmmlaq_s32(zero, A[0], vld1q_s8(g));
                P = vmmlaq_s32(P, A[1], vld1q_s8(g + 16));
                P = vmmlaq_s32(P, A[2], vld1q_s8(g + 32));
                P = vmmlaq_s32(P, A[3], vld1q_s8(g + 48));
                F[p][0] = vmlaq_f32(F[p][0], vcvtq_f32_s32(P), S);
                continue;
            }
            for (int k = 0; k < 4; k++) {
                const int32x4_t P = vmmlaq_s32(zero, A[k], vld1q_s8(g + 16 * k));
                F[p][k] = vmlaq_f32(F[p][k], vcvtq_f32_s32(P), S);
            }
        }
    }
    for (int p = 0; p < NP; p++)
        vst1q_f32(out[p], g_q4_fast ? F[p][0] : vaddq_f32(vaddq_f32(F[p][0], F[p][1]), vaddq_f32(F[p][2], F[p][3])));
}

#endif

#if defined(__ARM_NEON)
// One token's Q8 blocks, ready for dot_q4_q8_r4: both 16-byte halves, the scale as float,
// and 8 x (per-lane sum of x). With raw nibbles n in 0..15, sum((n - 8) * x) equals
// sum(n * x) - 8 * sum(x) exactly (integers), so the "- 8" leaves the inner loop.
struct XOne { int8x16_t a, b; int32x4_t corr; float d; };
static void make_one(const BlockQ8* x, int nb, std::vector<XOne>& out) {
    out.resize(nb);
    const int8x16_t ones = vdupq_n_s8(1);
    for (int i = 0; i < nb; i++) {
        out[i].a = vld1q_s8(x[i].qs);
        out[i].b = vld1q_s8(x[i].qs + 16);
        out[i].corr = vshlq_n_s32(dot_s8(dot_s8(vdupq_n_s32(0), out[i].a, ones), out[i].b, ones), 3);
        out[i].d = fp16_to_f32(x[i].d);
    }
}
// Four Q4 rows against one token (an expert that sees one token while writing): the
// activation loads and scale are shared by the four rows. Each row's lanes get the same
// integer sums, scale product and accumulation order as dot_q4_q8: bit-identical.
static inline void dot_q4_q8_r4(const BlockQ4* const w[4], const XOne* x, int nb, float out[4]) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    if (q4_fast()) {
        // Research (book 17.24): each row's lanes summed as integers (exact), the four rows'
        // sums in one vector, one convert and one multiply-add per block. Outputs differ from
        // the reference by rounding.
        float32x4_t acc = vdupq_n_f32(0);
        for (int i = 0; i < nb; i++) {
            const XOne& xb = x[i];
            int32x4_t p[4];
            for (int r = 0; r < 4; r++) {
                const uint8x16_t v = vld1q_u8(w[r][i].qs);
                const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m4)), hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
                p[r] = vsubq_s32(dot_s8(dot_s8(vdupq_n_s32(0), lo, xb.a), hi, xb.b), xb.corr);
            }
            const int32x4_t sum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            const float32x4_t d = {fp16_to_f32(w[0][i].d), fp16_to_f32(w[1][i].d), fp16_to_f32(w[2][i].d), fp16_to_f32(w[3][i].d)};
            acc = vmlaq_f32(acc, vcvtq_f32_s32(sum), vmulq_n_f32(d, xb.d));
        }
        vst1q_f32(out, acc);
        return;
    }
    float32x4_t acc[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int i = 0; i < nb; i++) {
        const XOne& xb = x[i];
        for (int r = 0; r < 4; r++) {
            const uint8x16_t v = vld1q_u8(w[r][i].qs);
            const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m4)), hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
            const int32x4_t p = vsubq_s32(dot_s8(dot_s8(vdupq_n_s32(0), lo, xb.a), hi, xb.b), xb.corr);
            acc[r] = vmlaq_n_f32(acc[r], vcvtq_f32_s32(p), fp16_to_f32(w[r][i].d) * xb.d);
        }
    }
    for (int r = 0; r < 4; r++) out[r] = vaddvq_f32(acc[r]);
}
#endif

// Quantized activations for one matmul input (+ the pair layout for the i8mm path, or the
// one-token layout for dot_q4_q8_r4).
struct XQ {
    std::vector<BlockQ8> q;
    XPairs pairs;
    bool has_pairs = false;
#if defined(__ARM_NEON)
    std::vector<XOne> one;
#endif
};
static bool is_quant(DType dt) { return dt == DType::Q4_0 || dt == DType::Q8_0 || dt == DType::Q1_0 || dt == DType::Q3K; }
static void prep_x(const float* X, int T, int C, DType dt, XQ& x) {
    if (!is_quant(dt)) return;
    x.q.resize((size_t)T * C / QK);
    for (int t = 0; t < T; t++) quantize_row_q8(X + (size_t)t * C, x.q.data() + (size_t)t * C / QK, C);
    if (g_i8mm && dt == DType::Q4_0 && T >= 2) {
        make_pairs(x.q.data(), T, C / QK, x.pairs);
        x.has_pairs = true;
    }
#if defined(__ARM_NEON)
    if (dt == DType::Q4_0 && T == 1) make_one(x.q.data(), C / QK, x.one);
#endif
}

// ---------------------------------------------------------------- matmul
// Rows [r0, r1) of Y = W . X (or Y +=), X already quantized to Q8 in xq when W is quantized.
static void matmul_rows(const Mat& W, const float* X, const XQ* xqs, int T, float* Y, bool accumulate, int r0, int r1) {
    const int R = W.rows, C = W.cols, nb = C / QK;
    const BlockQ8* xq = xqs ? xqs->q.data() : nullptr;
#if defined(__aarch64__) && defined(__APPLE__)
    if (W.dt == DType::Q4_0 && xqs && xqs->has_pairs) {  // row pairs x token pairs on SMMLA
        auto put = [&](int t, int r, float v) {
            if (t >= T) return;  // the copy that pads an odd T (book 17.33)
            float& y = Y[(size_t)t * R + r];
            y = accumulate ? y + v : v;
        };
        static const bool pad = !(getenv("GLM_Q4_PAD") && getenv("GLM_Q4_PAD")[0] == '0');  // A/B
        const int rp_end = r0 + ((r1 - r0) & ~1);
        int r = r0;
        for (; r < rp_end; r += 2) {
            const BlockQ4 *w0 = (const BlockQ4*)W.row(r), *w1 = (const BlockQ4*)W.row(r + 1);
            for (int ta = 0; ta < T; ta += 64) {
                const int tb = (pad && ta + 64 >= T && (T & 1)) ? T + 1 : std::min(T, ta + 64);
                int t = ta;
                for (; t + 4 <= tb; t += 4) {
                    float o[2][4];
                    q4_mm<2>(w0, w1, xqs->pairs, t / 2, nb, o);
                    for (int p = 0; p < 2; p++) {
                        put(t + 2 * p, r, o[p][0]); put(t + 2 * p + 1, r, o[p][1]);
                        put(t + 2 * p, r + 1, o[p][2]); put(t + 2 * p + 1, r + 1, o[p][3]);
                    }
                }
                for (; t + 2 <= tb; t += 2) {
                    float o[1][4];
                    q4_mm<1>(w0, w1, xqs->pairs, t / 2, nb, o);
                    put(t, r, o[0][0]); put(t + 1, r, o[0][1]); put(t, r + 1, o[0][2]); put(t + 1, r + 1, o[0][3]);
                }
                for (; t < tb; t++) {
                    put(t, r, dot_q4_q8(w0, xq + (size_t)t * nb, nb));
                    put(t, r + 1, dot_q4_q8(w1, xq + (size_t)t * nb, nb));
                }
            }
        }
        r0 = rp_end;  // an odd last row goes the usual way
    }
#endif
#if defined(__ARM_NEON)
    static const bool r4_off = getenv("GLM_Q4_R4") && getenv("GLM_Q4_R4")[0] == '0';  // research: A/B timing
    if (W.dt == DType::Q3K && xq) {  // 3-bit experts: rows in fours, each token (book 17.25)
        const int r4_end = r0 + ((r1 - r0) & ~3);
        for (int r = r0; r < r4_end; r += 4) {
            const BlockQ3K* w[4];
            for (int k = 0; k < 4; k++) w[k] = (const BlockQ3K*)W.row(r + k);
            static const bool multi = !(getenv("GLM_Q3K_MULTI") && getenv("GLM_Q3K_MULTI")[0] == '0');  // A/B
            int t = 0;
            if (multi)  // tokens in fours, then pairs (book 17.33): each group unpacked once for them
                for (; t + 1 < T; ) {
                    const int nt = T - t >= 3 ? std::min(4, T - t) : 2;  // 3: the 4-token kernel, the last token twice
                    float o[4][4];
                    const BlockQ8* xs[4] = {xq + (size_t)t * nb, xq + (size_t)(t + 1) * nb, nullptr, nullptr};
                    if (nt >= 3) {
                        xs[2] = xq + (size_t)(t + 2) * nb;
                        xs[3] = xq + (size_t)(t + (nt == 4 ? 3 : 2)) * nb;
                        dot_q3k_q8_r4_t<4>(w, xs, nb, o);
                    } else
                        dot_q3k_q8_r4_t<2>(w, xs, nb, o);
                    for (int u = 0; u < nt; u++)
                        for (int k = 0; k < 4; k++) {
                            float& y = Y[(size_t)(t + u) * R + r + k];
                            y = accumulate ? y + o[u][k] : o[u][k];
                        }
                    t += nt;
                }
            for (; t < T; t++) {
                float o[4];
                dot_q3k_q8_r4(w, xq + (size_t)t * nb, nb, o);
                for (int k = 0; k < 4; k++) {
                    float& y = Y[(size_t)t * R + r + k];
                    y = accumulate ? y + o[k] : o[k];
                }
            }
        }
        r0 = r4_end;  // the last 1-3 rows go the usual way
    }
    if (W.dt == DType::Q4_0 && T == 1 && xqs && !xqs->one.empty() && !r4_off) {  // one token: rows in fours
        const int r4_end = r0 + ((r1 - r0) & ~3);
        for (int r = r0; r < r4_end; r += 4) {
            const BlockQ4* w[4];
            for (int k = 0; k < 4; k++) w[k] = (const BlockQ4*)W.row(r + k);
            float o[4];
            dot_q4_q8_r4(w, xqs->one.data(), nb, o);
            for (int k = 0; k < 4; k++) Y[r + k] = accumulate ? Y[r + k] + o[k] : o[k];
        }
        r0 = r4_end;  // the last 1-3 rows go the usual way
    }
#endif
    // Tile the token dimension so a tile's activations stay in L1/L2 while
    // the chunk's weight rows are swept (big prefills fall off a cliff otherwise).
    const int TT = 64;
    for (int ta = 0; ta < T; ta += TT) {
        const int tb = std::min(T, ta + TT);
        for (int r = r0; r < r1; r++) {
            const uint8_t* wr = W.row(r);
            int t = ta;
            if (W.dt == DType::Q4_0) {
                for (; t + 4 <= tb; t += 4) {
                    float o[4];
                    const BlockQ8* xb = xq + (size_t)t * nb;
                    dot_q4_q8_x4((const BlockQ4*)wr, xb, xb + nb, xb + 2 * nb, xb + 3 * nb, nb, o);
                    for (int k = 0; k < 4; k++) {
                        float& y = Y[(size_t)(t + k) * R + r];
                        y = accumulate ? y + o[k] : o[k];
                    }
                }
            }
            for (; t < tb; t++) {
                float v;
                switch (W.dt) {
                    case DType::Q4_0: v = dot_q4_q8((const BlockQ4*)wr, xq + (size_t)t * nb, nb); break;
                    case DType::Q8_0: v = dot_q8_q8((const BlockQ8*)wr, xq + (size_t)t * nb, nb); break;
                    case DType::Q1_0: v = dot_q1_q8((const BlockQ1*)wr, xq + (size_t)t * nb, nb); break;
                    case DType::Q3K: v = dot_q3k_q8((const BlockQ3K*)wr, xq + (size_t)t * nb, nb); break;
                    case DType::BF16: v = dot_bf16_f32((const uint16_t*)wr, X + (size_t)t * C, C); break;
                    default: v = dot_f32((const float*)wr, X + (size_t)t * C, C); break;
                }
                float& y = Y[(size_t)t * R + r];
                y = accumulate ? y + v : v;
            }
        }
    }
}

static int row_chunk(int R) { return std::max(1, std::min(64, R / 32)); }
// Rows per task when one parallel section sweeps many matrices (matmul_n). Book
// 17.33: at least 32 (the 128-row head matrices were 4-row tasks, ~3,000 per layer, all pulled
// from one counter). Whole groups of 4 rows, so each row gets the same arithmetic.
// GLM_MN_CHUNK=0: row_chunk as before.
static int multi_chunk(int R) {
    static const int min_chunk = getenv("GLM_MN_CHUNK") ? atoi(getenv("GLM_MN_CHUNK")) & ~3 : 32;
    const int c = row_chunk(R);
    return min_chunk > c && c % 4 == 0 ? min_chunk : c;
}

void matmul(const Mat& W, const float* X, int T, float* Y, bool accumulate) {
    // Big batches (prompt reading) go to the GPU when it is on; it declines what it can't do.
    if (gpu::enabled && T >= gpu::min_tokens && gpu::matmul(W, X, T, Y, accumulate)) return;
    const int R = W.rows, C = W.cols;
    XQ xq;
    prep_x(X, T, C, W.dt, xq);
    const int chunk = row_chunk(R);
    const int ntask = (R + chunk - 1) / chunk;
    parallel_for(ntask, [&](int task) {
        const int r0 = task * chunk;
        matmul_rows(W, X, &xq, T, Y, accumulate, r0, std::min(R, r0 + chunk));
    });
}

void matmul_n(const Mat* Ws, float* const* Ys, int n, const float* X, int T) {
    if (n <= 0) return;
    const int C = Ws[0].cols;
    bool same = true;
    DType qt = DType::F32;  // the input is quantized once; pairs too if any matrix is Q4
    for (int i = 0; i < n; i++) {
        same = same && Ws[i].cols == C;
        if (is_quant(Ws[i].dt) && qt != DType::Q4_0) qt = Ws[i].dt;
    }
    if (gpu::enabled && T >= gpu::min_tokens) {  // GPU: one command buffer, X copied once
        std::vector<MatJob> jobs(n);
        for (int i = 0; i < n; i++) jobs[i] = {Ws[i], X, T, Ys[i]};
        for (int i = gpu::matmul_batch(jobs.data(), n, false); i < n; i++) matmul(Ws[i], X, T, Ys[i]);
        return;
    }
    if (!same) {  // odd shapes: one by one
        for (int i = 0; i < n; i++) matmul(Ws[i], X, T, Ys[i]);
        return;
    }
    // Quantize X once and sweep all matrices' row chunks in one parallel job: the
    // same per-row arithmetic as matmul(), so results are bit-identical.
    XQ xq;
    prep_x(X, T, C, qt, xq);
    struct Task { int m, r0, r1; };
    std::vector<Task> tasks;
    for (int i = 0; i < n; i++) {
        const int R = Ws[i].rows, chunk = multi_chunk(R);
        for (int r0 = 0; r0 < R; r0 += chunk) tasks.push_back({i, r0, std::min(R, r0 + chunk)});
    }
    parallel_for((int)tasks.size(), [&](int k) {
        const Task& t = tasks[k];
        matmul_rows(Ws[t.m], X, &xq, T, Ys[t.m], false, t.r0, t.r1);
    });
}

void matmul_jobs_start(const MatJob* jobs, int n, PendingJobs& p, bool accumulate) {
    p = PendingJobs{};
    p.accumulate = accumulate;
    if (accumulate) {  // all or nothing: the adds keep their order
        const bool big = gpu::enabled && n > 0 && jobs[0].T >= gpu::min_tokens;
        (big ? p.gpu : p.rest).assign(jobs, jobs + n);
    } else
        for (int i = 0; i < n; i++) ((gpu::enabled && jobs[i].T >= gpu::min_tokens) ? p.gpu : p.rest).push_back(jobs[i]);
    if (!p.gpu.empty() && !(p.ticket = gpu::matmul_batch_start(p.gpu.data(), (int)p.gpu.size(), accumulate))) {
        p.rest.insert(p.rest.end(), p.gpu.begin(), p.gpu.end());
        p.gpu.clear();
    }
}
void matmul_jobs_finish(PendingJobs& p) {
    if (p.accumulate) {
        for (const MatJob& j : p.rest) matmul(j.W, j.X, j.T, j.Y, true);
    } else if (!p.rest.empty()) matmul_jobs(p.rest.data(), (int)p.rest.size());
    if (p.ticket && !gpu::matmul_batch_wait(p.ticket))  // GPU failed (e.g. in the background): staged
        for (const MatJob& j : p.gpu) matmul(j.W, j.X, j.T, j.Y, p.accumulate);  // outputs untouched
    p = PendingJobs{};
}

void matmul_jobs(const MatJob* jobs, int n) {
    if (n <= 0) return;
    bool gpu_path = false;
    for (int i = 0; i < n; i++) gpu_path = gpu_path || (gpu::enabled && jobs[i].T >= gpu::min_tokens);
    if (gpu_path) {
        // The big ones in one GPU command buffer; the rest (few tokens, or anything the GPU
        // declined) one by one. Each job writes its own output, so the order doesn't matter.
        std::vector<MatJob> big, rest;
        for (int i = 0; i < n; i++) (jobs[i].T >= gpu::min_tokens ? big : rest).push_back(jobs[i]);
        for (size_t i = (size_t)gpu::matmul_batch(big.data(), (int)big.size(), false); i < big.size(); i++)
            rest.push_back(big[i]);
        for (const MatJob& j : rest) matmul(j.W, j.X, j.T, j.Y);
        return;
    }
    std::vector<std::unique_ptr<XQ>> xqs;
    std::vector<int> xi(n, -1);
    for (int i = 0; i < n; i++) {
        if (!is_quant(jobs[i].W.dt) || jobs[i].T <= 0) continue;
        for (int k = 0; k < i && xi[i] < 0; k++)
            if (xi[k] >= 0 && jobs[k].X == jobs[i].X && jobs[k].T == jobs[i].T && jobs[k].W.cols == jobs[i].W.cols &&
                jobs[k].W.dt == jobs[i].W.dt)
                xi[i] = xi[k];
        if (xi[i] < 0) {
            xi[i] = (int)xqs.size();
            xqs.push_back(std::make_unique<XQ>());
            prep_x(jobs[i].X, jobs[i].T, jobs[i].W.cols, jobs[i].W.dt, *xqs.back());
        }
    }
    struct Task { int m, r0, r1; };
    std::vector<Task> tasks;
    for (int i = 0; i < n; i++) {
        if (jobs[i].T <= 0) continue;
        const int R = jobs[i].W.rows, chunk = row_chunk(R);
        for (int r0 = 0; r0 < R; r0 += chunk) tasks.push_back({i, r0, std::min(R, r0 + chunk)});
    }
    parallel_for((int)tasks.size(), [&](int k) {
        const Task& t = tasks[k];
        const MatJob& j = jobs[t.m];
        matmul_rows(j.W, j.X, xi[t.m] >= 0 ? xqs[xi[t.m]].get() : nullptr, j.T, j.Y, false, t.r0, t.r1);
    });
}

void matmul_acc_seq(const Mat* Ws, const float* const* Xs, int n, int T, float* Y) {
    if (n <= 0 || T <= 0) return;
    if (gpu::enabled && T >= gpu::min_tokens) {  // GPU: one command buffer, added in order
        std::vector<MatJob> jobs(n);
        for (int i = 0; i < n; i++) jobs[i] = {Ws[i], Xs[i], T, Y};
        for (int i = gpu::matmul_batch(jobs.data(), n, true); i < n; i++) matmul(Ws[i], Xs[i], T, Y, true);
        return;
    }
    std::vector<XQ> xqs(n);
    for (int i = 0; i < n; i++) prep_x(Xs[i], T, Ws[i].cols, Ws[i].dt, xqs[i]);
    const int R = Ws[0].rows, chunk = row_chunk(R), ntask = (R + chunk - 1) / chunk;
    parallel_for(ntask, [&](int task) {
        const int r0 = task * chunk, r1 = std::min(R, r0 + chunk);
        for (int i = 0; i < n; i++) matmul_rows(Ws[i], Xs[i], &xqs[i], T, Y, true, r0, r1);
    });
}

// ---------------------------------------------------------------- gated delta rule
#if defined(__ARM_NEON)
// Columns [c0, c0 + 4*NB) of one step; the kv and o partial sums stay in registers.
template <int NB>
static inline void gdn_cols(float* S, const float* k, const float* v, const float* q, float beta, float decay,
                            int dk, int dv, float* o, int c0) {
    float32x4_t kv[NB], ov[NB];
    const float32x4_t vd = vdupq_n_f32(decay), vb = vdupq_n_f32(beta);
    for (int b = 0; b < NB; b++) kv[b] = vdupq_n_f32(0);
    for (int i = 0; i < dk; i++) {  // S *= decay; kv += k_i * S_i
        float* row = S + (size_t)i * dv + c0;
        const float32x4_t ki = vdupq_n_f32(k[i]);
        for (int b = 0; b < NB; b++) {
            const float32x4_t r = vmulq_f32(vld1q_f32(row + 4 * b), vd);
            vst1q_f32(row + 4 * b, r);
            kv[b] = vfmaq_f32(kv[b], ki, r);
        }
    }
    for (int b = 0; b < NB; b++) {
        kv[b] = vmulq_f32(vsubq_f32(vld1q_f32(v + c0 + 4 * b), kv[b]), vb);
        ov[b] = vdupq_n_f32(0);
    }
    for (int i = 0; i < dk; i++) {  // S_i += k_i * kv; o += q_i * S_i
        float* row = S + (size_t)i * dv + c0;
        const float32x4_t ki = vdupq_n_f32(k[i]);
        const float32x4_t qi = vdupq_n_f32(q ? q[i] : 0.f);
        for (int b = 0; b < NB; b++) {
            const float32x4_t r = vfmaq_f32(vld1q_f32(row + 4 * b), ki, kv[b]);
            vst1q_f32(row + 4 * b, r);
            if (q) ov[b] = vfmaq_f32(ov[b], qi, r);
        }
    }
    if (o)
        for (int b = 0; b < NB; b++) vst1q_f32(o + c0 + 4 * b, ov[b]);
}
#endif

void gdn_step(float* S, const float* k, const float* v, const float* q, float beta, float decay, int dk, int dv,
              float* o) {
    int c0 = 0;
#if defined(__ARM_NEON)
    // Book 17.33: 32 columns at a time (8 independent multiply-add chains instead of 4; each
    // column the same operations in the same order). GLM_GDN_COLS=16: 16 at a time as before.
    static const bool wide = !(getenv("GLM_GDN_COLS") && atoi(getenv("GLM_GDN_COLS")) == 16);
    if (wide)
        for (; c0 + 32 <= dv; c0 += 32) gdn_cols<8>(S, k, v, q, beta, decay, dk, dv, o, c0);
    for (; c0 + 16 <= dv; c0 += 16) gdn_cols<4>(S, k, v, q, beta, decay, dk, dv, o, c0);
    for (; c0 + 4 <= dv; c0 += 4) gdn_cols<1>(S, k, v, q, beta, decay, dk, dv, o, c0);
#endif
    for (; c0 < dv; c0++) {  // leftover columns (none for real models): scalar, same order
        float kv = 0;
        for (int i = 0; i < dk; i++) {
            float& s = S[(size_t)i * dv + c0];
            s *= decay;
            kv += k[i] * s;
        }
        kv = (v[c0] - kv) * beta;
        float acc = 0;
        for (int i = 0; i < dk; i++) {
            float& s = S[(size_t)i * dv + c0];
            s += k[i] * kv;
            acc += (q ? q[i] : 0.f) * s;
        }
        if (o) o[c0] = acc;
    }
}

void rmsnorm(float* x, const float* w, int n, float eps) {
    float ss = dot_f32(x, x, n);
    float s = 1.f / std::sqrt(ss / n + eps);
    if (w) for (int i = 0; i < n; i++) x[i] = x[i] * s * w[i];
    else for (int i = 0; i < n; i++) x[i] *= s;
}

// ---------------------------------------------------------------- speed test (book 17.10)
// Times the kernels the MoE spends its writing time in, on synthetic weights larger than
// the CPU caches, for each thread count given. Changes nothing in the engine.
std::string kernel_bench(const std::vector<int>& thread_counts) {
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
    const int D = 2048, F = 512, NE = 40, GR = 12352, NG = 3;  // 35B-A3B shapes: experts, a linear-attention layer's projections
    auto make = [](int rows, int cols, std::vector<uint8_t>& buf) {
        buf.resize((size_t)rows * row_bytes(DType::Q4_0, cols));
        uint32_t r = 12345;
        for (size_t i = 0; i < buf.size(); i++) { r = r * 1664525u + 1013904223u; buf[i] = (uint8_t)(r >> 24); }
        // fp16 scales of about 0.01 at the start of every 18-byte block
        const uint16_t d = f32_to_fp16(0.01f);
        for (size_t b = 0; b + sizeof(BlockQ4) <= buf.size(); b += sizeof(BlockQ4)) std::memcpy(&buf[b], &d, 2);
        return Mat{DType::Q4_0, rows, cols, buf.data()};
    };
    std::vector<std::vector<uint8_t>> eb(NE * 3), gb(NG);
    std::vector<Mat> gate(NE), up(NE), down(NE), proj(NG);
    for (int e = 0; e < NE; e++) {
        gate[e] = make(F, D, eb[3 * e]); up[e] = make(F, D, eb[3 * e + 1]); down[e] = make(D, F, eb[3 * e + 2]);
    }
    for (int g = 0; g < NG; g++) proj[g] = make(GR, D, gb[g]);
    const double expert_bytes = 3.0 * F * row_bytes(DType::Q4_0, D), proj_bytes = (double)GR * row_bytes(DType::Q4_0, D);
    std::vector<float> x((size_t)4 * D), ga((size_t)NE * F), uq((size_t)NE * F), y((size_t)NE * D), py((size_t)4 * GR);
    for (size_t i = 0; i < x.size(); i++) x[i] = std::sin(0.37f * (float)i);
    // the read test sweeps the same buffers (about 114 MB in all), so nothing more is allocated
    std::vector<std::pair<const uint64_t*, size_t>> mem;
    double mem_bytes = 0;
    for (auto* v : {&eb, &gb})
        for (auto& b : *v) { mem.push_back({(const uint64_t*)b.data(), b.size() / 8}); mem_bytes += (double)(b.size() / 8) * 8; }

    const int saved = compute_threads();
    std::string out;
    char line[512];
    for (int th : thread_counts) {
        set_compute_threads(th);
        // a) experts, one token each, batched as moe_qwen does: 20 experts' gate+up, then down
        auto experts = [&] {
            for (int b = 0; b < NE; b += 20) {
                std::vector<MatJob> jobs;
                for (int e = b; e < b + 20; e++) {
                    jobs.push_back({gate[e], x.data(), 1, &ga[(size_t)e * F]});
                    jobs.push_back({up[e], x.data(), 1, &uq[(size_t)e * F]});
                }
                matmul_jobs(jobs.data(), (int)jobs.size());
                jobs.clear();
                for (int e = b; e < b + 20; e++) jobs.push_back({down[e], &ga[(size_t)e * F], 1, &y[(size_t)e * D]});
                matmul_jobs(jobs.data(), (int)jobs.size());
            }
        };
        // a2) the same with 0.3 ms of idle time between batches, as between layers in a real
        //     pass (attention, routing): shows what parked threads and slowed cores cost
        auto experts_gaps = [&] {
            for (int b = 0; b < NE; b += 20) {
                std::this_thread::sleep_for(std::chrono::microseconds(300));
                std::vector<MatJob> jobs;
                for (int e = b; e < b + 20; e++) {
                    jobs.push_back({gate[e], x.data(), 1, &ga[(size_t)e * F]});
                    jobs.push_back({up[e], x.data(), 1, &uq[(size_t)e * F]});
                }
                matmul_jobs(jobs.data(), (int)jobs.size());
                jobs.clear();
                for (int e = b; e < b + 20; e++) jobs.push_back({down[e], &ga[(size_t)e * F], 1, &y[(size_t)e * D]});
                matmul_jobs(jobs.data(), (int)jobs.size());
            }
        };
        // a3) experts read from flash arrive one by one: 40 experts, each its own two batches
        auto experts_single = [&] {
            for (int e = 0; e < NE; e++) {
                MatJob j2[2] = {{gate[e], x.data(), 1, &ga[(size_t)e * F]}, {up[e], x.data(), 1, &uq[(size_t)e * F]}};
                matmul_jobs(j2, 2);
                MatJob jd{down[e], &ga[(size_t)e * F], 1, &y[(size_t)e * D]};
                matmul_jobs(&jd, 1);
            }
        };
        // b) one linear-attention layer's projections, 4 tokens (a writing pass with 3 drafts)
        auto projections = [&] { for (int g = 0; g < NG; g++) matmul(proj[g], x.data(), 4, py.data()); };
        // c) plain reads of every buffer, one parallel job per buffer
        std::atomic<uint64_t> sink{0};
        auto reads = [&] {
            parallel_for((int)mem.size(), [&](int i) {
                const uint64_t* m = mem[i].first;
                uint64_t a = 0, b = 0, c = 0, d = 0;
                for (size_t k = 0; k + 4 <= mem[i].second; k += 4) { a += m[k]; b += m[k + 1]; c += m[k + 2]; d += m[k + 3]; }
                sink += a + b + c + d;
            });
        };
        // d) the cost of one parallel_for with 32 tiny jobs (waking the threads)
        auto wake = [&] { for (int k = 0; k < 200; k++) parallel_for(32, [&](int i) { sink += (uint64_t)i; }); };
        auto timeit = [&](auto& f) {
            f();  // warm up
            int n = 0;
            const auto t0 = clk::now();
            do { f(); n++; } while (secs(t0) < 0.6);
            return secs(t0) / n;
        };
        const double te = timeit(experts), tg = timeit(experts_gaps), ts = timeit(experts_single), tp = timeit(projections),
                     tr = timeit(reads), tw = timeit(wake);
        const double sleep_s = 2 * 300e-6;  // the idle time itself, left out of the rate
        snprintf(line, sizeof line,
                 "threads %s: experts 1 token %.1f GB/s (%.2f ms per 40), after idle gaps %.1f GB/s, one by one %.1f GB/s | projections 4 tokens %.1f GB/s | memory reads %.1f GB/s | parallel_for (hot) %.1f us\n",
                 th == 0 ? "all" : std::to_string(th).c_str(), NE * expert_bytes / te / 1e9, te * 1e3,
                 NE * expert_bytes / std::max(1e-9, tg - sleep_s) / 1e9, NE * expert_bytes / ts / 1e9,
                 NG * proj_bytes / tp / 1e9, mem_bytes / tr / 1e9, tw / 200 * 1e6);
        out += line;
    }
    set_compute_threads(saved);
    return out;
}

}  // namespace glm

// ------------------------------------------------------------------ book 17.36: LittleBit's +-1 factors
namespace glm {
void binmat(const Mat& B, const float* X, int T, float* Y) {
    const int R = B.rows, C = B.cols, W = (C + 31) / 32, Cp = W * 32;
    // Inputs padded to whole words with zeros: a padding bit's sign times 0 adds nothing.
    std::vector<float> xp;
    const float* xs = X;
    if (Cp != C) {
        xp.assign((size_t)T * Cp, 0.f);
        for (int t = 0; t < T; t++) std::memcpy(&xp[(size_t)t * Cp], X + (size_t)t * C, (size_t)C * 4);
        xs = xp.data();
    }
    // Enough tasks for every core even for small matrices (k/v: 208 latent rows), in pairs of rows.
    const int RC = std::max(2, std::min(32, (R / 64 + 1) & ~1)), nchunks = (R + RC - 1) / RC;
#if defined(__ARM_NEON)
    // Each 4-bit nibble of a word picks the 4 lanes' sign bits; XOR flips the -1 inputs.
    static const auto masks = [] {
        std::array<uint32x4_t, 16> m;
        for (int n = 0; n < 16; n++) {
            uint32_t v[4];
            for (int i = 0; i < 4; i++) v[i] = (n >> i) & 1 ? 0x80000000u : 0u;
            m[n] = vld1q_u32(v);
        }
        return m;
    }();
    parallel_for(nchunks, [&](int ch) {
        const int r0 = ch * RC, r1 = std::min(R, r0 + RC);
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int tn = std::min(4, T - t0);
            int r = r0;
            for (; r + 1 < r1; r += 2) {  // two rows share each input load
                const uint32_t* w0 = reinterpret_cast<const uint32_t*>(B.row(r));
                const uint32_t* w1 = reinterpret_cast<const uint32_t*>(B.row(r + 1));
                float32x4_t a0[4][2], a1[4][2];
                for (int t = 0; t < 4; t++) a0[t][0] = a0[t][1] = a1[t][0] = a1[t][1] = vdupq_n_f32(0.f);
                for (int i = 0; i < W; i++) {
                    const uint32_t b0 = w0[i], b1 = w1[i];
                    for (int k = 0; k < 8; k++) {
                        const uint32x4_t m0 = masks[(b0 >> (4 * k)) & 15], m1 = masks[(b1 >> (4 * k)) & 15];
                        for (int t = 0; t < tn; t++) {
                            const uint32x4_t xv = vreinterpretq_u32_f32(vld1q_f32(xs + (size_t)(t0 + t) * Cp + (size_t)i * 32 + 4 * k));
                            a0[t][k & 1] = vaddq_f32(a0[t][k & 1], vreinterpretq_f32_u32(veorq_u32(xv, m0)));
                            a1[t][k & 1] = vaddq_f32(a1[t][k & 1], vreinterpretq_f32_u32(veorq_u32(xv, m1)));
                        }
                    }
                }
                for (int t = 0; t < tn; t++) {
                    Y[(size_t)(t0 + t) * R + r] = vaddvq_f32(vaddq_f32(a0[t][0], a0[t][1]));
                    Y[(size_t)(t0 + t) * R + r + 1] = vaddvq_f32(vaddq_f32(a1[t][0], a1[t][1]));
                }
            }
            for (; r < r1; r++) {
                const uint32_t* w = reinterpret_cast<const uint32_t*>(B.row(r));
                float32x4_t acc[4][2];
                for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = vdupq_n_f32(0.f);
                for (int i = 0; i < W; i++) {
                    const uint32_t bits = w[i];
                    for (int k = 0; k < 8; k++) {
                        const uint32x4_t m = masks[(bits >> (4 * k)) & 15];
                        for (int t = 0; t < tn; t++) {
                            const float* x = xs + (size_t)(t0 + t) * Cp + (size_t)i * 32 + 4 * k;
                            acc[t][k & 1] = vaddq_f32(acc[t][k & 1],
                                                      vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(x)), m)));
                        }
                    }
                }
                for (int t = 0; t < tn; t++) Y[(size_t)(t0 + t) * R + r] = vaddvq_f32(vaddq_f32(acc[t][0], acc[t][1]));
            }
        }
    });
#else
    parallel_for(nchunks, [&](int ch) {
        const int r0 = ch * RC, r1 = std::min(R, r0 + RC);
        for (int t = 0; t < T; t++)
            for (int r = r0; r < r1; r++) {
                const uint32_t* w = reinterpret_cast<const uint32_t*>(B.row(r));
                const float* x = xs + (size_t)t * Cp;
                float s = 0;
                for (int c = 0; c < Cp; c++) s += (w[c / 32] >> (c % 32)) & 1 ? -x[c] : x[c];
                Y[(size_t)t * R + r] = s;
            }
    });
#endif
}
}  // namespace glm

namespace glm {
std::vector<uint8_t> bin1_to_t(const uint8_t* packed, int rows, int cols) {
    const int W = (cols + 31) / 32, RB = (rows + 15) / 16;
    std::vector<uint8_t> out((size_t)RB * W * 64, 0);
    for (int r = 0; r < rows; r++)
        for (int w = 0; w < W; w++)
            for (int k = 0; k < 4; k++) out[(((size_t)(r / 16) * W + w) * 4 + k) * 16 + r % 16] = packed[((size_t)r * W + w) * 4 + k];
    return out;
}

void binmat_t(const Mat& B, const float* X, int T, float* Y, int R) {
    const BinJob j{B, X, T, Y, R};
    binmat_t_jobs(&j, 1);
}

void binmat_t_jobs(const BinJob* jobs, int n) {
    // Per job: int8 inputs per 32 columns with an fp32 scale, and per 4-column group the 16 sums
    // sum_i (bit i ? -q_i : q_i) as int16, split into a low-byte and a high-byte table.
    struct Prep { int W, RB; size_t woff; };
    std::vector<Prep> pr(n);
    size_t words = 0;
    for (int k = 0; k < n; k++) {
        pr[k] = {(jobs[k].B.cols + 31) / 32, jobs[k].B.rows / 16, words};
        words += (size_t)jobs[k].T * pr[k].W;
    }
    std::vector<float> d(words);
    std::vector<uint8_t> lut(words * 8 * 32);
    std::vector<std::pair<int, size_t>> wl;  // (job, word index within the job) in blocks of 16
    for (int k = 0; k < n; k++)
        for (size_t w0 = 0; w0 < (size_t)jobs[k].T * pr[k].W; w0 += 16) wl.push_back({k, w0});
    parallel_for((int)wl.size(), [&](int bi) {
        const int k = wl[bi].first;
        const BinJob& jb = jobs[k];
        const int C = jb.B.cols, W = pr[k].W;
        for (size_t tw = wl[bi].second; tw < std::min((size_t)jb.T * W, wl[bi].second + 16); tw++) {
            const int t = (int)(tw / W), w = (int)(tw % W);
            const float* x = jb.X + (size_t)t * C + (size_t)w * 32;
            const int nn = std::min(32, C - w * 32);
            float amax = 0;
            for (int q = 0; q < nn; q++) amax = std::max(amax, std::fabs(x[q]));
            const float dd = amax / 127.f, id = dd > 0 ? 1.f / dd : 0.f;
            d[pr[k].woff + tw] = dd;
            int8_t q[32] = {};
            for (int jj = 0; jj < nn; jj++) q[jj] = (int8_t)std::lrintf(x[jj] * id);
            for (int g = 0; g < 8; g++) {
                uint8_t* L = &lut[((pr[k].woff + tw) * 8 + g) * 32];
                for (int m = 0; m < 16; m++) {
                    int s = 0;
                    for (int i = 0; i < 4; i++) s += (m >> i) & 1 ? -q[4 * g + i] : q[4 * g + i];
                    L[m] = (uint8_t)(s & 0xff);
                    L[16 + m] = (uint8_t)((s >> 8) & 0xff);
                }
            }
        }
    });
    std::vector<std::pair<int, int>> rl;  // (job, first row block) in chunks
    for (int k = 0; k < n; k++) {
        const int RB = pr[k].RB, RBC = std::max(1, std::min(8, RB / 32 + 1));
        for (int rb = 0; rb < RB; rb += RBC) rl.push_back({k, rb});
    }
    parallel_for((int)rl.size(), [&](int ci) {
        const int k = rl[ci].first;
        const BinJob& jb = jobs[k];
        const int W = pr[k].W, RB = pr[k].RB, RBC = std::max(1, std::min(8, RB / 32 + 1));
        const uint8_t* bits = jb.B.data;
        for (int rb = rl[ci].second; rb < std::min(RB, rl[ci].second + RBC); rb++)
            for (int t = 0; t < jb.T; t++) {
                const size_t wo = pr[k].woff + (size_t)t * W;
#if defined(__ARM_NEON)
                float32x4_t acc[4] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f)};
                const uint8x16_t lo4 = vdupq_n_u8(0x0f);
                for (int w = 0; w < W; w++) {
                    const uint8_t* bw = bits + ((size_t)rb * W + w) * 64;
                    const uint8_t* L = &lut[(wo + w) * 8 * 32];
                    int16x8_t s0 = vdupq_n_s16(0), s1 = vdupq_n_s16(0);
                    for (int kk = 0; kk < 4; kk++) {
                        const uint8x16_t b = vld1q_u8(bw + kk * 16);
                        const uint8x16_t ix[2] = {vandq_u8(b, lo4), vshrq_n_u8(b, 4)};
                        for (int h = 0; h < 2; h++) {
                            const uint8_t* Lg = L + (2 * kk + h) * 32;
                            const uint8x16_t tl = vqtbl1q_u8(vld1q_u8(Lg), ix[h]), th = vqtbl1q_u8(vld1q_u8(Lg + 16), ix[h]);
                            s0 = vaddq_s16(s0, vreinterpretq_s16_u8(vzip1q_u8(tl, th)));
                            s1 = vaddq_s16(s1, vreinterpretq_s16_u8(vzip2q_u8(tl, th)));
                        }
                    }
                    const float dw = d[wo + w];
                    acc[0] = vfmaq_n_f32(acc[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), dw);
                    acc[1] = vfmaq_n_f32(acc[1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), dw);
                    acc[2] = vfmaq_n_f32(acc[2], vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), dw);
                    acc[3] = vfmaq_n_f32(acc[3], vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), dw);
                }
                float out[16];
                for (int i = 0; i < 4; i++) vst1q_f32(out + 4 * i, acc[i]);
#else
                float out[16] = {};
                for (int w = 0; w < W; w++) {
                    const uint8_t* bw = bits + ((size_t)rb * W + w) * 64;
                    const uint8_t* L = &lut[(wo + w) * 8 * 32];
                    int s[16] = {};
                    for (int kk = 0; kk < 4; kk++)
                        for (int h = 0; h < 2; h++)
                            for (int i = 0; i < 16; i++) {
                                const int m = h ? bw[kk * 16 + i] >> 4 : bw[kk * 16 + i] & 15;
                                const uint8_t* Lg = L + (2 * kk + h) * 32;
                                s[i] = (int16_t)(s[i] + (int16_t)(Lg[m] | (Lg[16 + m] << 8)));
                            }
                    const float dw = d[wo + w];
                    for (int i = 0; i < 16; i++) out[i] = std::fma((float)s[i], dw, out[i]);
                }
#endif
                for (int i = 0; i < 16 && rb * 16 + i < jb.R; i++) jb.Y[(size_t)t * jb.R + rb * 16 + i] = out[i];
            }
    });
}
}  // namespace glm
