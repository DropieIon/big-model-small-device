// GPU matmul must match the CPU matmul (CPU quantizes activations to Q8, the GPU
// keeps them fp32, so we compare against an exact fp32 reference and require the
// GPU to be at least as close as the CPU is).
#include "../engine/gpu.h"
#include "../engine/kernels.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace glm;

static std::vector<uint8_t> make(DType dt, int R, int C, std::mt19937& g, std::vector<float>& deq) {
    std::normal_distribution<float> n(0.f, 1.f);
    std::vector<float> w((size_t)R * C);
    for (auto& v : w) v = n(g) / std::sqrt((float)C);
    std::vector<uint8_t> out(row_bytes(dt, C) * R);
    for (int r = 0; r < R; r++) {
        uint8_t* dst = out.data() + row_bytes(dt, C) * r;
        const float* src = &w[(size_t)r * C];
        switch (dt) {
            case DType::Q4_0: quantize_row_q4(src, (BlockQ4*)dst, C); break;
            case DType::Q8_0: quantize_row_q8(src, (BlockQ8*)dst, C); break;
            case DType::BF16: for (int i = 0; i < C; i++) { uint32_t u; memcpy(&u, &src[i], 4); ((uint16_t*)dst)[i] = u >> 16; } break;
            default: memcpy(dst, src, C * 4);
        }
    }
    deq.resize((size_t)R * C);
    for (int r = 0; r < R; r++) dequantize_row(dt, out.data() + row_bytes(dt, C) * r, &deq[(size_t)r * C], C);
    return out;
}

int main() {
    if (!gpu::init()) { puts("no Metal device: skipped"); return 0; }
    std::mt19937 g(7);
    int fails = 0;
    const DType dts[] = {DType::Q4_0, DType::Q8_0, DType::BF16, DType::F32};
    const char* names[] = {"Q4_0", "Q8_0", "BF16", "F32"};
    struct Sz { int T, R, C; } sizes[] = {{16, 64, 64}, {33, 70, 96}, {100, 129, 512}, {257, 1000, 1024}};
    for (int d = 0; d < 4; d++)
        for (auto s : sizes)
            for (int acc = 0; acc < 2; acc++) {
                std::vector<float> deq;
                auto w = make(dts[d], s.R, s.C, g, deq);
                Mat W{dts[d], s.R, s.C, w.data()};
                std::normal_distribution<float> n(0.f, 1.f);
                std::vector<float> X((size_t)s.T * s.C), base((size_t)s.T * s.R);
                for (auto& v : X) v = n(g);
                for (auto& v : base) v = acc ? n(g) : 0.f;
                std::vector<float> ref = base, cpu = base, gpuY = base;
                for (int t = 0; t < s.T; t++)
                    for (int r = 0; r < s.R; r++) {
                        double sum = 0;
                        for (int c = 0; c < s.C; c++) sum += (double)deq[(size_t)r * s.C + c] * X[(size_t)t * s.C + c];
                        ref[(size_t)t * s.R + r] = (float)((acc ? base[(size_t)t * s.R + r] : 0) + sum);
                    }
                gpu::enabled = false;
                matmul(W, X.data(), s.T, cpu.data(), acc);
                bool ok = gpu::matmul(W, X.data(), s.T, gpuY.data(), acc);
                double ec = 0, eg = 0, mag = 0;
                for (size_t i = 0; i < ref.size(); i++) {
                    ec = std::max(ec, (double)std::fabs(cpu[i] - ref[i]));
                    eg = std::max(eg, (double)std::fabs(gpuY[i] - ref[i]));
                    mag = std::max(mag, (double)std::fabs(ref[i]));
                }
                const bool pass = ok && eg <= std::max(ec, 1e-4 * mag) + 1e-5;
                if (!pass || (s.T == 257 && acc == 0))
                    printf("%-5s T=%-3d R=%-4d C=%-4d acc=%d  max|gpu-ref|=%.2e  max|cpu-ref|=%.2e  %s\n", names[d], s.T, s.R,
                           s.C, acc, eg, ec, pass ? "ok" : "FAIL");
                fails += !pass;
            }
    // Throughput on a prefill-sized Q4 matmul (one MLP slice, 512 tokens).
    {
        std::vector<float> deq;
        const int T = 512, R = 2176, C = 5120;
        auto w = make(DType::Q4_0, R, C, g, deq);
        Mat W{DType::Q4_0, R, C, w.data()};
        std::vector<float> X((size_t)T * C, 0.01f), Y((size_t)T * R);
        auto time = [&](bool gp) {
            gpu::enabled = gp;
            matmul(W, X.data(), T, Y.data());
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; i++) matmul(W, X.data(), T, Y.data());
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 5;
        };
        double c = time(false), gg = time(true);
        printf("Q4 %dx%d, %d tokens: cpu %.1f ms (%.0f GFLOP/s), gpu %.1f ms (%.0f GFLOP/s), %.1fx\n", R, C, T, c * 1e3,
               2.0 * T * R * C / c / 1e9, gg * 1e3, 2.0 * T * R * C / gg / 1e9, c / gg);
    }
    printf("%s\n", fails ? "FAILED" : "all GPU matmuls match");
    return fails;
}
