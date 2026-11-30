// Checks quantized matmul kernels against an fp32 reference.
#include "../engine/kernels.h"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

using namespace glm;

static double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); i++) { num += (a[i] - b[i]) * (a[i] - b[i]); den += a[i] * a[i]; }
    return std::sqrt(num / den);
}

int main() {
    std::mt19937 rng(0);
    std::normal_distribution<float> nd;
    const int R = 512, C = 4096, T = 3;
    std::vector<float> W((size_t)R * C), X((size_t)T * C), ref((size_t)T * R);
    for (auto& w : W) w = nd(rng);
    for (auto& x : X) x = nd(rng);
    for (int t = 0; t < T; t++)
        for (int r = 0; r < R; r++) {
            double s = 0;
            for (int c = 0; c < C; c++) s += (double)W[(size_t)r * C + c] * X[(size_t)t * C + c];
            ref[(size_t)t * R + r] = (float)s;
        }
    int fails = 0;
    struct Case { DType dt; const char* name; double tol; };
    for (Case cs : {Case{DType::F32, "f32", 1e-5}, Case{DType::BF16, "bf16", 1e-2}, Case{DType::Q8_0, "q8_0", 1.5e-2},
                    Case{DType::Q4_0, "q4_0", 0.13}, Case{DType::Q1_0, "q1_0", 0.65}}) {
        const size_t rb = row_bytes(cs.dt, C);
        std::vector<uint8_t> buf((size_t)R * rb);
        for (int r = 0; r < R; r++) {
            const float* w = &W[(size_t)r * C];
            uint8_t* y = &buf[(size_t)r * rb];
            if (cs.dt == DType::F32) memcpy(y, w, C * 4);
            else if (cs.dt == DType::BF16)
                for (int c = 0; c < C; c++) { uint32_t u; memcpy(&u, &w[c], 4); ((uint16_t*)y)[c] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
            else if (cs.dt == DType::Q8_0) quantize_row_q8(w, (BlockQ8*)y, C);
            else if (cs.dt == DType::Q4_0) quantize_row_q4(w, (BlockQ4*)y, C);
            else quantize_row_q1(w, (BlockQ1*)y, C);
        }
        Mat m{cs.dt, R, C, buf.data()};
        std::vector<float> Y((size_t)T * R);
        matmul(m, X.data(), T, Y.data());
        // Also check dequantize_row agrees with the dot-product kernel.
        std::vector<float> row(C);
        dequantize_row(cs.dt, m.row(7), row.data(), C);
        double s = 0;
        for (int c = 0; c < C; c++) s += row[c] * X[c];
        double e = rel_err(ref, Y);
        bool ok = e < cs.tol && std::fabs(s - Y[7]) < 0.05 * std::fabs(ref[7]) + 1.0;
        printf("%-5s rel err %.4f (tol %.3f), dequant-vs-dot %.3f vs %.3f  %s\n", cs.name, e, cs.tol, s, Y[7], ok ? "OK" : "FAIL");
        fails += !ok;
    }
    // Batched paths (x4 SDOT, i8mm row/token pairs, jobs, in-order sums, fused delta rule)
    // must match one-token-at-a-time matmuls bit for bit, for odd row and token counts too.
    {
        const int R2 = 37, C2 = 256;
        std::vector<uint8_t> wq((size_t)R2 * row_bytes(DType::Q4_0, C2)), wq2(wq.size());
        std::vector<float> w((size_t)R2 * C2);
        for (int pass = 0; pass < 2; pass++) {
            for (auto& v : w) v = nd(rng);
            for (int r = 0; r < R2; r++)
                quantize_row_q4(&w[(size_t)r * C2], (BlockQ4*)&(pass ? wq2 : wq)[(size_t)r * row_bytes(DType::Q4_0, C2)], C2);
        }
        Mat m{DType::Q4_0, R2, C2, wq.data()}, m2{DType::Q4_0, R2, C2, wq2.data()};
        bool same = true;
        for (int Tn : {1, 2, 3, 4, 5, 7, 9, 70}) {
            std::vector<float> x((size_t)Tn * C2), x2(x.size()), y((size_t)Tn * R2), y1(y.size()), ya(y.size()), yb(y.size());
            for (auto& v : x) v = nd(rng);
            for (auto& v : x2) v = nd(rng);
            matmul(m, x.data(), Tn, y.data());
            for (int t = 0; t < Tn; t++) matmul(m, &x[(size_t)t * C2], 1, &y1[(size_t)t * R2]);
            same = same && memcmp(y.data(), y1.data(), y.size() * 4) == 0;
            // jobs vs separate calls
            std::vector<float> j1(y.size()), j2(y.size());
            MatJob jobs[2] = {{m, x.data(), Tn, j1.data()}, {m2, x2.data(), Tn, j2.data()}};
            matmul_jobs(jobs, 2);
            matmul(m2, x2.data(), Tn, yb.data());
            same = same && memcmp(j1.data(), y.data(), y.size() * 4) == 0 && memcmp(j2.data(), yb.data(), y.size() * 4) == 0;
            // in-order sum vs two accumulating calls
            std::fill(ya.begin(), ya.end(), 0.5f);
            std::vector<float> yc(y.size(), 0.5f);
            const Mat Ws[2] = {m, m2};
            const float* Xs[2] = {x.data(), x2.data()};
            matmul_acc_seq(Ws, Xs, 2, Tn, ya.data());
            matmul(m, x.data(), Tn, yc.data(), true);
            matmul(m2, x2.data(), Tn, yc.data(), true);
            same = same && memcmp(ya.data(), yc.data(), y.size() * 4) == 0;
        }
        printf("batched matmuls bit-identical: %s\n", same ? "OK" : "FAIL");
        fails += !same;

        // fused delta rule vs the row-by-row axpy form
        const int dk = 16, dv = 20;
        std::vector<float> S((size_t)dk * dv), S2, k(dk), v(dv), q(dk), o(dv), o2(dv, 0.f), kv(dv);
        for (auto& e : S) e = nd(rng);
        for (auto& e : k) e = nd(rng);
        for (auto& e : v) e = nd(rng);
        for (auto& e : q) e = nd(rng);
        S2 = S;
        const float beta = 0.7f, decay = 0.93f;
        gdn_step(S.data(), k.data(), v.data(), q.data(), beta, decay, dk, dv, o.data());
        std::fill(kv.begin(), kv.end(), 0.f);
        for (int i = 0; i < dk; i++) {
            float* row = &S2[(size_t)i * dv];
            for (int jj = 0; jj < dv; jj++) row[jj] *= decay;
            axpy(k[i], row, kv.data(), dv);
        }
        for (int jj = 0; jj < dv; jj++) kv[jj] = (v[jj] - kv[jj]) * beta;
        for (int i = 0; i < dk; i++) {
            axpy(k[i], kv.data(), &S2[(size_t)i * dv], dv);
            axpy(q[i], &S2[(size_t)i * dv], o2.data(), dv);
        }
        const bool g_ok = memcmp(S.data(), S2.data(), S.size() * 4) == 0 && memcmp(o.data(), o2.data(), o.size() * 4) == 0;
        printf("fused delta rule bit-identical: %s\n", g_ok ? "OK" : "FAIL");
        fails += !g_ok;
    }
    return fails;
}
