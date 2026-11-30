// Book 17.36: binmat_t (int8 inputs, table lookups) against binmat (fp32) on random +-1 matrices.
#include "kernels.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace glm;
int main() {
    std::mt19937 rng(7);
    int bad = 0;
    for (auto [R, C, T] : std::vector<std::tuple<int, int, int>>{{824, 4096, 1}, {12288, 824, 1}, {208, 4096, 3}, {4096, 12288, 2}, {37, 70, 5}}) {
        const int W = (C + 31) / 32;
        std::vector<uint8_t> packed((size_t)R * W * 4);
        for (auto& b : packed) b = rng() & 0xff;
        std::vector<float> X((size_t)T * C), Y0((size_t)T * R), Y1((size_t)T * R);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& x : X) x = nd(rng);
        Mat B{DType::BIN1, R, C, packed.data()};
        binmat(B, X.data(), T, Y0.data());
        auto tb = bin1_to_t(packed.data(), R, C);
        Mat BT{DType::BIN1T, (R + 15) / 16 * 16, C, tb.data()};
        binmat_t(BT, X.data(), T, Y1.data(), R);
        double num = 0, den = 0, mx = 0;
        for (size_t i = 0; i < Y0.size(); i++) {
            num += (Y1[i] - Y0[i]) * (Y1[i] - Y0[i]);
            den += Y0[i] * Y0[i];
            mx = std::max(mx, (double)std::fabs(Y1[i] - Y0[i]));
        }
        const double rel = std::sqrt(num / den);
        printf("R=%5d C=%5d T=%d  rel err %.2e  max|diff| %.3f  %s\n", R, C, T, rel, mx, rel < 1e-2 ? "OK" : "FAIL");
        bad += rel >= 1e-2;
    }
    return bad;
}
