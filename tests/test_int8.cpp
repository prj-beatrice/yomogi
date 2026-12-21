#define YOMOGI_BACKEND test
#include "kernels/int8.h"
#include <cassert>
#include <cmath>
#include <random>

int main() {
    using namespace test::w8;
    constexpr size_t n = FirstInput::n, k = FirstInput::k, max_length = 12;
    constexpr float scale = 0.00123f;
    std::mt19937 rng(42);
    auto sample = [&] { return int(rng() % 255) - 127; };
    std::vector<uint8_t> weights(n * k), input(max_length * k);
    std::vector<float> bias(n);
    for (auto &w : weights)
        w = sample();
    for (auto &x : input)
        x = sample();
    for (auto &b : bias)
        b = sample() * 0.1f;
    std::fill_n(weights.begin(), k, 127);
    std::fill_n(input.begin(), k, -127);

    // Both kernels use the same signed dot products for their first 32 outputs.
    Projection32 projection;
    projection.pack({weights.data(), 32 * k}, scale);
    FirstInput first;
    first.pack(weights, scale);

    std::vector<int32_t> sums(2 * max_length);
    auto activations = input;
    for (size_t i = 0; i < input.size(); ++i) {
        sums[i / (k / 2)] -= 8 * int8_t(input[i]);
        if constexpr (unsigned_lhs)
            activations[i] ^= 128;
    }

    // Exercise full batches and every tail for the 3- and 6-position kernels.
    for (size_t length = 1; length <= max_length; ++length) {
        auto projected = projection.project(input.data(), sums.data(), length, bias.data());
        std::vector<float> gates(length * n);
        first.run_quantized(activations.data(), length, gates.data(), bias.data());
        for (size_t t = 0; t < length; ++t)
            for (size_t j = 0; j < n; ++j) {
                int sum = 0;
                for (size_t i = 0; i < k; ++i)
                    sum += int8_t(input[t * k + i]) * int8_t(weights[j * k + i]);
                auto check = [&](float result) {
#ifdef __wasm__
                    // Relaxed SIMD also permits rounding the product before adding the bias.
                    volatile float product = float(sum) * scale;
                    if (result == product + bias[j])
                        return;
#endif
                    assert(result == std::fma(float(sum), scale, bias[j]));
                };
                check(gates[t * n + j]);
                if (j < 32)
                    check(projected[t * 32 + j]);
            }
    }
}
