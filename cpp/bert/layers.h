#pragma once
#include "../kernels/simd.h"
#include "../reader.h"
#include "shape.h"

namespace YOMOGI_BACKEND {
// exp(x) for the non-positive, shifted softmax scores.
// Underflow is flushed to zero below the smallest normal FP32 number.
inline FloatVec exp_vec(FloatVec x) {
    auto v = fp::max(x, fp::splat(-87.33654f));
    auto n = fp::nearest(fp::mul(v, fp::splat(1.4426950408889634f)));
    auto r = fp::fnmadd(n, fp::splat(0.693145751953125f), v);
    r = fp::fnmadd(n, fp::splat(1.428606765330187e-6f), r);
    auto p = fp::splat(1.f / 6);
    for (float c : {0.5f, 1.f, 1.f})
        p = fp::fmadd(p, r, fp::splat(c));
    return fp::select_ge(x, fp::splat(-87.33654f), fp::mul(p, fp::pow2_integer(n)), FloatVec{});
}
inline FloatVec gated_gelu(FloatVec x, FloatVec gate) {
    auto u = fp::fmadd(x, fp::splat(.30f), fp::splat(.5f));
    auto clamped = fp::min(fp::max(u, FloatVec{}), fp::splat(1.f));
    return fp::mul(fp::mul(x, clamped), gate);
}

// Stable two-pass variance; no E[x*x]-E[x]^2 cancellation for shifted inputs.
struct LayerNorm {
    float epsilon;
    std::vector<float> weight;
    explicit LayerNorm(Reader &in) {
        epsilon = in.scale();
        YMG_CHECK(in.u32() == bert_width);
        weight = read_half(in, bert_width);
    }
    void run(const float *x, float *y, size_t rows) const {
        const float *w = weight.data();
        for (size_t t = 0; t < rows; t++, x += bert_width, y += bert_width) {
            // Center before summing to retain small variation on a large offset.
            auto anchor = fp::splat(x[0]);
            FloatVec sums[32 / float_lanes]{};
            for (size_t j = 0; j < bert_width; j += 32)
                for (size_t k = 0; k < 32 / float_lanes; k++)
                    sums[k] = fp::add(sums[k], fp::sub(fp::load(x + j + k * float_lanes), anchor));
            auto mean = fp::splat(fp::sum32(sums) / float(bert_width));
            FloatVec squares[32 / float_lanes]{};
            for (size_t j = 0; j < bert_width; j += 32)
                for (size_t k = 0; k < 32 / float_lanes; k++) {
                    auto v = fp::sub(fp::sub(fp::load(x + j + k * float_lanes), anchor), mean);
                    squares[k] = fp::fmadd(v, v, squares[k]);
                }
            float variance = fp::sum32(squares) / float(bert_width);
            auto inv = fp::splat(1.f / std::sqrt(variance + epsilon));
            for (size_t j = 0; j < bert_width; j += float_lanes) {
                auto v = fp::mul(fp::sub(fp::sub(fp::load(x + j), anchor), mean), inv);
                fp::store(y + j, fp::mul(v, fp::load(w + j)));
            }
        }
    }
};
} // namespace YOMOGI_BACKEND
