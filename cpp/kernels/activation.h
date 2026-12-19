#pragma once
#include "../lstm_shape.h"
#include "quantize.h"
namespace YOMOGI_BACKEND {

#ifdef YOMOGI_AVX512
namespace state {
using V = __m512;
inline V load(const float *p) { return _mm512_loadu_ps(p); }
inline void store(float *p, V v) { _mm512_storeu_ps(p, v); }
inline V splat(float x) { return _mm512_set1_ps(x); }
inline V abs(V x) { return _mm512_abs_ps(x); }
inline V min(V a, V b) { return _mm512_min_ps(a, b); }
inline V max(V a, V b) { return _mm512_max_ps(a, b); }
inline V mul(V a, V b) { return _mm512_mul_ps(a, b); }
inline V fmadd(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
inline V fnmadd(V a, V b, V c) { return _mm512_fnmadd_ps(a, b, c); }
} // namespace state
#else
namespace state = fp;
#endif

// Piecewise quadratic: x * (1 - |x|/4), saturated at +/-2.
inline state::V tanh_activation(state::V x) {
    x = state::max(state::splat(-2), state::min(state::splat(2), x));
    auto a = state::abs(x);
    return state::mul(x, state::fnmadd(state::splat(0.25f), a, state::splat(1)));
}
inline state::V sigmoid(state::V x) {
    x = state::max(state::splat(-3.998f), state::min(state::splat(3.998f), x));
    auto a = state::abs(x);
    auto p = state::fnmadd(state::splat(0.03125f), a, state::splat(0.25f));
    // Leave a small positive margin at saturation so FMA rounding cannot
    // undershoot zero (which happens near -4 with the exact endpoint).
    return state::fmadd(x, p, state::splat(0.5f));
}

// Recurrence and the next layer reuse the same signed INT8 state.
inline int32_t lstm_step(const float *gate, float *cell, uint8_t *q) {
    alignas(64) float dst[lstm_hidden];
    constexpr size_t lanes = sizeof(state::V) / sizeof(float);
    for (size_t j = 0; j < lstm_hidden; j += lanes) {
        auto i = sigmoid(state::load(gate + j));
        auto f = sigmoid(state::load(gate + lstm_hidden + j));
        auto g = tanh_activation(state::load(gate + 2 * lstm_hidden + j));
        auto o = sigmoid(state::load(gate + 3 * lstm_hidden + j));
        auto c = state::fmadd(f, state::load(cell + j), state::mul(i, g));
        auto h = state::mul(o, tanh_activation(c));
        state::store(cell + j, c);
        state::store(dst + j, h);
    }
    return -8 * quantize_input<true>(dst, lstm_hidden, q, 1.f / 127);
}
} // namespace YOMOGI_BACKEND
