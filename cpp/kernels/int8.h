#pragma once
#include "../lstm_shape.h"
#include "../api.h"
#include "simd.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
namespace YOMOGI_BACKEND::w8 {

#ifdef YOMOGI_AVX512
using Acc = __m512i;
inline Acc load(const void *p) { return _mm512_loadu_si512(p); }
inline Acc broadcast(int32_t word) { return _mm512_set1_epi32(word); }
inline Acc dot(Acc acc, Acc a, Acc b) { return _mm512_dpbusd_epi32(acc, a, b); }
inline void store(float *out, Acc sum, float scale, const float *bias) {
    _mm512_storeu_ps(
        out, _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(scale), _mm512_loadu_ps(bias)));
}
#elif defined(YOMOGI_NEON)
using Acc = int32x4_t;
inline Acc load(const void *p) { return vreinterpretq_s32_s8(vld1q_s8(static_cast<const int8_t *>(p))); }
inline Acc broadcast(int32_t word) { return vdupq_n_s32(word); }
inline Acc dot(Acc acc, Acc a, Acc b) {
    return dot_bytes(acc, vreinterpretq_s8_s32(a), vreinterpretq_s8_s32(b));
}
inline void store(float *out, Acc sum, float scale, const float *bias) {
    vst1q_f32(out, vfmaq_n_f32(vld1q_f32(bias), vcvtq_f32_s32(sum), scale));
}
#else
using Acc = __m256i;
inline Acc load(const void *p) { return _mm256_loadu_si256(static_cast<const Acc *>(p)); }
inline Acc broadcast(int32_t word) { return _mm256_set1_epi32(word); }
inline Acc dot(Acc acc, Acc a, Acc b) {
#ifdef __wasm__
    // abs(a) is zero for a == 0, so only the negative lanes need a sign change.
    auto neg = _mm256_cmpgt_epi8(_mm256_setzero_si256(), a);
    return dpbusd(acc, _mm256_abs_epi8(a), _mm256_sub_epi8(_mm256_xor_si256(b, neg), neg));
#elif defined(YOMOGI_AVX2)
    // Both operands are in [-127,127]. Sign transfer keeps each pair sum in int16.
    return dpbusd(acc, _mm256_abs_epi8(a), _mm256_sign_epi8(b, a));
#else
    return dpbusd(acc, a, b);
#endif
}
inline void store(float *out, Acc sum, float scale, const float *bias) {
    _mm256_storeu_ps(
        out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(scale), _mm256_loadu_ps(bias)));
}
#endif

inline constexpr size_t lanes = sizeof(Acc) / sizeof(int32_t);

inline Acc load_four(const uint8_t *p) {
    int32_t word;
    std::memcpy(&word, p, sizeof(word));
    return broadcast(word);
}

// Keep all 32 outputs in registers. Each group of four inputs consumes a
// contiguous strip of weights shared by up to three positions.
struct Projection32 {
    static constexpr size_t n = OutputRow::width, k = lstm_width;
    alignas(64) uint8_t weights[k * n];
    float scale;

    void pack(Bytes codes, float multiplier) {
        YMG_CHECK(codes.size() == k * n);
        scale = multiplier;
        for (size_t r = 0; r < n; ++r)
            for (size_t j = 0; j < k; ++j)
                weights[(j / 4 * n + r) * 4 + j % 4] = codes[r * k + j] ^ (unsigned_lhs ? 128 : 0);
    }

    template <size_t M>
    void rows(const uint8_t *input, const int32_t *state_sum, float *out, const float *bias) const {
        Acc sums[M][n / lanes]{};
        // VNNI uses unsigned weights here. Each LSTM direction has already
        // computed -8 * sum(x), so together they cancel the +128 offset.
        if constexpr (unsigned_lhs)
            for (size_t t = 0; t < M; ++t)
                for (auto &sum : sums[t])
                    sum = broadcast(16 * (state_sum[2 * t] + state_sum[2 * t + 1]));
        for (size_t j = 0; j < k; j += 4) {
            Acc x[M];
            for (size_t t = 0; t < M; ++t)
                x[t] = load_four(input + t * k + j);
            for (size_t b = 0; b < n / lanes; ++b) {
                auto w = load(weights + j * n + b * lanes * 4);
                for (size_t t = 0; t < M; ++t) {
                    // On AVX2 reuse abs(x) across all output blocks.
                    auto &sum = sums[t][b];
                    sum = unsigned_lhs ? dot(sum, w, x[t]) : dot(sum, x[t], w);
                }
            }
        }
        for (size_t t = 0; t < M; ++t)
            for (size_t b = 0; b < n / lanes; ++b)
                store(out + t * n + b * lanes, sums[t][b], scale, bias + b * lanes);
    }

    std::vector<float> project(const uint8_t *input, const int32_t *state_sum, size_t length,
                               const float *bias) const {
        std::vector<float> out(length * n);
        size_t t = 0;
        for (; t + 3 <= length; t += 3)
            rows<3>(input + t * k, state_sum + 2 * t, out.data() + t * n, bias);
        for (; t < length; ++t)
            rows<1>(input + t * k, state_sum + 2 * t, out.data() + t * n, bias);
        return out;
    }
};

// On VNNI, compensate once for the unsigned first-layer inputs.
struct FirstInput {
    static constexpr size_t n = lstm_gates, k = lstm_width;
    size_t offset = 0;
    float scale = 0;
    std::vector<int8_t> weight;
    std::vector<int32_t> correction;

    void pack(Bytes src, float multiplier) {
        scale = multiplier;
        YMG_CHECK(src.size() == n * k);
        constexpr size_t padded = (n + 95) / 96 * 96;
        weight.resize(padded * k + 64);
        if constexpr (unsigned_lhs)
            correction.assign(padded, 0);
        offset = (64 - reinterpret_cast<uintptr_t>(weight.data()) % 64) % 64;
        for (size_t col = 0; col < n; ++col) {
            for (size_t j = 0; j < k; ++j) {
                auto q = int8_t(src[col * k + j]);
                size_t pos = col / lanes * lanes * k + (j / 4 * lanes + col % lanes) * 4 + j % 4;
                weight[offset + pos] = q;
                if constexpr (unsigned_lhs)
                    correction[col] -= 128 * q;
            }
        }
    }
    // Each block covers one vector of output channels.
    template <size_t M, size_t blocks>
    void rows(const uint8_t *__restrict a, float *__restrict out, size_t first, size_t last,
              const float *bias) const {
        for (size_t col = first; col < last; col += blocks * lanes) {
            const int8_t *w = weight.data() + offset + col * k;
            Acc acc[M][blocks];
#pragma GCC unroll 12
            for (size_t b = 0; b < blocks; ++b) {
                Acc c{};
                if constexpr (unsigned_lhs)
                    c = load(correction.data() + col + b * lanes);
#pragma GCC unroll 12
                for (size_t r = 0; r < M; ++r)
                    acc[r][b] = c;
            }
#pragma GCC unroll 2
            for (size_t j = 0; j < k; j += 4) {
                Acc weights[blocks];
#pragma GCC unroll 12
                for (size_t b = 0; b < blocks; ++b)
                    weights[b] = load(w + b * lanes * k + j * lanes);
#pragma GCC unroll 12
                for (size_t r = 0; r < M; ++r) {
                    auto x = load_four(a + r * k + j);
#pragma GCC unroll 12
                    for (size_t b = 0; b < blocks; ++b)
                        acc[r][b] = dot(acc[r][b], x, weights[b]);
                }
            }
#pragma GCC unroll 12
            for (size_t b = 0; b < blocks; ++b) {
                const size_t column = col + b * lanes;
                if (column >= n)
                    continue;
#pragma GCC unroll 12
                for (size_t r = 0; r < M; ++r)
                    store(out + r * n + column, acc[r][b], scale, bias + column);
            }
        }
    }

    // Reuse 96 outputs across the whole sequence.
    void run_quantized(const uint8_t *a, size_t m, float *out, const float *bias) const {
        for (size_t col = 0; col < n; col += 96) {
            size_t end = std::min(n, col + 96), row = 0;
            auto run = [&]<size_t M>() {
                constexpr size_t blocks =
                    lanes != 8 ? (M == 6 ? 3 : 6) : (M == 1 ? 12 : (M == 6 ? 2 : 4));
                rows<M, blocks>(a + row * k, out + row * n, col, end, bias);
                row += M;
            };
#ifndef YOMOGI_AVX2
            while (row + 6 <= m)
                run.template operator()<6>();
#endif
            while (row + 3 <= m)
                run.template operator()<3>();
            if (row + 2 == m)
                run.template operator()<2>();
            else if (row < m)
                run.template operator()<1>();
        }
    }
};
} // namespace YOMOGI_BACKEND::w8
