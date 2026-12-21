#pragma once
#include "../lstm_shape.h"
#include "../api.h"
#include "simd.h"
#include "int4_input.h"
#ifdef YOMOGI_SME2
#include <sys/sysctl.h>
#endif
#include <cstddef>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

namespace YOMOGI_BACKEND {
// Each packed byte holds two weights, biased by 8. The recurrent matrix
// is reused at every step. AVX2 can expand it at load time if it fits in L2.
#if defined(__wasm__)
inline constexpr bool expand_recurrent = true;
#elif defined(YOMOGI_AVX2)
extern const bool expand_recurrent;
#else
inline constexpr bool expand_recurrent = false;
#endif

#ifdef YOMOGI_AVX512
extern const bool prefetch_recurrent;

inline constexpr size_t input_rows = 32, recurrent_rows = 256, pack_width = 64;
#elif defined(YOMOGI_NEON)
#ifdef YOMOGI_I8MM
// Five pairs of inputs and eight outputs use 20 SMMLA accumulators.
inline constexpr size_t input_rows = 8, input_batch = 10;
#else
inline constexpr size_t input_rows = 16, input_batch = 5;
#endif
inline constexpr size_t recurrent_rows = 64, pack_width = 16;
#elif defined(YOMOGI_AVX2)
inline constexpr size_t input_rows = 16, recurrent_rows = 32, pack_width = 32;
#ifdef __wasm__
// Each 256-bit accumulator takes two Wasm SIMD registers.
inline constexpr size_t input_batch = 2;
#else
inline constexpr size_t input_batch = 3;
#endif
#else
inline constexpr size_t input_rows = 32, recurrent_rows = 96, pack_width = 32;
#endif

// VNNI and NEON leave the high nibble's dot product scaled by 16.
inline float packed_scale([[maybe_unused]] size_t row, float scale) {
#ifndef YOMOGI_AVX2
    if (row & (pack_width / 4))
        return scale * (1.f / 16);
#endif
    return scale;
}

template <bool recurrent> struct Int4Weights {
    std::vector<int8_t> bytes;
    std::vector<float> scales;
    size_t offset = 0, cols = 0;
    static constexpr size_t panel = recurrent ? recurrent_rows : input_rows;

    void pack(size_t n, size_t k, const uint8_t *codes, const float *scale, float input_scale) {
        YMG_CHECK(recurrent ? (n == lstm_gates && k == lstm_hidden) : n % panel == 0);
        cols = k;
        bool expanded = expand_recurrent && recurrent;
        bytes.assign(n * k / (expanded ? 1 : 2) + 64, expanded ? 8 : int8_t(0x88));
        offset = (64 - reinterpret_cast<uintptr_t>(bytes.data()) % 64) % 64;
        scales.resize(n);
        for (size_t r = 0; r < n; ++r) {
            YMG_CHECK(std::isfinite(scale[r]) && scale[r] > 0);
            scales[r] = packed_scale(r, scale[r] * input_scale);
            for (size_t j = 0; j < k; ++j) {
                auto code = (codes[(r * k + j) / 2] >> (4 * (j % 2))) & 15;
                YMG_CHECK(code != 0);
                set(r, j, code);
            }
        }
    }

    void set(size_t row, size_t j, unsigned q) {
        // The last 64 rows of a 1024 x 256 recurrent matrix form a shorter panel.
        size_t start = row / panel * panel;
        size_t width = recurrent ? std::min(panel, lstm_gates - start) : panel;
        size_t index = start * cols + j / 4 * width * 4 + (row - start) * 4 + j % 4;
#ifdef YOMOGI_I8MM
        if constexpr (!recurrent) {
            // SMMLA reads two rows of eight bytes. Keep the same groups of four
            // low and four high outputs as SDOT by exchanging row bits 1 and 2.
            static_assert(input_rows == 8);
            size_t r = (row & 1) | ((row & 2) << 1) | ((row & 4) >> 1);
            index = start * cols + j / 8 * width * 8 + r * 8 + j % 8;
        }
#endif
        if (expand_recurrent && recurrent) {
            bytes[offset + index] = int8_t(q);
            return;
        }
        auto &value = bytes[offset + index / (2 * pack_width) * pack_width + index % pack_width];
        unsigned shift = (index / pack_width % 2) * 4;
#ifdef YOMOGI_NEON
        // NEON consumes signed bytes. Only the high nibble needs its sign restored.
        if (shift)
            q ^= 8;
#endif
        value = int8_t((uint8_t(value) & ~(15u << shift)) | (q << shift));
    }

    const int8_t *data() const { return bytes.data() + offset; }
};

#ifdef YOMOGI_I8MM
// Interleave once per input, before scanning the weight panels. Only the
// first result of the last pair is used for an odd number of positions.
inline void pair_inputs(const uint8_t *src, size_t rows, size_t cols, uint8_t *dst) {
    for (size_t r = 0; r < rows; r += 2) {
        const auto *a = src + r * cols;
        const auto *b = r + 1 < rows ? a + cols : a;
        for (size_t j = 0; j < cols; j += 16) {
            auto x = vreinterpretq_u64_u8(vld1q_u8(a + j));
            auto y = vreinterpretq_u64_u8(vld1q_u8(b + j));
            vst1q_u8(dst, vreinterpretq_u8_u64(vzip1q_u64(x, y)));
            vst1q_u8(dst + 16, vreinterpretq_u8_u64(vzip2q_u64(x, y)));
            dst += 32;
        }
    }
}
#endif

#ifdef YOMOGI_SME2
inline bool use_sme2(size_t length) {
    if (length < 8)
        return false;
    static const bool enabled = [] {
        int value = 0;
        size_t size = sizeof(value);
        return sysctlbyname("hw.optional.arm.FEAT_SME2", &value, &size, nullptr, 0) == 0 && value;
    }();
    if (!enabled)
        return false;
    return sme2_512();
}
#endif

#if defined(YOMOGI_AVXVNNI) || defined(YOMOGI_AVX512)
#include "vnni.inc"
#elif defined(YOMOGI_NEON)
// packed = (low + 8) + 16 * high. Subtracting the low accumulator
// cancels its bias in the high output. Correct only the low output.
template <size_t Batch, size_t Rows, bool Add>
inline void int4_dot(const int8_t *w, const uint8_t *q, size_t cols, const float *ws,
                     const Int4GroupInput *sx, const float *bias, size_t column_offset = 0) {
    auto store = [&](size_t b, size_t p, int32x4_t low, int32x4_t packed) {
        for (size_t h = 0; h < 2; ++h) {
            size_t r = p * 8 + h * 4;
            auto v = h ? vsubq_s32(packed, low) : vaddq_s32(low, vdupq_n_s32(sx[b].correction));
            auto scale = vld1q_f32(ws + r);
            float *dst = sx[b].output + column_offset / sizeof(float) + r;
            vst1q_f32(dst, vfmaq_f32(vld1q_f32(Add ? dst : bias + r), vcvtq_f32_s32(v), scale));
        }
    };
    static_assert(Rows % 8 == 0);
    constexpr size_t pairs = Rows / 8;
#ifdef YOMOGI_I8MM
    if constexpr (!Add) {
        // Each SMMLA accumulates two positions by two outputs.
        constexpr size_t groups = (Batch + 1) / 2;
        // Avoid spilling the accumulators to the stack on GCC.
        int32x4_t acc[groups][Rows / 2]{};
#pragma GCC unroll 1
        for (size_t k = 0; k < cols; k += 8) {
            int8x16_t x[groups];
            for (size_t g = 0; g < groups; ++g)
                x[g] = vld1q_s8(reinterpret_cast<const int8_t *>(q + 2 * (g * cols + k)));
            for (size_t p = 0; p < Rows / 4; ++p) {
                auto packed = vld1q_s8(w + k * Rows / 2 + p * 16);
                auto low = vandq_s8(packed, vdupq_n_s8(15));
                for (size_t g = 0; g < groups; ++g) {
                    acc[g][2 * p] = vmmlaq_s32(acc[g][2 * p], x[g], low);
                    acc[g][2 * p + 1] = vmmlaq_s32(acc[g][2 * p + 1], x[g], packed);
                }
            }
        }
        static_assert(Rows == 8);
        for (size_t b = 0; b < Batch; ++b) {
            // Join the two halves for this position from neighboring 2x2 products.
            auto join = [&](size_t h) {
                auto left = vreinterpretq_s64_s32(acc[b / 2][h]);
                auto right = vreinterpretq_s64_s32(acc[b / 2][h + 2]);
                return vreinterpretq_s32_s64(b % 2 ? vzip2q_s64(left, right) : vzip1q_s64(left, right));
            };
            store(b, 0, join(0), join(1));
        }
        return;
    }
#endif
    constexpr size_t chains = Batch * pairs < 6 ? 2 : 1;
    int32x4_t lo[chains][Batch][pairs]{}, full[chains][Batch][pairs]{};
    for (size_t k = 0; k < cols; k += 16) {
        int8x16_t x[Batch];
        for (size_t b = 0; b < Batch; ++b)
            x[b] = vld1q_s8(reinterpret_cast<const int8_t *>(q + b * cols + k));
        auto step = [&]<int Lane>() {
            constexpr size_t c = Lane % chains;
            for (size_t p = 0; p < pairs; ++p) {
                auto packed = vld1q_s8(w + (k + 4 * Lane) * Rows / 2 + p * 16);
                auto low = vandq_s8(packed, vdupq_n_s8(15));
                for (size_t b = 0; b < Batch; ++b) {
#ifdef __ARM_FEATURE_DOTPROD
                    lo[c][b][p] = vdotq_laneq_s32(lo[c][b][p], low, x[b], Lane);
                    full[c][b][p] = vdotq_laneq_s32(full[c][b][p], packed, x[b], Lane);
#else
                    auto word = vreinterpretq_s8_s32(vdupq_laneq_s32(vreinterpretq_s32_s8(x[b]), Lane));
                    lo[c][b][p] = dot_bytes(lo[c][b][p], low, word);
                    full[c][b][p] = dot_bytes(full[c][b][p], packed, word);
#endif
                }
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    }
    for (size_t b = 0; b < Batch; ++b)
        for (size_t p = 0; p < pairs; ++p) {
            for (size_t c = 1; c < chains; ++c) {
                lo[0][b][p] = vaddq_s32(lo[0][b][p], lo[c][b][p]);
                full[0][b][p] = vaddq_s32(full[0][b][p], full[c][b][p]);
            }
            store(b, p, lo[0][b][p], full[0][b][p]);
        }
}
#else
inline void unpack_pair(__m256i packed, __m256i *dst) {
    const auto mask = _mm256_set1_epi8(15);
    dst[0] = _mm256_and_si256(packed, mask);
    dst[1] = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
}

template <size_t Batch, size_t Rows, bool Add, bool Expanded = false>
inline void int4_dot(const int8_t *w, const uint8_t *q, size_t cols, const float *ws,
                     const Int4GroupInput *sx, const float *bias, size_t column_offset = 0) {
    static_assert(Rows % 16 == 0 || (Expanded && Rows == 8));
    constexpr size_t blocks = Rows / 8;
    __m256i acc[Batch][blocks];
    for (size_t b = 0; b < Batch; ++b)
        for (auto &v : acc[b])
            v = _mm256_set1_epi32(sx[b].correction);

    auto step = [&](size_t j, auto &sums) {
        __m256i codes[blocks];
        if constexpr (Expanded) {
            std::memcpy(codes, w + j * Rows, sizeof(codes));
        } else {
            auto p = reinterpret_cast<const __m256i *>(w + j * Rows / 2);
            for (size_t i = 0; i < blocks; i += 2)
                unpack_pair(_mm256_load_si256(p + i / 2), codes + i);
        }
        for (size_t b = 0; b < Batch; ++b) {
            int32_t word;
            std::memcpy(&word, q + b * cols + j, 4);
            auto x = _mm256_set1_epi32(word);
            for (size_t i = 0; i < blocks; ++i) {
#ifdef __wasm__
                sums[b][i] = dpbusd(sums[b][i], codes[i], x);
#else
                auto pairs = _mm256_maddubs_epi16(codes[i], x);
                sums[b][i] = _mm256_add_epi16(sums[b][i], pairs);
#if defined(__GNUC__) && !defined(__clang__)
                // Keep the running sum in a register. GCC otherwise reassociates
                // the unrolled additions and spills the independent products.
                asm("" : "+x"(sums[b][i]));
#endif
#endif
            }
        }
    };
#ifdef __wasm__
    // Relaxed SIMD accumulates four byte products directly into each int32 lane.
    for (size_t j = 0; j < cols; j += 4)
        step(j, acc);
#else
    // Each 16-bit lane sums at most 16 products. Even for a signed
    // byte of -128 the magnitude is bounded by 16 * 15 * 128 = 30720.
    constexpr size_t chunk = 32;
    static_assert(chunk / 2 * 15 * 128 <= 32767);
    for (size_t g = 0; g < cols; g += chunk) {
        __m256i partial[Batch][blocks]{};
#pragma GCC unroll 8
        for (size_t t = 0; t < chunk; t += 4)
            step(g + t, partial);
        for (size_t b = 0; b < Batch; ++b)
            for (size_t i = 0; i < blocks; ++i)
                acc[b][i] =
                    _mm256_add_epi32(acc[b][i], _mm256_madd_epi16(partial[b][i], _mm256_set1_epi16(1)));
    }
#endif
    for (size_t b = 0; b < Batch; ++b)
        for (size_t i = 0; i < blocks; ++i) {
            size_t row = 8 * i;
            auto dst = sx[b].output + column_offset / sizeof(float) + row;
            auto scale = _mm256_loadu_ps(ws + row);
            auto base = _mm256_loadu_ps(Add ? dst : bias + row);
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[b][i]), scale, base));
        }
}
#endif

// Dispatch the remainder to one kernel of exactly the required size.
template <size_t N> inline void input_tail(size_t first, size_t count, const auto &block) {
    if (count == N)
        block.template operator()<N>(first);
    else if constexpr (N > 1)
        input_tail<N - 1>(first, count, block);
}

template <size_t Batch = input_batch> inline void input_blocks(size_t length, const auto &block) {
    size_t t = 0;
    for (; t + Batch <= length; t += Batch)
        block.template operator()<Batch>(t);
    if (t < length)
        input_tail<Batch - 1>(t, length - t, block);
}

#ifdef YOMOGI_AVX2
// Expand a panel once in L1 and reuse it across all positions.
inline void project_expanded(const Int4Weights<false> &weights, size_t n, const uint8_t *q, size_t m,
                             const float *bias, const auto &row) {
    static_assert(input_rows == 16);
    const float zero[input_rows]{};
    const size_t k = weights.cols;
    alignas(64) int8_t buffer[input_rows * max_int4_columns];
    for (size_t c = 0; c < n; c += input_rows) {
        auto src = reinterpret_cast<const __m256i *>(weights.data() + c * k / 2);
        auto dst = reinterpret_cast<__m256i *>(buffer);
#ifdef __wasm__
        // Split the panel so five positions share eight outputs at a time.
        constexpr size_t tile = 8, batch = 5;
        for (size_t j = 0; j < k / 4; ++j) {
            __m256i codes[2];
            unpack_pair(_mm256_load_si256(src + j), codes);
            dst[j] = codes[0];
            dst[j + k / 4] = codes[1];
        }
#else
        constexpr size_t batch = 2;
        for (size_t j = 0; j < k / 4; ++j)
            unpack_pair(_mm256_load_si256(src + j), dst + 2 * j);
#endif
        input_blocks<batch>(m, [&]<size_t Batch>(size_t t) {
            Int4GroupInput sx[Batch];
            for (size_t b = 0; b < Batch; ++b)
                sx[b] = row(t + b);
#ifdef __wasm__
            for (size_t i = 0; i < input_rows; i += tile) {
                const size_t pos = c + i;
                int4_dot<Batch, tile, false, true>(buffer + i * k, q + t * k, k,
                                                   weights.scales.data() + pos, sx,
                                                   bias ? bias + pos : zero, pos * sizeof(float));
            }
#else
            int4_dot<Batch, input_rows, false, true>(buffer, q + t * k, k, weights.scales.data() + c, sx,
                                                     bias ? bias + c : zero, c * sizeof(float));
#endif
        });
    }
}
#endif
} // namespace YOMOGI_BACKEND
