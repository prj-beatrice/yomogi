#pragma once
#include "../kernels/int8.h"
#include "../kernels/quantize.h"
#include "layers.h"
#include <array>
#include <bit>

namespace YOMOGI_BACKEND {
struct AttentionParameters {
    float scale[3][bert_heads];       // Q, K, V by head.
    float boundary[2][2][bert_width]; // First/last, K/V, channel before rotation.
};

struct Int8Attention {
    std::vector<uint8_t> keys, values, weights;
    std::vector<float> scores;

    template <bool Key>
    static int rotate(const float *x, const float *cos, const float *sin, uint8_t *out, float scale) {
        float rotated[head_dim];
        for (size_t j = 0; j < rotary_pairs; j += float_lanes) {
            auto c = fp::load(cos + j), s = fp::load(sin + j);
            auto a = fp::load(x + j), b = fp::load(x + j + rotary_pairs);
            fp::store(rotated + j, fp::sub(fp::mul(a, c), fp::mul(b, s)));
            fp::store(rotated + j + rotary_pairs, fp::add(fp::mul(b, c), fp::mul(a, s)));
        }
        return quantize_input<!Key>(rotated, head_dim, out, scale);
    }

    // VNNI consumes the full unsigned weight. Signed dot products need two
    // terms so even a softmax weight of 255 never saturates a pair sum.
    static w8::Acc weighted(w8::Acc acc, U32 word, w8::Acc value) {
#if defined(YOMOGI_AVXVNNI) || defined(YOMOGI_AVX512)
        return w8::dot(acc, w8::broadcast(word), value);
#else
#ifdef YOMOGI_NEON
        using w8::dot;
#else
        // Both parts fit in seven unsigned bits on AVX2 and Wasm.
        constexpr auto dot = dpbusd;
#endif
        auto lo = dot(acc, w8::broadcast(word & 0x7f7f7f7f), value);
        auto hi = dot(w8::Acc{}, w8::broadcast((word >> 7) & 0x01010101), value);
#ifdef YOMOGI_NEON
        return vaddq_s32(lo, vshlq_n_s32(hi, 7));
#else
        return _mm256_add_epi32(lo, _mm256_slli_epi32(hi, 7));
#endif
#endif
    }

    void run(const float *x, const float *cos, const float *sin, float *y, size_t rows, int window,
             const AttentionParameters &p) {
        using namespace w8;
        // Only K and V have boundary positions. Q and the output contain real tokens only.
        const size_t n = rows + 2, pad = (n + lanes - 1) / lanes * lanes;
        keys.resize(pad * head_dim);
        values.resize(pad * head_dim);
        weights.resize(pad);
        scores.resize(pad);
        for (size_t h = 0; h < bert_heads; ++h) {
            // Interleave groups of four channels for K, four positions for V.
            for (size_t t = 0; t < n; t += lanes) {
                uint8_t k[lanes][head_dim]{}, v[lanes][head_dim]{};
                for (size_t r = 0; r < lanes && t + r < n; ++r) {
                    size_t i = t + r;
                    bool boundary = i == 0 || i + 1 == n;
                    auto key =
                        (boundary ? p.boundary[i != 0][0] : x + (i - 1) * qkv_width + bert_width) +
                        h * head_dim;
                    auto value = boundary ? p.boundary[i != 0][1] + h * head_dim : key + bert_width;
                    rotate<true>(key, cos + i * rotary_pairs, sin + i * rotary_pairs, k[r],
                                 p.scale[1][h]);
                    quantize_input<true>(value, head_dim, v[r], p.scale[2][h]);
                }
                for (size_t j = 0; j < head_dim / 4; ++j)
                    for (size_t r = 0; r < lanes; ++r)
                        std::memcpy(keys.data() + t * head_dim + (j * lanes + r) * 4, k[r] + 4 * j, 4);
                for (size_t r = 0; r < lanes; r += 4)
                    for (size_t j = 0; j < head_dim; ++j)
                        for (size_t b = 0; b < 4; ++b)
                            values[(t + r) * head_dim + 4 * j + b] = v[r + b][j];
            }
            for (size_t i = 1; i <= rows; ++i) {
                size_t begin = window < 0 || i < size_t(window) ? 0 : i - window;
                size_t end = window < 0 ? n : std::min(n, i + window + 1);
                size_t first = begin / lanes * lanes, last = (end + lanes - 1) / lanes * lanes;
                uint8_t q[head_dim];
                int sum = rotate<false>(x + (i - 1) * qkv_width + h * head_dim, cos + i * rotary_pairs,
                                        sin + i * rotary_pairs, q, p.scale[0][h]);
                static_assert(head_dim == 64); // 1 / sqrt(head_dim) = 1/8.
                float scale = p.scale[0][h] * p.scale[1][h] * .125f;
                float mx = score(q, sum, scale, first, begin, end);
                float inv = softmax(first, last, mx);
                accumulate(first, end, p.scale[2][h] * inv / 255.f,
                           y + (i - 1) * bert_width + h * head_dim);
            }
        }
    }

  private:
    float score(const uint8_t *q, int sum, float scale, size_t first, size_t begin, size_t end) {
        using namespace w8;
        auto peak = fp::splat(-INFINITY);
        for (size_t j = first; j < end; j += lanes) {
            Acc acc[4]{};
            acc[0] = broadcast(unsigned_lhs ? -128 * sum : 0);
#pragma GCC unroll 16
            for (size_t d = 0; d < head_dim / 4; ++d)
                acc[d % 4] = dot(acc[d % 4], load(keys.data() + head_dim * j + 4 * lanes * d),
                                 load_four(q + 4 * d));
            using Dots = std::array<int32_t, lanes>;
            Dots sums{};
            for (auto part : acc) {
                auto dots = std::bit_cast<Dots>(part);
                for (size_t r = 0; r < lanes; ++r)
                    sums[r] += dots[r];
            }
            float block[lanes];
            for (size_t r = 0; r < lanes; ++r)
                block[r] = sums[r] * scale;
            if (j < begin || j + lanes > end)
                for (size_t r = 0; r < lanes; ++r)
                    if (U32(j + r) < U32(begin) || U32(j + r) >= U32(end))
                        block[r] = -INFINITY;
            for (size_t d = 0; d < lanes; d += float_lanes) {
                auto v = fp::load(block + d);
                fp::store(scores.data() + j + d, v);
                peak = fp::max(peak, v);
            }
        }
        float maxima[float_lanes];
        fp::store(maxima, peak);
        return *std::max_element(maxima, maxima + float_lanes);
    }

    // Round unnormalized weights to bytes; keep the denominator in FP32.
    float softmax(size_t first, size_t last, float mx) {
        FloatVec total[fp::block]{};
        for (size_t j = first; j < last; j += float_lanes) {
            auto e = exp_vec(fp::sub(fp::load(scores.data() + j), fp::splat(mx)));
            auto &part = total[(j / float_lanes) % fp::block];
            part = fp::add(part, e);
#ifdef YOMOGI_NEON
            auto bytes = vqmovun_s32(vcvtnq_s32_f32(vmulq_n_f32(e, 255.f)));
            auto packed = vmovn_u16(vcombine_u16(bytes, bytes));
            auto word = vget_lane_u32(vreinterpret_u32_u8(packed), 0);
            std::memcpy(weights.data() + j, &word, 4);
#else
            auto z = _mm256_cvtps_epi32(_mm256_mul_ps(e, _mm256_set1_ps(255.f)));
            auto words = _mm_packs_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256(z, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i *>(weights.data() + j),
                             _mm_packus_epi16(words, words));
#endif
        }
        return 1.f / fp::sum8(total);
    }

    void accumulate(size_t first, size_t end, float factor, float *out) const {
        using namespace w8;
        Acc acc[head_dim / lanes]{};
        for (size_t j = first; j < end; j += 4) {
            U32 word;
            std::memcpy(&word, weights.data() + j, 4);
            for (size_t d = 0; d < head_dim / lanes; ++d)
                acc[d] = weighted(acc[d], word, load(values.data() + head_dim * j + 4 * lanes * d));
        }
        for (size_t d = 0; d < head_dim / lanes; ++d) {
            auto dots = std::bit_cast<std::array<int32_t, lanes>>(acc[d]);
            for (size_t r = 0; r < lanes; ++r)
                out[d * lanes + r] = dots[r] * factor;
        }
    }
};
} // namespace YOMOGI_BACKEND
