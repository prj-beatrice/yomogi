#pragma once
#include "../api.h"
#include "simd.h"
namespace YOMOGI_BACKEND {

// Return the signed sum for zero-point correction. VNNI alone needs unsigned left operands.
template <bool Signed> inline int quantize_rows(const auto &load, size_t size, uint8_t *q, float scale) {
    const float multiplier = 1.f / scale;
    YMG_CHECK(size > 0 && size % 32 == 0);
#ifdef YOMOGI_NEON
    auto sum = vdupq_n_s32(0);
    for (size_t j = 0; j < size; j += 16) {
        auto pair = [&](size_t off) {
            auto a = vcvtnq_s32_f32(vmulq_n_f32(load(j + off), multiplier));
            auto b = vcvtnq_s32_f32(vmulq_n_f32(load(j + off + 4), multiplier));
            return vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
        };
        auto bytes = vcombine_s8(vqmovn_s16(pair(0)), vqmovn_s16(pair(8)));
        bytes = vmaxq_s8(bytes, vdupq_n_s8(-127));
        if constexpr (Signed)
            sum = dot_bytes(sum, bytes, vdupq_n_s8(1));
        vst1q_s8(reinterpret_cast<int8_t *>(q + j), bytes);
    }
    return vaddvq_s32(sum);
#else
    const auto inv = _mm256_set1_ps(multiplier);
    auto sum = _mm256_setzero_si256();
    for (size_t j = 0; j < size; j += 32) {
        auto a = _mm256_cvtps_epi32(_mm256_mul_ps(load(j), inv));
        auto b = _mm256_cvtps_epi32(_mm256_mul_ps(load(j + 8), inv));
        auto c = _mm256_cvtps_epi32(_mm256_mul_ps(load(j + 16), inv));
        auto d = _mm256_cvtps_epi32(_mm256_mul_ps(load(j + 24), inv));

        auto bytes = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
        bytes = _mm256_max_epi8(bytes, _mm256_set1_epi8(char(-127)));
        if constexpr (Signed) {
            // Sum signed bytes before packing the output.
#if defined(YOMOGI_AVXVNNI) || defined(YOMOGI_AVX512)
            sum = dpbusd(sum, _mm256_set1_epi8(1), bytes);
#else
            auto pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
        }
        bytes = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        if constexpr (!Signed && w8::unsigned_lhs)
            bytes = _mm256_xor_si256(bytes, _mm256_set1_epi8(char(128)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(q + j), bytes);
    }
    int32_t total = 0;
    if constexpr (Signed) {
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), sum);
        for (auto v : lanes)
            total += v;
    }
    return total;
#endif
}

template <bool Signed> inline int quantize_input(const float *x, size_t size, uint8_t *q, float scale) {
    return quantize_rows<Signed>([&](size_t j) { return fp::load(x + j); }, size, q, scale);
}
} // namespace YOMOGI_BACKEND
