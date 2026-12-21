#pragma once
#include <cstddef>
#ifdef YOMOGI_NEON
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace YOMOGI_BACKEND {
namespace w8 {
// VNNI requires the left operand to be unsigned.
#if defined(YOMOGI_AVXVNNI) || defined(YOMOGI_AVX512)
inline constexpr bool unsigned_lhs = true;
#else
inline constexpr bool unsigned_lhs = false;
#endif
} // namespace w8

#ifdef YOMOGI_NEON
// Sum each group of four signed byte products without saturating intermediate sums.
inline int32x4_t dot_bytes(int32x4_t acc, int8x16_t a, int8x16_t b) {
#ifdef __ARM_FEATURE_DOTPROD
    return vdotq_s32(acc, a, b);
#else
    auto lo = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    auto hi = vpaddlq_s16(vmull_high_s8(a, b));
    return vaddq_s32(acc, vpaddq_s32(lo, hi));
#endif
}
using FloatVec = float32x4_t;
#else
using FloatVec = __m256;
inline __m256i dpbusd(__m256i acc, __m256i u, __m256i s) {
#if defined(__wasm_relaxed_simd__)
    // The unsigned operand must fit in seven bits for the Wasm dot product.
    return {wasm_i32x4_relaxed_dot_i8x16_i7x16_add(s.v0, u.v0, acc.v0),
            wasm_i32x4_relaxed_dot_i8x16_i7x16_add(s.v1, u.v1, acc.v1)};
#elif defined(__wasm__)
    // Split even and odd bytes so each i16 dot adds two of the four products.
    const auto even = _mm256_and_si256(u, _mm256_set1_epi16(255));
    const auto odd = _mm256_srli_epi16(u, 8);
    auto lo = _mm256_madd_epi16(even, _mm256_srai_epi16(_mm256_slli_epi16(s, 8), 8));
    auto hi = _mm256_madd_epi16(odd, _mm256_srai_epi16(s, 8));
    return _mm256_add_epi32(acc, _mm256_add_epi32(lo, hi));
#elif defined(YOMOGI_AVXVNNI)
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#elif defined(YOMOGI_AVX512)
    return _mm256_dpbusd_epi32(acc, u, s);
#else
    // AVX2 callers keep u <= 127 so each pair sum fits in int16.
    auto pairs = _mm256_maddubs_epi16(u, s);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
}
#endif
inline constexpr size_t float_lanes = sizeof(FloatVec) / sizeof(float);

namespace fp {
using V = FloatVec;
#ifdef YOMOGI_NEON
inline V load(const float *p) { return vld1q_f32(p); }
inline void store(float *p, V v) { vst1q_f32(p, v); }
inline V splat(float x) { return vdupq_n_f32(x); }
inline V add(V a, V b) { return vaddq_f32(a, b); }
inline V sub(V a, V b) { return vsubq_f32(a, b); }
inline V mul(V a, V b) { return vmulq_f32(a, b); }
inline V fmadd(V a, V b, V c) { return vfmaq_f32(c, a, b); }
inline V fnmadd(V a, V b, V c) { return vfmsq_f32(c, a, b); }
inline V min(V a, V b) { return vminq_f32(a, b); }
inline V max(V a, V b) { return vmaxq_f32(a, b); }
inline V abs(V x) { return vabsq_f32(x); }
inline V nearest(V x) { return vrndnq_f32(x); }
inline V pow2_integer(V n) {
    return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23));
}
inline V select_ge(V a, V b, V yes, V no) { return vbslq_f32(vcgeq_f32(a, b), yes, no); }
#else
inline V load(const float *p) { return _mm256_loadu_ps(p); }
inline void store(float *p, V v) { _mm256_storeu_ps(p, v); }
inline V splat(float x) { return _mm256_set1_ps(x); }
inline V add(V a, V b) { return _mm256_add_ps(a, b); }
inline V sub(V a, V b) { return _mm256_sub_ps(a, b); }
inline V mul(V a, V b) { return _mm256_mul_ps(a, b); }
inline V fmadd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
inline V fnmadd(V a, V b, V c) { return _mm256_fnmadd_ps(a, b, c); }
inline V min(V a, V b) { return _mm256_min_ps(a, b); }
inline V max(V a, V b) { return _mm256_max_ps(a, b); }
inline V abs(V x) { return _mm256_andnot_ps(splat(-0.f), x); }
inline V nearest(V x) { return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT); }
inline V pow2_integer(V n) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
}
inline V select_ge(V a, V b, V yes, V no) {
    return _mm256_blendv_ps(no, yes, _mm256_cmp_ps(a, b, _CMP_GE_OQ));
}
#endif

// Preserve the same tree of additions on both vector widths.
inline constexpr size_t block = 8 / float_lanes;
inline V fold32(const V *x) { return add(add(x[0], x[block]), add(x[2 * block], x[3 * block])); }
inline float sum8(const V *x) {
#ifdef YOMOGI_NEON
    V h = add(x[0], x[1]);
    return vaddv_f32(vadd_f32(vget_low_f32(h), vget_high_f32(h)));
#else
    auto h = _mm_add_ps(_mm256_castps256_ps128(x[0]), _mm256_extractf128_ps(x[0], 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
#endif
}
inline float sum32(const V *x) {
    V a[block];
    for (size_t i = 0; i < block; ++i)
        a[i] = fold32(x + i);
    return sum8(a);
}
} // namespace fp
} // namespace YOMOGI_BACKEND
