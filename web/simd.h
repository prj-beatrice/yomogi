// Emscripten represents a 256-bit AVX vector as two Wasm SIMD vectors.
// Supply the missing FMA intrinsics and unaligned pointer overloads.
#include <immintrin.h>
inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#ifdef __wasm_relaxed_simd__
    return {wasm_f32x4_relaxed_madd(a.v0, b.v0, c.v0), wasm_f32x4_relaxed_madd(a.v1, b.v1, c.v1)};
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
inline __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) {
#ifdef __wasm_relaxed_simd__
    return {wasm_f32x4_relaxed_nmadd(a.v0, b.v0, c.v0), wasm_f32x4_relaxed_nmadd(a.v1, b.v1, c.v1)};
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}
inline __m256i _mm256_loadu_si256(const __m256i *p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(p));
}
inline void _mm256_storeu_si256(__m256i *p, __m256i a) {
    _mm256_storeu_si256(reinterpret_cast<__m256i_u *>(p), a);
}

// Emscripten implements this conversion one lane at a time. The model rounds
// to nearest (ties to even) before clipping its quantized activations.
inline __m256i round_to_int(__m256 a) {
    return {wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(a.v0)),
            wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(a.v1))};
}
#define _mm256_cvtps_epi32 round_to_int

// Like x86 min/max, pick b on equality or unordered inputs. Wasm pmin/pmax
// keep their first operand in those cases.
inline __m256 min_ps(__m256 a, __m256 b) {
    return {wasm_f32x4_pmin(b.v0, a.v0), wasm_f32x4_pmin(b.v1, a.v1)};
}
inline __m256 max_ps(__m256 a, __m256 b) {
    return {wasm_f32x4_pmax(b.v0, a.v0), wasm_f32x4_pmax(b.v1, a.v1)};
}
#define _mm256_min_ps min_ps
#define _mm256_max_ps max_ps
