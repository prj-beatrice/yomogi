#pragma once
#include <stddef.h>
#include <stdint.h>

namespace YOMOGI_BACKEND {
struct Int4GroupInput {
    int32_t correction;
    float *output;
};

// Capacity of the AVX2 and SME2 scratch buffers.
inline constexpr size_t max_int4_columns = 768;
#ifdef YOMOGI_SME2
bool sme2_512();
void sme2_w4(const int8_t *w, const uint8_t *q, size_t m, size_t n, size_t k, const float *scales,
             const Int4GroupInput *sx, const float *bias);
#endif
} // namespace YOMOGI_BACKEND
