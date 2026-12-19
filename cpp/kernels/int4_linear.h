#pragma once
#include "../reader.h"
#include "int4.h"

namespace YOMOGI_BACKEND {
// One scale per output row avoids a floating-point reduction after every K group.
struct Int4Linear {
    size_t n, k;
    Int4Weights<false> weights;
    float activation_scale;

    Int4Linear(Reader &in, size_t rows, size_t cols) : n(rows), k(cols) {
        YMG_CHECK(k <= max_int4_columns);
        Int4Table w(in, n, k);
        activation_scale = in.scale();
        weights.pack(n, k, w.codes.data(), w.scales.data(), activation_scale);
    }
    void multiply(const uint8_t *q, const Int4GroupInput *sx, size_t m) const {
#ifdef YOMOGI_SME2
        if (use_sme2(m)) {
            for (size_t t = 0; t < m; t += 16)
                sme2_w4(weights.data(), q + t * k, std::min(size_t(16), m - t), n, k,
                        weights.scales.data(), sx + t, nullptr);
            return;
        }
#endif
#ifdef YOMOGI_AVX2
        if (m >= 20) {
            project_expanded(weights, n, q, m, nullptr, [&](size_t t) { return sx[t]; });
            return;
        }
#endif
        const float zero[input_rows]{};
        for (size_t c = 0; c < n; c += input_rows) {
            auto w = weights.data() + c * k / 2;
            input_blocks(m, [&]<size_t Batch>(size_t r) {
                int4_dot<Batch, input_rows, false>(w, q + r * k, k, weights.scales.data() + c, sx + r,
                                                   zero, c * sizeof(float));
            });
        }
    }
};
} // namespace YOMOGI_BACKEND
