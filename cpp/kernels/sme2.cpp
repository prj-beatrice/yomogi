#include "int4_input.h"
#include <arm_sme.h>

namespace YOMOGI_BACKEND {
bool sme2_512() { return svcntsw() == 16; }

// One streaming region for up to 16 positions and all output channels.
// Use the same two 16-output SDOT panels for each 16 x 32 product.
__arm_new("za") __arm_locally_streaming
    void sme2_w4(const int8_t *w, const uint8_t *q, size_t m, size_t n, size_t k, const float *scales,
                 const Int4GroupInput *sx, const float *bias) {
    const auto all = svptrue_b8();
    const auto half = svptrue_pat_b8(SV_VL32);
    const auto rows = svwhilelt_b32_u64(size_t(0), m);
    alignas(64) int8_t input[16 * max_int4_columns];
    // Transpose 4-byte groups once, masking unused positions on load.
    for (size_t j = 0; j < k; j += 64) {
        auto cols = svwhilelt_b32_u64(j / 4, k / 4);
        for (size_t row = 0; row < m; ++row)
            svld1_hor_za32(0, row, cols, q + row * k + j);
        for (size_t col = 0; col < 16 && j + col * 4 < k; ++col)
            svst1_ver_za32(0, col, rows, input + j * 16 + col * 64);
    }
    const auto active = svwhilelt_b8_u64(size_t(0), m * 4);
    for (size_t c = 0; c < n; c += 32) {
        svzero_za();
        const auto *panel = w + c * k / 2;
        for (size_t j = 0; j < k; j += 4) {
            auto x = svld1_s8(active, input + j * 16);
            auto a = svld1_s8(half, panel + 8 * j);
            auto b = svld1_s8(half, panel + 8 * j + 8 * k);
            auto packed = svsplice_s8(half, a, b);
            svmopa_za32_s8_m(0, all, all, x, svand_n_s8_x(all, packed, 15));
            svmopa_za32_s8_m(1, all, all, x, packed);
        }
        auto s0 = svld1_f32(all, scales + c);
        auto s1 = svld1_f32(all, scales + c + 16);
        auto b0 = bias ? svld1_f32(all, bias + c) : svdup_f32(0);
        auto b1 = bias ? svld1_f32(all, bias + c + 16) : svdup_f32(0);
        for (size_t r = 0; r < m; ++r) {
            auto lo = svread_hor_za32_s32_m(svdup_s32(0), all, 0, r);
            auto hi = svread_hor_za32_s32_m(svdup_s32(0), all, 1, r);
            // Restore the SDOT order of alternating low/high groups of four outputs.
            auto values = svzipq_s32_x2(
                svcreate2_s32(svadd_n_s32_x(all, lo, sx[r].correction), svsub_s32_x(all, hi, lo)));
            auto x0 = svcvt_f32_s32_x(all, svget2_s32(values, 0));
            auto x1 = svcvt_f32_s32_x(all, svget2_s32(values, 1));
            svst1_f32(all, sx[r].output + c, svmla_f32_x(all, b0, x0, s0));
            svst1_f32(all, sx[r].output + c + 16, svmla_f32_x(all, b1, x1, s1));
        }
    }
}
} // namespace YOMOGI_BACKEND
