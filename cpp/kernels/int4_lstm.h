#pragma once
#include "../lstm_shape.h"
#include "../reader.h"
#include "int4.h"

namespace YOMOGI_BACKEND {
inline void add_recurrent_w4(const int8_t *w, const float *scales, const uint8_t *q, int32_t correction,
                             float *gate) {
    constexpr size_t rows = lstm_gates, cols = lstm_hidden, tile = recurrent_rows;
#ifdef YOMOGI_AVX2
    if (expand_recurrent) {
        for (size_t c = 0; c < rows; c += tile) {
            Int4GroupInput sx{correction, gate + c};
            int4_dot<1, tile, true, true>(w + c * cols, q, cols, scales + c, &sx, nullptr);
        }
        return;
    }
#endif
    constexpr size_t stride = cols / 2;
    Int4GroupInput sx{correction, nullptr};
    for (size_t c = 0; c + tile <= rows; c += tile) {
        sx.output = gate + c;
        int4_dot<1, tile, true>(w + c * stride, q, cols, scales + c, &sx, nullptr);
    }
    if constexpr (rows % tile != 0) {
        constexpr size_t start = rows / tile * tile, count = rows - start;
        sx.output = gate + start;
        int4_dot<1, count, true>(w + start * stride, q, cols, scales + start, &sx, nullptr);
    }
}

template <bool Recurrent> struct Int4LstmMatrix {
    Int4Weights<Recurrent> weights;

    void load(Reader &in, size_t cols, float input_scale) {
        Int4Table w(in, lstm_gates, cols);
        weights.pack(lstm_gates, cols, w.codes.data(), w.scales.data(), input_scale);
    }

    template <size_t Columns>
    void project(const uint8_t *input, const int32_t *correction, float *output, size_t length,
                 const float *bias) const {
        static_assert(!Recurrent);
        YMG_CHECK(weights.cols == Columns);
#ifdef YOMOGI_AVX2
        static_assert(Columns <= max_int4_columns);
        // The LSTM benefits from reusing unpacked weights at shorter lengths than BERT.
        if (length >= 10) {
            project_expanded(weights, lstm_gates, input, length, bias, [&](size_t t) {
                return Int4GroupInput{correction[t], output + t * lstm_gates};
            });
            return;
        }
#endif
        input_blocks(length, [&]<size_t Batch>(size_t t) {
            multiply<Batch, Columns>(input + t * Columns, correction + t, output + t * lstm_gates, bias);
        });
    }

    void add_recurrent(const uint8_t *input, int32_t correction, float *output) const {
        static_assert(Recurrent);
        add_recurrent_w4(weights.data(), weights.scales.data(), input, correction, output);
    }

  private:
#ifdef YOMOGI_SME2
    // LSTM gates use 16- or 8-position tiles, then the ordinary SDOT tail.
    static void input_blocks(size_t length, const auto &block) {
        size_t t = 0;
        if (use_sme2(length)) {
            for (; t + 16 <= length; t += 16)
                block.template operator()<16>(t);
            if (t + 8 <= length) {
                block.template operator()<8>(t);
                t += 8;
            }
        }
        YOMOGI_BACKEND::input_blocks(length - t,
                                     [&]<size_t B>(size_t i) { block.template operator()<B>(t + i); });
    }
#endif

    template <size_t Batch, size_t Columns>
    [[gnu::always_inline]] void multiply(const uint8_t *quantized, const int32_t *correction,
                                         float *output, const float *bias) const {
        static_assert(lstm_gates % input_rows == 0);
        Int4GroupInput sx[Batch];
        for (size_t b = 0; b < Batch; ++b)
            sx[b] = {correction[b], nullptr};
#ifdef YOMOGI_SME2
        if constexpr (Batch >= 8) {
            static_assert(Columns <= max_int4_columns);
            for (size_t b = 0; b < Batch; ++b)
                sx[b].output = output + b * lstm_gates;
            sme2_w4(weights.data(), quantized, Batch, lstm_gates, Columns, weights.scales.data(), sx,
                    bias);
            return;
        }
#endif
#ifdef YOMOGI_I8MM
        alignas(16) uint8_t paired[(Batch + Batch % 2) * Columns];
        pair_inputs(quantized, Batch, Columns, paired);
        quantized = paired;
#endif
        for (size_t c = 0; c < lstm_gates; c += input_rows) {
            for (size_t b = 0; b < Batch; ++b)
                sx[b].output = output + b * lstm_gates + c;
            int4_dot<Batch, input_rows, false>(weights.data() + c * Columns / 2, quantized, Columns,
                                               weights.scales.data() + c, sx, bias + c);
        }
    }
};
} // namespace YOMOGI_BACKEND
