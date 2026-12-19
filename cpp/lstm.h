#pragma once
#include "bert/encoder.h"
#include "kernels/activation.h"
#include "model.h"

namespace YOMOGI_BACKEND {
template <bool WithBert>
std::vector<float> project(const Model &model, const Utf32 &text, const Dictionary &dict,
                           const Bert *bert) {
    const size_t n = text.size();
    // Reject overlong token sequences before allocating the LSTM workspaces.
    auto tokens = WithBert ? bert->tokenizer.tokenize(text) : Tokenized{};
    auto x = std::make_unique_for_overwrite<uint8_t[]>(n * lstm_width);
    if constexpr (WithBert) {
        constexpr size_t offset = 2 * lstm_embedding;
        static_assert(offset + bert_width == lstm_width);
        bert->write_features(tokens, x.get() + offset, lstm_width, model.input_scale);
    }
    auto y = std::make_unique_for_overwrite<uint8_t[]>(n * lstm_width);
    std::vector<int32_t> input_sum(n), state_sum(n * 2);
    auto gate = std::make_unique_for_overwrite<float[]>(n * lstm_gates);
    const size_t chars = size_t(dict.char_count) + 1;
    for (size_t t = 0; t < n; ++t) {
        U32 surface = dict.surfaces.longest(text, t);
        auto copy = [&](uint8_t *dst, size_t id) {
            std::memcpy(dst, model.inputs.data() + id * lstm_embedding, lstm_embedding);
        };
        if constexpr (WithBert) {
            // The two tables share a scale and each has its own row for misses.
            auto dst = x.get() + t * lstm_width;
            copy(dst, dict.char_id(text[t]));
            copy(dst + lstm_embedding, chars + surface);
        } else {
            size_t id = surface ? chars - 1 + surface : dict.char_id(text[t]);
            copy(x.get() + t * lstm_embedding, id);
            input_sum[t] = model.corrections[id];
        }
    }

    for (size_t layer = 0; layer < lstm_layers; ++layer) {
        if (layer) {
            x.swap(y);
            for (size_t t = 0; t < n; ++t)
                input_sum[t] = state_sum[2 * t] + state_sum[2 * t + 1];
        }
        for (size_t dir = 0; dir < 2; ++dir) {
            const size_t id = 2 * layer + dir;
            const auto &d = model.directions[id];
            if (layer)
                d.input.project<lstm_width>(x.get(), input_sum.data(), gate.get(), n, d.bias.data());
            else if constexpr (WithBert)
                model.first_input[dir].run_quantized(x.get(), n, gate.get(), d.bias.data());
            else
                d.input.project<lstm_embedding>(x.get(), input_sum.data(), gate.get(), n, d.bias.data());
            alignas(32) float cell[lstm_hidden]{};
            for (size_t step = 0; step < n; ++step) {
                const size_t t = dir ? n - 1 - step : step;
                auto g = gate.get() + t * lstm_gates;
                if (step) {
                    const size_t prev = (dir ? t + 1 : t - 1) * 2 + dir;
                    auto q = y.get() + prev * lstm_hidden;
                    d.recurrent.add_recurrent(q, state_sum[prev], g);
                }
                const size_t index = t * 2 + dir;
                state_sum[index] = lstm_step(g, cell, y.get() + index * lstm_hidden);
            }
        }
    }
    return model.projection.project(y.get(), state_sum.data(), n, model.projection_bias.data());
}
} // namespace YOMOGI_BACKEND
