#pragma once
#include "../kernels/int4_linear.h"
#include "attention.h"
#include "tokenizer.h"
#include <memory>

namespace YOMOGI_BACKEND {
// One input workspace per call, reused for all linear layers.
struct LinearInput {
    static_assert(bert_inner <= max_int4_columns);
    size_t rows;
    std::unique_ptr<uint8_t[]> q;
    std::unique_ptr<Int4GroupInput[]> sx;
#ifdef YOMOGI_I8MM
    std::unique_ptr<uint8_t[]> paired;
#endif

    explicit LinearInput(size_t rows)
        : rows(rows), q(std::make_unique_for_overwrite<uint8_t[]>(rows * bert_inner)),
          sx(std::make_unique_for_overwrite<Int4GroupInput[]>(rows)) {
#ifdef YOMOGI_I8MM
        paired = std::make_unique_for_overwrite<uint8_t[]>((rows + rows % 2) * bert_inner);
#endif
    }
    template <bool Gelu = false> void linear(const Int4Linear &p, const float *input, float *out) {
        for (size_t r = 0; r < rows; ++r, input += p.k * (1 + Gelu)) {
            int sum = quantize_rows<true>(
                [&](size_t j) {
                    auto a = fp::load(input + j);
                    if constexpr (Gelu)
                        return gated_gelu(a, fp::load(input + j + p.k));
                    return a;
                },
                p.k, q.get() + r * p.k, p.activation_scale);
            sx[r] = {-8 * sum, out + r * p.n};
        }
#ifdef YOMOGI_I8MM
        pair_inputs(q.get(), rows, p.k, paired.get());
        p.multiply(paired.get(), sx.get(), rows);
#else
        p.multiply(q.get(), sx.get(), rows);
#endif
    }
};

struct BertEncoder {
    struct Layer {
        int window;
        AttentionParameters attention;
        Int4Linear qkv, output, up, down;
    };
    std::vector<int8_t> embedding;
    float embedding_scale;
    std::vector<LayerNorm> norms;
    std::vector<Layer> layers;
    std::array<std::vector<float>, 2> frequencies;

    BertEncoder(Reader &in, size_t vocab) {
        auto count = in.u32();
        YMG_CHECK(count == bert_layers && in.u32() == bert_inner);
        Int8Table tokens(in, bert_width, vocab);
        embedding_scale = tokens.scale;
        embedding.resize(tokens.codes.size());
        // Restore the channel-major table in cache-sized tiles.
        for (size_t i = 0; i < vocab; i += 256)
            for (size_t c = 0; c < bert_width; c += 16)
                for (size_t j = i; j < std::min(i + 256, vocab); ++j)
                    for (size_t k = c; k < c + 16; ++k)
                        embedding[j * bert_width + k] = int8_t(tokens.codes[k * vocab + j]);
        for (size_t i = 0; i < 2 * count + 1; ++i)
            norms.emplace_back(in);
        for (auto &f : frequencies) {
            f = in.array<float>();
            YMG_CHECK(f.size() == rotary_pairs);
        }
        layers.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto window = in.value<int32_t>();
            YMG_CHECK(window >= -1);
            AttentionParameters attention;
            for (auto &scales : attention.scale)
                for (float &s : scales)
                    s = in.scale();
            in.bytes(attention.boundary, sizeof(attention.boundary));
            layers.push_back({window,
                              attention,
                              {in, qkv_width, bert_width},
                              {in, bert_width, bert_width},
                              {in, 2 * bert_inner, bert_width},
                              {in, bert_width, bert_inner}});
        }
        in.end();
    }
    std::vector<float> forward(std::span<const U32> ids) const {
        YMG_CHECK(!ids.empty());
        const size_t n = ids.size(), size = n * bert_width;
        std::vector<float> x(size);
        auto norm = std::make_unique_for_overwrite<float[]>(size);
        // QKV and gated FFN are never live together.
        auto wide = std::make_unique_for_overwrite<float[]>(n * 2 * bert_inner);
        static_assert(2 * bert_inner >= qkv_width);
        LinearInput input(n);
        Int8Attention attention;
        for (size_t t = 0; t < n; t++) {
            size_t id = ids[t];
            YMG_CHECK(id < embedding.size() / bert_width);
            for (size_t j = 0; j < bert_width; j++)
                x[t * bert_width + j] = float(embedding[id * bert_width + j]) * embedding_scale;
        }
        norms[0].run(x.data(), x.data(), n);
        std::array<std::vector<float>, 2> cosine, sine;
        for (size_t kind = 0; kind < 2; ++kind) {
            cosine[kind].resize((n + 2) * rotary_pairs);
            sine[kind].resize((n + 2) * rotary_pairs);
            for (size_t t = 0; t < n + 2; ++t)
                for (size_t j = 0; j < rotary_pairs; ++j) {
                    float angle = float(t) * frequencies[kind][j];
                    cosine[kind][t * rotary_pairs + j] = float(std::cos(double(angle)));
                    sine[kind][t * rotary_pairs + j] = float(std::sin(double(angle)));
                }
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto &layer = layers[i];
            if (i)
                norms[2 * i].run(x.data(), norm.get(), n);
            input.linear(layer.qkv, i ? norm.get() : x.data(), wide.get());
            size_t kind = layer.window < 0 ? 0 : 1;
            attention.run(wide.get(), cosine[kind].data(), sine[kind].data(), norm.get(), n,
                          layer.window, layer.attention);
            input.linear(layer.output, norm.get(), wide.get());
            for (size_t j = 0; j < size; ++j)
                x[j] += wide[j];
            norms[2 * i + 1].run(x.data(), norm.get(), n);
            input.linear(layer.up, norm.get(), wide.get());
            input.linear<true>(layer.down, wide.get(), norm.get());
            for (size_t j = 0; j < size; ++j)
                x[j] += norm[j];
        }
        norms.back().run(x.data(), x.data(), n);
        return x;
    }
};

struct Bert {
    Tokenizer tokenizer;
    BertEncoder encoder;
    Bert(Reader tokens, Reader weights) : tokenizer(tokens), encoder(weights, tokenizer.scores.size()) {}
    void write_features(const Tokenized &tokens, uint8_t *dst, size_t stride, float scale) const {
        auto hidden = encoder.forward(tokens.ids);
        for (const auto &[start, end, first, last] : tokens.pieces) {
            // Average a run of unknown byte tokens before quantizing the shared feature.
            auto *feature = hidden.data() + first * bert_width;
            if (last > first + 1) {
                for (size_t t = first + 1; t < last; ++t)
                    for (size_t j = 0; j < bert_width; ++j)
                        feature[j] += hidden[t * bert_width + j];
                for (size_t j = 0; j < bert_width; ++j)
                    feature[j] /= last - first;
            }
            auto *bytes = dst + start * stride;
            quantize_input<false>(feature, bert_width, bytes, scale);
            for (size_t c = start + 1; c < end; ++c)
                std::memcpy(dst + c * stride, bytes, bert_width);
        }
    }
};
} // namespace YOMOGI_BACKEND
