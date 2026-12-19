#pragma once
#include "dictionary.h"
#include "kernels/int4_lstm.h"
#include "kernels/int8.h"
#include "lstm_shape.h"
#include "numeric/scope.h"
#include <array>
#include <cmath>

namespace YOMOGI_BACKEND {
// Dictionary candidates are sparse. Keep the coefficients and bias together
// so scoring a token needs just one row.
struct OutputWeights {
    static constexpr U32 width = OutputRow::width;
    float scale;
    std::vector<OutputRow> weights;
    void load(Reader &in, size_t total, std::span<const ExtraEntry> extra) {
        const size_t rows = total - extra.size();
        Int8Table table(in, rows, width);
        scale = table.scale;
        auto biases = read_bias(in, rows);
        weights.resize(total);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(weights[r].q.data(), table.codes.data() + r * width, width);
            weights[r].bias = biases[r];
        }
        for (size_t i = 0; i < extra.size(); ++i)
            weights[rows + i] = extra[i].output;
    }
    float score(U32 id, const float *x) const {
        YMG_CHECK(id < weights.size());
        const auto &row = weights[id];
        FloatVec blocks[width / float_lanes];
        for (size_t i = 0; i < width; i += float_lanes) {
            float q[float_lanes];
            for (size_t j = 0; j < float_lanes; ++j)
                q[j] = row.q[i + j];
            blocks[i / float_lanes] = fp::mul(fp::load(q), fp::load(x + i));
        }
        return fp::sum32(blocks) * scale + row.bias;
    }
};

template <U32 Width> struct RuleTable {
    U32 rows;
    std::vector<float> values;
    void load(Reader &in) {
        rows = in.u32();
        YMG_CHECK(rows && in.u32() == Width && in.u32() == 16);
        values = read_half(in, size_t(rows) * Width);
    }
    const float *row(U32 id) const {
        YMG_CHECK(id < rows);
        return values.data() + size_t(id) * Width;
    }
};

struct Direction {
    Int4LstmMatrix<false> input;
    Int4LstmMatrix<true> recurrent;
    std::vector<float> bias;
};
struct Model {
    static constexpr U32 output_dim = OutputWeights::width;
    w8::Projection32 projection;
    std::vector<float> projection_bias;
    OutputWeights output;
    RuleTable<output_dim> rule_start, rule_end;
    RuleTable<U32(Scope::Count)> scope_bias;
    std::array<Direction, 2 * lstm_layers> directions;
    std::array<w8::FirstInput, 2> first_input;

    float input_scale;
    std::vector<uint8_t> inputs;
    std::vector<int32_t> corrections;

    Model(Reader in, bool with_bert, const Dictionary &dict, std::span<const ExtraEntry> extra) {
        YMG_CHECK(in.u32() == lstm_layers && in.u32() == lstm_hidden && in.u32() == lstm_embedding &&
                  in.u32() == output_dim);
        const size_t rows = size_t(dict.char_count) + 1 + dict.surface_count;
        Int8Table table(in, rows + with_bert, lstm_embedding);
        input_scale = table.scale;
        inputs.assign(table.codes.begin(), table.codes.end());
        if (with_bert) {
            if constexpr (w8::unsigned_lhs)
                for (auto &code : inputs)
                    code ^= 128;
        } else {
            corrections.resize(rows);
            for (size_t r = 0; r < rows; ++r) {
                int sum = 0;
                for (size_t j = 0; j < lstm_embedding; ++j)
                    sum += int8_t(inputs[r * lstm_embedding + j]);
                corrections[r] = -8 * sum;
            }
        }
        for (size_t i = 0; i < directions.size(); ++i) {
            auto &d = directions[i];
            if (with_bert && i < 2) {
                Int8Table gates(in, lstm_gates, lstm_width);
                first_input[i].pack(gates.codes, input_scale * gates.scale);
            } else {
                d.input.load(in, i < 2 ? lstm_embedding : lstm_width, i < 2 ? input_scale : 1.f / 127);
            }
            d.recurrent.load(in, lstm_hidden, 1.f / 127);
            d.bias = read_bias(in, lstm_gates);
        }
        Int8Table proj(in, output_dim, lstm_width);
        projection.pack(proj.codes, proj.scale * (1.f / 127));
        projection_bias = read_bias(in, output_dim);
        output.load(in, dict.entries.size(), extra);
        rule_start.load(in);
        rule_end.load(in);
        scope_bias.load(in);
        YMG_CHECK(rule_start.rows == rule_end.rows && scope_bias.rows == rule_start.rows);
        in.end();
    }
};
} // namespace YOMOGI_BACKEND
