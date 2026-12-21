#define YOMOGI_BACKEND test
#include "kernels/int4_lstm.h"
#include <cassert>
#include <random>

namespace test {
#if defined(YOMOGI_AVX2) && !defined(__wasm__)
const bool expand_recurrent = false;
#elif defined(YOMOGI_AVX512)
const bool prefetch_recurrent = false;
#endif
} // namespace test

int main() {
    using namespace test;
    constexpr U32 rows = 1024, cols = 256;
    std::vector<U32> words{rows, cols, 4};
    words.insert(words.end(), rows, std::bit_cast<U32>(1.f));
    std::mt19937 rng(42);
    std::vector<int8_t> weights(rows * cols);
    for (auto &w : weights)
        w = int(rng() % 15) - 7;
    for (size_t i = 0; i < weights.size(); i += 8) {
        U32 packed = 0;
        for (int j = 0; j < 8; ++j)
            packed |= U32(weights[i + j] + 8) << (4 * j);
        words.push_back(packed);
    }

    Reader in({reinterpret_cast<const uint8_t *>(words.data()), words.size() * sizeof(U32)});
    Reader input_weights = in;
    Int4LstmMatrix<true> matrix;
    matrix.load(in, cols, 1.f);
    in.end();

    // One active column adds the last weight of each row to the gate.
    uint8_t input[cols]{};
    input[cols - 1] = 1;
    float output[rows];
    std::fill_n(output, rows, 1.f);
    matrix.add_recurrent(input, -8, output);
    for (U32 r = 0; r < rows; ++r)
        assert(output[r] == 1 + weights[r * cols + cols - 1]);

    // Exercise the short and expanded paths, including an incomplete final batch.
    Int4LstmMatrix<false> projection;
    projection.load(input_weights, cols, 1.f);
    for (int length : {3, 13}) {
        std::vector<uint8_t> inputs(length * cols);
        std::vector<int32_t> correction(length);
        std::vector<float> projected(length * rows);
        for (size_t i = 0; i < inputs.size(); ++i) {
            int x = int(rng() % 255) - 127;
            inputs[i] = x;
            correction[i / cols] -= 8 * x;
        }
        projection.project<cols>(inputs.data(), correction.data(), projected.data(), length, output);
        for (int i = 0; i < length; ++i)
            for (U32 r = 0; r < rows; ++r) {
                int sum = 0;
                for (U32 j = 0; j < cols; ++j)
                    sum += int8_t(inputs[i * cols + j]) * weights[r * cols + j];
                assert(projected[i * rows + r] == output[r] + sum);
            }
    }
}
