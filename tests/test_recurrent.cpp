#define YOMOGI_BACKEND test
#include "kernels/int4_lstm.h"
#include <cassert>

namespace test {
#ifdef YOMOGI_AVX2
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
    for (U32 r = 0; r < rows; ++r)
        words.insert(words.end(), cols / 8, (r % 15 + 1) * 0x11111111u);

    Reader in({reinterpret_cast<const uint8_t *>(words.data()), words.size() * sizeof(U32)});
    Reader input_weights = in;
    Int4LstmMatrix<true> matrix;
    matrix.load(in, cols, 1.f);
    in.end();

    // One active column adds each row's signed weight (-7 through 7) to the gate.
    uint8_t input[3 * cols]{};
    input[cols - 1] = 1;
    float output[rows];
    std::fill_n(output, rows, 1.f);
    matrix.add_recurrent(input, -8, output);
    for (int r = 0; r < int(rows); ++r)
        assert(output[r] == 1 + (r % 15 - 7));

    // The input matrix uses a different layout on I8MM. Exercise an odd batch.
    Int4LstmMatrix<false> projection;
    projection.load(input_weights, cols, 1.f);
    input[cols + 8] = 2;
    input[3 * cols - 1] = 3;
    const int32_t correction[] = {-8, -16, -24};
    float projected[3 * rows]{};
    projection.project<cols>(input, correction, projected, 3, output);
    for (int i = 0; i < 3; ++i)
        for (int r = 0; r < int(rows); ++r)
            assert(projected[i * rows + r] == output[r] + (i + 1) * (r % 15 - 7));
}
