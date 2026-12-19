#define YOMOGI_BACKEND test
#include "bert/attention.h"
#include <cassert>

// Rotate only the second token by 90 degrees. Each query then has score 1
// for its own key and 0 for the other key and both boundary keys.
void check_rotary() {
    using namespace test;
    AttentionParameters p{};
    for (size_t h = 0; h < 6; ++h) {
        p.scale[0][h] = .5f;
        p.scale[1][h] = 2.f;
        p.scale[2][h] = .25f;
    }
    float qkv[2 * 1152]{}, y[2 * 384]{}, cos[4 * 32]{}, sin[4 * 32]{};
    for (int i = 0; i < 4; ++i)
        std::fill_n((i == 2 ? sin : cos) + i * 32, 32, 1.f);
    // The three scales round Q to (4, 2), K to (2, 4), V to (2, -4).
    qkv[0] = 4.1f;
    qkv[1152] = 1.9f;
    qkv[384] = 2.2f;
    qkv[1152 + 384] = 4.4f;
    qkv[768] = 2.1f;
    qkv[1152 + 768] = -4.1f;
    Int8Attention{}.run(qkv, cos, sin, y, 2, -1, p);
    const float e = std::exp(-1.f), w = std::round(255 * e) / 255;
    assert(std::abs(y[0] - (2 - 4 * w) / (1 + 3 * e)) < .002f);
    assert(std::abs(y[384] - (-4 + 2 * w) / (1 + 3 * e)) < .002f);
}

int main() {
    check_rotary();
    using namespace test;
    Int8Attention attention;
    AttentionParameters p{};
    for (auto &scales : p.scale)
        std::fill_n(scales, 6, 1.f);

    // A key of 8 in the first channel gives logit 1 with a unit query.
    // Opposite extremes exercise the unsigned softmax weights on signed-dot CPUs.
    for (size_t h = 0; h < 6; ++h) {
        p.boundary[0][0][64 * h] = 8;
        std::fill_n(p.boundary[0][1] + 64 * h, 64, 127.f);
        std::fill_n(p.boundary[1][1] + 64 * h, 64, -127.f);
    }
    for (size_t n : {17, 1, 6, 7, 8}) {
        std::vector<float> qkv(n * 1152), y(n * 384), cos((n + 2) * 32, 1), sin((n + 2) * 32);
        for (size_t i = 0; i < n; ++i)
            for (size_t h = 0; h < 6; ++h) {
                qkv[i * 1152 + 64 * h] = 1;
                for (size_t j = 0; j < 64; ++j)
                    qkv[i * 1152 + 768 + 64 * h + j] = j % 2 ? -127.f : 127.f;
            }
        for (int window : {-1, 0, 2}) {
            attention.run(qkv.data(), cos.data(), sin.data(), y.data(), n, window, p);
            for (size_t i = 0; i < n; ++i) {
                bool left = window < 0 || i + 1 <= size_t(window);
                bool right = window < 0 || n - i <= size_t(window);
                int count = window < 0
                                ? n
                                : 1 + std::min(i, size_t(window)) + std::min(n - i - 1, size_t(window));
                float e = left ? std::exp(-1.f) : 1.f;
                float denom = left + (count + right) * e;
                for (size_t j = 0; j < 384; ++j) {
                    int v = j % 2 ? -127 : 127;
                    float expected =
                        (left * 255 * 127 + std::round(255 * e) * (count * v - right * 127)) /
                        (255 * denom);
                    assert(std::abs(y[i * 384 + j] - expected) < 0.06f);
                }
            }
        }
    }
}
