#pragma once
#include "api.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace YOMOGI_BACKEND {
using U32 = uint32_t;

// Section views are borrowed only while constructing the model.
class Reader {
    Bytes rest;

  public:
    explicit Reader(Bytes input) : rest(input) {
        static_assert(std::endian::native == std::endian::little);
    }
    size_t remaining() const { return rest.size(); }
    void end() const { YMG_CHECK(rest.empty()); }
    Bytes take(size_t n) {
        YMG_CHECK(n <= remaining());
        auto part = rest.first(n);
        rest = rest.subspan(n);
        return part;
    }
    void bytes(void *target, size_t n) {
        if (n)
            std::memcpy(target, take(n).data(), n);
    }
    template <class T> T value() {
        static_assert(std::is_arithmetic_v<T>);
        T result;
        bytes(&result, sizeof(T));
        return result;
    }
    U32 u32() { return value<U32>(); }
    U32 varint() {
        U32 result = 0;
        for (U32 shift = 0;; shift += 7) {
            auto byte = value<uint8_t>();
            YMG_CHECK(shift < 28 || byte < 16);
            result |= U32(byte & 127) << shift;
            if (!(byte & 128))
                return result;
        }
    }
    std::string str() {
        auto raw = take(u32());
        return {reinterpret_cast<const char *>(raw.data()), raw.size()};
    }
    template <class T> std::vector<T> array(size_t n) {
        static_assert(std::is_arithmetic_v<T>);
        YMG_CHECK(n <= remaining() / sizeof(T));
        std::vector<T> result(n);
        bytes(result.data(), n * sizeof(T));
        return result;
    }
    template <class T> std::vector<T> array() { return array<T>(u32()); }
    template <class Read> auto list(Read read) {
        auto n = u32();
        YMG_CHECK(n <= remaining());
        std::vector<decltype(read())> items(n);
        for (auto &item : items)
            item = read();
        return items;
    }
    void shape(size_t rows, size_t cols, U32 bits) {
        YMG_CHECK(u32() == rows && u32() == cols && u32() == bits);
    }
    float scale() {
        auto s = value<float>();
        YMG_CHECK(std::isfinite(s) && s > 0);
        return s;
    }
};

// Finite IEEE binary16 values, including subnormals.
inline float half_to_float(uint16_t value) {
    U32 sign = U32(value & 0x8000) << 16;
    U32 exponent = (value >> 10) & 31, mantissa = value & 1023;
    YMG_CHECK(exponent != 31);
    if (!exponent)
        return std::copysign(std::ldexp(float(mantissa), -24), sign ? -1.0f : 1.0f);
    return std::bit_cast<float>(sign | ((exponent + 112) << 23) | (mantissa << 13));
}

inline std::vector<float> read_half(Reader &in, size_t count) {
    YMG_CHECK(count <= in.remaining() / sizeof(uint16_t));
    std::vector<float> values(count);
    for (auto &v : values)
        v = half_to_float(in.value<uint16_t>());
    return values;
}

inline std::vector<float> read_bias(Reader &in, size_t width) {
    in.shape(1, width, 16);
    return read_half(in, width);
}

// INT8 matrices use signed bytes and one scale per table.
struct Int8Table {
    float scale;
    Bytes codes;
    Int8Table(Reader &in, size_t rows, size_t width) {
        in.shape(rows, width, 8);
        scale = in.scale();
        codes = in.take(rows * width);
        YMG_CHECK(std::find(codes.begin(), codes.end(), 128) == codes.end());
    }
};

// Matrix payloads have the same layout in the LSTM and the encoder.
// The caller supplies the activation scale when packing for the current CPU.
struct Int4Table {
    std::vector<float> scales;
    Bytes codes;
    Int4Table(Reader &in, size_t rows, size_t cols) {
        in.shape(rows, cols, 4);
        scales = in.array<float>(rows);
        codes = in.take(rows * cols / 2);
    }
};
} // namespace YOMOGI_BACKEND
