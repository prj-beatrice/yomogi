#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// A failed model invariant must never abort the embedding Python process.
#define YMG_CHECK(condition)                                                                            \
    do {                                                                                                \
        if (!(condition))                                                                               \
            throw std::runtime_error("Yomogi: " #condition);                                            \
    } while (false)

using Bytes = std::span<const uint8_t>;
using Package = std::span<const Bytes>;

struct OutputRow {
    static constexpr uint32_t width = 32;
    std::array<int8_t, width> q;
    float bias;
};
struct ExtraEntry {
    std::string surface, reading, pronunciation;
    OutputRow output;
};

struct Detail {
    size_t start, end;
    std::string read;
    std::optional<std::string> pronunciation, replacement, rule;
};
struct Output {
    std::string reading, normalized;
    std::vector<Detail> segments;
};
struct Engine {
    virtual ~Engine() = default;
    virtual std::string normalize(const std::string &) const = 0;
    virtual Output read(const std::string &, bool detailed) const = 0;
};
using Factory = std::unique_ptr<Engine>(Package, std::span<const ExtraEntry>);
Factory *select_backend();

namespace avx2 {
Factory create;
}
namespace avxvnni {
Factory create;
}
namespace avx512 {
Factory create;
}
namespace neon {
Factory create;
}
namespace dotprod {
Factory create;
}
namespace i8mm {
Factory create;
}
