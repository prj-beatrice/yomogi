#pragma once
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>
struct Span {
    size_t start = 0, end = 0;
    bool present = false;
};
struct CompiledRule {
    std::u32string_view pattern;
    size_t count;
    bool (*full)(const char32_t *, const char32_t *, size_t, std::vector<Span> &);
    size_t (*longest_prefix)(const char32_t *, const char32_t *);
};
std::span<const CompiledRule> numeric_patterns();
inline const CompiledRule *find_pattern(std::u32string_view pattern) {
    for (const auto &entry : numeric_patterns())
        if (entry.pattern == pattern)
            return &entry;
    throw std::runtime_error("This numeric pattern requires a different version of yomogi");
}
