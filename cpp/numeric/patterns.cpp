#include "patterns.h"
#include <ctre.hpp>
template <ctll::fixed_string Pattern, size_t Count>
bool ctre_full(const char32_t *begin, const char32_t *end, size_t at, std::vector<Span> &captures) {
    auto result = ctre::match<Pattern>(begin, end);
    static_assert(decltype(result)::count() == Count + 1);
    if (!result)
        return false;
    captures.resize(Count + 1);
    [&]<size_t... I>(std::index_sequence<I...>) {
        (
            [&] {
                const auto group = result.template get<I>();
                captures[I] = group ? Span{at + size_t(group.begin() - begin),
                                           at + size_t(group.end() - begin), true}
                                    : Span{};
            }(),
            ...);
    }(std::make_index_sequence<Count + 1>{});
    return true;
}
// A shorter candidate can match even if the full input fails a boundary or lookahead.
constexpr bool depends_on_end(std::u32string_view pattern) {
    for (auto marker : {U"$", U"\\b", U"\\B", U"(?=", U"(?!"})
        if (pattern.find(marker) != std::u32string_view::npos)
            return true;
    return false;
}
// Greedy repeats and longer alternatives first give the longest prefix.
// End-sensitive patterns must be matched against each candidate end.
template <ctll::fixed_string Pattern> size_t ctre_prefix(const char32_t *begin, const char32_t *end) {
    if constexpr (depends_on_end(Pattern)) {
        for (; end > begin; --end)
            if (ctre::match<Pattern>(begin, end))
                return end - begin;
        return 0;
    }
    auto result = ctre::starts_with<Pattern>(begin, end);
    return result ? result.size() : 0;
}

#include "patterns.inc"
std::span<const CompiledRule> numeric_patterns() { return compiled_rules; }
