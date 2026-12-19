#define YOMOGI_BACKEND test
#include "numeric/rules.h"
#include <cassert>

using namespace test;

// Check the prefix shortcut against exhaustive matching, including partial groups.
void check_longest_prefixes() {
    for (const auto &pattern : numeric_patterns()) {
        if (!pattern.full)
            continue;
        bool covered = false;
        std::vector<Span> captures;
        for (View sample : {U"１，２３４，５６７．８９億／２，５００．２５",
                            U"￥１，２３４万５，６７８／２，０００　Ｋ", U"２０２６／１２／０９",
                            U"１２：００：５６．７８", U"２　１／３", U"１／２円"}) {
            const auto *start = sample.data();
            size_t longest = 0;
            for (size_t n = 1; n <= sample.size(); ++n) {
                const auto *end = start + n;
                if (pattern.full(start, end, 0, captures))
                    longest = n;
                assert(pattern.longest_prefix(start, end) == longest);
            }
            covered |= longest != 0;
        }
        assert(covered);
    }
}

int main() {
    Numeric rules;
    for (const auto &p : numeric_patterns())
        if (!p.full) {
            assert(!rules.atomic);
            rules.atomic = &p;
        }
    assert(rules.atomic);
    check_longest_prefixes();
    // An inner match may start or end next to a slash, but not inside a decimal.
    assert((rules.boundaries(U"１２．３４／５６") ==
            std::vector<bool>{true, false, false, false, false, true, true, false, true}));
    assert((rules.boundaries(U"１．") == std::vector<bool>{true, true, true}));
    rules.grouping = U'，';
    // Match the shipped patterns by example. Only the replacement templates are needed here.
    auto add = [&](Reading reading, Extent extent, View sample, std::vector<Replacement> parts) {
        auto &rule = rules.structures.emplace_back();
        rule.action = rules.structures.size() - 1;
        rule.types = (1u << U32(Scope::Text)) | (1u << U32(Scope::Expression));
        if (extent == Extent::GroupedInteger)
            rule.types |= 1u << U32(Scope::Number);
        rule.reading = reading;
        rule.extent = extent;
        rule.replacement = std::move(parts);
        std::vector<Span> captures;
        for (const auto &p : numeric_patterns())
            if (p.full && p.full(sample.data(), sample.data() + sample.size(), 0, captures)) {
                assert(!rule.pattern);
                rule.pattern = &p;
            }
        assert(rule.pattern);
    };
    using enum Reading;
    add(Grouped, Extent::GroupedInteger, U"１，２３４", {{1}});
    add(Fraction, Extent::Expression, U"１，２３４／２，５００",
        {{2, Scope::Number}, {0, Scope::None, U"分の"}, {1, Scope::Number}});
    add(Fraction, Extent::Prefix, U"２　１／３",
        {{1}, {0, Scope::None, U"と"}, {3}, {0, Scope::None, U"分の"}, {2}});
    add(Currency, Extent::Prefix, U"￥１，２３４／２",
        {{2, Scope::Expression}, {0, Scope::None, U"円"}});

    auto candidates = [&](const Utf32 &text, size_t at, size_t end, Scope scope) {
        assert(at < end && end <= text.size());
        std::vector<Option> options;
        std::vector<bool> allowed;
        rules.numeric_candidates(options, text, at, end, scope, 0, allowed);
        return options;
    };
    auto defer = [](Span, Scope) { return Option{}; };
    using Matches = std::vector<std::pair<size_t, Utf32>>;
    auto check = [&](const Utf32 &text, const Matches &expected, Scope scope = Scope::None,
                     size_t at = 0, size_t end = View::npos) {
        Matches actual;
        for (const auto &o : candidates(text, at, end == View::npos ? text.size() : end, scope))
            if (o.rule)
                actual.emplace_back(o.end, rules.expand(o, text, defer));
        assert(actual == expected);
    };
    check(U"１，２３４，５６７円", {{9, U"１２３４５６７"}, {5, U"１２３４"}});
    check(U"１，２３４，５６７８", {{5, U"１２３４"}});
    check(U"１，２３４５", {});
    check(U"１，２３", {});
    check(U"１，２３４／２，５００", {{11, U"２５００分の１２３４"}, {5, U"１２３４"}});
    check(U"１，２３４／２，５００", {{5, U"１２３４"}}, Scope::Number);
    check(U"２　１／３", {{5, U"２と３分の１"}});
    check(U"２　１／３", {}, Scope::Expression);
    check(U"１／２円", {{3, U"２分の１"}});
    check(U"１／２．５", {{5, U"２．５分の１"}});
    check(U"￥１，２３４，５６７", {{6, U"１２３４"}}, Scope::Expression, 1, 6);

    const Utf32 amount = U"￥１，２３４，５６７／２";
    check(amount, {{12, U"２分の１２３４５６７"}, {10, U"１２３４５６７"}, {6, U"１２３４"}},
          Scope::Expression, 1);
    auto currency = candidates(amount, 0, amount.size(), Scope::None).at(0);
    assert(currency.rule && currency.rule->reading == Currency && currency.end == amount.size());
    auto choose = [&](Span span, Scope scope) {
        auto inner = candidates(amount, span.start, span.end, scope);
        return inner.empty() ? Option{} : inner.front();
    };
    assert(rules.expand(currency, amount, choose) == U"２分の１２３４５６７円");
    assert(rules.expand(currency, amount, defer) == U"１２３４５６７／２円");
}
