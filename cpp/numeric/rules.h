#pragma once
#include "../dictionary.h"
#include "patterns.h"
#include "scope.h"
#include <algorithm>
#include <array>

namespace YOMOGI_BACKEND {
using View = std::u32string_view;
inline View slice(View text, Span s) { return text.substr(s.start, s.end - s.start); }
inline bool digit(char32_t c) { return c >= U'０' && c <= U'９'; }
inline View integer(View digits) {
    YMG_CHECK(!digits.empty() && std::all_of(digits.begin(), digits.end(), digit));
    while (digits.size() > 1 && digits.front() == U'０')
        digits.remove_prefix(1);
    return digits;
}
inline unsigned value_of(View digits) {
    unsigned n = 0;
    for (auto c : digits) {
        YMG_CHECK(digit(c));
        n = std::min(100000u, n * 10 + unsigned(c - U'０')); // Only compare to small limits.
    }
    return n;
}

enum class Reading : U32 { Date = 1, Units, Currency, Fraction, Grouped };
// Rules may end at any valid prefix, at the whole expression, or after
// each complete group in a grouped integer.
enum class Extent : U32 { Prefix, Expression, GroupedInteger };
struct Child {
    U32 capture;
    Scope scope;
};
struct Check {
    enum Kind : U32 { Nonzero, Under60, Less };
    Kind test;
    U32 a, b;
};
struct DateFields {
    U32 year, month, day;
};
struct Replacement {
    U32 capture = 0;
    Scope scope = Scope::None;
    Utf32 literal;
    std::vector<std::pair<Utf32, Utf32>> map;
};
struct Structure {
    U32 action, types;
    Reading reading;
    Extent extent;
    const CompiledRule *pattern;
    std::vector<Child> children;
    std::vector<Check> checks;
    DateFields date{};
    std::vector<Replacement> replacement;
    std::vector<std::pair<U32, U32>> reading_parts;
};

// All options at one decision share their starting offset and scope.
// An action indexes the dictionary followed by the model's numeric heads.
struct Option {
    size_t end;
    U32 action;
    const Structure *rule = nullptr;
    std::vector<Span> captures;
};
inline bool is_expression(const Option &o) { return o.rule && o.rule->extent == Extent::Expression; }
struct FixedCounter {
    Utf32 unit;
    std::string suffix;
    std::vector<std::pair<std::string, std::string>> endings;

    void append_to(std::string &base) const {
        for (const auto &[tail, replacement] : endings)
            if (!base.empty() && base.ends_with(tail)) {
                base.replace(base.size() - tail.size(), tail.size(), replacement);
                return;
            }
        base += suffix;
    }
};

struct Numeric {
    static constexpr U32 mode_count = 4, variant_count = 3;
    static constexpr U32 variant_head = mode_count;
    static constexpr U32 ending_head = variant_head + variant_count;

    static constexpr std::string_view heads[] = {
        "ja_cardinal",       "ja_digits",         "en_cardinal", "en_digits",      "reading_variant_0",
        "reading_variant_1", "reading_variant_2", "keep_ending", "contract_ending"};
    static_assert(heads[variant_head] == "reading_variant_0" && heads[ending_head] == "keep_ending");

    std::vector<std::string> names, ja[10], en[10], ja_scales, en_scales, teens, tens;
    std::vector<U32> zero_padded_ids;
    std::vector<std::string> months, days;
    std::vector<std::pair<std::string, std::string>> year_endings;
    std::vector<FixedCounter> counters, fixed_literals;
    U32 point_counter = 0;
    std::string irregular[10][4];
    std::vector<std::array<std::string, 3>> scale_endings;
    const CompiledRule *atomic = nullptr;
    std::vector<Structure> structures;
    char32_t grouping = 0;

    void load(Reader in) {
        auto strings = [&] { return in.list([&] { return in.str(); }); };
        auto ending = [&] { return std::pair{in.str(), in.str()}; };
        names = strings();
        YMG_CHECK(names.size() > std::size(heads) && names.back() == "defer" &&
                  std::equal(std::begin(heads), std::end(heads), names.begin()));
        zero_padded_ids = in.array<U32>();
        months = strings();
        days = strings();
        YMG_CHECK(months.size() == 12 && days.size() == 31);
        year_endings = in.list(ending);
        auto counter = [&] {
            FixedCounter c{decode(in.str()), in.str(), {}};
            YMG_CHECK(!c.unit.empty());
            return c;
        };
        counters = in.list([&] {
            auto c = counter();
            c.endings = in.list(ending);
            return c;
        });
        fixed_literals = in.list([&] {
            auto literal = counter();
            for (const auto &c : counters)
                if (c.unit == literal.unit && c.suffix == literal.suffix)
                    return c;
            return literal;
        });
        point_counter = in.u32();
        YMG_CHECK(point_counter < counters.size());
        for (auto &words : ja)
            words = strings();
        for (auto &words : en)
            words = strings();
        ja_scales = strings();
        en_scales = strings();
        teens = strings();
        tens = strings();
        YMG_CHECK(teens.size() == 10 && tens.size() == 10);
        U32 count = in.u32();
        for (U32 i = 0; i < count; ++i) {
            U32 d = in.u32(), p = in.u32();
            YMG_CHECK(d < 10 && p < 4);
            irregular[d][p] = in.str();
        }

        scale_endings = in.list([&] { return std::array{in.str(), in.str(), in.str()}; });
        atomic = find_pattern(decode(in.str()));
        YMG_CHECK(!atomic->count);
        structures = in.list([&] { return read_structure(in); });
        in.end();
        YMG_CHECK(grouping);
    }

    Structure read_structure(Reader &in) {
        Structure r{};
        r.action = in.u32();
        r.types = in.u32();
        r.reading = Reading(in.u32());
        YMG_CHECK(r.reading >= Reading::Date && r.reading <= Reading::Grouped);
        r.extent = Extent(in.u32());
        YMG_CHECK(r.extent <= Extent::GroupedInteger);
        YMG_CHECK(r.action >= std::size(heads) && r.action < names.size() - 1);
        r.pattern = find_pattern(decode(in.str()));
        YMG_CHECK(r.pattern->full && r.pattern->count == in.u32());
        r.children = in.list([&] {
            Child child{in.u32(), Scope(in.u32())};
            YMG_CHECK(child.capture && child.capture <= r.pattern->count &&
                      (child.scope == Scope::Expression || child.scope == Scope::Number));
            return child;
        });
        if (r.reading == Reading::Date) {
            r.date = {in.u32(), in.u32(), in.u32()};
            YMG_CHECK(r.date.month && r.date.month <= r.pattern->count &&
                      r.date.year <= r.pattern->count && r.date.day <= r.pattern->count);
        }
        r.checks = in.list([&] {
            Check c{Check::Kind(in.u32()), in.u32(), in.u32()};
            YMG_CHECK(c.test <= Check::Less && c.a && c.a <= r.pattern->count &&
                      c.b <= r.pattern->count && (c.test == Check::Less) == bool(c.b));
            return c;
        });
        r.replacement = in.list([&] {
            Replacement p;
            const U32 kind = in.u32();
            YMG_CHECK(kind <= 2);
            if (!kind)
                p.literal = decode(in.str());
            else {
                p.capture = in.u32();
                YMG_CHECK(p.capture && p.capture <= r.pattern->count);
                if (kind == 1) {
                    auto child = std::find_if(r.children.begin(), r.children.end(),
                                              [&](Child c) { return c.capture == p.capture; });
                    YMG_CHECK(child != r.children.end());
                    p.scope = child->scope;
                }
                auto remove = decode(in.str());
                if (r.extent == Extent::GroupedInteger) {
                    YMG_CHECK(remove.size() == 1 && (!grouping || grouping == remove.front()));
                    grouping = remove.front();
                } else
                    YMG_CHECK(remove.empty());
                p.map = in.list([&] { return std::pair{decode(in.str()), decode(in.str())}; });
            }
            return p;
        });
        if (r.extent == Extent::GroupedInteger)
            YMG_CHECK(r.pattern->count == 1 && r.replacement.size() == 1 &&
                      r.replacement.front().capture == 1);
        if (r.reading == Reading::Date || r.reading == Reading::Units)
            YMG_CHECK(r.children.empty() && r.replacement.empty());
        r.reading_parts = in.list([&] {
            U32 capture = in.u32(), counter = in.u32();
            YMG_CHECK(capture && capture <= r.pattern->count && counter <= counters.size());
            return std::pair{capture, counter};
        });
        return r;
    }

    Utf32 expand(const Option &chosen, View text, const auto &choose_child) const {
        Utf32 out;
        for (const auto &part : chosen.rule->replacement) {
            if (!part.capture) {
                out += part.literal;
                continue;
            }
            const auto &span = chosen.captures.at(part.capture);
            if (!span.present)
                continue;
            auto value = slice(text, span);
            if (part.scope != Scope::None) {
                auto inner = choose_child(span, part.scope);
                if (is_expression(inner)) {
                    YMG_CHECK(inner.end == span.end);
                    YMG_CHECK(span.start > chosen.captures[0].start || span.end < chosen.end);
                    out += expand(inner, text, choose_child);
                    continue;
                }
            }
            if (!part.map.empty()) {
                auto item = std::find_if(part.map.begin(), part.map.end(),
                                         [&](const auto &kv) { return kv.first == value; });
                YMG_CHECK(item != part.map.end());
                value = item->second;
            }
            out += value;
        }
        // Only grouped integers admit a separator within a matched quantity.
        std::erase(out, grouping);
        return out;
    }

    void add_modes(std::vector<Option> &out, View digits, size_t end, U32 offset) const {
        YMG_CHECK(digits.size() > 1);
        size_t n = integer(digits).size();
        if (n <= ja_scales.size() * 4)
            out.push_back({end, offset});
        out.push_back({end, offset + 1});
        if (n <= en_scales.size() * 3)
            out.push_back({end, offset + 2});
        out.push_back({end, offset + 3});
    }
    std::vector<bool> boundaries(View text) const {
        std::vector<bool> allowed(text.size() + 1, true);
        for (size_t at = 0; at < text.size();) {
            const size_t n = atomic->longest_prefix(text.data() + at, text.data() + text.size());
            if (n > 1)
                std::fill(allowed.begin() + at + 1, allowed.begin() + at + n, false);
            at += n ? n : 1;
        }
        return allowed;
    }
    // Check the integer part of each quantity, ignoring grouping and decimal places.
    bool fits_quantity(View s) const {
        for (size_t i = 0; i < s.size();) {
            if (!digit(s[i])) {
                ++i;
                continue;
            }
            size_t width = 0;
            while (i < s.size() && (digit(s[i]) || s[i] == grouping)) {
                if (digit(s[i]) && (width || s[i] != U'０'))
                    ++width;
                ++i;
            }
            if (width > ja_scales.size() * 4)
                return false;
            if (i < s.size() && s[i] == U'．') {
                ++i;
                while (i < s.size() && digit(s[i]))
                    ++i;
            }
        }
        return true;
    }
    bool valid(const Structure &rule, View text, const std::vector<Span> &g) const {
        auto value = [&](U32 id) { return slice(text, g.at(id)); };
        for (const auto &[capture, counter] : rule.reading_parts)
            if (counter && g.at(capture).present &&
                integer(value(capture)).size() > ja_scales.size() * 4)
                return false;
        if (rule.reading == Reading::Currency || rule.reading == Reading::Fraction)
            for (auto child : rule.children)
                if (!fits_quantity(value(child.capture)))
                    return false;
        for (const auto &c : rule.checks) {
            if (c.test == Check::Nonzero) {
                if (g.at(c.a).present && value(c.a).find_first_of(U"１２３４５６７８９") == View::npos)
                    return false;
            } else if (c.test == Check::Under60) {
                if (g.at(c.a).present && value_of(value(c.a)) >= 60)
                    return false;
            } else {
                YMG_CHECK(g.at(c.a).present && g.at(c.b).present);
                auto a = integer(value(c.a)), b = integer(value(c.b));
                if (!(a.size() < b.size() || (a.size() == b.size() && a < b)))
                    return false;
            }
        }
        if (rule.date.month) {
            const auto [year, month, day] = rule.date;
            unsigned y = year && g.at(year).present ? value_of(value(year)) : 2000;
            unsigned m = value_of(value(month)), d = day ? value_of(value(day)) : 1;
            constexpr unsigned days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
            bool leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
            if (m < 1 || m > 12 || d < 1 || d > days[m - 1] + (m == 2 && leap))
                return false;
        }
        return true;
    }
    void dictionary_candidates(std::vector<Option> &out, const Utf32 &points, size_t at,
                               const Dictionary &dict) const {
        const size_t first = out.size();
        dict.words.for_each_candidate(points, at, [&](U32 id, size_t end) { out.push_back({end, id}); });
        if (points[at] != U'０' || (at > 0 && digit(points[at - 1])))
            return;
        size_t canonical = at;
        while (canonical < points.size() && points[canonical] == U'０')
            ++canonical;
        if (canonical == points.size())
            return;
        const size_t ordinary_end = out.size();
        dict.words.for_each_candidate(points, canonical, [&](U32 id, size_t end) {
            if (std::find(zero_padded_ids.begin(), zero_padded_ids.end(), id) != zero_padded_ids.end())
                out.push_back({end, id});
        });
        if (out.size() != ordinary_end)
            std::sort(out.begin() + first, out.end(), [](const Option &a, const Option &b) {
                return a.end != b.end ? a.end < b.end : a.action < b.action;
            });
    }
    void numeric_candidates(std::vector<Option> &out, const Utf32 &text, size_t at, size_t end,
                            Scope scope, U32 dictionary_size, std::vector<bool> &allowed) const {
        const bool nested = scope != Scope::None;
        const U32 type = 1u << U32(nested ? scope : Scope::Text);
        size_t digit_end = at;
        while (digit_end < end && digit(text[digit_end]))
            ++digit_end;
        size_t limit = digit_end;
        std::vector<std::pair<const Structure *, size_t>> active;
        for (const auto &r : structures) {
            if (!(r.types & type) || (nested && r.extent == Extent::Prefix))
                continue;
            if (size_t length = r.pattern->longest_prefix(text.data() + at, text.data() + end)) {
                active.emplace_back(&r, at + length);
                limit = std::max(limit, at + length);
            }
        }
        // For equal scores and lengths, keep rule order, then modes, then dictionary IDs.
        for (size_t stop = limit; stop > at; --stop) {
            if (stop < text.size() && digit(text[stop - 1]) && digit(text[stop]))
                continue;
            const size_t first = out.size();
            for (auto [rule, rule_end] : active) {
                if (stop > rule_end)
                    continue;
                const auto &r = *rule;
                std::vector<Span> captures;
                if (r.extent == Extent::GroupedInteger) {
                    // The matched integer and its only capture cover the same span.
                    // Each complete group after the first separator is a valid end.
                    if (stop <= digit_end || (stop != rule_end && text[stop] != grouping))
                        continue;
                    captures.assign(2, Span{at, stop, true});
                } else {
                    if (r.extent == Extent::Expression && stop != rule_end)
                        continue;
                    if (!r.pattern->full(text.data() + at, text.data() + stop, at, captures))
                        continue;
                }
                if (!r.children.empty() && allowed.empty())
                    allowed = boundaries(text);
                if (!std::all_of(r.children.begin(), r.children.end(), [&](const auto &child) {
                        const auto &span = captures.at(child.capture);
                        return !span.present || (allowed[span.start] && allowed[span.end]);
                    }))
                    continue;
                if (!valid(r, text, captures))
                    continue;
                YMG_CHECK(std::none_of(out.begin() + first, out.end(), [&](const Option &o) {
                    return o.action == dictionary_size + r.action;
                }));

                out.push_back({stop, dictionary_size + r.action, rule, std::move(captures)});
            }
            if (!nested && stop > at + 1 && stop == digit_end)
                add_modes(out, View(text).substr(at, stop - at), stop, dictionary_size);
        }
    }
    void candidates(std::vector<Option> &out, const Utf32 &text, size_t at, size_t end, Scope scope,
                    const Dictionary &dict, std::vector<bool> &allowed) const {
        out.clear();
        const U32 dictionary_size = dict.entries.size();
        const bool numeric_start = digit(text[at]) || View(U"¥￥＄€").find(text[at]) != View::npos;
        if (numeric_start && !(at && digit(text[at - 1]) && digit(text[at])))
            numeric_candidates(out, text, at, end, scope, dictionary_size, allowed);
        if (scope != Scope::None) {
            size_t stop = at + 1;
            if (digit(text[at]))
                while (stop < end && digit(text[stop]))
                    ++stop;
            out.push_back({stop, dictionary_size + U32(names.size() - 1)});
        } else {
            dictionary_candidates(out, text, at, dict);
        }
    }
};
} // namespace YOMOGI_BACKEND
