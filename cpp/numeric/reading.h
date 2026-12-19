#pragma once
#include "rules.h"

namespace YOMOGI_BACKEND {
inline bool can_contract(std::string_view read) {
    for (auto tail : {"イチ", "ロク", "ハチ", "ジュウ", "ヒャク", "ビャク", "ピャク"})
        if (read.ends_with(tail))
            return true;
    return false;
}
// All supported contractions replace the last kana with ッ.
inline void contract(std::string &read) {
    read.replace(read.size() - std::string_view("ッ").size(), std::string::npos, "ッ");
}
// Only the closed vocabulary produced by numeric rules is transformed.
// Dictionary entries always use their own pronunciation.
inline std::string number_pronunciation(std::string read) {
    for (auto [from, to] :
         std::initializer_list<std::pair<std::string_view, std::string_view>>{{"ジュウ", "ジュー"},
                                                                              {"キュウ", "キュー"},
                                                                              {"ビョウ", "ビョー"},
                                                                              {"チョウ", "チョー"},
                                                                              {"ショウ", "ショー"},
                                                                              {"ヨウカ", "ヨーカ"},
                                                                              {"トオカ", "トーカ"},
                                                                              {"ケイ", "ケー"},
                                                                              {"レイ", "レー"}}) {
        for (size_t pos = 0; (pos = read.find(from, pos)) != std::string::npos; pos += to.size())
            read.replace(pos, from.size(), to);
    }
    return read;
}

// A fixed reading and a model-selected reading use the same Japanese place
// values, including irregular hundreds/thousands and large-unit contractions.
struct NumberReader {
    const Numeric &r;

    void adjust_scale(std::string &read, const std::string &scale, bool whole_word) const {
        for (const auto &[unit, tail, ending] : r.scale_endings)
            if (scale == unit && (whole_word ? read == tail : read.ends_with(tail))) {
                read.replace(read.size() - tail.size(), tail.size(), ending);
                return;
            }
    }

    template <class Pick>
    std::string japanese_place(unsigned d, unsigned power, bool fixed, Pick pick) const {
        static constexpr const char *units[] = {"", "ジュウ", "ヒャク", "セン"};
        if (!r.irregular[d][power].empty())
            return r.irregular[d][power];
        if (power && d == 1)
            return units[power];
        if (fixed)
            return r.ja[d][0] + units[power];
        std::string word;
        if (d == 2)
            word = "ニ";
        else if (power && d == 4)
            word = pick(2) ? "シ" : "ヨン";
        else if (power && d == 9)
            word = "キュウ";
        else
            word = r.ja[d].at(pick(r.ja[d].size()));
        return word + units[power];
    }

    template <class Choose>
    std::string number(View digits, U32 mode, Choose choose, bool fixed = false) const {
        YMG_CHECK(!digits.empty() && mode < Numeric::mode_count);
        const bool japanese = mode < 2, place = mode % 2 == 0;
        const auto &scales = japanese ? r.ja_scales : r.en_scales;
        const unsigned width = japanese ? 4 : 3;
        const auto first = place ? digits.size() - integer(digits).size() : 0;
        YMG_CHECK(!place || digits.size() - first <= scales.size() * width);
        const size_t terminal = digits.size() - 1;
        const auto last = place ? digits.find_last_not_of(U'０') : terminal;
        std::string read;
        for (size_t i = first; i < digits.size(); ++i) {
            const unsigned d = digits[i] - U'０';
            YMG_CHECK(d < 10);
            const auto remaining = digits.size() - 1 - i, power = remaining % width,
                       group = remaining / width;
            auto pick = [&](size_t count) { return choose(i, Numeric::variant_head, count); };
            auto variant = [&](const auto &words) { return words.at(pick(words.size())); };
            std::string word;
            if (!place)
                word = variant(japanese ? r.ja[d] : r.en[d]);
            else if (i == first && !d)
                word = fixed ? r.ja[0][0] : (japanese && pick(2) ? "レイ" : "ゼロ");
            else if (japanese) {
                if (!d)
                    continue;
                word = japanese_place(d, power, fixed, pick);
            } else if (!power && i > first && digits[i - 1] == U'１') {
                word = r.teens[d];
                if ((d == 1 || d == 2 || d == 7) && pick(2))
                    word = d == 1 ? "イレヴン" : d == 2 ? "トゥエルヴ" : "セヴンティーン";
            } else if (!d || (power == 1 && d == 1))
                continue;
            else if (power == 1)
                word = d == 7 && pick(2) ? "セヴンティー" : r.tens[d];
            else {
                word = variant(r.en[d]);
                if (power == 2)
                    word += "ハンドレッド";
            }
            if (place && group && digits.substr(i + 1, power).find_first_not_of(U'０') == View::npos) {
                if (japanese)
                    adjust_scale(word, scales[group], true);
                word += scales[group];
            }
            if (japanese && !fixed && i == last && can_contract(word) &&
                choose(terminal, Numeric::ending_head, 2)) {
                if (word.ends_with("ジュウ") && choose(terminal, Numeric::variant_head, 2))
                    word.replace(word.size() - std::string_view("ジュウ").size(), std::string::npos,
                                 "ジッ");
                else
                    contract(word);
            }
            read += word;
        }
        YMG_CHECK(!read.empty());
        return read;
    }
    std::string cardinal(View digits) const {
        return number(
            digits, 0, [](size_t, U32, size_t) { return 0u; }, true);
    }
    std::string fixed_reading(const Option &option, View text, Utf32 *replacement) const {
        const auto &rule = *option.rule;
        auto value = [&](U32 id) { return slice(text, option.captures.at(id)); };
        std::string read;
        if (rule.reading == Reading::Units) {
            for (const auto &[id, counter] : rule.reading_parts) {
                if (!option.captures.at(id).present)
                    continue;
                auto digits = value(id);
                if (!counter) { // Fractional seconds keep leading zeros.
                    if (replacement)
                        *replacement += digits;
                    for (auto c : digits) {
                        YMG_CHECK(digit(c));
                        read += r.ja[c - U'０'][0];
                    }
                    continue;
                }
                const auto &profile = r.counters.at(counter - 1);
                auto word = cardinal(digits);
                profile.append_to(word);
                read += word;
                if (replacement) {
                    *replacement += integer(digits);
                    *replacement += profile.unit;
                }
            }
            return read;
        }
        const auto [year, month, day] = rule.date;
        auto date_part = [&](U32 id, char32_t suffix) {
            auto digits = value(id);
            if (replacement) {
                *replacement += integer(digits);
                *replacement += suffix;
            }
            return digits;
        };
        if (year && option.captures.at(year).present) {
            read = cardinal(date_part(year, U'年'));
            for (const auto &[tail, ending] : r.year_endings)
                if (read.ends_with(tail)) {
                    read.replace(read.size() - tail.size(), tail.size(), ending);
                    break;
                }
            read += "ネン";
        }
        read += r.months.at(value_of(date_part(month, U'月')) - 1);
        if (day)
            read += r.days.at(value_of(date_part(day, U'日')) - 1);
        return read;
    }
    std::string quantity(View text) const {
        std::string read;
        for (size_t at = 0; at < text.size();) {
            if (digit(text[at])) {
                size_t end = at + 1;
                while (end < text.size() && digit(text[end]))
                    ++end;
                auto word = cardinal(text.substr(at, end - at));
                at = end;
                if (at < text.size() && text[at] == U'．') {
                    r.counters[r.point_counter].append_to(word);
                    ++at;
                    YMG_CHECK(at < text.size() && digit(text[at]));
                    while (at < text.size() && digit(text[at]))
                        word += r.ja[text[at++] - U'０'][0];
                }
                read += word;
                continue;
            }
            auto item = std::find_if(r.fixed_literals.begin(), r.fixed_literals.end(),
                                     [&](const auto &c) { return text.substr(at).starts_with(c.unit); });
            YMG_CHECK(item != r.fixed_literals.end());
            if (item->unit == U"万" || item->unit == U"億" || item->unit == U"兆")
                adjust_scale(read, item->suffix, false);
            item->append_to(read);
            at += item->unit.size();
        }
        return read;
    }
};
} // namespace YOMOGI_BACKEND
