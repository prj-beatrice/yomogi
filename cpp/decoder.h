#pragma once
#include "model.h"
#include "numeric/reading.h"
#include <limits>
#include <span>
#include <tuple>

namespace YOMOGI_BACKEND {
// Adjust dictionary mass in log space. Rule scores keep their original scale.
inline double logadd(double a, double b) {
    if (a < b)
        std::swap(a, b);
    return std::isinf(a) && a < 0 ? b : a + std::log1p(std::exp(b - a));
}
inline void redistribute(const std::vector<Option> &options, std::vector<double> &scores,
                         const Dictionary &dict) {
    auto original = scores;
    for (size_t i = 0; i < options.size(); ++i) {
        U32 id = options[i].action;
        if (id >= dict.entries.size() || !dict.entries[id].suppressed)
            continue;
        auto reading = dict.string_at(dict.entries[id].read_id);
        double total = -std::numeric_limits<double>::infinity();
        std::vector<size_t> eligible;
        for (size_t j = 0; j < options.size(); ++j) {
            U32 other = options[j].action;
            if (other >= dict.entries.size() || dict.entries[other].suppressed)
                continue;
            auto r = dict.string_at(dict.entries[other].read_id);
            if (!r.empty() && (r.starts_with(reading) || reading.starts_with(r))) {
                eligible.push_back(j);
                total = logadd(total, original[j]);
            }
        }
        if (eligible.empty())
            continue;
        for (auto j : eligible)
            scores[j] = logadd(scores[j], original[i] + original[j] - total);
        scores[i] = -std::numeric_limits<double>::infinity();
    }
}
struct Scorer {
    const Model &model;
    const Dictionary &dict;
    const std::vector<float> &hidden;

    float rule_score(U32 action, size_t begin, size_t end, Scope scope) const {
        YMG_CHECK(begin < end && end * model.output_dim <= hidden.size());
        const float *first = hidden.data() + begin * model.output_dim;
        const float *last = hidden.data() + (end - 1) * model.output_dim;
        const float *a = model.rule_start.row(action), *b = model.rule_end.row(action);
        float score = 0;
        for (U32 j = 0; j < model.output_dim; ++j)
            score += a[j] * first[j] + b[j] * last[j];
        score += model.scope_bias.row(action)[U32(scope)];
        YMG_CHECK(std::isfinite(score));
        return score;
    }
    // Only decisions on the original text compete with other segmentations.
    size_t choose(const std::vector<Option> &options, size_t at, Scope scope,
                  std::span<double> suffix = {}) const {
        YMG_CHECK(!options.empty());
        if (options.size() == 1) {
            if (!suffix.empty())
                suffix[at] = suffix[options.front().end];
            return 0;
        }
        std::vector<double> scores;
        scores.reserve(options.size());
        bool suppressed = false;
        for (const auto &o : options) {
            if (o.action < dict.entries.size()) {
                YMG_CHECK(at < o.end && o.end * model.output_dim <= hidden.size());
                float s = model.output.score(o.action, hidden.data() + at * model.output_dim);
                YMG_CHECK(std::isfinite(s));
                scores.push_back(s);
                suppressed |= dict.entries[o.action].suppressed;
            } else
                scores.push_back(rule_score(o.action - dict.entries.size(), at, o.end, scope));
        }
        if (suppressed)
            redistribute(options, scores, dict);
        // Combine each local log probability with the best remaining path.
        // The log normalizer is common to all candidates at this position.
        double sum = 0;
        if (!suffix.empty()) {
            double peak = *std::max_element(scores.begin(), scores.end());
            for (size_t i = 0; i < scores.size(); ++i) {
                scores[i] -= peak;
                sum += std::exp(scores[i]);
                scores[i] += suffix[options[i].end];
            }
        }
        size_t best = 0;
        for (size_t i = 1; i < options.size(); ++i)
            if (std::tie(scores[i], options[i].end) > std::tie(scores[best], options[best].end))
                best = i;
        if (!suffix.empty())
            suffix[at] = scores[best] - std::log(sum);
        return best;
    }
    size_t variant(size_t at, U32 head, size_t count) const {
        YMG_CHECK(count && count <= Numeric::variant_count);
        if (count == 1)
            return 0;
        float scores[Numeric::variant_count];
        for (U32 i = 0; i < count; ++i)
            scores[i] = rule_score(head + i, at, at + 1, Scope::Reader);
        return std::max_element(scores, scores + count) - scores;
    }
};

// Each segment retains its original offsets. Only a fraction with a pending
// contraction changes the encoder context, regardless of the display string.
enum class Pending { None, Number, Grouped, Contraction };
struct Segment {
    size_t start, end, context_start;
    U32 action;
    Pending pending = Pending::None;
    std::string read;
    Utf32 replacement;
};
struct Decoder {
    const Numeric &rules;
    const Utf32 &text;
    const Scorer &score;
    const bool detailed;
    const U32 dict_size = score.dict.entries.size();
    NumberReader reader{rules};
    std::vector<bool> allowed;
    std::vector<Option> options;
    Utf32 context;

    std::vector<Option> best_path() {
        std::vector<double> suffix(text.size() + 1);
        std::vector<Option> path(text.size());
        for (size_t at = text.size(); at-- > 0;) {
            rules.candidates(options, text, at, text.size(), Scope::None, score.dict, allowed);
            if (options.empty())
                options.push_back({at + 1, 0}); // Unknown character.
            path[at] = std::move(options[score.choose(options, at, Scope::None, suffix)]);
        }
        return path;
    }

    std::vector<Segment> decode() {
        auto path = best_path();
        std::vector<Segment> segments;
        segments.reserve(text.size());
        size_t copied = 0;
        for (size_t at = 0; at < text.size();) {
            const auto &choice = path[at];
            // The text since the last expanded fraction is still copied verbatim.
            auto &s =
                segments.emplace_back(at, choice.end, context.size() + (at - copied), choice.action);
            prepare(s, choice);
            if (s.pending == Pending::Contraction) {
                context.append(text, copied, at - copied);
                context += s.replacement;
                copied = s.end;
            }
            at = s.end;
        }
        if (copied)
            context.append(text, copied);
        return segments;
    }

    void prepare(Segment &s, const Option &choice) {
        if (!choice.rule) {
            if (s.action >= dict_size)
                s.pending = Pending::Number;
            else if (s.action)
                s.read = score.dict.string_at(score.dict.entries[s.action].read_id);
            return;
        }
        switch (choice.rule->reading) {
        case Reading::Date:
        case Reading::Units:
            s.read = reader.fixed_reading(choice, text, detailed ? &s.replacement : nullptr);
            break;
        case Reading::Grouped:
        case Reading::Currency:
        case Reading::Fraction:
            s.replacement = rules.expand(choice, text, [&](Span span, Scope scope) {
                rules.candidates(options, text, span.start, span.end, scope, score.dict, allowed);
                // Grouping alone is deterministic. Keep all competing options for an expression.
                if (std::none_of(options.begin(), options.end(), is_expression))
                    return Option{};
                return std::move(options[score.choose(options, span.start, scope)]);
            });
            if (choice.rule->reading == Reading::Grouped) {
                s.pending = Pending::Grouped;
                break;
            }
            s.read = reader.quantity(s.replacement);
            if (choice.rule->reading == Reading::Fraction && can_contract(s.read))
                s.pending = Pending::Contraction;
            break;
        }
    }

    void finish(Segment &s) {
        const size_t begin = s.context_start;
        if (s.pending == Pending::Contraction) {
            if (score.variant(begin + s.replacement.size() - 1, Numeric::ending_head, 2))
                contract(s.read);
        } else if (s.pending == Pending::Grouped || s.pending == Pending::Number) {
            View digits = View(text).substr(s.start, s.end - s.start);
            U32 mode = s.action - dict_size;
            std::vector<size_t> positions;
            if (s.pending == Pending::Grouped) {
                for (size_t i = 0; i < digits.size(); ++i)
                    if (digits[i] != rules.grouping)
                        positions.push_back(begin + i);
                options.clear();
                rules.add_modes(options, s.replacement, begin + digits.size(), dict_size);
                digits = s.replacement;
                mode = options[score.choose(options, begin, Scope::Reader)].action - dict_size;
            }
            s.read = reader.number(digits, mode, [&](size_t i, U32 head, size_t n) {
                return score.variant(positions.empty() ? begin + i : positions.at(i), head, n);
            });
        }
    }

    Detail detail(Segment &s) const {
        Detail d{s.start, s.end, std::move(s.read)};
        if (s.action >= dict_size) {
            d.rule = rules.names.at(s.action - dict_size);
            d.pronunciation = number_pronunciation(d.read);
            if (!s.replacement.empty())
                d.replacement = encode(s.replacement);
        } else if (d.read.empty())
            d.pronunciation = "";
        else {
            auto pron = score.dict.string_at(score.dict.entries[s.action].pron_id);
            if (!pron.empty())
                d.pronunciation = pron;
        }
        return d;
    }
};

template <class Encoder>
Output predict(const std::string &source, const Model &model, const Dictionary &dict,
               const Numeric &numeric, bool detailed, Encoder &&project) {
    Output result;
    const auto text = dict.normalize(source);
    if (text.empty())
        return result;
    auto projected = project(text);
    Scorer score{model, dict, projected};
    Decoder decoder{numeric, text, score, detailed};
    auto segments = decoder.decode();
    if (!decoder.context.empty() && decoder.context != text)
        projected = project(decoder.context);
    if (detailed) {
        result.normalized = encode(text);
        result.segments.reserve(segments.size());
    }
    for (auto &s : segments) {
        decoder.finish(s);
        result.reading += s.read;
        if (detailed)
            result.segments.push_back(decoder.detail(s));
    }
    return result;
}
} // namespace YOMOGI_BACKEND
