#pragma once
#include "../trie.h"
#include <array>
#include <limits>

namespace YOMOGI_BACKEND {
struct Tokenized {
    struct Piece {
        size_t start, end;  // Character span.
        size_t first, last; // Token span, excluding special tokens.
    };
    std::vector<U32> ids;
    std::vector<Piece> pieces;
};

// Unigram tokenization without extra normalization or a dummy prefix.
// The input is already normalized; positions remain Unicode characters.
struct Tokenizer {
    Trie trie;
    std::vector<float> scores;
    std::array<U32, 256> bytes{};
    U32 max_tokens;
    double unknown_score;
    explicit Tokenizer(Reader &in) {
        U32 count = in.u32();
        max_tokens = in.u32();
        YMG_CHECK(max_tokens > 2 && count > 256 && count <= in.remaining() / 8);
        Trie::Keys keys;
        scores.resize(count);
        for (U32 id = 0; id < count; ++id) {
            auto word = in.str();
            keys.add(decode(word), id);
            scores[id] = in.value<float>();
            YMG_CHECK(std::isfinite(scores[id]));
            if (word.size() == 6 && word.starts_with("<0x") && word.back() == '>')
                bytes[std::stoul(word.substr(3, 2), nullptr, 16)] = id;
        }
        for (auto id : bytes)
            YMG_CHECK(id != 0);
        unknown_score = *std::min_element(scores.begin(), scores.end()) - 10.0;
        trie.build(std::move(keys));
        in.end();
    }
    Tokenized tokenize(const Utf32 &source) const {
        struct Node {
            double score = -std::numeric_limits<double>::infinity();
            size_t start = 0;
            U32 id = 0;
        };
        std::vector<Node> best(source.size() + 1);
        best[0].score = 0;
        for (size_t start = 0; start < source.size(); ++start) {
            bool single = false;
            auto consider = [&](U32 id, size_t end, double score) {
                double value = best[start].score + score;
                if (value > best[end].score)
                    best[end] = {value, start, id};
            };
            trie.for_each_candidate(source, start, [&](U32 id, size_t end) {
                consider(id, end, scores[id]);
                single |= end == start + 1;
            });
            if (!single)
                consider(0, start + 1, unknown_score);
        }
        Tokenized out;
        for (size_t end = source.size(); end;) {
            size_t start = best[end].start;
            // Merge consecutive unknown pieces before byte fallback. All the
            // resulting byte tokens cover the entire fused character span.
            if (best[end].id == 0)
                while (start && best[start].id == 0)
                    start = best[start].start;
            out.pieces.push_back({start, end, 0, 0});
            end = start;
        }
        std::reverse(out.pieces.begin(), out.pieces.end());
        for (auto &[start, end, first, last] : out.pieces) {
            first = out.ids.size();
            U32 id = best[end].id;
            if (id) {
                out.ids.push_back(id);
            } else {
                auto raw = encode(std::u32string_view(source).substr(start, end - start));
                for (unsigned char c : raw)
                    out.ids.push_back(bytes[c]);
            }
            last = out.ids.size();
        }
        if (out.ids.size() + 2 > max_tokens)
            throw std::invalid_argument("Input exceeds the ModernBERT token limit");
        return out;
    }
};
} // namespace YOMOGI_BACKEND
