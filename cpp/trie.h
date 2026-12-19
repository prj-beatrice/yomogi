#pragma once
#include "text.h"
#include <algorithm>

namespace YOMOGI_BACKEND {
struct Trie {
    // Offsets stay valid as the shared buffer grows.
    struct Keys {
        struct Word {
            U32 begin, end, id;
        };
        Utf32 text;
        std::vector<Word> words;
        void add(std::u32string_view word, U32 id) {
            U32 begin = U32(text.size());
            text += word;
            YMG_CHECK(text.size() <= UINT32_MAX);
            words.push_back({begin, U32(text.size()), id});
        }
    };
    struct Node {
        U32 edge_begin, id_begin;
    };
    std::vector<Node> nodes;
    std::vector<U32> edges, all_ids, root_bmp;

    // Lexicographic order makes each prefix a contiguous range. Visit those ranges
    // breadth first so edge i leads to node i+1, without building per-node maps.
    void build(Keys keys) {
        auto &words = keys.words;
        YMG_CHECK(nodes.empty() && words.size() <= UINT32_MAX);
        auto word = [&](const Keys::Word &w) {
            return std::u32string_view(keys.text).substr(w.begin, w.end - w.begin);
        };
        auto less = [&](const auto &a, const auto &b) {
            int cmp = word(a).compare(word(b));
            return cmp < 0 || (cmp == 0 && a.id < b.id);
        };
        if (!std::is_sorted(words.begin(), words.end(), less))
            std::sort(words.begin(), words.end(), less);
        root_bmp.assign(65536, 0);
        all_ids.reserve(words.size());
        std::vector<std::pair<U32, U32>> ranges{{0, U32(words.size())}};
        for (size_t node = 0; node < ranges.size(); ++node) {
            nodes.push_back({U32(edges.size()), U32(all_ids.size())});
            auto [i, end] = ranges[node];
            while (i < end && words[i].begin == words[i].end)
                all_ids.push_back(words[i++].id);
            while (i < end) {
                U32 first = i;
                U32 c = keys.text[words[i].begin];
                do {
                    ++words[i].begin;
                    ++i;
                } while (i < end && keys.text[words[i].begin] == c);
                ranges.emplace_back(first, i);
                edges.push_back(c);
                if (!node && c < 65536)
                    root_bmp[c] = edges.size();
            }
        }
        nodes.push_back({U32(edges.size()), U32(all_ids.size())});
    }
    U32 step(U32 node, U32 c) const {
        if (node == 0 && c < 65536)
            return root_bmp[c];
        U32 lo = nodes[node].edge_begin, hi = nodes[node + 1].edge_begin;
        if (hi - lo <= 8) {
            for (U32 i = lo; i < hi; ++i)
                if (edges[i] == c)
                    return i + 1;
            return 0;
        }
        while (lo < hi) {
            U32 mid = lo + (hi - lo) / 2;
            if (edges[mid] < c)
                lo = mid + 1;
            else
                hi = mid;
        }
        return (lo < nodes[node + 1].edge_begin && edges[lo] == c) ? lo + 1 : 0;
    }
    template <class Fn> void for_each_candidate(const Utf32 &text, size_t start, Fn &&fn) const {
        YMG_CHECK(!nodes.empty());
        U32 node = 0;
        for (size_t i = start; i < text.size(); ++i) {
            node = step(node, text[i]);
            if (!node)
                break;
            for (U32 k = nodes[node].id_begin; k < nodes[node + 1].id_begin; ++k)
                fn(all_ids[k], i + 1);
        }
    }
    U32 longest(const Utf32 &text, size_t start) const {
        U32 id = 0;
        for_each_candidate(text, start, [&](U32 candidate, size_t) { id = candidate; });
        return id;
    }
};
} // namespace YOMOGI_BACKEND
