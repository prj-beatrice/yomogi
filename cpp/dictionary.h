#pragma once
#include "trie.h"
#include <span>
#include <unordered_map>

namespace YOMOGI_BACKEND {
struct Entry {
    U32 read_id, pron_id;
    bool suppressed;
};
struct Dictionary {
    Normalizer normalize;
    std::unordered_map<U32, U32> non_bmp_chars;
    std::vector<U32> bmp_chars;
    std::string strings;
    std::vector<U32> offsets;
    std::string_view string_at(U32 id) const {
        return std::string_view(strings).substr(offsets[id], offsets[id + 1] - offsets[id]);
    }
    std::vector<Entry> entries;
    Trie words, surfaces;
    U32 char_count, surface_count;
    Dictionary(Reader in, std::span<const ExtraEntry> extra) : normalize(in), bmp_chars(65536, 0) {
        char_count = in.u32();
        for (U32 i = 0; i < char_count; ++i) {
            U32 c = in.u32(), id = in.u32();
            YMG_CHECK(id && id <= char_count);
            if (c < 65536) {
                YMG_CHECK(!bmp_chars[c]);
                bmp_chars[c] = id;
            } else {
                YMG_CHECK(non_bmp_chars.emplace(c, id).second);
            }
        }
        U32 string_count = in.varint();
        YMG_CHECK(extra.size() <= (UINT32_MAX - string_count) / 2);
        YMG_CHECK(string_count > 0 && string_count <= in.remaining() / 2);
        offsets.reserve(size_t(string_count) + 1 + 2 * extra.size());
        offsets.push_back(0);
        auto add_string = [&](const std::string &s) {
            U32 id = offsets.size() - 1;
            strings += s;
            YMG_CHECK(strings.size() <= UINT32_MAX);
            offsets.push_back(U32(strings.size()));
            return id;
        };
        std::string previous;
        for (U32 i = 0; i < string_count; ++i) {
            U32 prefix = in.varint(), suffix = in.varint();
            YMG_CHECK(prefix <= previous.size() && suffix <= in.remaining());
            previous.resize(size_t(prefix) + suffix);
            in.bytes(previous.data() + prefix, suffix);
            add_string(previous);
        }
        YMG_CHECK(string_at(0).empty());
        auto relative_id = [&](U32 base, U32 code) {
            int64_t id = base + (int64_t(code >> 1) ^ -int64_t(code & 1));
            YMG_CHECK(id >= 0 && id < string_count);
            return U32(id);
        };
        U32 count = in.varint();
        YMG_CHECK(count && count <= in.remaining() / 3 && extra.size() <= UINT32_MAX - count);
        entries.reserve(count + extra.size());
        entries.resize(count);
        Trie::Keys keys;
        keys.words.reserve(count + extra.size());
        U32 spelling = 0, reading = 0;
        for (U32 id = 0; id < count; ++id) {
            spelling = relative_id(spelling, in.varint());
            auto word = decode(string_at(spelling));
            if (id && !word.empty())
                keys.add(word, id);
        }
        for (auto &entry : entries) {
            reading = relative_id(reading, in.varint());
            entry.read_id = reading;
        }
        for (auto &entry : entries) {
            U32 code = in.varint();
            entry.suppressed = code == 1;
            if (code >= 2)
                entry.pron_id = relative_id(entry.read_id, code - 2);
        }
        surface_count = in.varint();
        YMG_CHECK(surface_count <= in.remaining());
        Trie::Keys surface_keys;
        surface_keys.words.reserve(surface_count);
        U32 surface = 0;
        for (U32 i = 0; i < surface_count; ++i) {
            surface = relative_id(surface, in.varint());
            auto word = decode(string_at(surface));
            YMG_CHECK(!word.empty());
            surface_keys.add(word, i + 1);
        }
        in.end();
        // Extra entries participate in decoding only. Leave the encoder's surface IDs intact.
        for (const auto &item : extra) {
            keys.add(normalize(item.surface), U32(entries.size()));
            entries.push_back({add_string(item.reading), add_string(item.pronunciation), false});
        }
        keep_readings();
        words.build(std::move(keys));
        surfaces.build(std::move(surface_keys));
    }
    // Trie keys own the spellings. Retain only readings and pronunciations.
    void keep_readings() {
        std::vector<U32> remap(offsets.size() - 1, UINT32_MAX);
        size_t bytes = 0, count = 0;
        for (const auto &entry : entries) {
            for (U32 id : {entry.read_id, entry.pron_id}) {
                if (remap[id] == UINT32_MAX) {
                    remap[id] = 0;
                    bytes += string_at(id).size();
                    ++count;
                }
            }
        }
        std::string text;
        text.reserve(bytes);
        std::vector<U32> starts;
        starts.reserve(count + 1);
        for (U32 id = 0; id < remap.size(); ++id) {
            if (remap[id] == UINT32_MAX)
                continue;
            remap[id] = U32(starts.size());
            starts.push_back(U32(text.size()));
            text += string_at(id);
        }
        starts.push_back(U32(text.size()));
        for (auto &entry : entries) {
            entry.read_id = remap[entry.read_id];
            entry.pron_id = remap[entry.pron_id];
        }
        strings = std::move(text);
        offsets = std::move(starts);
    }
    U32 char_id(U32 c) const {
        if (c < 65536)
            return bmp_chars[c];
        auto it = non_bmp_chars.find(c);
        return it == non_bmp_chars.end() ? 0 : it->second;
    }
};
} // namespace YOMOGI_BACKEND
