#pragma once
#include "reader.h"
#include <string_view>
#include <unordered_map>
#include <utility>

namespace YOMOGI_BACKEND {
using Utf32 = std::u32string;

inline Utf32 decode(std::string_view text) {
    Utf32 out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        auto first = static_cast<unsigned char>(text[i++]);
        int extra = first < 0x80 ? 0 : first < 0xE0 ? 1 : first < 0xF0 ? 2 : 3;
        YMG_CHECK(first < 0x80 || (first >= 0xC2 && first <= 0xF4));
        U32 code = first & (extra ? (1u << (6 - extra)) - 1 : 0x7F);
        for (int j = 0; j < extra; ++j) {
            YMG_CHECK(i < text.size());
            auto next = static_cast<unsigned char>(text[i++]);
            YMG_CHECK((next & 0xC0) == 0x80);
            code = (code << 6) | (next & 0x3F);
        }
        YMG_CHECK(code <= 0x10FFFF && !(code >= 0xD800 && code <= 0xDFFF));
        YMG_CHECK(!extra || code >= (extra == 1 ? 0x80u : extra == 2 ? 0x800u : 0x10000u));
        out.push_back(code);
    }
    return out;
}

inline std::string encode(std::u32string_view text) {
    std::string out;
    out.reserve(text.size() * 3);
    for (U32 c : text) {
        if (c < 0x80)
            out += char(c);
        else if (c < 0x800) {
            out += char(0xC0 | (c >> 6));
            out += char(0x80 | (c & 63));
        } else if (c < 0x10000) {
            out += char(0xE0 | (c >> 12));
            out += char(0x80 | ((c >> 6) & 63));
            out += char(0x80 | (c & 63));
        } else {
            out += char(0xF0 | (c >> 18));
            out += char(0x80 | ((c >> 12) & 63));
            out += char(0x80 | ((c >> 6) & 63));
            out += char(0x80 | (c & 63));
        }
    }
    return out;
}

struct Normalizer {
    std::unordered_map<U32, Utf32> nfd;
    std::unordered_map<U32, U32> non_bmp_ccc;
    std::unordered_map<uint64_t, U32> compose;
    std::vector<Utf32> halfwidth;
    std::vector<uint8_t> bmp_ccc;
    std::vector<uint64_t> bmp_has_nfd, bmp_compose_second;
    explicit Normalizer(Reader &in)
        : bmp_ccc(65536, 0), bmp_has_nfd(1024, 0), bmp_compose_second(1024, 0) {
        U32 count = in.u32();
        for (U32 i = 0; i < count; ++i) {
            U32 code = in.u32(), length = in.u32();
            YMG_CHECK(length <= in.remaining() / sizeof(char32_t));
            Utf32 parts(length, U'\0');
            in.bytes(parts.data(), length * sizeof(char32_t));
            if (code < 65536)
                bmp_has_nfd[code >> 6] |= uint64_t(1) << (code & 63);
            nfd.emplace(code, std::move(parts));
        }
        count = in.u32();
        for (U32 i = 0; i < count; ++i) {
            U32 code = in.u32(), value = in.u32();
            YMG_CHECK(value <= 255);
            if (code < 65536)
                bmp_ccc[code] = uint8_t(value);
            else
                non_bmp_ccc.emplace(code, value);
        }
        count = in.u32();
        for (U32 i = 0; i < count; ++i) {
            U32 a = in.u32(), b = in.u32(), c = in.u32();
            if (b < 65536)
                bmp_compose_second[b >> 6] |= uint64_t(1) << (b & 63);
            compose.emplace((uint64_t(a) << 32) | b, c);
        }
        for (int i = 0; i < 63; ++i)
            halfwidth.push_back(decode(in.str()));
    }
    U32 combining(U32 c) const {
        if (c < 65536)
            return bmp_ccc[c];
        auto it = non_bmp_ccc.find(c);
        return it == non_bmp_ccc.end() ? 0 : it->second;
    }
    Utf32 operator()(const std::string &source) const {
        auto decoded = decode(source);
        Utf32 out;
        out.reserve(decoded.size());
        // Canonical ordering is stable within each run of combining marks.
        auto append = [&](U32 c) {
            out.push_back(c);
            if (U32 cc = combining(c))
                for (size_t i = out.size() - 1; i && combining(out[i - 1]) > cc; --i)
                    std::swap(out[i], out[i - 1]);
        };
        auto decompose = [&](U32 c) {
            if (c >= 65536 || (bmp_has_nfd[c >> 6] & (uint64_t(1) << (c & 63)))) {
                if (auto it = nfd.find(c); it != nfd.end()) {
                    for (U32 part : it->second)
                        append(part);
                    return;
                }
            }
            append(c);
        };
        for (U32 c : decoded) {
            if (c >= 0xFF61 && c <= 0xFF9F) {
                for (U32 part : halfwidth[c - 0xFF61])
                    decompose(part);
                continue;
            }
            if (c == 0x20)
                c = 0x3000;
            else if (c == 0x301C)
                c = 0xFF5E;
            else if (c >= 0x21 && c <= 0x7E)
                c += 0xFEE0;
            decompose(c);
        }
        // Composition can only shorten the result.
        size_t written = 0;
        size_t starter = 0;
        U32 last_cc = 0;
        for (U32 c : out) {
            U32 cc = combining(c);
            const bool maybe_compose =
                written && (c >= 65536 || (bmp_compose_second[c >> 6] & (uint64_t(1) << (c & 63))));
            auto it = maybe_compose ? compose.find((uint64_t(out[starter]) << 32) | c) : compose.end();
            if (it != compose.end() && (last_cc == 0 || last_cc < cc))
                out[starter] = it->second;
            else {
                if (!cc)
                    starter = written;
                out[written++] = c;
                last_cc = cc;
            }
        }
        out.resize(written);
        return out;
    }
};
} // namespace YOMOGI_BACKEND
