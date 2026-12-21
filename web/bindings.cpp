#include "../cpp/api.h"
#include "../cpp/reader.h"
#include <emscripten/bind.h>
#include <string_view>

using emscripten::val;

static std::unique_ptr<Engine> engine;

static void load(val bytes) {
    // Copy directly into Wasm memory, avoiding Embind's intermediate std::string.
    const auto size = bytes["byteLength"].as<size_t>();
    auto data = std::make_unique_for_overwrite<uint8_t[]>(size);
    val(emscripten::typed_memory_view(size, data.get())).call<void>("set", bytes);
    avx2::Reader in(Bytes(data.get(), size));
    auto header = in.take(8);
    std::string_view magic(reinterpret_cast<const char *>(header.data()), header.size());
    YMG_CHECK(magic == "YOMOGI01" || magic == "YOMOGI02");
    std::vector<Bytes> parts(magic == "YOMOGI01" ? 3 : 5);
    for (auto &part : parts) {
        auto length = in.value<uint64_t>();
        YMG_CHECK(length <= in.remaining());
        part = in.take(length);
    }
    in.end();
    engine = avx2::create(parts, {});
}

static val analyze(const std::string &text) {
    YMG_CHECK(engine);
    const auto result = engine->read(text, true);
    auto out = val::object(), segments = val::array();
    out.set("reading", result.reading);
    out.set("normalized", result.normalized);
    for (const auto &s : result.segments) {
        auto row = val::object();
        row.set("start", s.start);
        row.set("end", s.end);
        row.set("reading", s.read);
        if (s.pronunciation)
            row.set("pronunciation", *s.pronunciation);
        segments.call<void>("push", row);
    }
    out.set("segments", segments);
    return out;
}

EMSCRIPTEN_BINDINGS(yomogi) {
    emscripten::function("load", &load);
    emscripten::function("analyze", &analyze);
}
