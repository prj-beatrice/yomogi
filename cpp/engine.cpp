// The linker can merge identical standard-library instantiations from different
// backends. Keep them at the common ISA, even when compiling the VNNI kernels.
#include "dictionary.h"
#include <array>
#include <cmath>
#ifndef YOMOGI_NEON
#include <immintrin.h>
#endif

#if defined(YOMOGI_AVX512)
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx512vnni,avx512vl"))), apply_to = function)
#else
#pragma GCC target("avx512vnni,avx512vl")
#endif
#elif defined(YOMOGI_AVXVNNI)
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avxvnni"))), apply_to = function)
#else
#pragma GCC target("avxvnni")
#endif
#endif

#include "decoder.h"
#include "lstm.h"

namespace YOMOGI_BACKEND {
class Runtime final : public Engine {
    Dictionary dict;
    Model model;
    Numeric numeric;
    std::unique_ptr<Bert> bert;

  public:
    Runtime(Package package, std::span<const ExtraEntry> extra)
        : dict(Reader(package[0]), extra), model(Reader(package[1]), package.size() == 5, dict, extra) {
        numeric.load(Reader(package[2]));
        YMG_CHECK(numeric.names.size() == model.rule_start.rows);
        if (package.size() == 5)
            bert = std::make_unique<Bert>(Reader(package[3]), Reader(package[4]));
    }
    std::string normalize(const std::string &text) const override {
        return encode(dict.normalize(text));
    }
    Output read(const std::string &text, bool detailed) const override {
        return predict(text, model, dict, numeric, detailed, [&](const Utf32 &context) {
            if (!bert)
                return project<false>(model, context, dict, nullptr);
            return project<true>(model, context, dict, bert.get());
        });
    }
};
std::unique_ptr<Engine> create(Package p, std::span<const ExtraEntry> extra) {
    return std::make_unique<Runtime>(p, extra);
}
} // namespace YOMOGI_BACKEND

#if defined(__clang__) && (defined(YOMOGI_AVXVNNI) || defined(YOMOGI_AVX512))
#pragma clang attribute pop
#endif
