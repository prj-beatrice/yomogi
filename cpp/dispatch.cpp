#include "api.h"
#ifdef YOMOGI_ARM_DISPATCH
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#elif defined(YOMOGI_X86)
#include <cpuid.h>

struct CpuId {
    unsigned eax, ebx, ecx, edx;
};
static CpuId cpuid(unsigned leaf, unsigned subleaf = 0) {
    CpuId r;
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
}
static const auto vendor = cpuid(0);
static const auto cpu = cpuid(1);

// An expanded 1024 x 256 recurrent matrix alone fills a 256 KiB L2 cache.
// Use the legacy CPUID L2 size as a hint. Zero means unknown.
namespace avx2 {
extern const bool expand_recurrent = [] {
    unsigned l2_kib = cpuid(0x80000000).eax >= 0x80000006 ? cpuid(0x80000006).ecx >> 16 : 0;
    return l2_kib == 0 || l2_kib > 256;
}();
} // namespace avx2

namespace avx512 {
// Older compilers lack __builtin_cpu_is("znver5"). Family 1Ah also includes Zen 6.
constexpr bool is_zen5_signature(unsigned eax) {
    const unsigned family = ((eax >> 8) & 0xf) + ((eax >> 20) & 0xff);
    const unsigned model = ((eax >> 12) & 0xf0) | ((eax >> 4) & 0xf);
    return family == 0x1a &&
           (model <= 0x4f || (model >= 0x60 && model <= 0x77) || (model >= 0xd0 && model <= 0xd7));
}

// CPUID vendor string "AuthenticAMD" (EBX, EDX, ECX).
extern const bool prefetch_recurrent = vendor.ebx == 0x68747541 && vendor.edx == 0x69746e65 &&
                                       vendor.ecx == 0x444d4163 && is_zen5_signature(cpu.eax);
} // namespace avx512

static unsigned xstate() {
    unsigned lo, hi;
    asm volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return lo;
}
#endif

// This translation unit must be compiled for the platform baseline.
Factory *select_backend() {
#ifdef YOMOGI_X86
    constexpr auto required = (1u << 27) | (1u << 28) | (1u << 12); // OSXSAVE, AVX, FMA
    const auto state = (cpu.ecx & required) == required ? xstate() : 0;
    const auto features = vendor.eax >= 7 ? cpuid(7) : CpuId{};
    if ((state & 6) != 6 || !(features.ebx & (1u << 5)))
        throw std::runtime_error("Yomogi requires AVX2 and FMA on x86-64");
    constexpr auto avx512_features = (1u << 16) | (1u << 30) | (1u << 31); // F, BW, VL
    if ((state & 0xe6) == 0xe6 && (features.ebx & avx512_features) == avx512_features &&
        (features.ecx & (1u << 11)))
        return avx512::create;
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4)))
        return avxvnni::create;
    return avx2::create;
#elif defined(YOMOGI_ARM_DISPATCH)
#ifdef _WIN32
    // Older Windows SDKs may not name PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE.
    const bool dot = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE);
    const bool matrix = IsProcessorFeaturePresent(66);
#else
    const bool dot = getauxval(AT_HWCAP) & HWCAP_ASIMDDP;
    // Linux arm64 HWCAP2_I8MM. Older manylinux headers omit the name.
    const bool matrix = getauxval(AT_HWCAP2) & (1UL << 13);
#endif
    if (!dot)
        return neon::create;
    return matrix ? i8mm::create : dotprod::create;
#else
    return neon::create;
#endif
}
