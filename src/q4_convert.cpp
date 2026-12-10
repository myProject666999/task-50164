/*
 * q4_convert.cpp — IEEE-754 binary32 <-> binary16 conversions and CPU tiers.
 *
 * f32_to_f16 is a bit-exact round-to-nearest/ties-to-even conversion used for
 * every half-precision unpack result.  Special values (NaN, infinity, signed
 * zero and subnormals) follow the IEEE-754 rules.
 */
#include "q4_internal.h"

#include <string.h>

namespace q4 {

/* Forced CPU tier override (-1 = auto-detect). */
static int g_forced = -1;

uint16_t f32_to_f16(uint32_t bits) {
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {                       /* NaN / infinity */
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        /* NaN: keep it a NaN (quiet) with the top payload bits. */
        uint16_t h = (uint16_t)(sign | 0x7C00u | (mant >> 13));
        if ((h & 0x03FFu) == 0) h |= 0x0200u;
        return h;
    }

    if (exp >= 143u) return (uint16_t)(sign | 0x7C00u);  /* overflow -> inf */

    int uexp = (int)exp - 112;               /* half biased exponent */

    if (uexp <= 0) {                         /* half subnormal or zero */
        if (uexp < -10) return sign;         /* underflow -> signed zero */
        const uint32_t m = mant | 0x00800000u;   /* 24-bit significand */
        const int shift = 14 - uexp;             /* 14 .. 23 */
        const uint32_t a = 1u << (shift - 1);
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        if (rem > a || (rem == a && (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }

    /* half normal: uexp in 1..30 */
    uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const uint32_t a = 1u << 12;
    if (rem > a || (rem == a && (q & 1u))) ++q;
    q += (uint32_t)uexp << 10;
    if (q >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);  /* rounded to inf */
    return (uint16_t)(sign | q);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0x1Fu) {
        out = sign | 0x7F800000u | (mant << 13);   /* inf / NaN */
    } else if (exp != 0) {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (mant == 0) {
        out = sign;                                 /* signed zero */
    } else {                                        /* subnormal */
        int e = -14;
        while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
        mant &= 0x03FFu;
        out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof f);
    return f;
}

int cpu_tier() {
    int f = __atomic_load_n(&g_forced, __ATOMIC_RELAXED);
    if (f >= 0) return f;
    static int cached = -1;
    int t = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (t >= 0) return t;
    __builtin_cpu_init();
    t = TIER_SCALAR;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c"))
        t = TIER_AVX2;
    __atomic_store_n(&cached, t, __ATOMIC_RELAXED);
    return t;
}

void cpu_tier_force(int tier) {
    __atomic_store_n(&g_forced, tier, __ATOMIC_RELAXED);
}

} // namespace q4
