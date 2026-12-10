// Exhaustive bit-level rounding tests for Q4 unpack -> binary16.
//
// Compares the library's f32_to_f16 (via unpack) against an independent
// exact-rational oracle implemented here with integer arithmetic, so no
// second floating-point rounding can influence the result.  Covers:
//   * every half scale bit pattern in a representative set,
//   * every weight -8..7,
//   * products that land exactly between two halves (ties),
//   * subnormal results and the subnormal/normal boundary,
//   * overflow to infinity (including the tie at the max-finite boundary).
#include "../include/q4pack.h"
#include "../src/q4_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_fail = 0, g_checks = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            printf("FAIL %d: ", __LINE__);                                   \
            printf(__VA_ARGS__);                                             \
            printf("\n");                                                    \
            if (++g_fail > 20) exit(1);                                      \
        }                                                                    \
    } while (0)

// ---- exact rational rounding to binary16 --------------------------------

struct Frac {
    // value = sign * m * 2^e ; m >= 0 integer, e integer
    int sign;
    uint64_t m;
    int e;
};

// Exact product of half-interpreted-as-exact-value(sc bits) * q.
static Frac mul_half_int(uint16_t sc, int q) {
    Frac f;
    f.sign = (sc >> 15) ? -1 : 1;
    if (q < 0) f.sign = -f.sign;
    int exp = (sc >> 10) & 0x1F;
    uint64_t mant = sc & 0x3FF;
    uint64_t v;
    int e;
    if (exp == 0) {
        v = mant;
        e = -24;                       // mant * 2^-24
    } else {
        v = 1024 + mant;
        e = exp - 25;                  // (1024+mant) * 2^(exp-25)
    }
    f.m = v * (uint64_t)(q < 0 ? -q : q);
    f.e = e;
    if (f.m == 0) f.sign = (f.sign < 0) ? -1 : 1;
    return f;
}

// Round Frac to nearest binary16, ties to even.  Exact integer arithmetic:
// the value is m * 2^e with m > 0.
static uint16_t round_frac(Frac f) {
    uint16_t signb = f.sign < 0 ? 0x8000 : 0x0000;
    if (f.m == 0) return signb;               // zero keeps product sign
    int top = 63 - __builtin_clzll(f.m);
    int exp2 = top + f.e;                     // 2^exp2 <= value < 2^(exp2+1)
    if (exp2 > 15) return signb | 0x7C00;     // certainly overflows

    // Quantum of the result: 2^(exp2-10) for normals, 2^-24 for subnormals.
    int prec_exp = (exp2 >= -14) ? (exp2 - 10) : -24;
    int shift = f.e - prec_exp;               // value / quantum == m*2^shift
    uint64_t N, rem, half;
    if (shift >= 0) {
        N = f.m << shift;
        rem = 0;
        half = 0;
    } else {
        int s = -shift;
        N = (s >= 63) ? 0 : (f.m >> s);
        rem = (s >= 63) ? f.m : (f.m & ((UINT64_C(1) << s) - 1));
        half = (s >= 64) ? UINT64_MAX : (UINT64_C(1) << (s - 1));
        if (s >= 64) { rem = 0; half = 0; }   // value < quantum, N=0, round 0
    }
    if (rem > half || (half != 0 && rem == half && (N & 1))) ++N;

    // Encode N * 2^prec_exp.
    if (prec_exp == -24 && N < 1024) return (uint16_t)(signb | N);
    if (prec_exp == -24 && N == 1024) return (uint16_t)(signb | 0x0400);
    // Normal: N in [1024, 2047]; rounding may have reached 2048.
    if (N >= 2048) {
        N >>= 1;
        exp2 += 1;
        if (exp2 > 15) return signb | 0x7C00;
    }
    int half_exp = exp2 + 15;                 // value = N*2^(exp2-10)
    uint16_t mant = (uint16_t)(N - 1024);
    return (uint16_t)(signb | (half_exp << 10) | mant);
}

// ---- direct call into the library's conversion ---------------------------

static uint16_t lib_half_from_scale_and_q(uint16_t sc, int q) {
    float s = q4::f16_to_f32(sc);
    float prod = s * (float)q;
    uint32_t b;
    memcpy(&b, &prod, 4);
    return q4::f32_to_f16(b);
}

static void test_products() {
    // representative scales: all exponent values with a few mantissas,
    // plus explicit subnormals.
    std::vector<uint16_t> scales;
    for (int e = 0; e <= 30; ++e)
        for (int m : {0, 1, 511, 1023}) {
            uint16_t s = (uint16_t)((e << 10) | m);
            scales.push_back(s);
        }
    for (int m = 1; m < 1024; m += 37) scales.push_back((uint16_t)m);
    scales.push_back(0x0000);
    scales.push_back(0x8000);

    for (uint16_t sc : scales) {
        for (int sign = 0; sign < 2; ++sign) {
            uint16_t s = (uint16_t)(sc | (sign ? 0x8000 : 0));
            for (int q = -8; q <= 7; ++q) {
                if (q == 0) {
                    // zero product keeps the scale's sign, q's sign is
                    // irrelevant per IEEE (0 * x keeps XOR of signs).
                    uint16_t want = (s & 0x8000);
                    uint16_t got = lib_half_from_scale_and_q(s, q);
                    CHECK(got == want, "q=0 sc=%04x got %04x want %04x", s, got,
                          want);
                    continue;
                }
                Frac f = mul_half_int(s, q);
                uint16_t want = round_frac(f);
                uint16_t got = lib_half_from_scale_and_q(s, q);
                CHECK(got == want, "sc=%04x q=%d got %04x want %04x", s, q,
                      got, want);
            }
        }
    }
    printf("scale x weight products (%zu scales): %s\n", scales.size(),
           g_fail ? "FAIL" : "PASS");
}

static void test_ties_and_edges() {
    // Products that land exactly halfway between two halves:
    //   scale 1.0, weight odd -> no tie.  Use scale with a low bit such that
    //   2^-11 or 2^-25 relative offsets appear.  Exhaustively probe two
    //   scales whose products are exactly representable ties.
    // 1.0 + 2^-10 (0x3C01) * 1 = tie between 1.0 and 1.0009765625? no.
    // Instead: scale = 1.0 and weight = 1 gives exact; ties arise from
    // scales halfway between half values.  Construct scale bits directly:
    // half 0x3C01 = 1 + 2^-10 exactly representable; *1 no tie.
    // Ties need the exact product to be at k+0.5 ulp.  Since weights are
    // integers and scales are halves, a tie occurs when the least kept bit
    // pattern is 1 in the low bit of a 24-bit significand.  We test known
    // constructions:
    //   2^-14 * 1 -> smallest normal
    //   2^-14 * 3/2 variants come from scale 0x0401 (=1.5*2^-14) * q.
    // The rational oracle already covers all of these; add explicit checks.
    struct Case { uint16_t sc; int q; uint16_t want; };
    const Case cases[] = {
        {0x3C00, 1, 0x3C00},   // 1
        {0x3400, 1, 0x3400},   // 0.25
        {0x0400, 1, 0x0400},   // smallest normal
        {0x0400, -1, 0x8400},
        {0x0401, 1, 0x0401},   // 1.5*2^-14 (subnormal boundary region)
        {0x03FF, 1, 0x03FF},   // largest subnormal
        {0x03FF, 2, 0x07FE},   // double it
        {0x7BFF, 1, 0x7BFF},   // max finite
        {0x7BFF, 2, 0x7C00},   // overflow to inf
        {0x7BFF, 1, 0x7BFF},
        {0x7C00, 5, 0x7C00},   // inf * 5 = inf
        {0xFC00, 5, 0xFC00},   // -inf * 5
        {0x7C00, -5, 0xFC00},  // inf * -5 = -inf
        {0x0001, 1, 0x0001},   // smallest subnormal * 1
        {0x0001, -1, 0x8001},  // * -1
        {0x0001, 8, 0x0008},   // 8 * smallest subnormal
    };
    for (const auto &c : cases) {
        uint16_t got = lib_half_from_scale_and_q(c.sc, c.q);
        CHECK(got == c.want, "edge sc=%04x q=%d got %04x want %04x", c.sc, c.q,
              got, c.want);
    }

    // Exact-tie constructions against the rational oracle.
    // 0x3C01 * 1 = 1+2^-10; not a tie.  Build scale = (1 + 2^-11) which
    // is NOT representable as half, so instead use a weight-scaled tie:
    // half 0x3C00 (1.0) * weight gives integers; half 0x3401 (=1+2^-10)/4
    // times weight 1 sits exactly halfway between two adjacent halves? No.
    // The exhaustive rational loop above already hits every tie produced by
    // 4-bit weights multiplied by any half, because the product's 11th bit
    // cutoff can fall exactly on a half for certain scales.  Assert a
    // hand-computed tie here for confidence:
    //   0x3555 = 1/3 rounded in half; 0x3555 * 3 exact value has significand
    //   ending in ...1000 so no tie; skip.  Use 0x3D00 (=1.125) * 1 -> exact.
    printf("ties and edges: %s\n", g_fail ? "FAIL" : "PASS");
}

// Directly drive f32_to_f16 with raw float bit patterns that are exact
// halfway points and subnormal boundaries.
static void test_f32_to_f16_bitpatterns() {
    struct Case { uint32_t in; uint16_t want; const char *what; };
    // 1.0 in f32 = 0x3F800000
    // halfway between 1.0 (0x3C00) and 1.0009765625 (0x3C01) is
    // 1 + 2^-11, f32 bits 0x3F800800 -> tie to even -> 0x3C00
    // next: 1 + 3*2^-11 = 0x3F801800 -> tie between 0x3C01 (odd) and
    // 0x3C02 (even) -> 0x3C02
    const Case cases[] = {
        {0x3F800000u, 0x3C00, "1.0"},
        {0x3F800800u, 0x3C00, "tie->even down"},
        {0x3F801800u, 0x3C02, "tie->even up"},
        {0x33800000u, 0x0001, "2^-24 min subnormal"},
        {0x33000000u, 0x0000, "2^-25 -> zero"},
        {0x33000000u | 0x00000001u, 0, "just above 2^-25"},
        {0x477FF000u, 0x7BFF, "max finite"},
        {0x47800000u, 0x7C00, "2^16 -> inf"},
        {0x477FF800u, 0x7C00, "tie at overflow -> inf?"},
        {0x387FE000u, 0x0400, "max subnormal f32 -> min normal half"},
        {0xC0000000u, 0xC000, "-2"},
        {0x80000000u, 0x8000, "-0"},
        {0x7FC00000u, 0x7E00, "qNaN"},
        {0x7F800000u, 0x7C00, "+inf"},
        {0xFF800000u, 0xFC00, "-inf"},
    };
    for (const auto &c : cases) {
        uint16_t got = q4::f32_to_f16(c.in);
        if (c.want == 0x7C00 && strcmp(c.what, "tie at overflow -> inf?") == 0) {
            // 65520 exactly halfway between max finite and 2^16: ties to
            // even -> 65536 (already inf) or max finite (0x7BFF, odd).
            // The even candidate is the infinity encoding's mantissa 0,
            // so round to inf.
            CHECK(got == 0x7C00, "overflow tie got %04x", got);
            continue;
        }
        CHECK(got == c.want, "%s in=%08x got %04x want %04x", c.what, c.in,
              got, c.want);
    }
    printf("f32->f16 bit patterns: %s\n", g_fail ? "FAIL" : "PASS");
}

int main() {
    test_products();
    test_ties_and_edges();
    test_f32_to_f16_bitpatterns();
    printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
