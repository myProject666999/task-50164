// Correctness tests for q4pack, derived from the specification.
// Exits non-zero on any failure.
//
// Half results are checked against the compiler's native _Float16 conversion
// (hardware round-to-nearest-even), which is an independent implementation
// from the library's own bit-level f32_to_f16.  Exhaustive bit-level tests
// for exact ties, subnormals and overflow live in test_rounding.cpp.
#include "../include/q4pack.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                      \
            printf(__VA_ARGS__);                                             \
            ++g_fail;                                                        \
            if (g_fail > 40) { printf("too many failures\n"); exit(1); }     \
        }                                                                    \
    } while (0)

static uint16_t native_half(float f) {
    _Float16 h = (_Float16)f;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static uint16_t as_u16(uint16_t x) { return x; }

// f32 bits -> half via library-independent native conversion, for scale
// values coming straight from float.
static uint16_t half_from_double(double d) {
    _Float16 h = (_Float16)d;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

// ---- spec examples -------------------------------------------------------

static double half_to_double(uint16_t h);

static void test_examples() {
    uint8_t out[64];
    memset(out, 0xAA, sizeof out);
    uint64_t bad = 0;

    int8_t w1[] = {-8, 7, 0, 3};
    uint16_t s1[] = {0x3C00};
    q4_status_t st = q4_pack(w1, s1, 1, 4, out, sizeof out, &bad, 1);
    CHECK(st == Q4_OK, "pack example status %d", st);
    CHECK(out[0] == 0x78 && out[1] == 0x30, "got %02x %02x want 78 30", out[0],
          out[1]);

    int8_t w2[] = {1, 2, 3, 4, 5, 6};
    uint16_t s2[] = {0x3C00, 0x3C00};
    memset(out, 0xAA, sizeof out);
    st = q4_pack(w2, s2, 2, 3, out, sizeof out, &bad, 1);
    CHECK(st == Q4_OK, "pack 2x3 status %d", st);
    CHECK(out[0] == 0x21 && out[1] == 0x03 && out[2] == 0x54 && out[3] == 0x06,
          "got %02x %02x %02x %02x want 21 03 54 06", out[0], out[1], out[2],
          out[3]);

    // Unpack the same examples to half and float, checking scale 1.0.
    uint8_t pk[64];
    size_t sz = (size_t)q4_packed_size(1, 4);
    st = q4_pack(w1, s1, 1, 4, pk, sz, &bad, 1);
    CHECK(st == Q4_OK, "repack");
    uint16_t h[4];
    st = q4_unpack(pk, 1, 4, 0, 4, h, NULL, 1);
    CHECK(st == Q4_OK, "unpack example");
    CHECK(as_u16(h[0]) == native_half(-8.0f) && as_u16(h[1]) == native_half(7.0f) &&
              as_u16(h[2]) == native_half(0.0f) && as_u16(h[3]) == native_half(3.0f),
          "half vals %04x %04x %04x %04x", h[0], h[1], h[2], h[3]);
    float f[4];
    st = q4_unpack(pk, 1, 4, 0, 4, NULL, f, 1);
    CHECK(st == Q4_OK, "unpack example f32");
    CHECK(f[0] == -8.0f && f[1] == 7.0f && f[2] == 0.0f && f[3] == 3.0f,
          "f32 vals %g %g %g %g", f[0], f[1], f[2], f[3]);
    printf("spec examples: %s\n", g_fail ? "FAIL" : "PASS");
}

// ---- exhaustive 4-bit weight x many scales -------------------------------

static void test_rounding_grid() {
    // A row of 128 weights covering every nibble, scaled by each of a set of
    // representative half scales; compare against native conversion.
    const uint16_t scales[] = {
        0x0000,  // +0
        0x8000,  // -0
        0x3C00,  // 1.0
        0xBC00,  // -1.0
        0x3555,  // ~0.333
        0x03FF,  // largest subnormal
        0x0001,  // smallest subnormal
        0x7BFF,  // max finite
        0x0400,  // smallest normal
        0x7C00,  // +inf
        0xFC00,  // -inf
        0x7E00,  // NaN
        0x7FFF,  // NaN payload
        0x8001,  // -smallest subnormal
    };
    const int ns = (int)(sizeof(scales) / sizeof(scales[0]));
    const int cols = 128;
    const int rows = ns * 2;

    std::vector<int8_t> w((size_t)rows * cols);
    std::vector<uint16_t> s((size_t)rows * 1);
    for (int r = 0; r < rows; ++r) {
        uint16_t sc = scales[(r / 2) % ns];
        s[r] = sc;
        for (int c = 0; c < cols; ++c) {
            int q = ((c + r) % 16) - 8;   // -8..7
            w[(size_t)r * cols + c] = (int8_t)q;
        }
    }
    size_t sz = (size_t)q4_packed_size(rows, cols);
    std::vector<uint8_t> pk(sz);
    uint64_t bad = 0;
    q4_status_t st = q4_pack(w.data(), s.data(), rows, cols, pk.data(), sz, &bad, 1);
    CHECK(st == Q4_OK, "grid pack %d", st);

    std::vector<uint16_t> got((size_t)rows * cols);
    st = q4_unpack(pk.data(), rows, cols, 0, (uint64_t)rows * cols, got.data(),
                   NULL, 4);
    CHECK(st == Q4_OK, "grid unpack %d", st);

    for (int r = 0; r < rows; ++r) {
        uint16_t sc = scales[(r / 2) % ns];
        int exp = (sc >> 10) & 0x1F;
        bool nan = exp == 0x1F && (sc & 0x3FF) != 0;
        bool inf = exp == 0x1F && (sc & 0x3FF) == 0;
        for (int c = 0; c < cols; ++c) {
            int q = ((c + r) % 16) - 8;
            uint16_t g = got[(size_t)r * cols + c];
            if (nan) {
                CHECK((g & 0x7C00) == 0x7C00 && (g & 0x3FF) != 0,
                      "NaN result r=%d c=%d q=%d -> %04x", r, c, q, g);
            } else {
                // Exact product as double; q fits exactly, half scale is
                // exact, so double multiply is exact.
                double scv = half_to_double(sc);
                double prod = scv * (double)q;
                uint16_t want = half_from_double(prod);
                CHECK(g == want,
                      "r=%d c=%d q=%d scale=%04x got %04x want %04x", r, c, q,
                      sc, g, want);
            }
        }
    }
    printf("rounding grid (%d rows): %s\n", rows, g_fail ? "FAIL" : "PASS");
}

// ---- range error ---------------------------------------------------------

static void test_range() {
    const int rows = 3, cols = 10;
    std::vector<int8_t> w((size_t)rows * cols, 0);
    std::vector<uint16_t> s((size_t)rows * 1, 0x3C00);
    size_t sz = (size_t)q4_packed_size(rows, cols);
    std::vector<uint8_t> pk(sz);
    memset(pk.data(), 0x5A, sz);
    uint64_t bad = 0;
    int badrow = 2, badcol = 4;
    w[(size_t)badrow * cols + badcol] = 9;   // first out-of-range in order
    q4_status_t st = q4_pack(w.data(), s.data(), rows, cols, pk.data(), sz, &bad, 1);
    CHECK(st == Q4_ERR_RANGE, "range status %d", st);
    CHECK(bad == (uint64_t)(badrow * cols + badcol), "index %llu want %d",
          (unsigned long long)bad, badrow * cols + badcol);
    for (size_t i = 0; i < sz; ++i)
        CHECK(pk[i] == 0x5A, "buffer altered at %zu", i);

    w[(size_t)badrow * cols + badcol] = -8;   // boundary ok
    w[0] = -9;                                 // now first offender is index 0
    bad = 0;
    st = q4_pack(w.data(), s.data(), rows, cols, pk.data(), sz, &bad, 1);
    CHECK(st == Q4_ERR_RANGE && bad == 0, "low boundary: status %d idx %llu",
          st, (unsigned long long)bad);
    w[0] = 7;
    st = q4_pack(w.data(), s.data(), rows, cols, pk.data(), sz, &bad, 1);
    CHECK(st == Q4_OK, "high boundary status %d", st);
    printf("range errors: %s\n", g_fail ? "FAIL" : "PASS");
}

// ---- determinism ---------------------------------------------------------

static void test_determinism() {
    const int rows = 7, cols = 300;
    std::mt19937_64 rng(123);
    size_t n = (size_t)rows * cols;
    size_t ng = (size_t)rows * ((cols + 127) / 128);
    std::vector<int8_t> w(n);
    std::vector<uint16_t> s(ng);
    for (auto &x : w) x = (int8_t)((int)(rng() % 16) - 8);
    for (auto &x : s) x = (uint16_t)(0x3C00 + (rng() % 64));
    size_t sz = (size_t)q4_packed_size(rows, cols);
    std::vector<uint8_t> a(sz), b(sz);
    uint64_t bad = 0;
    for (int t = 0; t < 6; ++t) {
        memset(a.data(), 0x00, sz);
        memset(b.data(), 0xFF, sz);
        q4_status_t sa = q4_pack(w.data(), s.data(), rows, cols, a.data(), sz, &bad, t == 0 ? 1 : 8);
        q4_status_t sb = q4_pack(w.data(), s.data(), rows, cols, b.data(), sz, &bad, t == 0 ? 1 : 8);
        CHECK(sa == Q4_OK && sb == Q4_OK, "determinism status");
        CHECK(memcmp(a.data(), b.data(), sz) == 0, "pack not deterministic");
    }
    printf("determinism: %s\n", g_fail ? "FAIL" : "PASS");
}

// ---- odd shapes ----------------------------------------------------------

static void test_odd_shapes() {
    const int rows = 5, cols = 13;    // < 128, odd, non-power-of-two
    std::mt19937_64 rng(7);
    size_t n = (size_t)rows * cols;
    std::vector<int8_t> w(n);
    std::vector<uint16_t> s((size_t)rows * 1);
    for (auto &x : w) x = (int8_t)((int)(rng() % 16) - 8);
    for (auto &x : s) x = 0x3C00;
    size_t sz = (size_t)q4_packed_size(rows, cols);
    std::vector<uint8_t> pk(sz);
    uint64_t bad = 0;
    q4_status_t st = q4_pack(w.data(), s.data(), rows, cols, pk.data(), sz, &bad, 1);
    CHECK(st == Q4_OK, "odd pack");
    std::vector<uint16_t> got(n);
    st = q4_unpack(pk.data(), rows, cols, 0, n, got.data(), NULL, 1);
    CHECK(st == Q4_OK, "odd unpack");
    for (size_t i = 0; i < n; ++i) {
        uint16_t want = native_half((float)w[i]);
        CHECK(got[i] == want, "i=%zu w=%d got %04x want %04x", i, w[i], got[i],
              want);
    }
    // padding nibble must be zero
    for (int r = 0; r < rows; ++r) {
        uint8_t last = pk[(size_t)r * ((cols + 1) / 2) + (cols / 2)];
        CHECK((last >> 4) == 0, "row %d padding nibble %02x", r, last);
    }
    // single-weight rows
    const int r2 = 9, c2 = 1;
    std::vector<int8_t> w2((size_t)r2 * c2);
    std::vector<uint16_t> s2((size_t)r2);
    for (int i = 0; i < r2; ++i) { w2[i] = (int8_t)(i - 4); s2[i] = 0x3C00; }
    size_t sz2 = (size_t)q4_packed_size(r2, c2);
    std::vector<uint8_t> pk2(sz2);
    st = q4_pack(w2.data(), s2.data(), r2, c2, pk2.data(), sz2, &bad, 1);
    CHECK(st == Q4_OK, "1-col pack");
    std::vector<uint16_t> g2((size_t)r2);
    st = q4_unpack(pk2.data(), r2, c2, 0, r2, g2.data(), NULL, 1);
    CHECK(st == Q4_OK, "1-col unpack");
    for (int i = 0; i < r2; ++i)
        CHECK(g2[i] == native_half((float)w2[i]), "1col i=%d", i);
    printf("odd shapes: %s\n", g_fail ? "FAIL" : "PASS");
}

// ---- sub-ranges and 64-bit offsets ----------------------------------------

static void test_ranges() {
    const int rows = 4096, cols = 4096;
    std::mt19937_64 rng(42);
    size_t n = (size_t)rows * cols;
    std::vector<int8_t> w(n);
    for (auto &x : w) x = (int8_t)((int)(rng() % 16) - 8);   // deterministic
    size_t ng = (size_t)rows * (cols / 128);
    std::vector<uint16_t> s(ng);
    for (auto &x : s) x = (uint16_t)(0x3800 | (rng() & 0x3FF));
    size_t sz = (size_t)q4_packed_size(rows, cols);
    std::vector<uint8_t> pk(sz);
    uint64_t bad = 0;
    q4_status_t st = q4_pack(w.data(), s.data(), rows, cols, pk.data(), sz, &bad, 1);
    CHECK(st == Q4_OK, "ranges pack");

    std::vector<uint16_t> full(n);
    st = q4_unpack(pk.data(), rows, cols, 0, n, full.data(), NULL, 4);
    CHECK(st == Q4_OK, "full unpack");

    // Compare many sub-ranges against the full result.
    const uint64_t starts[] = {0, 1, 127, 128, 129, 4095, 4096, 4097,
                               100000, 131072, n / 2, n / 2 + 1, n - 131072,
                               n - 1000, n - 1};
    for (uint64_t s0 : starts) {
        if (s0 >= n) continue;
        uint64_t cnt = 131072;
        if (cnt > n - s0) cnt = (uint64_t)n - s0;
        std::vector<uint16_t> part((size_t)cnt);
        st = q4_unpack(pk.data(), rows, cols, s0, cnt, part.data(), NULL, 2);
        CHECK(st == Q4_OK, "range start=%llu status %d", (unsigned long long)s0, st);
        for (uint64_t i = 0; i < cnt; ++i)
            CHECK(part[(size_t)i] == full[(size_t)(s0 + i)],
                  "range start=%llu i=%llu got %04x want %04x",
                  (unsigned long long)s0, (unsigned long long)i,
                  part[(size_t)i], full[(size_t)(s0 + i)]);
    }
    printf("sub-ranges: %s\n", g_fail ? "FAIL" : "PASS");
}

int main() {
    test_examples();
    test_rounding_grid();
    test_range();
    test_determinism();
    test_odd_shapes();
    test_ranges();
    printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

// Defined late so test_rounding_grid can call it; converts half bits exactly.
static double half_to_double(uint16_t h) {
    uint16_t sign = h >> 15;
    int exp = (h >> 10) & 0x1F;
    int mant = h & 0x3FF;
    if (exp == 0x1F) return mant ? NAN : (sign ? -INFINITY : INFINITY);
    double v;
    if (exp == 0) v = ldexp(mant, -24);
    else v = ldexp(1024 + mant, exp - 25);
    return sign ? -v : v;
}
