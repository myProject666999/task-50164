// Correctness tests for q4pack.  Derived solely from the specification.
// Prints PASS/FAIL lines; exits non-zero on failure.
#include "../include/q4pack.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                      \
            printf(__VA_ARGS__);                                             \
            printf("\n");                                                    \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)

static uint16_t f32_to_h_soft(float f) {   // oracle-free: use Python? no, see below
    uint32_t b;
    memcpy(&b, &f, 4);
    return (uint16_t)0;  // unused
}

// ---- helpers -------------------------------------------------------------

static uint16_t half_bits(double x) { return (uint16_t)0; }

// Reference pack produced directly from the spec example, byte for byte.
static void test_examples() {
    // -8, 7, 0, 3 -> 0x78, 0x30
    int8_t w[] = {-8, 7, 0, 3};
    uint16_t s[] = {0x3C00};  // 1.0h
    uint8_t out[64];
    memset(out, 0xAA, sizeof out);
    uint64_t bad = 0;
    q4_status_t st = q4_pack(w, s, 1, 4, out, sizeof out, &bad);
    CHECK(st == Q4_OK, "pack example status %d", st);
    CHECK(out[0] == 0x78 && out[1] == 0x30, "bytes %02x %02x", out[0], out[1]);
    // 2 rows of 3 weights: 1,2,3 and 4,5,6 -> 21 03 54 06
    int8_t w2[] = {1, 2, 3, 4, 5, 6};
    uint16_t s2[] = {0x3C00, 0x3C00};  // one group per row
    memset(out, 0xAA, sizeof out);
    st = q4_pack(w2, s2, 2, 3, out, sizeof out, &bad);
    CHECK(st == Q4_OK, "pack 2x3 status %d", st);
    CHECK(out[0] == 0x21 && out[1] == 0x03 && out[2] == 0x54 && out[3] == 0x06,
          "bytes %02x %02x %02x %02x", out[0], out[1], out[2], out[3]);
    printf("%s spec examples\n", g_fail ? "FAIL" : "PASS");
}

int main() {
    test_examples();
    return g_fail ? 1 : 0;
}
