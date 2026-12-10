/*
 * q4_internal.h — implementation-internal declarations for q4pack.
 */
#ifndef Q4_INTERNAL_H
#define Q4_INTERNAL_H

#include "q4pack.h"

#include <stddef.h>
#include <stdint.h>

namespace q4 {

/* ---- layout ---------------------------------------------------------- */

inline uint64_t bytes_per_row(uint64_t cols) { return (cols + 1) / 2; }
inline uint64_t groups_per_row(uint64_t cols) { return (cols + Q4PACK_GROUP - 1) / Q4PACK_GROUP; }
inline uint64_t row_stride(uint64_t cols) {
    return bytes_per_row(cols) + 2 * groups_per_row(cols);
}

/* ---- conversions ----------------------------------------------------- */

/* IEEE-754 binary32 bits -> binary16 bits, round to nearest, ties to even.
 * Handles subnormals, overflow to infinity and NaN. */
uint16_t f32_to_f16(uint32_t bits);

/* binary16 bits -> binary32, exact. */
float f16_to_f32(uint16_t h);

/* ---- capability tiers ------------------------------------------------ */

enum { TIER_SCALAR = 0, TIER_AVX2 = 2 };

/* Runtime CPU tier; may be forced for testing (set before first use). */
int cpu_tier();
void cpu_tier_force(int tier);

/* ---- weight validation ----------------------------------------------- */

/* Returns the index of the first weight outside [-8, 7], or UINT64_MAX. */
uint64_t find_invalid_weight(const int8_t *w, uint64_t n);

/* ---- pack ------------------------------------------------------------ */

/* Precondition: every weight is in range; `out` has rows*row_stride(cols)
 * bytes.  Writes every byte.  Scalar reference implementation. */
void pack_impl_scalar(const int8_t *w, const uint16_t *scales, uint64_t rows,
                      uint64_t cols, uint8_t *out);

/* ---- unpack (one contiguous flat range [lo, hi)) --------------------- */

/* Scalar reference implementations; always built and always correct. */
void unpack_f16_span_scalar(const uint8_t *packed, uint64_t rows,
                            uint64_t cols, uint64_t lo, uint64_t hi,
                            uint16_t *out);
void unpack_f32_span_scalar(const uint8_t *packed, uint64_t rows,
                            uint64_t cols, uint64_t lo, uint64_t hi,
                            float *out);

/* ---- accelerated implementations ------------------------------------ */

/* Only ever called after cpu_tier() == TIER_AVX2.  definitions live in
 * q4_unpack_avx2.cpp. */
void unpack_f16_span_avx2(const uint8_t *packed, uint64_t rows,
                            uint64_t cols, uint64_t lo, uint64_t hi,
                            uint16_t *out);
void unpack_f32_span_avx2(const uint8_t *packed, uint64_t rows,
                            uint64_t cols, uint64_t lo, uint64_t hi,
                            float *out);

/* ---- little-endian fixed-width helpers (unaligned safe) --------------- */

inline uint16_t load_u16(const void *p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof v);
    return v;
}
inline void store_u16(void *p, uint16_t v) { __builtin_memcpy(p, &v, sizeof v); }

} // namespace q4

#endif /* Q4_INTERNAL_H */
