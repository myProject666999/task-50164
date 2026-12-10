/*
 * q4_scalar.cpp — scalar reference pack/unpack implementations.
 *
 * Always built; the correctness reference for the vector kernels.  Also
 * serves small spans and CPUs without AVX-512.  All packed-buffer accesses
 * are unaligned-safe (load_u16/store_u16).
 */
#include "q4_internal.h"

namespace q4 {

static inline int32_t nibble_to_q(uint8_t byte, uint64_t c) {
    uint32_t nib = (c & 1) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 0xF);
    return (nib >= 8) ? (int32_t)nib - 16 : (int32_t)nib;
}

static inline uint16_t half_of(float f) {
    uint32_t b;
    __builtin_memcpy(&b, &f, sizeof b);
    return f32_to_f16(b);
}

/* Scale bytes start after all row weight bytes. */
static inline const uint8_t *scale_base(const uint8_t *packed, uint64_t rows,
                                        uint64_t cols) {
    return packed + rows * bytes_per_row(cols);
}

void pack_impl_scalar(const int8_t *w, const uint16_t *scales, uint64_t rows,
                      uint64_t cols, uint8_t *out) {
    const uint64_t bpr = bytes_per_row(cols);
    const uint64_t ng = groups_per_row(cols);
    uint8_t *sout = out + rows * bpr;

    for (uint64_t r = 0; r < rows; ++r) {
        const int8_t *wrow = w + r * cols;
        uint8_t *orow = out + r * bpr;
        for (uint64_t b = 0; b < bpr; ++b) {
            const uint64_t c = 2 * b;
            uint32_t lo = (uint32_t)(wrow[c] & 0xF);
            uint32_t hi = (c + 1 < cols) ? (uint32_t)(wrow[c + 1] & 0xF) : 0u;
            orow[b] = (uint8_t)(lo | (hi << 4));
        }
        for (uint64_t g = 0; g < ng; ++g)
            store_u16(sout + (r * ng + g) * 2, scales[r * ng + g]);
    }
}

/* The product is evaluated as float(half_scale) * (float)q.  The scale is
 * exactly representable in binary32 and q is a small integer, so the
 * binary32 product is exact; a single rounding to binary16 then gives the
 * correctly rounded nearest half (ties to even), including subnormals and
 * overflow to infinity.
 */
void unpack_f16_span_scalar(const uint8_t *packed, uint64_t rows,
                            uint64_t cols, uint64_t lo, uint64_t hi,
                            uint16_t *out) {
    const uint64_t bpr = bytes_per_row(cols);
    const uint64_t ng = groups_per_row(cols);
    const uint8_t *sb = scale_base(packed, rows, cols);
    uint64_t r = lo / cols;
    uint64_t c = lo % cols;
    uint64_t left = hi - lo;
    uint16_t *o = out;
    while (left) {
        uint64_t take = cols - c;
        if (take > left) take = left;
        const uint8_t *wrow = packed + r * bpr;
        const uint8_t *srow = sb + r * ng * 2;
        for (uint64_t k = 0; k < take; ++k, ++c) {
            int32_t q = nibble_to_q(wrow[c >> 1], c);
            float prod = f16_to_f32(load_u16(srow + (c >> 7) * 2)) * (float)q;
            *o++ = half_of(prod);
        }
        left -= take;
        ++r;
        c = 0;
    }
}

void unpack_f32_span_scalar(const uint8_t *packed, uint64_t rows,
                            uint64_t cols, uint64_t lo, uint64_t hi,
                            float *out) {
    const uint64_t bpr = bytes_per_row(cols);
    const uint64_t ng = groups_per_row(cols);
    const uint8_t *sb = scale_base(packed, rows, cols);
    uint64_t r = lo / cols;
    uint64_t c = lo % cols;
    uint64_t left = hi - lo;
    float *o = out;
    while (left) {
        uint64_t take = cols - c;
        if (take > left) take = left;
        const uint8_t *wrow = packed + r * bpr;
        const uint8_t *srow = sb + r * ng * 2;
        for (uint64_t k = 0; k < take; ++k, ++c) {
            int32_t q = nibble_to_q(wrow[c >> 1], c);
            *o++ = f16_to_f32(load_u16(srow + (c >> 7) * 2)) * (float)q;
        }
        left -= take;
        ++r;
        c = 0;
    }
}

} // namespace q4
