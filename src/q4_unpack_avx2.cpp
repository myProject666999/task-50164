/*
 * q4_unpack_avx2.cpp — AVX2 + F16C unpack kernels.
 *
 * Eight weights are decoded at a time from four packed bytes.  The scale is
 * broadcast as an exactly representable binary32 value and multiplied by the
 * small integer weight (exact), then VCVTPS2PH applies one correctly rounded
 * conversion to binary16 — bit-identical to the scalar reference.
 * Weight bytes are loaded with unaligned-capable instructions and a partial
 * row segment never reads past its last needed byte (the loop only runs when
 * eight weights, i.e. four whole packed bytes, remain inside the row).
 *
 * Arrays inside this file are indexed only by compile-time constants, so
 * they do not require dynamic stack alignment.
 */
#include "q4_internal.h"

#include <immintrin.h>

namespace q4 {

#define Q4_TARGET_AVX2 __attribute__((target("avx2,f16c")))

static inline int32_t nibble_to_q(uint8_t byte, uint64_t c) {
    uint32_t nib = (c & 1) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 0xF);
    return (nib >= 8) ? (int32_t)nib - 16 : (int32_t)nib;
}

/* Decode four packed bytes into eight sign-extended weights in column order. */
Q4_TARGET_AVX2 static inline __m256i decode8(const uint8_t *p) {
    __m128i raw = _mm_cvtsi32_si128(*(const int32_t *)p);
    __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
    /* Interleave the low/high nibble bytes into column order
     * [c0 c1 c2 c3 c4 c5 c6 c7].  Nibble values 8..15 are exactly the
     * signed 8-bit values -8..-1, so sign extension to int32 is the
     * two's-complement conversion. */
    __m128i inter = _mm_unpacklo_epi8(lo, hi);   /* [c0..c7], each 0..15 */
    __m256i q = _mm256_cvtepu8_epi32(inter);
    /* Two's-complement: 8..15 -> -8..-1. */
    return _mm256_srai_epi32(_mm256_slli_epi32(q, 28), 28);
}

Q4_TARGET_AVX2 static inline __m256 decode_scale(uint16_t h) {
    return _mm256_cvtph_ps(_mm_set1_epi16((short)h));
}

Q4_TARGET_AVX2 void unpack_f16_span_avx2(const uint8_t *packed, uint64_t rows,
                                         uint64_t cols, uint64_t lo,
                                         uint64_t hi, uint16_t *out) {
    const uint64_t bpr = bytes_per_row(cols);
    const uint64_t ng = groups_per_row(cols);
    const uint8_t *sb = packed + rows * bpr;
    uint64_t r = lo / cols;
    uint64_t c = lo % cols;
    uint64_t left = hi - lo;
    uint16_t *o = out;
    const __m256i rnd = _mm256_set1_epi32(_MM_FROUND_TO_NEAREST_INT |
                                          _MM_FROUND_NO_EXC);

    while (left) {
        uint64_t take = cols - c;
        if (take > left) take = left;
        const uint8_t *wrow = packed + r * bpr;
        const uint8_t *srow = sb + r * ng * 2;
        uint64_t k = 0;

        /* Odd starting column: one scalar step to reach an even column. */
        if ((c & 1) && k < take) {
            int32_t q = nibble_to_q(wrow[c >> 1], c);
            float s = f16_to_f32(load_u16(srow + (c >> 7) * 2));
            float prod = s * (float)q;
            uint32_t pb;
            __builtin_memcpy(&pb, &prod, sizeof pb);
            *o++ = f32_to_f16(pb);
            ++c; ++k;
        }
        /* Eight weights per iteration while a full group of four packed
         * bytes lies inside the row segment. */
        while (k + 8 <= take && ((c & 127u) + 8u <= 128u)) {
            __m256i q = decode8(wrow + (c >> 1));
            __m256 s = decode_scale(load_u16(srow + (c >> 7) * 2));
            __m256 prod = _mm256_mul_ps(s, _mm256_cvtepi32_ps(q));
            __m128i h = _mm256_cvtps_ph(prod, _MM_FROUND_TO_NEAREST_INT |
                                                _MM_FROUND_NO_EXC);
            _mm_storeu_si128((__m128i *)(o), h);
            o += 8; c += 8; k += 8;
        }
        /* Trailing weights of this segment. */
        for (; k < take; ++k, ++c) {
            int32_t q = nibble_to_q(wrow[c >> 1], c);
            float s = f16_to_f32(load_u16(srow + (c >> 7) * 2));
            float prod = s * (float)q;
            uint32_t pb;
            __builtin_memcpy(&pb, &prod, sizeof pb);
            *o++ = f32_to_f16(pb);
        }
        (void)rnd;
        left -= take;
        ++r;
        c = 0;
    }
}

Q4_TARGET_AVX2 void unpack_f32_span_avx2(const uint8_t *packed, uint64_t rows,
                                         uint64_t cols, uint64_t lo,
                                         uint64_t hi, float *out) {
    const uint64_t bpr = bytes_per_row(cols);
    const uint64_t ng = groups_per_row(cols);
    const uint8_t *sb = packed + rows * bpr;
    uint64_t r = lo / cols;
    uint64_t c = lo % cols;
    uint64_t left = hi - lo;
    float *o = out;

    while (left) {
        uint64_t take = cols - c;
        if (take > left) take = left;
        const uint8_t *wrow = packed + r * bpr;
        const uint8_t *srow = sb + r * ng * 2;
        uint64_t k = 0;

        if ((c & 1) && k < take) {
            *o++ = f16_to_f32(load_u16(srow + (c >> 7) * 2)) *
                   (float)nibble_to_q(wrow[c >> 1], c);
            ++c; ++k;
        }
        while (k + 8 <= take && ((c & 127u) + 8u <= 128u)) {
            __m256i q = decode8(wrow + (c >> 1));
            __m256 s = decode_scale(load_u16(srow + (c >> 7) * 2));
            _mm256_storeu_ps(o, _mm256_mul_ps(s, _mm256_cvtepi32_ps(q)));
            o += 8; c += 8; k += 8;
        }
        for (; k < take; ++k, ++c) {
            *o++ = f16_to_f32(load_u16(srow + (c >> 7) * 2)) *
                   (float)nibble_to_q(wrow[c >> 1], c);
        }
        left -= take;
        ++r;
        c = 0;
    }
}

} // namespace q4
