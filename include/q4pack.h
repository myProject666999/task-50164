/*
 * q4pack.h — pack/unpack signed 4-bit weights with per-group fp16 scales.
 *
 * Tensor shape: dense row-major, `rows` rows x `cols` columns.
 *
 * Weights are signed 4-bit integers in [-8, 7].  Two weights share one packed
 * byte: the even-column weight (first of the pair) in the low nibble, the
 * odd-column weight (second) in the high nibble.  Nibbles are two's
 * complement, so patterns 8..15 mean -8..-1.
 *
 * Scale groups: every run of 128 consecutive weights *within a row* shares
 * one IEEE-754 binary16 scale factor; a row's trailing partial group has its
 * own factor.  Groups never cross a row boundary.
 *
 * Packed buffer layout (one contiguous, self-contained buffer):
 *
 *   [0, rows*ceil(cols/2))          weight bytes, row-major
 *   [rows*ceil(cols/2), +rows*ng]   scale factors, row-major binary16
 *
 * where ng = ceil(cols/128) is the number of scale groups per row.  Row r
 * starts on a fresh byte at r*ceil(cols/2).  In a row with an odd column
 * count the high nibble of the last byte is padding and is written as zero.
 * Binary16 scales are stored in the host byte order (x86 little-endian).
 * Total size = rows * (ceil(cols/2) + 2*ceil(cols/128)) bytes.
 *
 * Unpacking: out[i] = (float)scale[group(i)] * (double)weight[i], where
 * group(i) = (row(i)*ng + (col(i)/128)).  For half output the result is the
 * correctly rounded binary16 value of that exact real product (IEEE-754
 * round-to-nearest, ties-to-even), including subnormal and overflow to
 * infinity.  For float output the result is the correctly rounded binary32
 * value.  Special scale values (0, subnormal, inf, NaN) follow IEEE-754
 * multiply semantics.
 *
 * Threading / side effects: no global mutable state, no heap allocation
 * inside the library; every call is independent and safe to run concurrently
 * (a shared const packed buffer may be unpacked by many threads that each
 * own their output region).  Worker threads are created only for large
 * calls and joined before return.
 *
 * Determinism: pack() output is a pure function of its inputs and is
 * byte-for-byte reproducible for identical input.
 */
#ifndef Q4PACK_H
#define Q4PACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4PACK_GROUP 128

typedef enum q4_status {
    Q4_OK = 0,
    Q4_ERR_ARG = 1,       /* NULL pointer or invalid shape/thread count */
    Q4_ERR_RANGE = 2,     /* weight outside [-8, 7]; *err_index set */
    Q4_ERR_NOMEM = 3,     /* internal scratch allocation failed */
    Q4_ERR_THREAD = 4     /* internal worker thread creation failed */
} q4_status_t;

const char *q4_strerror(int status);

/* Number of packed bytes for a rows x cols tensor; 0 if invalid. */
size_t q4_packed_size(uint64_t rows, uint64_t cols);

/* Number of weights (rows * cols). */
uint64_t q4_weight_count(uint64_t rows, uint64_t cols);

/*
 * Pack a rows x cols tensor.
 *
 *   w        : rows*cols signed weights, one int8 per weight, row-major
 *   scales   : rows * ceil(cols/128) binary16 values, row-major
 *   out      : buffer of at least q4_packed_size(rows,cols) bytes
 *   out_cap  : capacity of `out` in bytes
 *   err_index: if non-NULL, receives the offending index on Q4_ERR_RANGE
 *              (UINT64_MAX on success or other errors)
 *   nthreads : 0 = auto, >0 = up to that many workers (small calls inline)
 *
 * On Q4_ERR_RANGE the first offending weight in row-major order is reported
 * through *err_index (0-based), and `out` is left completely untouched.
 * On success every byte of the packed buffer is written, including padding,
 * so the result is fully deterministic.
 */
q4_status_t q4_pack(const int8_t *w, const uint16_t *scales, uint64_t rows,
                    uint64_t cols, void *out, size_t out_cap,
                    uint64_t *err_index, int nthreads);

/*
 * Unpack a contiguous slice of the flat weight the tensor represents.
 *
 * The flat index space is 0 .. rows*cols-1 in row-major order.  A call
 * unpacking `count` weights starting at flat index `start` needs exactly
 * the bytes touched by those weights and their scale factors; it never
 * reads outside the packed buffer.
 *
 *   packed     : q4_pack()-produced buffer (read-only, may be shared)
 *   rows, cols : original tensor shape (defines row/group boundaries)
 *   start,count: flat weight range; start+count <= rows*cols
 *   out_f16    : destination for count binary16 values, or NULL
 *   out_f32    : destination for count binary32 values, or NULL
 *   nthreads   : 0 = auto, >0 = up to that many workers (small calls are
 *                always run inline)
 *
 * Exactly one of out_f16/out_f32 must be non-NULL.  Both may not be set
 * and both may not be NULL (Q4_ERR_ARG).  The two outputs are independent;
 * filling float instead of half is exact single precision.
 *
 * Half rounding is the correctly rounded nearest binary16 of the exact
 * product (ties to even).
 */
q4_status_t q4_unpack(const void *packed, uint64_t rows, uint64_t cols,
                      uint64_t start, uint64_t count,
                      uint16_t *out_f16, float *out_f32, int nthreads);

/* Number of worker threads an nthreads==0 call would use. */
int q4_default_threads(void);

#ifdef __cplusplus
}
#endif

#endif /* Q4PACK_H */
