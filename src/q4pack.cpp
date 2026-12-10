/*
 * q4pack.cpp — public entry points, validation and work partitioning.
 *
 * No global mutable state: all threading is per-call and joined before the
 * call returns.  Worker threads use only a handful of local variables, so
 * extra per-thread memory is far below the 64 KB budget regardless of span
 * size.  The packed buffer is validated and fully written before any output
 * for unpacking is touched.
 */
#include "q4_internal.h"

#include <thread>
#include <vector>

namespace q4 {

uint64_t find_invalid_weight(const int8_t *w, uint64_t n) {
    /* v is valid iff (uint8_t)(v + 8) <= 15, i.e. v in [-8, 7]. */
    for (uint64_t i = 0; i < n; ++i)
        if ((uint8_t)((int)w[i] + 8) > 15u) return i;
    return UINT64_MAX;
}

/* Split [0, n) into `nparts` nearly equal chunks. */
static inline void chunk_bounds(uint64_t n, uint64_t part, uint64_t nparts,
                                uint64_t *lo, uint64_t *hi) {
    *lo = n * part / nparts;
    *hi = n * (part + 1) / nparts;
}

/*
 * Run fn(lo, hi) over [nparts] chunks of [begin, end).  Chunk 0 runs on the
 * calling thread.  If worker creation fails, the remaining chunks run inline
 * rather than failing the call.
 */
template <typename Fn>
static void parallel_ranges(uint64_t begin, uint64_t end, uint64_t nparts,
                            Fn fn) {
    const uint64_t n = end - begin;
    if (nparts <= 1 || n == 0) {
        if (n) fn(begin, end);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t)nparts - 1);
    uint64_t started = 1;
    try {
        for (uint64_t p = 1; p < nparts; ++p) {
            uint64_t a, b;
            chunk_bounds(n, p, nparts, &a, &b);
            pool.emplace_back([&fn, begin, a, b]() { fn(begin + a, begin + b); });
            ++started;
        }
    } catch (...) {
    }
    uint64_t a0, b0;
    chunk_bounds(n, 0, nparts, &a0, &b0);
    fn(begin + a0, begin + b0);
    for (auto &t : pool) t.join();
    for (uint64_t p = started; p < nparts; ++p) {
        uint64_t a, b;
        chunk_bounds(n, p, nparts, &a, &b);
        fn(begin + a, begin + b);
    }
}

/* Choose a worker count for a given element count and CPU request. */
static inline uint64_t choose_parts(uint64_t count, int nt, uint64_t grain) {
    if (count < grain) return 1;
    uint64_t parts = (uint64_t)nt;
    if (parts > count / (grain / 2)) parts = count / (grain / 2);
    if (parts < 1) parts = 1;
    if (parts > 32) parts = 32;
    return parts;
}

} // namespace q4

extern "C" {

const char *q4_strerror(int status) {
    switch (status) {
    case Q4_OK: return "success";
    case Q4_ERR_ARG: return "invalid argument";
    case Q4_ERR_RANGE: return "weight outside [-8, 7]";
    case Q4_ERR_NOMEM: return "out of memory";
    case Q4_ERR_THREAD: return "worker thread failure";
    default: return "unknown status";
    }
}

int q4_default_threads(void) {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    return (int)(hw > 32 ? 32 : hw);
}

uint64_t q4_weight_count(uint64_t rows, uint64_t cols) {
    if (rows == 0 || cols == 0) return 0;
    if (rows > UINT64_MAX / cols) return 0;
    return rows * cols;
}

size_t q4_packed_size(uint64_t rows, uint64_t cols) {
    if (rows == 0 || cols == 0) return 0;
    if (rows > UINT64_MAX / cols) return 0;
    const uint64_t bpr = q4::bytes_per_row(cols);
    const uint64_t ng = q4::groups_per_row(cols);
    if (bpr + 2 * ng > UINT64_MAX / rows) return 0;
    return (size_t)(rows * (bpr + 2 * ng));
}

q4_status_t q4_pack(const int8_t *w, const uint16_t *scales, uint64_t rows,
                    uint64_t cols, void *out, size_t out_cap,
                    uint64_t *err_index, int nthreads) {
    if (err_index) *err_index = UINT64_MAX;
    if (nthreads < 0) return Q4_ERR_ARG;
    const uint64_t n = q4_weight_count(rows, cols);
    if (rows == 0 || cols == 0) return Q4_ERR_ARG;
    if (w == NULL || scales == NULL || out == NULL) return Q4_ERR_ARG;
    const size_t need = q4_packed_size(rows, cols);
    if (need == 0 || out_cap < need) return Q4_ERR_ARG;

    const uint64_t bad = q4::find_invalid_weight(w, n);
    if (bad != UINT64_MAX) {
        if (err_index) *err_index = bad;
        return Q4_ERR_RANGE;   /* target buffer untouched */
    }

    const uint64_t bpr = q4::bytes_per_row(cols);
    const uint64_t ng = q4::groups_per_row(cols);
    uint8_t *dst = (uint8_t *)out;
    uint8_t *sdst = dst + rows * bpr;

    const uint64_t parts =
        q4::choose_parts(n, nthreads == 0 ? q4_default_threads() : nthreads,
                         UINT64_C(1) << 17);
    q4::parallel_ranges(0, rows, parts > rows ? rows : parts,
                        [&](uint64_t rlo, uint64_t rhi) {
        for (uint64_t r = rlo; r < rhi; ++r) {
            const int8_t *wrow = w + r * cols;
            uint8_t *orow = dst + r * bpr;
            for (uint64_t b = 0; b < bpr; ++b) {
                const uint64_t c = 2 * b;
                uint32_t lo = (uint32_t)(wrow[c] & 0xF);
                uint32_t hi = (c + 1 < cols) ? (uint32_t)(wrow[c + 1] & 0xF)
                                             : 0u;
                orow[b] = (uint8_t)(lo | (hi << 4));
            }
            for (uint64_t g = 0; g < ng; ++g)
                q4::store_u16(sdst + (r * ng + g) * 2, scales[r * ng + g]);
        }
    });
    return Q4_OK;
}

q4_status_t q4_unpack(const void *packed, uint64_t rows, uint64_t cols,
                      uint64_t start, uint64_t count, uint16_t *out_f16,
                      float *out_f32, int nthreads) {
    if (nthreads < 0) return Q4_ERR_ARG;
    const uint64_t n = q4_weight_count(rows, cols);
    if (rows == 0 || cols == 0) {
        if (rows == 0 && cols == 0 && start == 0 && count == 0) return Q4_OK;
        return Q4_ERR_ARG;
    }
    if (packed == NULL) return Q4_ERR_ARG;
    if ((out_f16 == NULL) == (out_f32 == NULL)) return Q4_ERR_ARG;
    if (start > n || count > n - start) return Q4_ERR_ARG;
    if (count == 0) return Q4_OK;

    int nt = nthreads == 0 ? q4_default_threads() : nthreads;
    if (nt < 1) nt = 1;
    if (nt > 32) nt = 32;

    const uint64_t end = start + count;
    const uint8_t *pk = (const uint8_t *)packed;
    const int tier = q4::cpu_tier();

    auto work = [&](uint64_t lo, uint64_t hi) {
        if (out_f16) {
            if (tier == q4::TIER_AVX2)
                q4::unpack_f16_span_avx2(pk, rows, cols, lo, hi,
                                         out_f16 + (lo - start));
            else
                q4::unpack_f16_span_scalar(pk, rows, cols, lo, hi,
                                           out_f16 + (lo - start));
        } else {
            if (tier == q4::TIER_AVX2)
                q4::unpack_f32_span_avx2(pk, rows, cols, lo, hi,
                                         out_f32 + (lo - start));
            else
                q4::unpack_f32_span_scalar(pk, rows, cols, lo, hi,
                                           out_f32 + (lo - start));
        }
    };

    /* Small spans always run inline; the p99 budget targets ~131k weights. */
    const uint64_t parts = q4::choose_parts(count, nt, UINT64_C(1) << 17);
    q4::parallel_ranges(start, end, parts, work);
    return Q4_OK;
}

} // extern "C"
