#pragma once

// Exact Q6_K x Q8_K matrix tile, using the stock x86 reduction lanes.
#include <immintrin.h>

#if defined(_WIN32)
#define RWKV_Q6_UNROLL _Pragma("GCC unroll 4")
#else
#define RWKV_Q6_UNROLL
#endif

static inline __m256i rwkv_q6_load(const void * p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

static inline float rwkv_q6_sum(__m256 x) {
    __m128 y = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    y = _mm_add_ps(y, _mm_movehl_ps(y, y));
    return _mm_cvtss_f32(_mm_add_ss(y, _mm_movehdup_ps(y)));
}

// Call only with a constant tile size of 1, 2, 3 or 4. All four token rows
// share one unpack of the weights. Keep the original FP32 FMA order.
static inline __attribute__((always_inline)) void rwkv_q6_tile(int rows, int blocks, const block_q6_K * GGML_RESTRICT w,
        const block_q8_K * GGML_RESTRICT a, float * GGML_RESTRICT dst, size_t stride) {
    const __m256i mask = _mm256_set1_epi8(15);
    __m256 acc[4] = {0};
    for (int k = 0; k < blocks; ++k) {
#ifdef _WIN32
        const int distance = rows == 2 ? 2 : 0;
#else
        const int distance = rows == 2 ? 2 : (rows == 1 ? 2 : 5);
#endif
        if (distance && k + distance < blocks) {
            const char * next = (const char *)(w + k + distance);
            _mm_prefetch(next, _MM_HINT_T0);
            _mm_prefetch(next + 64, _MM_HINT_T0);
            _mm_prefetch(next + 128, _MM_HINT_T0);
        }
        const __m128i sc8 = _mm_loadu_si128((const __m128i *)w[k].scales);
        const __m256i sc = _mm256_cvtepi8_epi16(sc8);
        // Signed Q6 weights use a bias of 32. Account for it per lane
        // using Q8 block sums, exactly as in the upstream AVX2 dot product.
        __m256i dots[4];
        RWKV_Q6_UNROLL
        for (int t = 0; t < rows; ++t) {
            const __m256i sums = rwkv_q6_load(a[t*blocks+k].bsums);
            dots[t] = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(sums, sc), 5));
        }
        RWKV_Q6_UNROLL
        for (int j = 0; j < 2; ++j) {
            const __m256i x = rwkv_q6_load(w[k].ql + j*64);
            const __m256i y = rwkv_q6_load(w[k].ql + j*64 + 32);
            const __m256i h = rwkv_q6_load(w[k].qh + j*32);
            const __m256i low[4] = {x, y, _mm256_srli_epi16(x, 4), _mm256_srli_epi16(y, 4)};
            const __m256i high[4] = {
                _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(3)), 4),
                _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(12)), 2),
                _mm256_and_si256(h, _mm256_set1_epi8(48)),
                _mm256_srli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(-64)), 2),
            };
#ifndef _WIN32
            const __m256i half = j ? _mm256_permute2x128_si256(sc, sc, 0x11) : _mm256_permute2x128_si256(sc, sc, 0x00);
            const __m256i idx = _mm256_setr_epi64x(0x0100010001000100LL, 0x0100010001000100LL,
                                                   0x0302030203020302LL, 0x0302030203020302LL);
#endif
            RWKV_Q6_UNROLL
            for (int b = 0; b < 4; ++b) {
                const __m256i q = _mm256_or_si256(_mm256_and_si256(low[b],mask), high[b]);
#ifdef _WIN32
                const __m128i idx = _mm_set_epi64x(0x0101010101010101LL, 0);
                const __m128i bytes = _mm_shuffle_epi8(sc8, _mm_add_epi8(idx, _mm_set1_epi8((char)(j*8 + 2*b))));
                const __m256i scale = _mm256_cvtepi8_epi16(bytes);
#else
                const __m256i scale = _mm256_shuffle_epi8(half, _mm256_add_epi8(idx, _mm256_set1_epi8((char)(4*b))));
#endif
                RWKV_Q6_UNROLL
                for (int t = 0; t < rows; ++t) {
                    const __m256i v = rwkv_q6_load(a[t*blocks+k].qs + j*128 + b*32);
                    // Each signed pair is bounded by 2*63*128 = 16128.
                    const __m256i p = _mm256_maddubs_epi16(q, v);
                    dots[t] = _mm256_add_epi32(dots[t], _mm256_madd_epi16(p, scale));
                }
            }
        }
        const float d = GGML_CPU_FP16_TO_FP32(w[k].d);
        RWKV_Q6_UNROLL
        for (int t = 0; t < rows; ++t) {
            const __m256 factor = _mm256_set1_ps(d * a[t*blocks+k].d);
            acc[t] = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps(dots[t]), acc[t]);
        }
    }
    RWKV_Q6_UNROLL
    for (int t = 0; t < rows; ++t) {
        dst[t*stride] = rwkv_q6_sum(acc[t]);
    }
}

#undef RWKV_Q6_UNROLL

// The caller has verified the contiguous Q6_K and Q8_K strides and that
// this is one non-broadcast matrix. Return the first row left to ggml.
static inline int64_t rwkv_q6_compute(int blocks, const void * weights, const void * activations, void * result,
                                      size_t stride, int64_t begin, int64_t end, int64_t first,
                                      int64_t last, int64_t tokens) {
    const block_q6_K * w = (const block_q6_K *) weights;
    const block_q8_K * a = (const block_q8_K *) activations;
    float * dst = (float *)result;
#ifdef RWKV_MOBILE_CPU_PAIR
    if (tokens == 2 && first == 0 && last == 2) {
        for (int64_t col = begin; col < end; ++col)
            rwkv_q6_tile(2, blocks, w + blocks*col, a, dst + col, stride);
        return last;
    }
    if (tokens == 3 && first == 0 && last == 3) {
        for (int64_t col = begin; col < end; ++col)
            rwkv_q6_tile(3, blocks, w + blocks*col, a, dst + col, stride);
        return last;
    }
#endif
#ifndef _WIN32
    if (tokens == 1 && first == 0 && last == 1) {
        for (int64_t col = begin; col < end; ++col) {
            rwkv_q6_tile(1, blocks, w + blocks*col, a, dst + col, stride);
        }
        return last;
    }
#else
    (void)tokens;
#endif
    const int64_t stop = last - (last - first) % 4;
    if (stop == first) return first;
#ifdef _WIN32
    // Bound the working set of weight rows when traversing multiple tiles.
    const int64_t width = 8;
#else
    const int64_t width = end - begin;
#endif
    for (int64_t base = begin; base < end; base += width) {
        const int64_t limit = end - base < width ? end : base + width;
        for (int64_t token = first; token < stop; token += 4) {
            for (int64_t col = base; col < limit; ++col) {
                rwkv_q6_tile(4, blocks, w + blocks*col, a + blocks*token, dst + stride*token + col, stride);
            }
        }
    }
    return stop;
}
