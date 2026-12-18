// Exact x86 kernels for the pinned ggml Q4_Kx8 / Q8_K interleaves.
// Optional four-byte weight interleave is private to the Windows CPU repacker.
#include "repack.h"
#include <immintrin.h>
#include <cstring>

// Enable the extra instructions only in the specialized functions. All
// other code keeps the existing AVX2 requirement, even on a VNNI build host.
#if !defined(RWKV_Q4K_DISABLE_VNNI) && ((defined(__clang__) && __clang_major__ >= 14) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 12))
#include <cpuid.h>
#define RWKV_Q4K_VNNI __attribute__((target("avxvnni")))
#endif

namespace {

// Decode [scale0..7, min0..7] for one group of 32 from two register fragments.
inline __m128i unpack_scales(__m128i base, __m128i packed) {
    const __m128i top = _mm_and_si128(_mm_srli_epi16(base, 2), _mm_set1_epi8(48));
    const __m128i low = _mm_unpacklo_epi32(packed, _mm_srli_epi16(packed, 4));
    const __m128i extra = _mm_or_si128(top, _mm_and_si128(low, _mm_set1_epi8(15)));
    return _mm_unpacklo_epi32(_mm_and_si128(base, _mm_set1_epi8(63)), extra);
}

inline __m128i unpack(const uint8_t * p) {
    const __m128i base = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
    uint32_t tail;
    std::memcpy(&tail, p + 8, sizeof(tail));
    const __m128i packed = _mm_cvtsi32_si128(static_cast<int>(tail));
    return unpack_scales(base, packed);
}

// Read exactly the two adjacent 12-byte records, including the last pair.
template<bool Packed>
inline void scale_pair(const uint8_t * p, __m128i & lo, __m128i & hi) {
    if constexpr (Packed) {
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 8));
        lo = unpack_scales(a, _mm_srli_si128(a, 8));
        hi = unpack_scales(_mm_srli_si128(b, 4), _mm_srli_si128(b, 12));
    } else {
        lo = unpack(p);
        hi = unpack(p + 12);
    }
}

#if defined(RWKV_Q4K_PACK4)
constexpr bool pack_four = true;
#else
constexpr bool pack_four = false;
#endif

inline __m256i broadcast8(const int8_t * p) {
    return _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)));
}

// Each chunk holds eight consecutive bytes from each of eight output
// channels. Broadcast the matching eight activations instead of shuffling
// every pair of weights into 32-bit lanes. Reduce only after all four chunks.
template<bool High, int Stride>
inline __m256i dot32(const uint8_t * w, const int8_t * a, __m128i scale) {
    const __m256i mask = _mm256_set1_epi8(15);
    __m256i left = _mm256_setzero_si256(), right = left;
    #pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const __m256i input = broadcast8(a + Stride * j);
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 64*j));
        __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 64*j + 32));
        if (High) {
            x = _mm256_srli_epi16(x, 4);
            y = _mm256_srli_epi16(y, 4);
        }
        left = _mm256_add_epi16(left, _mm256_maddubs_epi16(_mm256_and_si256(x, mask), input));
        right = _mm256_add_epi16(right, _mm256_maddubs_epi16(_mm256_and_si256(y, mask), input));
    }
    // Worst intermediate is 16 * 15 * 128 = 30720, safe in int16.
    const __m256i partial = _mm256_permute4x64_epi64(_mm256_hadd_epi16(left, right), 0xd8);
    return _mm256_madd_epi16(partial, _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(scale, scale)));
}

inline __m256i corrections(__m128i lo, __m128i hi) {
    return _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(lo, hi));
}

inline __m256i sum_pairs(const int16_t * sums) {
    const __m128i val = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sums));
    return _mm256_broadcastd_epi32(_mm_hadd_epi16(val, val));
}

inline __m256 half8(const ggml_half * p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

inline __m256 apply_scale(__m256 acc, __m256i value, __m256 scale, __m256 d) {
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(value), _mm256_mul_ps(scale, d), acc);
}

#ifdef RWKV_Q4K_VNNI
bool has_vnni() {
    static const bool enabled = []() {
        unsigned a, b, c, d;
        // AVX-VNNI is enumerated in leaf 7, subleaf 1, EAX bit 4.
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && a >= 1 &&
               __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & 16u);
    }();
    return enabled;
}

// A 32-bit lane sums 16 products of an unsigned nibble and a signed
// byte. Its magnitude cannot exceed 30720, so packing never saturates.
inline __m256i fold_pairs(__m256i left, __m256i right, __m128i scale) {
    const __m256i partial = _mm256_permute4x64_epi64(_mm256_packs_epi32(left, right), 0xd8);
    return _mm256_madd_epi16(partial, _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(scale, scale)));
}

template<bool High, int Stride>
RWKV_Q4K_VNNI inline __m256i dot_vnni(const uint8_t * w, const int8_t * a, __m128i scale) {
    const __m256i mask = _mm256_set1_epi8(15);
    __m256i left = _mm256_setzero_si256(), right = left;
    #pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const __m256i input = broadcast8(a + Stride*j);
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 64*j));
        __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 64*j + 32));
        if (High) {
            x = _mm256_srli_epi16(x, 4);
            y = _mm256_srli_epi16(y, 4);
        }
        left = _mm256_dpbusd_avx_epi32(left, _mm256_and_si256(x, mask), input);
        right = _mm256_dpbusd_avx_epi32(right, _mm256_and_si256(y, mask), input);
    }
    return fold_pairs(left, right, scale);
}

#ifdef RWKV_Q4K_PACK4
// One dword from each of eight columns is already in VNNI lane order.
// Leave the Q8 activation stride and the order of the float operations intact.
inline __m256i broadcast4(const int8_t * ptr) {
    uint32_t word;
    std::memcpy(&word, ptr, sizeof(word));
    return _mm256_set1_epi32(static_cast<int>(word));
}

template<int Rows>
RWKV_Q4K_VNNI inline void packed_dot(const uint8_t * q, const int8_t * a,
                                     __m128i lo, __m128i hi, __m256i * sums) {
    static_assert(Rows == 1 || Rows == 4);
    constexpr int width = Rows == 4 ? 2 : 1;
    const __m256i mask = _mm256_set1_epi8(15);
    // Process two of the four rows at a time to limit register pressure.
    for (int base = 0; base < Rows; base += width) {
        __m256i low[width] = {}, high[width] = {};
        #pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 32*j));
            const __m256i u = _mm256_and_si256(raw, mask);
            const __m256i v = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
            #pragma GCC unroll 2
            for (int r = 0; r < width; ++r) {
                const auto * x = a + (Rows == 4 ? 8*(base+r) + 32*(j/2) + 4*(j%2) : 4*j);
                low[r] = _mm256_dpbusd_avx_epi32(low[r], u, broadcast4(x));
                high[r] = _mm256_dpbusd_avx_epi32(high[r], v, broadcast4(x + (Rows == 4 ? 128 : 32)));
            }
        }
        // 32 signed bytes times a nibble times a six-bit scale fits in int32.
        #pragma GCC unroll 2
        for (int r = 0; r < width; ++r) {
            const auto left = _mm256_mullo_epi32(low[r], _mm256_cvtepu8_epi32(lo));
            const auto right = _mm256_mullo_epi32(high[r], _mm256_cvtepu8_epi32(hi));
            sums[base+r] = _mm256_add_epi32(left, right);
        }
    }
}
#else
RWKV_Q4K_VNNI inline void four_tokens(const uint8_t * q, const int8_t * a, __m128i lo, __m128i hi, __m256i * sums) {
#ifdef _WIN32
    #pragma GCC unroll 4
    for (int r = 0; r < 4; ++r) {
        const auto * x = a + 8*r;
        sums[r] = _mm256_add_epi32(dot_vnni<false,32>(q, x, lo), dot_vnni<true,32>(q, x+128, hi));
    }
#else
    // Each half reuses the same unpacked weights for all four rows.
    for (int half = 0; half < 2; ++half) {
        __m256i left[4] = {}, right[4] = {};
        for (int j = 0; j < 4; ++j) {
            __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64*j));
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64*j + 32));
            const __m256i mask = _mm256_set1_epi8(15);
            u = _mm256_and_si256(half ? _mm256_srli_epi16(u, 4) : u, mask);
            v = _mm256_and_si256(half ? _mm256_srli_epi16(v, 4) : v, mask);
            for (int r = 0; r < 4; ++r) {
                const auto x = broadcast8(a + half*128 + 32*j + 8*r);
                left[r] = _mm256_dpbusd_avx_epi32(left[r], u, x);
                right[r] = _mm256_dpbusd_avx_epi32(right[r], v, x);
            }
        }
        for (int r = 0; r < 4; ++r) {
            const __m256i partial = fold_pairs(left[r], right[r], half ? hi : lo);
            sums[r] = half ? _mm256_add_epi32(sums[r], partial) : partial;
        }
    }
#endif
}
#endif // RWKV_Q4K_PACK4
#endif

template<bool Vnni>
__attribute__((always_inline)) inline void gemv(int n, float * s, const void * vx, const void * vy, int nc) {
    const int nb = n / QK_K;
    const auto * a = static_cast<const block_q8_K *>(vy);
    const auto * w = static_cast<const block_q4_Kx8 *>(vx);
    for (int col = 0; col < nc; col += 8, w += nb) {
        __m256 val = _mm256_setzero_ps(), sub = val;
        for (int k = 0; k < nb; ++k) {
            // Visit the next 1152-byte block at 64-byte intervals, within this task's columns.
#ifdef _WIN32
            const int ahead = 4;
#else
            const int ahead = 3;
#endif
            if ((int64_t)((nc - col) / 8) * nb - k > ahead) {
                const char * next = reinterpret_cast<const char *>(w + k + ahead);
                #pragma GCC unroll 18
                for (int offset = 0; offset < (int)sizeof(block_q4_Kx8); offset += 64) {
                    _mm_prefetch(next + offset, _MM_HINT_T0);
                }
            }
            __m256i dot = _mm256_setzero_si256(), mins = dot;
            #pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                const auto * q = w[k].qs + 256*i;
                const auto * x = a[k].qs + 64*i;
                __m128i lo, hi;
                scale_pair<Vnni && pack_four>(w[k].scales + 24*i, lo, hi);
                __m256i pair;
#ifdef RWKV_Q4K_VNNI
                if constexpr (Vnni) {
#ifdef RWKV_Q4K_PACK4
                    packed_dot<1>(q, x, lo, hi, &pair);
#else
                    pair = _mm256_add_epi32(dot_vnni<false,8>(q, x, lo), dot_vnni<true,8>(q, x+32, hi));
#endif
                } else
#endif
                {
                    pair = _mm256_add_epi32(dot32<false,8>(q, x, lo), dot32<true,8>(q, x+32, hi));
                }
                dot = _mm256_add_epi32(dot, pair);
                mins = _mm256_add_epi32(mins, _mm256_madd_epi16(sum_pairs(a[k].bsums + 4*i), corrections(lo, hi)));
            }
            // GEMV accumulates integers over the full 256 before scaling.
            const __m256 d = _mm256_set1_ps(a[k].d);
            val = apply_scale(val, dot, half8(w[k].d), d);
            sub = apply_scale(sub, mins, half8(w[k].dmin), d);
        }
        _mm256_storeu_ps(s + col, _mm256_sub_ps(val, sub));
    }
}

template<bool Vnni>
__attribute__((always_inline)) inline void gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK_K;
    const auto * a = static_cast<const block_q8_Kx4 *>(vy);
    for (int row = 0; row < nr; row += 4, a += nb) {
        const auto * w = static_cast<const block_q4_Kx8 *>(vx);
        for (int col = 0; col < nc; col += 8, w += nb) {
            __m256 val[4] = {}, sub[4] = {};
            for (int k = 0; k < nb; ++k) {
                const __m256 scale = half8(w[k].d), bias = half8(w[k].dmin);
#ifdef RWKV_Q4K_PACK4
                #pragma GCC unroll 1
#endif
                for (int i = 0; i < 4; ++i) {
                    const auto * q = w[k].qs + 256*i;
                    __m128i lo, hi;
                    scale_pair<Vnni && pack_four>(w[k].scales + 24*i, lo, hi);
                    const __m256i corr = corrections(lo, hi);
                    __m256i sums[4];
#ifdef RWKV_Q4K_VNNI
                    if constexpr (Vnni) {
#ifdef RWKV_Q4K_PACK4
                        packed_dot<4>(q, a[k].qs + 256*i, lo, hi, sums);
#else
                        four_tokens(q, a[k].qs + 256*i, lo, hi, sums);
#endif
                    }
#endif
                    for (int r = 0; r < 4; ++r) {
                        __m256i dot;
                        if constexpr (Vnni) {
                            dot = sums[r];
                        } else {
                            // The AVX2 fallback consumes each result immediately.
                            const auto * x = a[k].qs + 256*i + 8*r;
                            dot = _mm256_add_epi32(dot32<false,32>(q, x, lo), dot32<true,32>(q, x+128, hi));
                        }
                        const __m256i mins = _mm256_madd_epi16(sum_pairs(a[k].bsums + 16*i + 4*r), corr);
                        // GEMM rounds each pair of subblocks, unlike GEMV.
                        const __m256 d = _mm256_set1_ps(a[k].d[r]);
                        val[r] = apply_scale(val[r], dot, scale, d);
                        sub[r] = apply_scale(sub[r], mins, bias, d);
                    }
                }
            }
            for (int r = 0; r < 4; ++r) {
                _mm256_storeu_ps(s + (row+r)*bs + col, _mm256_sub_ps(val[r], sub[r]));
            }
        }
    }
}

#ifdef RWKV_Q4K_VNNI
#if !defined(_WIN32) || defined(RWKV_Q4K_PACK4)
RWKV_Q4K_VNNI void gemv_vnni(int n, float * s, const void * vx, const void * vy, int nc) {
    gemv<true>(n, s, vx, vy, nc);
}
#endif

RWKV_Q4K_VNNI void gemm_vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    gemm<true>(n, s, bs, vx, vy, nr, nc);
}
#endif
#ifdef RWKV_MOBILE_CPU_PAIR
// Two or three ordinary Q8_K rows. The four-way GEMM has different floating point
// grouping, so accumulate all 256 products as integers as in serial GEMV.
#ifdef RWKV_Q4K_VNNI
template <int Rows>
RWKV_Q4K_VNNI void verify_rows_q4(int n, float * s, size_t bs, const void * vx, const void * vy, int nc) {
    const int nb = n / QK_K;
    const auto * a = static_cast<const block_q8_K *>(vy);
    const auto * w = static_cast<const block_q4_Kx8 *>(vx);
    const __m256i mask = _mm256_set1_epi8(15);
    for (int col = 0; col < nc; col += 8, w += nb) {
        __m256 val[Rows] = {}, sub[Rows] = {};
        for (int k = 0; k < nb; ++k) {
            if ((int64_t)((nc-col)/8) * nb - k > 4) {
                const auto * next = reinterpret_cast<const char *>(w+k+4);
                #pragma GCC unroll 18
                for (int off=0; off<(int)sizeof(*w); off+=64) _mm_prefetch(next+off, _MM_HINT_T0);
            }
            __m256i dot[Rows] = {}, mins[Rows] = {};
            for (int i = 0; i < 4; ++i) {
                const auto * q = w[k].qs + 256*i;
                __m128i lo, hi;
                scale_pair<pack_four>(w[k].scales + 24*i, lo, hi);
                __m256i left[Rows] = {}, right[Rows] = {};
#ifndef RWKV_Q4K_PACK4
                __m256i upper_left[Rows] = {}, upper_right[Rows] = {};
#endif
                #pragma GCC unroll 8
                for (int j = 0; j < 8; ++j) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 32*j));
                    const __m256i u = _mm256_and_si256(raw, mask);
                    const __m256i v = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                    for (int r = 0; r < Rows; ++r) {
                        const auto * x = a[k+r*nb].qs + 64*i;
#ifdef RWKV_Q4K_PACK4
                        left[r]  = _mm256_dpbusd_avx_epi32(left[r],  u, broadcast4(x+4*j));
                        right[r] = _mm256_dpbusd_avx_epi32(right[r], v, broadcast4(x+4*j+32));
#else
                        const auto offset = 8*(j/2);
                        auto & acc = (j&1) ? right[r] : left[r];
                        acc = _mm256_dpbusd_avx_epi32(acc, u, broadcast8(x+offset));
                        auto & upper = (j&1) ? upper_right[r] : upper_left[r];
                        upper = _mm256_dpbusd_avx_epi32(upper, v, broadcast8(x+offset+32));
#endif
                    }
                }
                for (int r=0; r<Rows; ++r) {
#ifdef RWKV_Q4K_PACK4
                    auto pair = _mm256_add_epi32(_mm256_mullo_epi32(left[r], _mm256_cvtepu8_epi32(lo)),
                                                 _mm256_mullo_epi32(right[r], _mm256_cvtepu8_epi32(hi)));
#else
                    auto pair = _mm256_add_epi32(fold_pairs(left[r],right[r],lo),
                                                 fold_pairs(upper_left[r],upper_right[r],hi));
#endif
                    dot[r] = _mm256_add_epi32(dot[r],pair);
                    mins[r] = _mm256_add_epi32(mins[r],_mm256_madd_epi16(sum_pairs(a[k+r*nb].bsums+4*i),corrections(lo,hi)));
                }
            }
            for (int r=0; r<Rows; ++r) {
                const auto d = _mm256_set1_ps(a[k+r*nb].d);
                val[r] = apply_scale(val[r],dot[r],half8(w[k].d),d);
                sub[r] = apply_scale(sub[r],mins[r],half8(w[k].dmin),d);
            }
        }
        for (int r=0; r<Rows; ++r) _mm256_storeu_ps(s+r*bs+col,_mm256_sub_ps(val[r],sub[r]));
    }
}
#endif
// Four verified positions have a packed Q8_Kx4 input. Retain integer
// accumulators for a whole superblock, just like independent GEMVs.
#ifdef RWKV_Q4K_VNNI
RWKV_Q4K_VNNI void verify_four(int n, float * s, size_t bs, const void * vx, const void * vy, int nc) {
    const int nb = n / QK_K;
    const auto * a = static_cast<const block_q8_Kx4 *>(vy);
    const auto * w = static_cast<const block_q4_Kx8 *>(vx);
    for(int col=0;col<nc;col+=8,w+=nb) {
        __m256 val[4]={}, sub[4]={};
        for(int k=0;k<nb;++k){
            if ((int64_t)((nc-col)/8) * nb - k > 4) {
                const auto * next = reinterpret_cast<const char *>(w+k+4);
                #pragma GCC unroll 18
                for (int off=0; off<(int)sizeof(*w); off+=64) _mm_prefetch(next+off, _MM_HINT_T0);
            }
            __m256i dot[4]={}, mins[4]={};
            for(int i=0;i<4;++i){
                const auto * q=w[k].qs+256*i;
                __m128i lo,hi;
                scale_pair<pack_four>(w[k].scales+24*i,lo,hi);
                const __m256i corr=corrections(lo,hi);
                __m256i sums[4];
#ifdef RWKV_Q4K_PACK4
                packed_dot<4>(q, a[k].qs+256*i,lo,hi,sums);
#else
                four_tokens(q,a[k].qs+256*i,lo,hi,sums);
#endif
                for(int r=0;r<4;++r){
                    dot[r]=_mm256_add_epi32(dot[r],sums[r]);
                    mins[r]=_mm256_add_epi32(mins[r], _mm256_madd_epi16(sum_pairs(a[k].bsums+16*i+4*r),corr));
                }
            }
            for(int r=0;r<4;++r){
                const __m256 d=_mm256_set1_ps(a[k].d[r]);
                val[r]=apply_scale(val[r],dot[r],half8(w[k].d),d);
                sub[r]=apply_scale(sub[r],mins[r],half8(w[k].dmin),d);
            }
        }
        for(int r=0;r<4;++r)_mm256_storeu_ps(s+r*bs+col,_mm256_sub_ps(val[r],sub[r]));
    }
}
#endif
#endif
} // namespace
#ifdef RWKV_MOBILE_CPU_PAIR
extern "C" void rwkv_q4k_verify_two(int,float *,size_t,const void *,const void *,int);
extern "C" void rwkv_q4k_verify_three(int,float *,size_t,const void *,const void *,int);
void rwkv_q4k_verify_two(int n,float * s,size_t bs,const void * vx,const void * vy,int nc) {
#ifdef RWKV_Q4K_VNNI
    if (has_vnni()) return verify_rows_q4<2>(n,s,bs,vx,vy,nc);
#endif
    const auto * a = static_cast<const block_q8_K *>(vy);
    gemv<false>(n,s,vx,a,nc);
    gemv<false>(n,s+bs,vx,a+n/QK_K,nc);
}

void rwkv_q4k_verify_three(int n,float * s,size_t bs,const void * vx,const void * vy,int nc) {
#ifdef RWKV_Q4K_VNNI
    if (has_vnni()) return verify_rows_q4<3>(n,s,bs,vx,vy,nc);
#endif
    const auto * a = static_cast<const block_q8_K *>(vy);
    gemv<false>(n,s,vx,a,nc);
    gemv<false>(n,s+bs,vx,a+n/QK_K,nc);
    gemv<false>(n,s+2*bs,vx,a+2*(n/QK_K),nc);
}

extern "C" bool rwkv_q4k_has_four();
bool rwkv_q4k_has_four() {
#ifdef RWKV_Q4K_VNNI
    return has_vnni();
#else
    return false;
#endif
}
extern "C" bool rwkv_verify_four(int,float *,size_t,const void *,const void *,int);
bool rwkv_verify_four(int n,float * s,size_t bs,const void * vx,const void * vy,int nc) {
#ifdef RWKV_Q4K_VNNI
    if (has_vnni()) {
        verify_four(n,s,bs,vx,vy,nc);
        return true;
    }
#endif
    return false;
}
#endif

// Called at model load by the matching private copy of repack.cpp.
// Use the same cached capability test as both kernels, including in fallback builds.
extern "C" int rwkv_q4k_interleave();
extern "C" int rwkv_q4k_interleave() {
#if defined(RWKV_Q4K_VNNI) && defined(RWKV_Q4K_PACK4)
    if (has_vnni()) return 4;
#endif
    return 8;
}

extern "C" void rwkv_q4k_gemv(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
extern "C" void rwkv_q4k_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

void rwkv_q4k_gemv(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (nr != 1 || n % QK_K || nc % 8) {
        return ggml_gemv_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
    }
#if defined(RWKV_Q4K_VNNI) && (!defined(_WIN32) || defined(RWKV_Q4K_PACK4))
    if (has_vnni()) return gemv_vnni(n, s, vx, vy, nc);
#endif
    gemv<false>(n, s, vx, vy, nc);
}

void rwkv_q4k_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (nr % 4 || n % QK_K || nc % 8) {
        return ggml_gemm_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
    }
#ifdef RWKV_Q4K_VNNI
    if (has_vnni()) return gemm_vnni(n, s, bs, vx, vy, nr, nc);
#endif
    gemm<false>(n, s, bs, vx, vy, nr, nc);
}
