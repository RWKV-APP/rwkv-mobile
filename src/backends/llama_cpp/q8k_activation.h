#pragma once
// Exact Q8_K activation conversion. Retain the sign of the first maximum,
// and the scalar path's rounding and 16-element correction sums.
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
#include <float.h>
#include <math.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
static inline __m256 rwkv_abs8(__m256 x) {
    return _mm256_andnot_ps(_mm256_set1_ps(-0.f), x);
}
static inline __m256i rwkv_bytes32(const float * x, __m256 scale) {
    const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x),scale));
    const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+8),scale));
    const __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+16),scale));
    const __m256i d = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+24),scale));
    const __m256i bytes = _mm256_packs_epi16(_mm256_packs_epi32(a,b),_mm256_packs_epi32(c,d));
    return _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0,4,1,5,2,6,3,7));
}
#else
#include <arm_neon.h>
static inline int8x16_t rwkv_bytes16(const float * x, float scale) {
    int16x8_t a = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x),scale))),
                                vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+4),scale))));
    int16x8_t b = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+8),scale))),
                                vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+12),scale))));
    return vcombine_s8(vqmovn_s16(a),vqmovn_s16(b));
}
#endif
static inline void rwkv_quantize_q8k(const float * x, block_q8_K * y, int64_t k) {
    for (int64_t offset = 0; offset < k; offset += QK_K, x += QK_K, ++y) {
        float peak=0;
#if defined(__AVX2__)
        __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;
        __m256 invalid=a;
        for (int j=0;j<QK_K;j+=32) {
            const __m256 r0=rwkv_abs8(_mm256_loadu_ps(x+j));
            const __m256 r1=rwkv_abs8(_mm256_loadu_ps(x+j+8));
            const __m256 r2=rwkv_abs8(_mm256_loadu_ps(x+j+16));
            const __m256 r3=rwkv_abs8(_mm256_loadu_ps(x+j+24));
            a=_mm256_max_ps(a,r0); b=_mm256_max_ps(b,r1); c=_mm256_max_ps(c,r2); d=_mm256_max_ps(d,r3);
            invalid=_mm256_or_ps(invalid,_mm256_or_ps(_mm256_cmp_ps(r0,r1,_CMP_UNORD_Q),_mm256_cmp_ps(r2,r3,_CMP_UNORD_Q)));
        }
        const __m256 v=_mm256_max_ps(_mm256_max_ps(a,b),_mm256_max_ps(c,d));
        __m128 m=_mm_max_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        m=_mm_max_ps(m,_mm_movehl_ps(m,m));
        peak=_mm_cvtss_f32(_mm_max_ss(m,_mm_movehdup_ps(m)));
        if (_mm256_movemask_ps(invalid) || !(peak>=FLT_MIN*128.f && peak<=FLT_MAX/2.f)) {
            quantize_row_q8_K_ref(x,y,QK_K);continue;
        }
        const __m256 lim=_mm256_set1_ps(peak);
        for (int j=0;j<QK_K;j+=8) {
            const unsigned mask=(unsigned)_mm256_movemask_ps(_mm256_cmp_ps(rwkv_abs8(_mm256_loadu_ps(x+j)),lim,_CMP_EQ_OQ));
            if(mask){peak=x[j+__builtin_ctz(mask)];break;}
        }
        const float scale=-127.f/peak;
        const __m256 factor=_mm256_set1_ps(scale);
        for(int j=0;j<QK_K;j+=32){
            const __m256i q=rwkv_bytes32(x+j,factor);
            _mm256_storeu_si256((__m256i *)(y->qs+j),q);
            const __m256i pairs=_mm256_maddubs_epi16(_mm256_set1_epi8(1),q);
            __m128i sum=_mm_hadd_epi16(_mm256_castsi256_si128(pairs),_mm256_extracti128_si256(pairs,1));
            sum=_mm_hadd_epi16(sum,sum);
            sum=_mm_hadd_epi16(sum,sum);
            const int word=_mm_cvtsi128_si32(sum);
            memcpy(y->bsums+j/16,&word,4);
        }
#else
        float32x4_t a=vdupq_n_f32(0),b=a,c=a,d=a;
        for(int j=0;j<QK_K;j+=16){
            a=vmaxq_f32(a,vabsq_f32(vld1q_f32(x+j)));
            b=vmaxq_f32(b,vabsq_f32(vld1q_f32(x+j+4)));
            c=vmaxq_f32(c,vabsq_f32(vld1q_f32(x+j+8)));
            d=vmaxq_f32(d,vabsq_f32(vld1q_f32(x+j+12)));
        }
        peak=vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d)));
        if(!(peak>=FLT_MIN*128.f && peak<=FLT_MAX/2.f)){quantize_row_q8_K_ref(x,y,QK_K);continue;}
        for(int j=0;j<QK_K;j+=4){
            const uint32x4_t hits=vceqq_f32(vabsq_f32(vld1q_f32(x+j)),vdupq_n_f32(peak));
            if(!vmaxvq_u32(hits))continue;
            for(int lane=0;lane<4;++lane)if(fabsf(x[j+lane])==peak){peak=x[j+lane];break;}
            break;
        }
        const float scale=-127.f/peak;
        for(int j=0;j<QK_K;j+=16){
            const int8x16_t q=rwkv_bytes16(x+j,scale);
            vst1q_s8(y->qs+j,q);
            y->bsums[j/16]=vaddlvq_s8(q);
        }
#endif
        y->d=1.f/scale;
    }
}
#endif
