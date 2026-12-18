#pragma once
#if defined(__ANDROID__) && defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8)
// Both callers check ASIMDDP. Specialize the two common shapes so the
// compiler can keep activation sums and weight fragments in registers.
__attribute__((target("dotprod"),always_inline))
static inline void rwkv_q4k_tile(int n, float * restrict s, size_t bs, const void * vx, size_t bx,
                              const void * vy, size_t by,int count) {
    const block_q8_K * y[2] = { vy, count==2 ? (const block_q8_K *)((const char *)vy+by) : vy };
    for (int row=0;row<count;row++) {
        const block_q4_K * x=(const block_q4_K *)((const char *)vx+row*bx);
        float acc[2]={0,0};
        for(int i=0;i<n/QK_K;++i) {
            uint32_t v[3],lo[2],hi[2];
            memcpy(v,x[i].scales,12);
            lo[0]=v[0]&0x3f3f3f3f;
            lo[1]=(v[2]&0x0f0f0f0f)|(((v[0]>>6)&0x03030303)<<4);
            hi[0]=v[1]&0x3f3f3f3f;
            hi[1]=((v[2]>>4)&0x0f0f0f0f)|(((v[1]>>6)&0x03030303)<<4);
            const uint8_t * scales=(const uint8_t *)lo;
            const int16x8_t mins=vreinterpretq_s16_u16(vmovl_u8(vld1_u8((const uint8_t *)hi)));
            const float d=GGML_CPU_FP16_TO_FP32(x[i].d);
            const float dm=GGML_CPU_FP16_TO_FP32(x[i].dmin);
            int32x4_t sums[2]={vdupq_n_s32(0),vdupq_n_s32(0)};
            for(int j=0;j<4;++j) {
                const uint8x16_t a=vld1q_u8(x[i].qs+32*j),b=vld1q_u8(x[i].qs+32*j+16);
                const int8x16_t a0=vreinterpretq_s8_u8(vandq_u8(a,vdupq_n_u8(15)));
                const int8x16_t b0=vreinterpretq_s8_u8(vandq_u8(b,vdupq_n_u8(15)));
                const int8x16_t a1=vreinterpretq_s8_u8(vshrq_n_u8(a,4));
                const int8x16_t b1=vreinterpretq_s8_u8(vshrq_n_u8(b,4));
                for(int col=0;col<count;++col) {
                    const int8_t * p=y[col][i].qs+64*j;
                    int32x4_t u=vdotq_s32(vdupq_n_s32(0),a0,vld1q_s8(p));
                    int32x4_t w=vdotq_s32(vdupq_n_s32(0),a1,vld1q_s8(p+32));
                    u=vdotq_s32(u,b0,vld1q_s8(p+16));
                    w=vdotq_s32(w,b1,vld1q_s8(p+48));
                    sums[col]=vmlaq_n_s32(sums[col],u,scales[2*j]);
                    sums[col]=vmlaq_n_s32(sums[col],w,scales[2*j+1]);
                }
            }
            for(int col=0;col<count;++col) {
                const int16_t * z=y[col][i].bsums;
                const int16x8_t t=vpaddq_s16(vld1q_s16(z),vld1q_s16(z+8));
                const int32x4_t minprod=vaddq_s32(vmull_s16(vget_low_s16(t),vget_low_s16(mins)),
                                                vmull_s16(vget_high_s16(t),vget_high_s16(mins)));
                acc[col]-=(y[col][i].d*dm)*vaddvq_s32(minprod);
                acc[col]+=(y[col][i].d*d)*vaddvq_s32(sums[col]);
            }
        }
        s[row]=acc[0];if(count==2)s[row+bs]=acc[1];
    }
}
__attribute__((target("dotprod")))
static void rwkv_q4k_two_cols(int n, float * restrict s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by) {
    rwkv_q4k_tile(n,s,bs,vx,bx,vy,by,2);
}
void rwkv_q4k_single(int n, float * restrict s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
__attribute__((target("dotprod")))
void rwkv_q4k_single(int n, float * restrict s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    assert(nrc == 1);
    (void)nrc;
    rwkv_q4k_tile(n,s,bs,vx,bx,vy,by,1);
}

__attribute__((target("dotprod"),always_inline))
static inline void rwkv_q6k_tile(int n, float * restrict s, size_t bs, const void * vx, size_t bx,
                          const void * vy, size_t by, int count) {
    const block_q8_K * y[2] = {vy, count==2 ? (const block_q8_K *)((const char *)vy+by) : vy};
    for(int row=0; row<count; ++row) {
        const block_q6_K * x=(const block_q6_K *)((const char *)vx+row*bx);
        float acc[2]={0,0};
        for(int i=0;i<n/QK_K;++i) {
            int32x4_t dots[2]={vdupq_n_s32(0),vdupq_n_s32(0)};
            for(int j=0;j<2;++j){
                const uint8x16_t h0=vld1q_u8(x[i].qh+j*32),h1=vld1q_u8(x[i].qh+j*32+16);
                const uint8x16_t l[4]={vld1q_u8(x[i].ql+j*64),vld1q_u8(x[i].ql+j*64+16),
                                       vld1q_u8(x[i].ql+j*64+32),vld1q_u8(x[i].ql+j*64+48)};
                const uint8x16_t mask=vdupq_n_u8(48);
                const uint8x16_t high[8]={vshlq_n_u8(h0,4),vshlq_n_u8(h1,4),vshlq_n_u8(h0,2),vshlq_n_u8(h1,2),
                                          h0,h1,vshrq_n_u8(h0,2),vshrq_n_u8(h1,2)};
                #pragma clang loop unroll(full)
                for(int k=0;k<8;++k){
                    const uint8x16_t lo=k<4?vandq_u8(l[k],vdupq_n_u8(15)):vshrq_n_u8(l[k-4],4);
                    const int8x16_t q=vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo,vandq_u8(high[k],mask))),vdupq_n_s8(32));
                    for(int col=0;col<count;++col){
                        const int8x16_t a=vld1q_s8(y[col][i].qs+128*j+16*k);
                        const int32x4_t d=vdotq_s32(vdupq_n_s32(0),q,a);
                        dots[col]=vmlaq_n_s32(dots[col],d,x[i].scales[8*j+k]);
                    }
                }
            }
            const float wd=GGML_CPU_FP16_TO_FP32(x[i].d);
            for(int col=0;col<count;++col) acc[col]+=wd*y[col][i].d*vaddvq_s32(dots[col]);
        }
        s[row]=acc[0];
        if(count==2)s[row+bs]=acc[1];
    }
}
__attribute__((target("dotprod")))
static void rwkv_q6k_rows(int n, float * restrict s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by) {
    rwkv_q6k_tile(n,s,bs,vx,bx,vy,by,2);
}
void rwkv_q6k_single(int n, float * restrict s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
__attribute__((target("dotprod")))
void rwkv_q6k_single(int n, float * restrict s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    assert(nrc == 1);
    (void)nrc;
    rwkv_q6k_tile(n,s,bs,vx,bx,vy,by,1);
}

#endif
