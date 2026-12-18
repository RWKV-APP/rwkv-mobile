// RWKV7 G1m 2.9B. NT is 1 for decode or 2..4 for speculative verification.
// One SIMD group owns adjacent output rows. All positions share each weight fetch.
#include <metal_stdlib>
#ifndef MLX_MATH
#define MLX_MATH 0
#endif
using namespace metal;
#if AIR_DRAFT
constant uint D = 768;
#else
constant uint D = 2560;
#endif
#define IN(i,x) const device half *x [[buffer(i)]]
#define OUT(i,x) device half *x [[buffer(i)]]
#define ID uint i [[thread_position_in_grid]]
// Prefill uses runtime lengths and full tiles. Only real prompt rows
// can update the recurrent matrix or either token-shift buffer.
#if PREFILL
#define LENGTH constant uint &length [[buffer(16)]]
#define LIMIT , LENGTH
#else
#define LIMIT
#endif
#define LANE uint lane [[thread_index_in_simdgroup]]

// Only the FFN contraction has a width of 10240. Decode and prefill must
// interpret the same resident weights, including one-token prefill tails.
template<uint K>
inline uint packetIndex(uint row, uint k) {
#if INTERLEAVE
    if (K == 10240)
        return ((row / INTERLEAVE) * (K / 8) + k / 8) * INTERLEAVE + row % INTERLEAVE;
#endif
    return (row * K + k) / 8;
}

template<uint K, uint ROWS, bool RELU, bool ADD = false, bool SQUARE = false>
inline void q6(const device half *x, const device ushort *w,
               const device half *scale, const device half *bias, device half *y,
               uint lane, uint row, uint n) {
    float accum[ROWS][NT] = {};
    for (uint k = lane * 8; k < K; k += 256) {
        float sum[NT] = {}, a[NT][8];
        for (uint t = 0; t < NT; ++t) {
            auto p = x + t * K + k;
            for (uint j = 0; j < 8; j += 4) {
                sum[t] += p[j] + p[j+1] + p[j+2] + p[j+3];
                a[t][j] = p[j];
                a[t][j+1] = p[j+1] / 64.f;
                a[t][j+2] = p[j+2] / 16.f;
                a[t][j+3] = p[j+3] / 4.f;
            }
        }
        if (RELU) {
            bool empty = true;
            for (uint t = 0; t < NT; ++t) empty = empty && sum[t] == 0;
            if (empty) continue;
        }
        for (uint r = 0; r < ROWS; ++r) {
            uint index = (row + r) * K + k;
            auto ptr = w + packetIndex<K>(row + r, k) * 3;
            ushort lo = ptr[0], mid = ptr[1], hi = ptr[2];
            uchar bytes[6] = {uchar(lo), uchar(lo>>8), uchar(mid), uchar(mid>>8), uchar(hi), uchar(hi>>8)};
            for (uint t = 0; t < NT; ++t) {
                float product = 0;
                for (uint j = 0; j < 2; ++j) {
                    auto v = a[t] + 4 * j;
                    auto b = bytes + 3 * j;
                    product += (b[0] & 63) * v[0];
                    product += (b[0] & 192) * v[1];
                    product += (b[1] & 15) * (256.f * v[1]);
                    product += (b[1] & 240) * v[2];
                    product += (b[2] & 3) * (256.f * v[2]);
                    product += (b[2] & 252) * v[3];
                }
                accum[r][t] += float(scale[index / 64]) * product + sum[t] * float(bias[index / 64]);
            }
        }
    }
    for (uint t = 0; t < NT; ++t) {
        for (uint r = 0; r < ROWS; ++r) {
            float result = simd_sum(accum[r][t]);
            if (!lane) {
                uint index = t * n + row + r;
                half v = half(result);
                if (SQUARE) {
                    v = max(0.h, v);
                    v *= v;
                }
                if (ADD) v += y[index];
                y[index] = v;
            }
        }
    }
}

#define Q6(NAME,K,R,SPARSE,ADD,SQUARE) \
kernel void NAME(IN(0,x), const device ushort *w [[buffer(1)]], IN(2,s), IN(3,b), OUT(4,y), \
                 ID, LANE, uint threads [[threads_per_grid]]) { \
    q6<K,R,SPARSE,ADD,SQUARE>(x,w,s,b,y,lane,(i/32)*R,(threads/32)*R); \
}
Q6(project,2560,2,false,false,false)
Q6(outputAdd,2560,2,false,true,false)
Q6(expandSquared,2560,2,false,false,true)
#ifndef FFN_ROWS
#define FFN_ROWS 8
#endif
Q6(contractAdd,10240,FFN_ROWS,true,true,false)

// Each SIMD group still computes the same two output rows as project.
// Independently bound projections share a dispatch without packing weights.
#define INPUTS(B,X,W,S,A,Y) IN(B,X), const device ushort *W [[buffer(B+1)]], \
                             IN(B+2,S), IN(B+3,A), OUT(B+4,Y)
kernel void triple(INPUTS(0,x0,w0,s0,b0,y0), INPUTS(5,x1,w1,s1,b1,y1),
                   INPUTS(10,x2,w2,s2,b2,y2), ID, LANE, uint threads [[threads_per_grid]]) {
    uint row = (i / 32) * 2;
    // R/K/V have D rows each. The three low-rank projections use 96, 96, 320.
    uint n = threads == 3 * D * 16 ? D : 96;
    if (row < n) q6<D,2,false>(x0,w0,s0,b0,y0,lane,row,n);
    else if (row < 2*n) q6<D,2,false>(x1,w1,s1,b1,y1,lane,row-n,n);
    else q6<D,2,false>(x2,w2,s2,b2,y2,lane,row-2*n,n == D ? D : 320);
}
#undef INPUTS

kernel void embed(const device uchar *w [[buffer(0)]], IN(1,s), IN(2,b),
                  const device uint *tokens [[buffer(3)]], OUT(4,y), ID) {
    uint j = tokens[i / D] * D + i % D;
    // Embedding parameters and output use BF16, unlike the FP16 blocks.
    float h = float(w[j]) * float(s[j / 64]) + float(b[j / 64]);
    uint u = as_type<uint>(h);
    y[i] = half(as_type<float>((u + 0x7fff + ((u >> 16) & 1u)) & 0xffff0000u));
}

inline float reduce320(float x, threadgroup float *tmp, uint lane, uint group) {
    x = simd_sum(x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) tmp[group] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < D/256 ? tmp[lane] : 0.f);
}

inline void normalize(const device half *x, const device half *w, const device half *b,
                      device half *y, uint t, uint lid, uint lane, threadgroup float *tmp, bool wide) {
    uint base = t * D + 8 * lid;
    float a[8], sum = 0, ss = 0;
#if MLX_MATH
    // Reproduce the reference reduction tree and fused sum of squares.
    for (int j = 7; j >= 0; --j) { a[j] = x[base+j]; sum += a[j]; }
    float mean = reduce320(sum,tmp,lane,lid/32) * (1.f / D);
    for (int j = 7; j >= 0; --j) { a[j] -= mean; ss = fma(a[j], a[j], ss); }
    float inv = precise::rsqrt(fma(reduce320(ss,tmp,lane,lid/32), 1.f / D, 1e-5f));
#else
    for (uint j = 0; j < 8; ++j) { a[j] = x[base+j]; sum += a[j]; }
    float mean = reduce320(sum,tmp,lane,lid/32) / D;
    for (uint j = 0; j < 8; ++j) { a[j] -= mean; ss += a[j] * a[j]; }
    float inv = precise::rsqrt(reduce320(ss,tmp,lane,lid/32) / D + 1e-5f);
#endif
    for (uint j = 0; j < 8; ++j) {
        uint d = 8*lid+j;
        y[base+j] = wide ? half(a[j]*inv * float(w[d]) + float(b[d])) : half(a[j]*inv) * w[d] + b[d];
    }
}

kernel void norm(IN(0,x), IN(1,w), IN(2,b), OUT(3,y), LANE,
                 uint t [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float tmp[10];
    normalize(x,w,b,y,t,lid,lane,tmp,false);
}

kernel void preNorm(IN(0,x), IN(1,w), IN(2,b), OUT(3,y), LANE,
                 uint t [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float tmp[10];
    normalize(x,w,b,y,t,lid,lane,tmp,true);
}

// Each speculative row owns a complete, separately committable state.
#if NT >= 3
#define EXTRA_STATES(i) , OUT(i,third), OUT(i+1,fourth)
#define SNAPSHOT(t) ((t) == 0 ? first : (t) == 1 ? second : (t) == 2 ? third : fourth)
#else
#define EXTRA_STATES(i)
#define SNAPSHOT(t) ((t) == 0 ? first : second)
#endif

kernel void timeMix(IN(0,x), IN(1,old), OUT(2,first), OUT(3,second),
                    IN(4,r), IN(5,k), IN(6,v), IN(7,a), IN(8,w), IN(9,g),
                    OUT(10,xr), OUT(11,xk), OUT(12,xv), OUT(13,xa), OUT(14,xw), OUT(15,xg) EXTRA_STATES(16), ID LIMIT) {
    #pragma clang fp contract(off)
    uint d = i % D;
    half u = x[i], delta = (i < D ? old[d] : x[i-D]) - u;
#if PREFILL
    if (i / D == length - 1) first[d] = u;
#else
    SNAPSHOT(i / D)[d] = u;
#endif
    xr[i] = u + delta * r[d];
    xk[i] = u + delta * k[d];
    xv[i] = u + delta * v[d];
    xa[i] = u + delta * a[d];
    xw[i] = u + delta * w[d];
    xg[i] = u + delta * g[d];
}

kernel void channelMix(IN(0,x), IN(1,old), OUT(2,first), OUT(3,second), IN(4,k), OUT(5,y) EXTRA_STATES(6), ID LIMIT) {
    #pragma clang fp contract(off)
    uint d = i % D;
    half u = x[i], delta = (i < D ? old[d] : x[i-D]) - u;
#if PREFILL
    if (i / D == length - 1) first[d] = u;
#else
    SNAPSHOT(i / D)[d] = u;
#endif
    y[i] = u + delta * k[d];
}

inline half sig(half x) { half y = 1.h / (1.h + exp(-abs(x))); return x < 0 ? 1.h - y : y; }

kernel void activate(OUT(0,w), OUT(1,g), ID, uint threads [[threads_per_grid]]) {
#if MLX_MATH
    if (i < threads / 320 * 96) w[i] = precise::tanh(w[i]);
#else
    if (i < threads / 320 * 96) w[i] = half(tanh(float(w[i])));
#endif
    g[i] = sig(g[i]);
}

kernel void up96(IN(0,x), IN(1,w), IN(2,b), OUT(3,y), ID, LANE) {
    uint row = i / 32;
    for (uint t = 0; t < NT; ++t) {
        float h = 0;
#if MLX_MATH
        // Four values per lane, zero-filled to 128, then a shuffle tree.
        if (lane < 24) {
            float4 z;
            for (uint u = 0; u < 4; ++u) {
                uint j = lane * 4 + u;
                z[u] = float(w[96*row+j]) * float(x[96*t+j]);
            }
            h = z.w + z.z + z.y + z.x;
        }
        for (ushort stride = 16; stride; stride >>= 1)
            h += simd_shuffle_down(h, stride);
#else
        for (uint j = lane * 3; j < lane * 3 + 3; ++j)
            h += float(w[96*row+j]) * float(x[96*t+j]);
        h = simd_sum(h);
#endif
        if (!lane) y[t*D+row] = half(h) + b[row];
    }
}

// Decode and short-prompt matrix-vector paths share their reduction order.
// A 64-wide row in MLX mode fits in four lanes of 16 coefficients each.
template<uint K>
inline void q8Row(const device half *x, const device uchar *w,
                  const device half *s, const device half *b,
                  device half *y, uint row, uint lane) {
    if (MLX_MATH && K == 64) {
        float product = 0, sum = 0;
        for (uint j = (lane % 4) * 16; j < (lane % 4 + 1) * 16; ++j) {
            float a = x[j];
            sum += a;
            product += a * float(w[row*K+j]);
        }
        float h = quad_sum(product * float(s[row]) + sum * float(b[row]));
        if (lane % 4 == 0) y[row] = half(h);
        return;
    }
    float h = 0;
    for (uint j = lane * 4; j < K; j += 128) {
        uint base = row * K + j;
        float a = x[j], c = x[j+1], d = x[j+2], e = x[j+3];
        h += (a*w[base] + c*w[base+1] + d*w[base+2] + e*w[base+3]) * float(s[base/64])
             + (a+c+d+e) * float(b[base/64]);
    }
    h = simd_sum(h);
    if (!lane) y[row] = half(h);
}

kernel void up64(IN(0,x), const device uchar *w [[buffer(1)]], IN(2,s), IN(3,b), OUT(4,y), ID, LANE) {
    for (uint t = 0; t < NT; ++t)
        q8Row<64>(x + t*64, w, s, b, y + t*D, i / (MLX_MATH ? 4 : 32), lane);
}

kernel void up320(IN(0,x), const device uchar *w [[buffer(1)]], IN(2,s), IN(3,b), OUT(4,y), ID, LANE) {
    for (uint t = 0; t < NT; ++t)
        q8Row<320>(x + t*320, w, s, b, y + t*D, i / 32, lane);
}

kernel void blend(OUT(0,v), IN(1,v0), IN(2,scale), IN(3,bias), ID) {
    #pragma clang fp contract(off)
    v[i] += (v0[i] - v[i]) * sig(scale[i] + bias[i % D]);
}

kernel void prepare(IN(0,k), IN(1,kk), IN(2,ka), IN(3,rate), IN(4,decay),
                    OUT(5,key), device float *a [[buffer(6)]], device float *b [[buffer(7)]], OUT(8,w), ID, LANE) {
    #pragma clang fp contract(off)
    uint base = (i / 32) * 64 + lane * 2;
    half p = k[base] * kk[base % D], q = k[base+1] * kk[(base+1) % D];
#if MLX_MATH
    // Match FP16 rounding after every add in this 64-element reduction.
    half energy = 0;
    if (!lane) {
        for (uint j = base; j < base + 64; ++j) {
            half item = k[j] * kk[j % D];
            energy += item * item;
        }
    }
    half len = max(half(1e-7f), sqrt(simd_broadcast_first(energy)));
#else
    half len = max(half(1e-7f), half(sqrt(simd_sum(float(p*p) + float(q*q)))));
#endif
    for (uint j = base; j < base+2; ++j) {
        float n = float(j == base ? p : q) / float(len);
        half iclr = sig(rate[j]);
        a[j] = -n;
        b[j] = n * iclr;
        key[j] = k[j] * (1.h + (iclr - 1.h) * ka[j % D]);
        w[j] = half(exp(-0.606531f * float(sig(decay[j]))));
    }
}

// Speculative steps round through FP16 between positions.
// Each prefix is a complete rollback point, including both token-shift buffers.
kernel void recurrent(IN(0,r), IN(1,w), IN(2,k), IN(3,v), const device float *a [[buffer(4)]], const device float *b [[buffer(5)]],
                      IN(6,old), OUT(7,first), OUT(8,second), OUT(9,y) EXTRA_STATES(10), ID, LANE LIMIT) {
#if MLX_MATH && PREFILL
    #pragma clang fp contract(off)
#endif
    uint row = (i / 32) * 8, col = 2 * lane;
    uint pos = (row/64)*64 + col;
    float2 m[8];
    for (uint u = 0; u < 8; ++u) {
        uint index = (row+u)*64+col;
        m[u] = float2(old[index],old[index+1]);
    }
#if PREFILL
    uint steps = length;
#else
    uint steps = NT;
#endif
    for (uint t = 0; t < steps; ++t) {
        uint j = t*D+pos;
        float2 av(a[j],a[j+1]), bv(b[j],b[j+1]), kv(k[j],k[j+1]);
        float2 wv(w[j],w[j+1]), rv(r[j],r[j+1]);
#if PREFILL
        auto next = first;
#else
        auto next = SNAPSHOT(t);
#endif
        for (uint u = 0; u < 8; ++u) {
#if MLX_MATH && PREFILL
            // Keep the decay multiply separate before the fused update.
            // This matters while the recurrent state is still FP32.
            float sa = simd_sum(fma(m[u].y, av.y, m[u].x * av.x));
            float2 decayed = m[u] * wv + float2(half2(kv) * v[t*D+row+u]);
            m[u] = fma(float2(sa), bv, decayed);
            float h = simd_sum(fma(m[u].y, rv.y, m[u].x * rv.x));
#else
            float sa = simd_sum(dot(m[u],av));
            // The key/value product rounds to half before the FP32 update.
            m[u] = m[u] * wv + float2(half2(kv) * v[t*D+row+u]) + sa * bv;
            float h = simd_sum(dot(m[u],rv));
#endif
            if (!lane) y[t*D+row+u] = half(h);
#if PREFILL
            // A multi-token MLX call retains FP32 matrix state inside the chunk.
            if (t + 1 < steps) continue;
#endif
            uint index = (row+u)*64+col;
            half2 rounded = half2(m[u]);
            next[index] = rounded.x;
            next[index+1] = rounded.y;
            m[u] = float2(rounded);
        }
    }
#if PREFILL
    if (!lane) {
        for (uint t = length; t < ((length + TILE - 1) / TILE) * TILE; ++t)
            for (uint u = 0; u < 8; ++u) y[t*D+row+u] = 0;
    }
#endif
}

kernel void post(IN(0,h), IN(1,r), IN(2,k), IN(3,rk), IN(4,v), IN(5,gate),
                 IN(6,scale), IN(7,bias), OUT(8,out), ID, LANE) {
    #pragma clang fp contract(off)
    uint j = (i/32)*64 + lane*2;
    // Match the eight adjacent values used per lane by layer normalization.
    float sum = 0, ss = 0, a[8];
    for (uint step = 0; step < 8; ++step) {
        uint u = MLX_MATH ? 7 - step : step;
        a[u] = lane < 8 ? h[(j / 64) * 64 + lane * 8 + u] : 0;
        sum += a[u];
    }
    float mean = simd_sum(sum) / 64;
    for (uint step = 0; step < 8; ++step) {
        uint u = MLX_MATH ? 7 - step : step;
        float val = a[u] - mean;
        ss = fma(val, val, ss);
    }
    float inv = precise::rsqrt(simd_sum(lane < 8 ? ss : 0.f) / 64 + 0.00064f);
#if PREFILL
    half ratio = rk[j / 64]; // Already reduced by ratios.
#else
    // The short per-head reduction rounds each add in FP16. Promoting the
    // running total to float changes the residual even on the first token.
    half ratio = 0;
    for (uint col = 0; col < 64; ++col) {
        uint p = (j / 64) * 64 + col;
        ratio += r[p] * k[p] * rk[p % D];
    }
#endif
    for (uint u = j; u < j+2; ++u) {
        half z = scale[u % D] * half((float(h[u]) - mean)*inv) + bias[u % D];
        out[u] = (z + ratio * v[u]) * gate[u];
    }
}

#if PREFILL
#include <metal_simdgroup_matrix>
// Accumulate one head per thread instead of repeating the same serial
// reduction across an entire SIMD group for every prompt position.
kernel void ratios(IN(0,r), IN(1,k), IN(2,rk), OUT(3,out), ID) {
    #pragma clang fp contract(off)
    half sum = 0;
    for (uint u = 0; u < 64; ++u) {
        uint j = i * 64 + u;
        sum += r[j] * k[j] * rk[j % D];
    }
    out[i] = sum;
}

// Load activations directly into SIMD matrices. Alternate two unpacked
// weight tiles so the barrier that publishes tile i also protects tile i-1
// from being overwritten at i+1. All four SIMD groups cross each barrier.
// Specialize dimensions so the inner loop has no runtime format branches.
template<uint K, uint N, uint BITS, uint OP>
kernel void mm(IN(0,x), const device uchar *packed [[buffer(1)]],
               IN(2,scale), IN(3,bias), OUT(4,y),
               uint tile [[threadgroup_position_in_grid]],
               uint tid [[thread_index_in_threadgroup]],
               uint simd [[simdgroup_index_in_threadgroup]], LENGTH) {
    // For the vocabulary head use all four SIMD groups along the
    // output channels. A zero input stride repeats the one valid row.
    constexpr bool head = N == 65536;
    constexpr uint M = head ? 8 : TILE, C = head ? 64 : 32;
    constexpr uint groupsY = M == 128 ? 4 : 2, groupsX = 4 / groupsY;
    constexpr uint MR = head ? 1 : M / (8 * groupsY), NR = head ? C / 32 : C / (8 * groupsX);
    uint row = (tile / (N / C)) * M, col = (tile % (N / C)) * C;
#if MLX_MATH
    // Measured thresholds for this fixture on M4 Pro. Wide FFN matrices
    // and the vocabulary head switch to tiled math at ten rows.
    constexpr uint tileThreshold = (N >= 10240 || K == 10240) ? 10 : 12;
    if (length < tileThreshold && BITS != 16) {
        uint lane = tid % 32;
        for (uint t = 0; t < (head ? 1 : length); ++t) {
            if (BITS == 6) {
                auto w = reinterpret_cast<const device ushort *>(packed);
                for (uint j = 4 * simd; j < C; j += 16)
                    q6<K,4,K == 10240,OP == 1,OP == 2>(
                        x + t*K, w, scale, bias, y + t*N, lane, col+j, N);
            } else {
                constexpr uint lanes = K == 64 ? 4 : 32;
                for (uint j = tid / lanes; j < C; j += 128 / lanes)
                    q8Row<K>(x + t*K, packed, scale, bias, y + t*N, col+j, lane);
            }
        }
        return;
    }
#endif
    // 96-wide LoRA weights always use the smaller step. Matrix products
    // still accumulate eight K values at a time in strictly increasing order.
    constexpr uint stride = K % 64 == 0 ? 64 : 32;
    constexpr uint lanes = stride / 8, rowsPerLoad = 128 / lanes;
    constexpr bool acrossChannels = K == 10240;
    uint r = acrossChannels ? tid % rowsPerLoad : tid / lanes;
    uint c = (acrossChannels ? tid / rowsPerLoad : tid % lanes) * 8;
    threadgroup half storage[2 * C * stride];
    uint m = head ? 0 : (simd / groupsX) * M / groupsY;
    uint n = head ? simd * C / 4 : (simd % groupsX) * C / groupsX;
    simdgroup_float8x8 acc[MR][NR];
    for (uint i = 0; i < MR; ++i)
        for (uint j = 0; j < NR; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint k = 0; k < K; k += stride) {
        auto right = storage + ((k / stride) % 2) * C * stride;
        for (uint a = r; a < C; a += rowsPerLoad) {
            uint offset = (col + a) * K + k + c;
            uint index = a * stride + c;
            if (BITS == 16) {
                auto w = reinterpret_cast<const device half *>(packed);
                for (uint j = 0; j < 8; ++j) right[index + j] = w[offset + j];
            } else {
                half s = scale[offset / 64], b = bias[offset / 64];
                if (BITS == 6) {
                    auto w = reinterpret_cast<const device ushort *>(packed) +
                             packetIndex<K>(col + a, k + c) * 3;
                    uint words[2] = {uint(w[0]) | (uint(w[1]) << 16),
                                     (uint(w[1]) >> 8) | (uint(w[2]) << 8)};
                    auto dst = reinterpret_cast<threadgroup half4 *>(right + index);
                    for (uint j = 0; j < 2; ++j) {
                        uint4 codes = (uint4(words[j]) >> uint4(0,6,12,18)) & uint4(63);
                        dst[j] = fma(half4(codes), half4(s), half4(b));
                    }
                } else {
                    for (uint j = 0; j < 8; ++j)
                        right[index + j] = fma(half(packed[offset + j]), s, b);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < stride; j += 8) {
            simdgroup_half8x8 a[MR], b[NR];
            for (uint u = 0; u < MR; ++u)
                simdgroup_load(a[u], x + (row + m + 8*u) * K + k + j, head ? 0 : K);
            for (uint v = 0; v < NR; ++v)
                simdgroup_load(b[v], right + (n + 8*v) * stride + j, stride, ulong2(0), true);
            for (uint u = 0; u < MR; ++u)
                for (uint v = 0; v < NR; ++v)
                    simdgroup_multiply_accumulate(acc[u][v], a[u], b[v], acc[u][v]);
        }
    }
    // Convert fragments in registers. Only the two dense 96-wide up
    // projections have an additive bias after reduction.
    for (uint u = 0; u < MR; ++u) {
        for (uint v = 0; v < NR; ++v) {
            uint dst = (row + m + u * 8) * N + col + n + v * 8;
            simdgroup_half8x8 result, add;
            if (OP == 1) simdgroup_load(add, y + dst, N);
            if (BITS == 16) simdgroup_load(add, bias + col + n + v * 8, 0);
            for (uint j = 0; j < 2; ++j) {
                half value = half(acc[u][v].thread_elements()[j]);
                // Dense prefill projections add the bias to the FP32 accumulator.
                if (MLX_MATH && BITS == 16)
                    value = half(acc[u][v].thread_elements()[j] + float(add.thread_elements()[j]));
                else if (OP == 1 || BITS == 16)
                    value += add.thread_elements()[j];
                if (OP == 2) {
                    value = max(value, 0.h);
                    value *= value;
                }
                result.thread_elements()[j] = value;
            }
            simdgroup_store(result, y + dst, N);
        }
    }
}

#define MM(K,N,B,O) \
template [[host_name("mm_" #K "_" #N "_" #O)]] kernel void mm<K,N,B,O>( \
    const device half *, const device uchar *, const device half *, const device half *, device half *, \
    uint, uint, uint, constant uint &);
MM(2560,2560,6,0)
MM(2560,2560,6,1)
MM(2560,96,6,0)
MM(2560,320,6,0)
MM(2560,64,6,0)
MM(96,2560,16,0)
MM(64,2560,8,0)
MM(320,2560,8,0)
MM(2560,10240,6,2)
MM(10240,2560,6,1)
#if MLX_MATH
MM(2560,65536,6,0)
#endif
#undef MM


// Project just the final real row through the vocabulary matrix.
kernel void lastNorm(IN(0,x), IN(1,w), IN(2,b), OUT(3,y), LANE,
                     uint lid [[thread_position_in_threadgroup]], LENGTH) {
    threadgroup float tmp[10];
    normalize(x + (length - 1) * D, w, b, y, 0, lid, lane, tmp, false);
}
#endif


#if AIR_DRAFT

// G1D uses affine Q8 for blocks and Q6 for the embedding and output.
// Advance one or two confirmed positions. Only score the last position.
kernel void draftEmbed(const device uchar *w [[buffer(0)]], IN(1,s), IN(2,b),
                    const device uint *tokens [[buffer(3)]], OUT(4,y), ID) {
    uint j = tokens[i / D] * D + i % D;
    uint bit = 6 * (j & 3), offset = (j >> 2) * 3 + (bit >> 3);
    uint u = w[offset];
    if ((bit & 7) > 2) u |= uint(w[offset+1]) << 8;
    y[i] = half((u >> (bit & 7)) & 63u) * s[j / 64] + b[j / 64];
}

kernel void draftHead(IN(0,x), const device ushort *w [[buffer(1)]],
                      IN(2,s), IN(3,b), OUT(4,y), ID, LANE) {
    uint row = i / 32;
    float total = 0;
    for (uint k = 8 * lane; k < D; k += 256) {
        uint j = row * D + k;
        const device ushort *p = w + (j/8)*3;
        uint lo = uint(p[0]) | (uint(p[1]) << 16);
        uint hi = uint(p[1] >> 8) | (uint(p[2]) << 8);
        float v = 0, z = 0;
        for (uint a = 0; a < 8; ++a) {
            float f = x[(NT-1)*D+k+a];
            v += f * float(((a < 4 ? lo : hi) >> ((a & 3)*6)) & 63u);
            z += f;
        }
        total += v * s[j/64] + z * b[j/64];
    }
    total = simd_sum(total);
    if (lane == 0) y[row] = half(total);
}
#define DRAFT8(NAME,K,OP) \
kernel void NAME(IN(0,x), const device uchar *w [[buffer(1)]], IN(2,s), IN(3,b), OUT(4,y), \
                 ID, LANE, uint threads [[threads_per_grid]]) { \
    uint row = i / 32; float a[NT] = {}; \
    for (uint k = lane * 8; k < K; k += 256) { \
        uint j = row * K + k; \
        float sc = s[j/64], bias = b[j/64]; \
        for (uint u = 0; u < 8; ++u) { \
            float v = float(w[j+u])*sc + bias; \
            for (uint t = 0; t < NT; ++t) a[t] += v * x[t*K+k+u]; \
        } \
    } \
    for (uint t = 0; t < NT; ++t) { \
        half r = half(simd_sum(a[t])); \
        if (!lane) { uint p = t*(threads/32)+row; \
            if (OP == 1) r += y[p]; \
            if (OP == 2) { r = max(r,0.h); r *= r; } \
            y[p] = r; } \
    } \
}
DRAFT8(draftLinear,768,0)
DRAFT8(draftOut,768,1)
DRAFT8(draftKey,768,2)
DRAFT8(draftValue,3072,1)
#define DRAFT_UP(NAME,K,BIAS) \
kernel void NAME(IN(0,x), IN(1,w), IN(2,b), OUT(3,y), ID, LANE) { \
    uint row = i/32; \
    for (uint t=0;t<NT;++t) { \
        float a = 0; \
        for (uint k=lane;k<K;k+=32) a += float(w[row*K+k])*float(x[t*K+k]); \
        half v = half(simd_sum(a)); \
        if (!lane) y[t*D+row] = BIAS ? v + b[row] : v; \
    } \
}
DRAFT_UP(draft64,64,true)
DRAFT_UP(draft32,32,false)
DRAFT_UP(draft128,128,false)
kernel void draftAct(OUT(0,w), OUT(1,g), ID) {
    if (i < NT * 64) w[i] = precise::tanh(w[i]);
    g[i] = sig(g[i]);
}


#endif
