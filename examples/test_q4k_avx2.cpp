#include "repack.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" int rwkv_q4k_interleave();
extern "C" void rwkv_q4k_gemv(int, float *, size_t, const void *, const void *, int, int);
extern "C" void rwkv_q4k_gemm(int, float *, size_t, const void *, const void *, int, int);

int main(int argc, char **) {
    std::mt19937 rng(761125);
    const int width = rwkv_q4k_interleave();
    if (width != 4 && width != 8) return 2;
    std::printf("Q4_K interleave %d bytes\n", width);
    size_t count = 0;
    for (const int nr : {1, 4, 8, 12, 16, 20, 32, 64}) {
        const auto ref = nr == 1 ? ggml_gemv_q4_K_8x8_q8_K : ggml_gemm_q4_K_8x8_q8_K;
        const auto opt = nr == 1 ? rwkv_q4k_gemv : rwkv_q4k_gemm;
        for (const int n : {256, 512, 768, 2048, 2560, 3072, 8192, 10240}) {
            for (int mode = 0; mode < 5; ++mode) {
                const int nc = argc > 1 && mode == 4 && n == 2560 ? 1024 : 8 * (1 + rng()%17);
                const int nb = n / 256;
                const int stride = nc + 13;
                std::vector<block_q4_Kx8> w(nb * nc / 8);
                std::vector<block_q8_K> a(nb);
                std::vector<block_q8_Kx4> b(nb * nr / 4);
                for (auto & q : w) {
                    for (int i = 0; i < 8; ++i) {
                        q.d[i] = mode == 0 ? 0 : mode < 3 ? 0x3c00 : rng()%0x4100;
                        q.dmin[i] = mode == 0 ? 0 : mode < 3 ? 0x3c00 : rng()%0x4100;
                    }
                    for (auto & v : q.scales) v = mode < 3 ? 255 : rng();
                    for (auto & v : q.qs) v = mode < 3 ? 255 : rng();
                }
                auto sample = [&](){return int8_t(mode == 1 ? -128 : mode == 2 ? 127 : int(rng()%256)-128);};
                for (auto & q : a) {
                    q.d = float(int(rng()%512)-256)/8192;
                    for (auto & v : q.qs) v = sample();
                    for (auto & v : q.bsums) v = int(rng()%4081)-2048;
                }
                for (auto & q : b) {
                    for (auto & d : q.d) d = float(int(rng()%512)-256)/8192;
                    for (auto & v : q.qs) v = sample();
                    for (auto & v : q.bsums) v = int(rng()%4081)-2048;
                }
                const void * inp = nr == 1 ? static_cast<void *>(a.data()) : static_cast<void *>(b.data());
                std::vector<float> x(stride*nr, -1.25f), y(x);
                ref(n, x.data(), stride, w.data(), inp, nr, nc);
                // Use the original eight-byte layout for the independent reference.
                auto packed = w;
                if (width == 4) {
                    for (size_t b = 0; b < w.size(); ++b) {
                        for (int i = 0; i < QK_K/16; ++i) {
                            for (int c = 0; c < 8; ++c) {
                                for (int h = 0; h < 2; ++h) {
                                    std::memcpy(packed[b].qs + 64*i + 32*h + 4*c, w[b].qs + 64*i + 8*c + 4*h, 4);
                                }
                            }
                        }
                    }
                }
                opt(n, y.data(), stride, packed.data(), inp, nr, nc);
                if (std::memcmp(x.data(), y.data(), sizeof(float)*x.size())) {
                    for (size_t i = 0; i < x.size(); ++i) {
                        if (std::memcmp(&x[i], &y[i], sizeof(float))) {
                            std::printf("FAIL nr=%d n=%d nc=%d mode=%d at %zu ref=%a new=%a\n",nr,n,nc,mode,i,x[i],y[i]);
                            return 1;
                        }
                    }
                }
                count += nr*nc;
                if (nc == 1024) {
                    auto timed = [&](decltype(ref) fn) {
                        auto t = std::chrono::steady_clock::now();
                        for (int i = 0; i < 160/nr; ++i) fn(n, y.data(), stride, fn == opt ? packed.data() : w.data(), inp, nr, nc);
                        return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
                    };
                    double t1[5], t2[5];
                    for (int r=0; r<5; ++r) {
                        if (r%2) { t2[r]=timed(opt); t1[r]=timed(ref); }
                        else { t1[r]=timed(ref); t2[r]=timed(opt); }
                    }
                    std::sort(t1,t1+5); std::sort(t2,t2+5);
                    std::printf("nr=%d ratio=%.3f ref=%.5f opt=%.5f\n", nr,t1[2]/t2[2],t1[2],t2[2]);
                }
            }
        }
    }
    std::printf("PASS exact Q4_K %zu outputs, including padded strides and integer extremes\n",count);
}
