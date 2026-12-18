#include "ggml-cpu.h"
#include "quants.h"
#include "simd-mappings.h"
#include "q6k_avx2.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    ggml_cpu_init();
    std::mt19937 rng(761218);
    size_t checked = 0;
    for (const int blocks : {1, 2, 4, 10, 12, 16, 32, 40}) {
        for (const int tokens : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 65}) {
            for (int mode = 0; mode < 6; ++mode) {
                const int cols = mode < 4 ? 32 : 1 + rng()%57;
                const int stride = cols + 9;
                const int begin = tokens > 8 && mode > 3 ? 3 : 0;
                const int first = mode > 3 && cols > 2 ? 1 : 0;
                std::vector<block_q6_K> w(cols * blocks);
                std::vector<block_q8_K> a(tokens * blocks);
                for (auto & q : w) {
                    for (auto & v : q.ql) v = mode < 2 ? 255 : rng();
                    for (auto & v : q.qh) v = mode < 2 ? 255 : rng();
                    for (auto & v : q.scales) v = mode < 2 ? -128 : int(rng()%256)-128;
                    q.d = mode < 2 ? 0x3c00 : (rng()%0x4200) | ((rng()%2) << 15);
                }
                for (auto & q : a) {
                    q.d = float(int(rng()%1024)-512) / 16384;
                    for (auto & v : q.qs) v = mode == 0 ? -128 : mode == 1 ? 127 : mode == 2 ? 0 : int(rng()%256)-128;
                    for (int i = 0; i < 16; ++i) {
                        q.bsums[i] = 0;
                        for (int j = 0; j < 16; ++j) q.bsums[i] += q.qs[16*i+j];
                    }
                }
                std::vector<float> ref(stride*tokens, -99.25f);
                std::vector<float> got(ref);
                auto old = [&](int t, int col, float * p) {
                    ggml_vec_dot_q6_K_q8_K(blocks*QK_K, p, 0, w.data()+blocks*col, 0, a.data()+blocks*t, 0, 1);
                };
                const int done = (int)rwkv_q6_compute(blocks, w.data(), a.data(), got.data(),
                                                       stride, first, cols, begin, tokens, tokens);
                if (done < begin || done > tokens || (tokens-begin >= 4 && done == begin)) {
                    std::printf("Bad tile boundary %d %d %d\n", begin, done, tokens);
                    return 2;
                }
                for (int t=begin; t<tokens; ++t) {
                    for (int c=first; c<cols; ++c) {
                        old(t,c,&ref[stride*t+c]);
                        if (t >= done) old(t,c,&got[stride*t+c]);
                        else ++checked;
                    }
                }
                if (std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float))) {
                    for (size_t i=0;i<ref.size();++i) {
                        if (std::memcmp(&ref[i], &got[i], sizeof(float))) {
                            std::printf("FAIL Q6_K blocks=%d tokens=%d mode=%d item=%zu ref=%a new=%a\n",
                                        blocks,tokens,mode,i,ref[i],got[i]);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS exact Q6_K %zu tiled outputs, including offsets, padding, tails and integer extremes\n", checked);
    return checked ? 0 : 3;
}
