// Exercise byte-exactness against two, three and four independent production GEMVs.
#include "repack.h"
#include <cstring>
extern "C" void rwkv_q4k_verify_two(int,float *,size_t,const void *,const void *,int);
extern "C" void rwkv_q4k_verify_three(int,float *,size_t,const void *,const void *,int);
extern "C" int rwkv_q4k_interleave();
extern "C" bool rwkv_q4k_has_four();
extern "C" bool rwkv_verify_four(int,float *,size_t,const void *,const void *,int);
extern "C" void rwkv_q4k_gemv(int,float *,size_t,const void *,const void *,int,int);
#include <random>
#include <cstdio>
#include <vector>
#include <cstdlib>
int main() {
    std::mt19937 rng(972615);
    size_t total = 0;
    for (int n : {256,512,768,2048,2560,3072,8192,10240}) {
        const int nb=n/QK_K;
        for (int m=0; m<40; ++m) {
            const int nc=8*(1+rng()%32), stride=nc+13;
            std::vector<block_q4_Kx8> w(nb*nc/8);
            std::vector<block_q8_K> a(4*nb);
            for(auto & q:w) {
                for(int i=0;i<8;++i) {
                    q.d[i]=m<3?0x3c00:rng()%0x4100;
                    q.dmin[i]=m<3?0x3c00:rng()%0x4100;
                }
                for(auto & v:q.scales)v=m<3?255:rng();
                for(auto & v:q.qs)v=m<3?255:rng();
            }
            for(auto & q:a) {
                q.d=float(int(rng()%512)-256)/8192;
                for(auto & v:q.qs)v=m==1?-128:m==2?127:int(rng()%256)-128;
                for(auto & v:q.bsums)v=int(rng()%4081)-2048;
            }
            for(int rows: {2,3,4}) {
            std::vector<float> serial(stride*4,-123.25f), pair(serial);
            for(int i=0;i<rows;i++) {
                auto * out=serial.data()+stride*i;
                rwkv_q4k_gemv(n,out,stride,w.data(),a.data()+nb*i,1,nc);
            }
            if (rows==4) {
                if (!rwkv_q4k_has_four()) continue;
                // The Q4_K packer can change weight interleave. The 8x8
                // ggml trait always interleaves activations in groups of 8.
                constexpr int inter=8;
                std::vector<block_q8_Kx4> packed(nb);
                for (int i=0;i<nb;++i) for(int row=0;row<4;++row) {
                    const auto & x=a[nb*row+i];
                    packed[i].d[row]=x.d;
                    for(int j=0;j<QK_K;++j)
                        packed[i].qs[(j/inter*4+row)*inter+j%inter]=x.qs[j];
                    for(int j=0;j<QK_K/16;++j)
                        packed[i].bsums[(j/4*4+row)*4+j%4]=x.bsums[j];
                }
                if (!rwkv_verify_four(n,pair.data(),stride,w.data(),packed.data(),nc))return 20;
            } else {
                (rows==2?rwkv_q4k_verify_two:rwkv_q4k_verify_three)(n,pair.data(),stride,w.data(),a.data(),nc);
            }
            if(std::memcmp(serial.data(),pair.data(),serial.size()*sizeof(float))) {
                std::fprintf(stderr,"disagreement rows=%d n=%d nc=%d test=%d\n",rows,n,nc,m);
                return 19;
            }
            total+=nc*rows;
            }
        }
    }
    std::printf("PASS interleave=%d outputs=%zu\n",rwkv_q4k_interleave(),total);
}
