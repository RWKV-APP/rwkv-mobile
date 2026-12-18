#define RWKV_METAL_MLX_DRAFT
#include "metal_core.hpp"
int main(int argc,char **argv) {
    @autoreleasepool {
        try {
            AirDraft d([NSString stringWithUTF8String:argv[1]],nullptr,nullptr);
            std::vector<float> seq,pair;
            int tokens[] = {370,107,6812,33,446,905,821,31};
            d.reset();
            for (int t:tokens) d.run(&t,1,seq);
            auto f=digest(d.state[d.slot].contents,AirDraft::bytes);
            d.reset();
            for(int i=0;i<8;i+=2)d.run(tokens+i,2,pair);
            auto g=digest(d.state[d.slot].contents,AirDraft::bytes);
            for (float v:pair) check(std::isfinite(v),"nonfinite logits");
            cout<<"pair "<<d.pairs<<" argmax "<<greedy(seq)<<" "<<greedy(pair)<<" states "<<f<<" "<<g<<endl;
            check(f==g && seq==pair, "mismatch");
            bool caught=false;
            try { d.run(tokens,3,pair); } catch (const exception &) {caught=true;}
            check(caught,"width check");
            return 0;
        } catch (const exception &e) { cerr<<e.what()<<endl;return 1; }
    }
}
