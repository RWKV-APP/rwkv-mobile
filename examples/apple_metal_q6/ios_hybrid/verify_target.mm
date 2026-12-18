#include "metal_core.hpp"
int main(int argc,char **argv) {
    @autoreleasepool {
        try {
            constexpr char shader[] =
#include "metal_shader.inc"
            ;
            Decoder m([NSString stringWithUTF8String:argv[1]],[NSString stringWithUTF8String:shader],true,4,true);
            std::vector<int> t(520);
            for (int i=0;i<t.size();++i) t[i]=1+(37+i*211)%65000;
            for (int n : {2,11,17,32,33,48,49,64,65,80,81,96,97,112,113,128,129,160,161,192,193,224,225,256,257,512}) {
                m.reset();m.consume(t.data(),n);
                auto base=m.fingerprint();
                auto pref=m.read(0);
                int id=greedy(pref);
                m.reset();m.consume(t.data(),n);
                check(base==m.fingerprint() && pref==m.read(0),"dirty prefill scratch");
                auto snapshot=m.state[m.current];
                std::vector<uint8_t> saved(stateBytes);
                memcpy(saved.data(),snapshot.contents,stateBytes);
                m.run(id);m.commit(1);
                auto first=m.fingerprint();auto a=m.read(0);
                int other=greedy(a);
                m.run(other);m.commit(1);
                auto second=m.fingerprint();auto b=m.read(0);
                for(int accepted : {0,1}) {
                    memcpy(m.state[m.current].contents,saved.data(),stateBytes);
                    int pair[2]={id,(other+1-accepted)%int(vocab)};
                    m.run(pair,2);m.commit(1);
                    check(first==m.fingerprint() && a==m.read(0),"first row changed");
                    if (accepted) m.commit(1);
                    else { m.run(other);m.commit(1); }
                    check(second==m.fingerprint() && b==m.read(accepted),"accept/reject changed target");
                }
                cout<<"pass "<<n<<" "<<base<<endl;
            }
            return 0;
        } catch(const exception &e) {cerr<<e.what()<<endl;return 1;}
    }
}
