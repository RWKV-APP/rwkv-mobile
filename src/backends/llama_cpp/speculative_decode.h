#pragma once
#include "runtime.h"
#include "llama_cpp_backend.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <map>
#include <numeric>

namespace rwkvmobile {

// Verify up to four positions using the ordered CPU path.
// Sampling always belongs to the original runtime.
// An unconfirmed state must be discarded before a stop, cache save or miss.
class SpeculativeDecode {
    using Clock = std::chrono::steady_clock;
    using Us = std::chrono::microseconds;
    struct Estimate {
        double total = 0, produced = 0;
        int n=0, pause=0;
        void update(double cost,int kept,double single) {
            total = n ? total*.75+cost*.25 : cost;
            produced = n ? produced*.75+kept*.25 : kept;
#if defined(__ANDROID__)
            if (++n>=6 && single>0 && total>single*produced*.98) { pause=8; n=0; }
#else
            if (++n>=10 && single>0 && total>single*produced*1.03) { pause=6; n=0; }
#endif
        }
    };
    ModelInstance & owner;
    llama_cpp_backend * target=nullptr, * small=nullptr;
    const char * file=nullptr;
    std::vector<int> ids, verify, prior;
    int priorOffers=0, triples=0;
    bool saved=false;
    int rescued=0, ahead=0, draftsRebuilt=0, fours=0;
    int pending[2]={}, pendingCount=0;
    bool confident=false;
    static constexpr size_t window=128;
    int width=2;
    std::vector<Tensor1D> results;
    std::map<int,float> penalties;
    size_t synced=0, prompt=0;
    int kept=0, misses=0, neuralCount=0;
    int attempts=0,hits=0,partials=0,lookups=0,skips=0,errors=0,rounds=0,catchup=0;
    bool lookup=true, neural=true, adapt=true, previousNeural=false;
    double minGap=0, one=0, blockUs=0;
    long long draftUs=0,verifyUs=0,rollbackUs=0;
    Estimate phrase, guess;

    static long long us(Clock::time_point t) {return std::chrono::duration_cast<Us>(Clock::now()-t).count();}
    static int setting(const char *k,int fallback){auto v=std::getenv(k);return v?std::atoi(v):fallback;}

    // Search committed tokens only. Never look at reference completions.
    int match(int budget) {
        const int n=int(ids.size());
        if(!lookup||phrase.pause||budget<2||n<4)return 0;
        // Propose the next token of a sibling checkpoint only while the
        // entire generated prefix still agrees. No logits or state are reused.
        if (!prior.empty()) {
            const auto k=ids.size()-prompt;
            if(k<prior.size() && std::equal(ids.begin()+prompt,ids.end(),prior.begin()) && prior[k]>0) {
                const auto nmax=std::min(prior.size()-k,size_t(std::min(width,budget)-1));
                for(size_t i=0;i<nmax && prior[k+i]>0;++i)verify.push_back(prior[k+i]);
                ++priorOffers;
                return 1;
            }
            prior.clear();
        }
        const int low=std::max(0,n-2048);
        for(int l=std::min(10,n-1);l>=3;--l) {
            for(int end=n-1; end>=low+l; --end) {
                if(ids[end-1]!=ids.back() || !std::equal(ids.end()-l,ids.end(),ids.begin()+end-l))continue;
                if(ids[end]==0)continue;
                verify.push_back(ids[end]);
                if(width>=3 && budget>=3 && end+1<n && ids[end+1]>0){
                    verify.push_back(ids[end+1]);
                    if(width>=4 && budget>=4 && l>=4 && end+2<n && ids[end+2]>0)
                        verify.push_back(ids[end+2]);
                }
                return 1;
            }
        }
        return 0;
    }
    int predict(int extra=0) {
        if(!small) {
            if(!owner.speculative_draft||owner.speculative_path!=file) {
                auto m=std::make_shared<llama_cpp_backend>(true);
                if(m->init(nullptr)||m->load_model(file)||m->get_num_vocab()!=target->get_num_vocab())return -1;
                owner.speculative_path=file;
                owner.speculative_draft=m;
            }
            small=static_cast<llama_cpp_backend *>(owner.speculative_draft.get());
            if(small->zero_state())return -1;
            synced=prompt>window?prompt-window:0;
        }
        Tensor1D scores;
        if(extra){
            if(pendingCount>=2 || synced!=ids.size()+pendingCount)return -1;
            if(!pendingCount)saved=small->draft_prefix(false);
            if(small->draft_forward(&extra,1,scores))return -1;
            pending[pendingCount++]=extra;
            ++synced;
        }else{
            // A miss can occur before the last guess was reached. Never index
            // past the committed prefix while checking the tentative suffix.
            if(pendingCount){
                if(synced<size_t(pendingCount))return -1;
                const size_t base=synced-pendingCount;
                const bool hit=synced<=ids.size() &&
                    std::equal(pending,pending+pendingCount,ids.begin()+base);
                if(!hit && saved && small->draft_prefix(true,pendingCount)){
                    synced=base;
                    ++rescued;
                }else if(!hit){
                    if(small->zero_state())return -1;
                    ++draftsRebuilt;
                    synced=ids.size()-std::min<size_t>(ids.size(),16);
                }
                pendingCount=0;
                saved=false;
            }
            if(synced>=ids.size())return -1;
            if(ids.size()-synced>192){
                if(small->zero_state())return -1;
                synced=ids.size()-std::min<size_t>(ids.size(),window);
            }
        }
        while(synced<ids.size()) {
            const int n=int(std::min<size_t>(128,ids.size()-synced));
            if(n==2)++catchup;
            if(small->draft_forward(ids.data()+synced,n,scores))return -1;
            synced+=n;
        }
        const int size=small->get_num_vocab();
        if(!scores.data_ptr||scores.dtype!=TensorDType::F32||scores.count<size_t(size))return -1;
        auto p=reinterpret_cast<float *>(scores.data_ptr);
        for(auto & e:penalties) p[e.first]-=penaltyP+penaltyF*e.second;
        if(extra)p[extra]-=penaltyP+penaltyF;
        auto top=std::max_element(p,p+size);
        if(!std::isfinite(*top))return -1;
        if(minGap>0) for(int i=0;i<size;++i) if(p+i!=top && p[i]>*top-minGap)return 0;
        if(width>=3 && pendingCount<width-2){
            confident=std::none_of(p,p+size,[&](const float & y){return &y!=top && y>*top-1.f;});
        }
        return int(top-p);
    }
    float penaltyP=0,penaltyF=0;
    void closeEstimate(int used) {
        if(verify.size()<2)return;

        if(used==int(verify.size())){misses=0;}
        else {if(!previousNeural && ++misses>=3){phrase.pause=5;misses=0;}}
        if(adapt && (!previousNeural||neuralCount>1))
            (previousNeural?guess:phrase).update(blockUs,used,one);
    }
    int trim(Tensor1D & logits,bool stopping) {
        if(!kept)return RWKV_SUCCESS;
        const auto then=Clock::now();
        int status=RWKV_SUCCESS;
        if(kept<int(verify.size())) {
            ++partials;
            if(stopping)logits=logits.copy();
            status=target->retain_prefix(kept,int(verify.size()));
        }
        const auto cost=us(then);
        rollbackUs+=cost;
        blockUs+=cost;
        closeEstimate(kept);
        kept=0;verify.clear();results.clear();
        return status;
    }
public:
    SpeculativeDecode(ModelInstance & m,const std::vector<int> & input, const state_node * node):owner(m){
        const char * mode=std::getenv("RWKV_SPEC_MODE");
        if(!mode||m.backend_name!="llama.cpp")return;
        std::string s(mode);
        if(s!="cache"&&s!="auto"&&s!="lookup"&&s!="hybrid"&&s!="neural")return;
        target=static_cast<llama_cpp_backend *>(m.backend.get());
        if(!target->can_capture()){target=nullptr;return;}
        file=std::getenv("RWKV_SPEC_DRAFT");
        lookup=s!="neural";
        neural=s!="cache"&&s!="lookup"&&file&&*file;
        if ((s=="cache" || s=="auto") && node && node->ids.size()==input.size() &&
            node->ids==input && !node->children.empty()) {
            auto & full=node->children.back()->ids;
            if(full.size()>input.size()+2 && std::equal(input.begin(),input.end(),full.begin())) {
                prior.assign(full.begin()+input.size(),full.begin()+std::min(full.size(),input.size()+size_t(4096)));
            }
        }
        if(s=="auto" && !prior.empty()) neural=false;
        adapt=setting("RWKV_SPEC_ADAPT",1)!=0;
        minGap=std::max(0,setting("RWKV_SPEC_MARGIN",0));
#if (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__))) && (defined(__x86_64__) || defined(_M_X64))
        // Three positions stay on the ordered GEMV path. Phones use two.
        const int requested=setting("RWKV_SPEC_DEPTH",3);
        width=requested==2 ? 2 : requested==4 && target->can_verify_four() ? 4 : 3;
#endif
        ids=input;prompt=ids.size();
        penaltyP=m.sampler->get_presence_penalty();
        penaltyF=m.sampler->get_frequency_penalty();
    }
    ~SpeculativeDecode(){
        if(target) LOGI("SPEC25 offers=%d hits=%d blocks=%d partial=%d lookup=%d neural=%d catchup=%d skip=%d draft_us=%lld verify_us=%lld trim_us=%lld err=%d prior=%d triples=%d ahead=%d rebuilds=%d rescued=%d four=%d",
           attempts,hits,rounds,partials,lookups,neuralCount,catchup,skips,draftUs,verifyUs,rollbackUs,errors,priorOffers,triples,ahead,draftsRebuilt,rescued,fours);
    }
    bool active() const {return target!=nullptr;}
    int cancel(Tensor1D & logits){return trim(logits,true);}
    int step(const std::vector<int> & emitted,int token,int budget,Tensor1D & logits){
        if(ids.size()==prompt)ids.insert(ids.end(),emitted.begin(),emitted.end());
        ids.push_back(token);
        if(neural && (penaltyP||penaltyF)){
            for(auto & e:penalties)e.second*=.99f;
            penalties[token]+=1;
        }
        if(kept){
            if(token==verify[kept]){
                logits=std::move(results[kept++]);++hits;
                if(kept==int(verify.size()))return trim(logits,false);
                return RWKV_SUCCESS;
            }
            if(int rc=trim(logits,false))return rc;
        }
        if(phrase.pause)--phrase.pause;
        if(guess.pause)--guess.pause;
        const auto start=Clock::now();
        verify={token};previousNeural=false;
        if(budget>=2 && one>0) {
            const int matched=match(budget);
            if(matched)++lookups;
            else if(neural&&!guess.pause) {
                auto t=Clock::now();
                int proposal=predict();
                // A second or third neural guess requires a lead of at
                // least one logit. Target sampling never depends on the gap.
                const int limit=std::min(width,budget);
                while(proposal>0){
                    verify.push_back(proposal);
                    if(int(verify.size())>=limit || !confident)break;
                    if(verify.size()==2)++ahead;
                    proposal=predict(proposal);
                }
                draftUs+=us(t);
                ++neuralCount;
                previousNeural=true;
                if(proposal<0){neural=false;++errors;}
            }
        }
        if(verify.size()>1){
            auto t=Clock::now();
            if(verify.size()==3)++triples;
            if(verify.size()==4)++fours;
            int rc=target->verify_rows(verify,results);
            verifyUs+=us(t);
            if(rc==RWKV_SUCCESS){
                blockUs=us(start);
                attempts+=int(verify.size())-1;++rounds;
                logits=std::move(results[0]);kept=1;
                return RWKV_SUCCESS;
            }
            ++errors;
            if(rc!=RWKV_ERROR_UNSUPPORTED)return rc;
            neural=lookup=false;
        }
        auto t=Clock::now();
        int rc=target->eval(token,logits);
        double cost=us(t);
        one=one>0?.8*one+.2*cost:cost;
        if(adapt&&previousNeural&&neuralCount>1)guess.update(us(start),1,one);
        ++skips;
        return rc;
    }
};
}
