#pragma once
#include "include/iEXL3.h"
#include "Math.hpp"
#include <vector>

namespace iexl3 {
inline u32 targetSample(const float *row,float temp,float p,u32 k,u64 &seed,std::nullptr_t,
                        u32 vocab=Vocab,float presencePenalty=0.f,u64 *seen=nullptr) {
    const auto token=sample(row,vocab,temp,p,k,seed,nullptr,nullptr,presencePenalty,seen);
    if(seen)seen[token/64]|=u64(1)<<(token%64);
    return token;
}

inline u32 targetSample(const float *row,float temp,float p,u32 k,u64 &seed,const IEXL3Constraint *c,
                        u32 vocab=Vocab,float presencePenalty=0.f,u64 *seen=nullptr) {
    std::array<u64,(Vocab+63)/64> stackBits{};
    std::vector<u64> heapBits;
    u64 *bits=stackBits.data();
    if(vocab>Vocab) {
        heapBits.assign((vocab+63)/64,0);
        bits=heapBits.data();
    }
    require(!c->mask(c->user,bits,vocab),"Constraint mask failed");
    const auto token=sample<true>(row,vocab,temp,p,k,seed,nullptr,bits,presencePenalty,seen);
    c->accept(c->user,token);
    if(seen)seen[token/64]|=u64(1)<<(token%64);
    return token;
}

struct TargetObserver {
    IEXL3Target receive;
    void *context;
};

inline u32 targetSample(const float *row,float temp,float p,u32 k,u64 &seed,TargetObserver observer,
                        u32 vocab=Vocab,float presencePenalty=0.f,u64 *seen=nullptr) {
    const auto token=targetSample(row,temp,p,k,seed,nullptr,vocab,presencePenalty,seen);
    observer.receive(observer.context,row,vocab,token,seed);
    return token;
}

template<class C>
inline u32 verifySamples(const u32 *ids,u32 n,const float *logits,float temp,float p,u32 k,
                         u64 &seed,u32 *out,IEXL3Stats &stats,C constraint,u32 vocab=Vocab,
                         float presencePenalty=0.f,u64 *seen=nullptr) {
    u32 committed=1;
    while(committed<n) {
        const u32 next=targetSample(logits+(committed-1)*vocab,temp,p,k,seed,constraint,vocab,presencePenalty,seen);
        out[committed-1]=next;
        ++stats.verified_pairs;
        if(next!=ids[committed] || next==EOT || next==248046)break;
        ++stats.accepted_pairs;
        ++committed;
    }
    return committed;
}
}
