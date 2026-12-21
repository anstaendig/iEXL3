#include "Engine.hpp"
#include "KVLayout.h"

namespace iexl3 {

void Engine::finishUpdates() {
    bool encoded=false;
    try {
        for(auto &l:layers)if(l.gdn.pending) {
            if(!encoded) {
                encoded=true;
                gpu.begin();
            }
            const auto &r=l.gdn;
            gpu.launch(consolidate,grid(gpu.config.valueWidth()/8),32,r.state,r.updates,r.pending);
        }
        if(encoded) {
            gpu.sync();
            for(auto &l:layers)l.gdn.pending=0;
        }
    } catch(...) {
        valid=false;
        gpu.discard();
        throw;
    }
}
void Engine::transferPrompt(bool restoring) {
    require(valid && !verifying && stats.position>0,"A completed prompt is required");
    require(restoring || !memoryPressure,"Retry checkpoints disabled after a memory warning");
    if(restoring)
        require(prompt.data && stats.position>=prompt.position,"No prompt checkpoint");
    else
        require(!draft || draft->proposedFor==gpu.config.vocab,"Save the prompt before drafting");
    if(!restoring && accumulate)finishUpdates();

    const u32 end=restoring ? prompt.position : stats.position;
    struct Span { void *address; size_t length; };
    std::vector<Span> spans;
    spans.reserve(100);
    size_t bytes=0;
    auto include=[&](Buffer b,size_t offset=0,size_t count=0) {
        const size_t n=count ? count : b.length;
        require(b && b.contents && offset<=b.length && n<=b.length-offset,"Missing prompt state");
        spans.push_back({static_cast<uint8_t *>(b.contents)+offset,n});
        bytes+=n;
    };
    const KVLayout kv(options,options.batch,gpu.config);
    auto tail=[&](const Attention &a,u32 position) {

        if(kv.ring && position>IEXL3_KV_PREFIX_ROWS) {
            const auto count=std::min(IEXL3_KV_RECENT_ROWS,position-IEXL3_KV_PREFIX_ROWS);
            const auto start=(position-count)%kv.ring;
            const auto chunk=std::min(count,kv.ring-start);
            include(a.kv,(IEXL3_KV_PREFIX_ROWS+start)*kv.rowBytes,chunk*kv.rowBytes);
            if(chunk<count)
                include(a.kv,IEXL3_KV_PREFIX_ROWS*kv.rowBytes,(count-chunk)*kv.rowBytes);
        }
        if(!a.keys)return;
        const u32 mask=indexRing(options.batch)-1;
        constexpr size_t row=128*sizeof(float);
        for(u32 j=position&~3u;j<position;j++)
            include(a.keys,(j&mask)*row,row);
    };

    for(const auto &l:layers) {
        if(l.gdn.state) {
            include(l.gdn.state);
            include(l.gdn.history);
        } else tail(l.qsa,end);
    }
    include(lexical.history);
    include(w.logits,0,gpu.config.vocab*sizeof(float));
    if(draft) {
        include(draft->prev);

        tail(draft->layer.qsa,end-1);
    }
    if(!restoring) {
        dropPrompt();
        require(iexl3_available_memory()>bytes+(384ull<<20),"Insufficient memory for fast retry");
        prompt.data.reset(new uint8_t[bytes]);
        prompt.bytes=bytes;
        prompt.position=end;
        prompt.rotary=rotary;
        prompt.prev=prev;
        prompt.prev2=prev2;
        prompt.acceptance=recentAcceptance;prompt.realized=realized;
    } else {
        require(bytes==prompt.bytes,"The prompt state changed shape");
    }
    auto *cursor=prompt.data.get();
    for(auto span:spans) {
        if(restoring)std::memcpy(span.address,cursor,span.length);
        else std::memcpy(cursor,span.address,span.length);
        cursor+=span.length;
    }
    if(restoring) {
        for(auto &l:layers)l.gdn.pending=0;
        stats.position=end;
        rotary=prompt.rotary;
        stats.prompt_rewinds++;
        prev=prompt.prev;
        prev2=prompt.prev2;
        recentAcceptance=prompt.acceptance;realized=prompt.realized;
        std::fill(seenTokens.begin(),seenTokens.end(),0);
        if(draft)draft->proposedFor=gpu.config.vocab;
    }
}
}
