#pragma once
#include "Pager.hpp"
#include "Vision.hpp"
#include "include/iEXL3.h"

namespace iexl3 {
struct Mixer {
    Matrix down,up,inject;
    Buffer gain=nil;
    Pipeline input[IEXL3_MAX_BLOCK]{},output[IEXL3_MAX_BLOCK]{};
};
struct Recurrent {
    static constexpr u32 limit=8;
    Buffer updates=nil,spare=nil;
    u32 pending=0;
    Matrix qkv,z,a,b,out;
    Buffer A=nil,dt=nil,weight=nil,gain=nil,history=nil,state=nil;
    Buffer historyAt[IEXL3_MAX_BLOCK-1]{},priorState=nil;
    Buffer redoQkv=nil,redoDecay=nil,redoBeta=nil;
};
struct Attention {
    std::shared_ptr<uint8_t> rows,indexRows;
    Matrix q,k,v,out,index;
    Buffer qGain=nil,kGain=nil,idxQ=nil,idxK=nil,kv=nil,keys=nil,compressed=nil;
};
struct Layer {
    Mixer attn,mlp;
    Recurrent gdn;
    Attention qsa;
    Matrix router,sharedGate,gate,up,down;
};
struct Lexical {
    Matrix key,value;
    Buffer kn=nil,qn=nil,cn=nil,weight=nil,history=nil;
    Buffer historyAt[IEXL3_MAX_BLOCK-1]{};
};
struct Draft {
    struct Screen {
        Buffer signs=nil,scale=nil,binary=nil,mag=nil,peaks=nil,selected=nil,best=nil;
        Pipeline op=nil,pool=nil,rank=nil,project=nil;
        static constexpr u32 groups=8,pages=32,tiles=2;
    } screen;
    Layer layer;
    Mixer mixer;
    Matrix embed,hidden;
    Buffer normH=nil,normE=nil,prev=nil,next=nil,inputs=nil,logits=nil;
    std::unique_ptr<Pager> pager;
    u32 proposedFor=Vocab;
};
struct Workspace {
    u32 capacity=0;
    Buffer streams,ple,x,normalized,low,mixed,inject,guesses;
    Buffer qkv,z,a,b,heads,result;
    Buffer keys,values,idx,score,selected,partial;
    Buffer router,routes,sharedGate,gate,up,shared,expert,logits;
    void allocate(GPU &gpu, u32 batch, u32 context,bool allLogits=true);
    void shrinkToDecode(GPU &gpu, u32 context);
};
struct DraftLookup {
    u32 row,id,last,older;
};
u64 deviceRoom();
class Engine {
    std::string modelFolder;
    Checkpoint source;
    GPU gpu;
    IEXL3Options options;
    Pipeline gdnIn[IEXL3_MAX_BLOCK]{}, qsaIn[IEXL3_MAX_BLOCK]{}, sharedIn[IEXL3_MAX_BLOCK]{};
    Workspace w;

    struct ForecastIndex { u32 layer, seen; };
    u32 forecastRows=0;
    Buffer forecastHistory=nil,forecastPending=nil;
    std::vector<Layer> layers;
    Mixer finalMix;
    Matrix head;
    Lexical lexical;
    std::unique_ptr<Draft> draft;
    std::unique_ptr<Pager> pager;
    IEXL3Stats stats{};
    u64 memoryCeiling=0, extraCapacity=0;
    void expandCache();
    void returnExtraCache();
    void requestMemory();
    u32 extraBanks=0;
    double growthTime=0;
    u32 attentionRows=0;
    enum class CacheState { minimum, ready, requested };
    std::atomic<CacheState> cacheState{CacheState::minimum};
    u32 prev=EOT,prev2=EOT;
    bool valid=true;
    bool verifying=false;
    Pipeline accumulate=nil,consolidate=nil;
    void finishUpdates();
    bool memoryPressure=false;
    bool triedOpeningReads=false;
    float recentAcceptance=0.75f, realized=0.75f;
    float presencePenalty=0.f;
    std::vector<u64> seenTokens;
    const VisionPlan *vision=nullptr;
    RotaryState rotary;
    struct Prompt {
        RotaryState rotary;
        std::unique_ptr<uint8_t[]> data;
        size_t bytes=0;
        u32 position=0,prev=0,prev2=0;
        float acceptance=0, realized=0;
    } prompt;
    void transferPrompt(bool restoring);
    std::vector<Buffer> state;
    Matrix matrix(const std::string &key,u32 k,u32 n,u32 bits=0);
    Buffer weights(const std::string &key,u32 count);
    Buffer zeros(size_t bytes);
    void loadMixer(Mixer &mix, const std::string &key, bool last=false);
    bool incrementalAttention() const;
    void resizeAttention(Attention &a,u32 rows);
    void ensureAttention(u32 end);
    void loadLayer(Layer &layer,u32 index,bool prediction=false);
    void reserveRollback(Layer &layer,u32 index);
    u64 buildScreen(bool allowRead);
    u32 shortlist(float *margin,float *confidence,const DraftLookup *input);
    void loadDraft(const char *folder,bool nativeHead);
    void draftInput(Run p,bool previous,u32 row=0);
    void remember(u32 committed);
    void mix(const Mixer &mix, u32 n, bool last=false,Buffer destination=nil);
    void predict(u32 layer,u32 batch);
    void ple(const Run &p);
    void recurrent(Recurrent &r,const Run &p);
    void attention(const Attention &a,Run p,bool keysOnly=false);
    void shared(const Layer &layer,u32 batch);
    void route(u32 layer,const Run &p,bool record=false);
    void combine(const Run &p,bool projected=false);
    struct LateRow {
        static constexpr u32 lanes=4;
        dispatch_group_t group=dispatch_group_create();
        std::exception_ptr failure;
        void finish() {
            dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
            if(failure)std::rethrow_exception(std::exchange(failure,nullptr));
        }
        ~LateRow() { dispatch_group_wait(group,DISPATCH_TIME_FOREVER); }
    };
    void startRow(const u32 *ids,u32 row,LateRow &late);
    void pipelined(const Run &p,LateRow *late=nullptr);
    struct Observer {
        IEXL3Progress callback;
        void *context;
        u32 total, done=0, next=0;
        IEXL3Logits receive=nullptr;
        void report(u32 progress) {
            if(!callback || progress<next)return;
            if(callback(context,int(progress),int(total)))throw std::runtime_error("Prompt cancelled");
            next=std::min(total,progress+std::max(1u,total/100));
        }
    };
    void embed(const u32 *ids,u32 offset,u32 n,u32 ready=0);
    void finishTile(const u32 *ids,u32 n,float *out,bool all,bool last,const Observer &observer);
    u32 tile(const u32 *ids,u32 rows,float *out,bool all,Observer &observer,u64 budget,u32 ready);
public:
    std::atomic<bool> cancelled{false};
    Engine(const char *folder,const char *library,IEXL3Options opts,IEXL3Progress progress,void *ctx);
    bool requestCacheReduction() {
        auto expected=CacheState::ready;
        return cacheState.compare_exchange_strong(expected,CacheState::requested);
    }
    void stagePrefix(IEXL3Progress progress,void *context);
    void serviceCache();
    void prepareReply() { if(valid)requestMemory(); }
    void finishReply() { gpu.releaseMemory(); }
    void shrinkCache(u32 banks);
    void startCacheTrace() {
        require(valid && !stats.position && !triedOpeningReads,"Cache replay requires an empty session");
        pager->startTrace();
        extraCapacity=0;
    }
    u64 replayCache(u32 mib) const {
        require(!stats.cache_reductions,"Cannot replay a resized cache");
        return pager->replayMisses(mib==options.cache_mib ? 0 : mib);
    }
    void reset();
    void setPresencePenalty(float penalty,const u32 *seen,size_t count);
    void savePrompt() { transferPrompt(false); }
    void rewindPrompt() { transferPrompt(true); }
    void dropPrompt() { prompt={}; }
    void eval(const u32 *ids,size_t n,float *out,size_t outCount,bool all,
              IEXL3Progress progress=nullptr,void *context=nullptr,IEXL3Logits receive=nullptr,u32 ready=0);
    void prefillVision(const u32 *ids,size_t n,const IEXL3VisionSpan *spans,size_t count,
                       IEXL3Progress progress,void *context);
    void encodeImage(const float *rgb,u32 width,u32 height,uint16_t *output,size_t outputElements,
                     IEXL3Progress progress,void *context);
    template<class C=std::nullptr_t>
    u32 draw(float temp,float topP,u32 topK,u64 &seed,C constraint=nullptr);
    u32 propose(u32 token,float *margin=nullptr,bool fast=false,float *confidence=nullptr,
                const DraftLookup *input=nullptr);
    template<class C=std::nullptr_t>
    u32 advance(u32 token,u32 limit,float temp,float topP,u32 topK,u64 &seed,u32 *out,C constraint=nullptr);
    IEXL3Stats telemetry() const;
    IEXL3ExecutionStats executionStats() const { return gpu.executionStats; }
    IEXL3ModelInfo modelInfo() const {
        const auto &c=source.config;
        return {c.hidden,c.vocab,c.layers,c.experts,c.active};
    }
private:
    template<class C=std::nullptr_t>
    u32 verifyBlock(const u32 *ids,u32 n,u32 ready,float temp,float topP,u32 topK,u64 &seed,u32 *out,C constraint=nullptr);
};
}
