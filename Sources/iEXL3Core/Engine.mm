#include "ColumnBatch.h"
#include "Engine.hpp"
#include "Constraint.hpp"
#include "Attention.hpp"
#include "Prefill.hpp"
#include "VisionEncoder.hpp"
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <mutex>

namespace iexl3 {
void Engine::mix(const Mixer &m,u32 n,bool last,Buffer destination) {
    if(n<=IEXL3_MAX_BLOCK){
        if(gpu.config.hidden!=2048)gpu.launch("stream_norm",grid(n*4),32,w.streams,m.gain,w.normalized);
        else gpu.launch("stream_norm_short",grid(n*4),256,w.streams,m.gain,w.normalized);
        gpu.launch(m.input[n-1],grid(last ? 128 : 132),256,m.down.w,last ? m.down.w : m.inject.w,
            w.normalized,w.low,w.inject);
        gpu.launch(m.output[n-1],grid(gpu.config.hidden/2),64,m.up.w,w.low,w.normalized,destination ? destination : w.x);
        return;
    }
    gpu.launch("stream_norm",grid(n*4),32,w.streams,m.gain,w.normalized);
    m.down(gpu,w.normalized,w.low,n);
    gpu.launch("mix_silu",grid(n*256/128),128,w.low);
    m.up(gpu,w.low,w.mixed,n);
    gpu.launch("mix_streams",grid(n*gpu.config.hidden/128),128,w.normalized,w.mixed,destination ? destination : w.x);
    if(!last){
        m.inject(gpu,w.normalized,w.inject,n);
        gpu.launch("mix_weights",grid(n),4,w.inject);
    }
}
void Engine::ple(const Run &p) {
    lexical.key(gpu,w.ple,w.qkv,p.batch);
    lexical.value(gpu,w.ple,w.result,p.batch);
    gpu.launch("stream_norm",grid(p.batch*4),32,w.qkv,lexical.kn,w.normalized);
    gpu.launch("stream_norm",grid(p.batch*4),32,w.streams,lexical.qn,w.mixed);
    gpu.launch("ple_gate",grid(p.batch*4),32,w.normalized,w.mixed,w.result,w.qkv);
    gpu.launch("stream_norm",grid(p.batch*4),32,w.qkv,lexical.cn,w.normalized);
    gpu.launch("ple_convolve",grid(gpu.config.hc()/128,3),128,w.normalized,w.qkv,lexical.weight,lexical.history,w.streams,p,
               p.saveFirst ? lexical.historyAt[0] : lexical.history, p.saveFirst>1 ? lexical.historyAt[1] : lexical.history,
               p.saveFirst>2 ? lexical.historyAt[2] : lexical.history);
}
void Engine::recurrent(Recurrent &r,const Run &p) {
    const auto &c=gpu.config;
    const bool retain=p.saveFirst>1 && !accumulate;
    __unsafe_unretained Buffer qkv=retain ? r.redoQkv : w.qkv;
    __unsafe_unretained Buffer decay=retain ? r.redoDecay : w.a;
    __unsafe_unretained Buffer beta=retain ? r.redoBeta : w.b;
    if(p.batch<=IEXL3_MAX_BLOCK)
        gpu.launch(gdnIn[p.batch-1],grid(((c.qkvWidth()+c.valueWidth())/iexl3ColumnBatch(options.resident_bits,p.batch)+2*c.linearValues)/4),128,
                   w.x,r.qkv.w,r.z.w,r.a.w,r.b.w,qkv,w.z,decay,beta);
    else {
        r.qkv(gpu,w.x,qkv,p.batch);
        r.z(gpu,w.x,w.z,p.batch);
        r.a(gpu,w.x,decay,p.batch); r.b(gpu,w.x,beta,p.batch);
    }
    gpu.launch("gdn_convolve",grid(c.qkvWidth()/128),128,qkv,r.weight,r.history,p,p.saveFirst ? r.historyAt[0] : r.history,p.saveFirst>1 ? r.historyAt[1] : r.history,
               p.saveFirst>2 ? r.historyAt[2] : r.history);
    gpu.launch("gdn_normalize",grid(c.linearValues,p.batch),32,qkv,decay,beta,r.A,r.dt);
    if(accumulate && (p.saveFirst || r.pending)) {
        const u32 offset=p.saveFirst && r.pending+p.batch<=Recurrent::limit ? r.pending : 0;
        gpu.launch(accumulate,grid(c.valueWidth()/8),32,qkv,decay,beta,r.state,w.heads,p,
                   r.updates,r.spare,r.pending,offset);
        if(p.saveFirst && !offset)std::swap(r.updates,r.spare);
        r.pending=offset;
    } else if(p.saveFirst)
        gpu.launch("gdn_verify",grid(gpu.config.valueWidth()/8),32,qkv,decay,beta,r.state,w.heads,p,r.priorState);
    else gpu.launch("gdn_values",grid(gpu.config.valueWidth()/8),32,qkv,decay,beta,r.state,w.heads,p);
    gpu.launch("gdn_gate",grid(c.linearValues*p.batch),32,w.heads,w.z,r.gain);
    r.out(gpu,w.heads,w.result,p.batch);
}
void Engine::attention(const Attention &a,Run p,bool keysOnly) {
    const auto &c=gpu.config;
    const bool fused=p.batch<=IEXL3_MAX_BLOCK && !keysOnly;
    if(fused)
        gpu.launch(qsaIn[p.batch-1],grid((2*c.queryWidth()/iexl3ColumnBatch(options.resident_bits,p.batch)+2*c.kvWidth()+(p.context>2048?640:0))/4),128,
                   w.x,a.q.w,a.k.w,a.v.w,p.context>2048?a.index.w:a.q.w,w.qkv,w.keys,w.values,w.idx);
    else {
        if(!keysOnly)a.q(gpu,w.x,w.qkv,p.batch);
        a.k(gpu,w.x,w.keys,p.batch); a.v(gpu,w.x,w.values,p.batch);
    }
    p.tasks=keysOnly ? c.attentionHeads : 0u;
    const KVLayout layout(options,options.batch,gpu.config);
    p.kvRing=layout.ring;
    const auto name=layout.bits==4 ? "qsa_qk_k4" : layout.bits==8 ? "qsa_qk_k8" : "qsa_qk";
    const bool positioned=vision || rotary.skipped || rotary.group!=~0u;
    auto launch=[&](const char *plain,const char *visual,MTLSize groups,const auto &... args) {
        if(!positioned)gpu.launch(plain,groups,32,args...,p);
        else if(vision)gpu.launch(visual,groups,32,args...,p,vision->positions);
        else gpu.launch(visual,groups,32,args...,p,rotary);
    };
    const auto visual=layout.bits==4 ? "vision_qk_k4" : layout.bits==8 ? "vision_qk_k8" : "vision_qk";
    launch(name,visual,grid(c.attentionHeads+c.kvHeads-p.tasks,p.batch),w.qkv,w.keys,w.values,a.qGain,a.kGain,a.kv);
    if(p.context>2048){
        p.keyMask=indexRing(options.batch)-1;
        if(!fused)a.index(gpu,w.x,w.idx,p.batch);
        launch("qsa_index","vision_index",grid(5,p.batch),w.idx,a.idxQ,a.keys);
        u32 complete=(p.position+p.batch)/4, added=complete-p.position/4;
        if(added) launch("qsa_pool","vision_pool",grid(added),a.keys,a.idxK,a.compressed);
        if(!keysOnly && complete>512){
            scoreGroups(gpu,w.idx,a.compressed,w.score,p);
            selectGroups(gpu,w.score,w.selected,p);
        }
    }
    if(keysOnly)return;
    p.splits=std::max(1u,std::min((p.position+p.batch+31)/32,p.batch<=IEXL3_MAX_BLOCK ? 32u : 32/p.batch));
    attend(gpu,w.qkv,a.kv,w.selected,w.partial,p,layout.bits);
    gpu.launch("qsa_merge",grid(p.batch*c.attentionHeads),32,w.qkv,w.partial,w.heads,p);
    a.out(gpu,w.heads,w.result,p.batch);
}
void Engine::shared(const Layer &l,u32 n) {
    if(n<=IEXL3_MAX_BLOCK)
        gpu.launch(sharedIn[n-1],grid(gpu.config.ff/4+1),128,w.x,l.gate.w,l.up.w,l.sharedGate.w,w.gate,w.sharedGate);
    else {
        l.sharedGate(gpu,w.x,w.sharedGate,n);
        l.gate(gpu,w.x,w.gate,n);l.up(gpu,w.x,w.up,n);
        gpu.launch("silu_product",grid(n*gpu.config.ff/128),128,w.gate,w.up);
    }
    l.down(gpu,w.gate,w.shared,n);
}
void Engine::route(u32 i,const Run &p,bool record) {
    const u32 n=p.batch;
    auto &l=layers[i];
    if(i==1)ple(p);
    mix(l.attn,n);
    if(gpu.config.attention(i)) attention(l.qsa,p); else recurrent(l.gdn,p);
    gpu.launch("mix_add",grid(n*gpu.config.hc()/128),128,w.streams,w.result,w.inject);
    mix(l.mlp,n);
    l.router(gpu,w.x,w.router,n);
    if(record)
        gpu.launch("route_and_record",grid(n),32,w.router,w.routes,
                   ForecastIndex{i,forecastRows},forecastHistory,forecastPending);
    else gpu.launch("route_top8",grid(n),32,w.router,w.routes);
}
void Engine::combine(const Run &p,bool projected) {
    const u32 n=p.batch;
    if(!projected) pager->encode(gpu,p,w.x,w.expert);
    gpu.launch("moe_combine",grid(n*gpu.config.hidden/128),128,w.expert,w.routes,w.shared,w.sharedGate,w.inject,w.streams);
}
void Engine::predict(u32 layer,u32 batch) {
    const auto &candidate=layers[layer];

    mix(candidate.mlp,batch,true,w.result);
    candidate.router(gpu,w.result,w.router,batch);
    const size_t offset=size_t(layer&1)*IEXL3_MAX_BLOCK*Active*sizeof(Route);
    gpu.launch("forecast_routes",grid(batch),256,w.router,Binding{w.guesses,offset},
               ForecastIndex{layer,forecastRows},forecastHistory,forecastPending);
}
void Engine::pipelined(const Run &p,LateRow *late) {

    route(0,p);
    Command previous=nil, predPrev=nil;
    const bool lookahead=forecastHistory!=nil;
    bool issued=false;
    Command following=nil;
    auto guessPtr=[&](u32 layer) {
        return static_cast<const Route *>(w.guesses.contents)+size_t(layer&1)*IEXL3_MAX_BLOCK*Active;
    };
    for(u32 i=0;i<gpu.config.layers;++i) @autoreleasepool {
        Command producer=following ? std::exchange(following,nil) : gpu.commit(),pred=nil,cached=nil;
        try {

            if(predPrev) {
                gpu.wait(predPrev);
                predPrev=nil;
                if(lookahead && i && !issued)
                    pager->forecast(i,guessPtr(i),p.batch);
            }
            issued=false;

            if(lookahead && i+1<gpu.config.layers) {
                gpu.begin();
                predict(i+1,p.batch);
                pred=gpu.commit();
            }
            gpu.begin();
            shared(layers[i],p.batch);
            pager->encodeCached(gpu,i,p,w.routes,w.x,w.expert);
            cached=gpu.commit();

            const bool more=i+1<gpu.config.layers;
            const u64 ticket=more ? gpu.gate() : 0;
            gpu.begin(ticket);
            pager->encodeTile(gpu,p,w.x,w.expert,{},true);
            combine(p,true);
            if(more)route(i+1,p,lookahead);
            if(ticket)following=gpu.commit();
            if(previous) { gpu.wait(previous); previous=nil; }
            gpu.wait(producer);
            if(cancelled.load())throw std::runtime_error("Generation cancelled");
            pager->prepare(i,static_cast<const Route *>(w.routes.contents),p.batch,{},nullptr,true);
            if(late && !i)late->finish();
            gpu.open(ticket);
            if(pred && gpu.ready(pred)) {
                gpu.wait(pred);
                pred=nil;
                pager->forecast(i+1,guessPtr(i+1),p.batch);
                issued=true;
            }
            previous=cached;
            predPrev=pred;
        } catch(...) {
            gpu.openAll();
            [following waitUntilCompleted];
            [predPrev waitUntilCompleted];
            [previous waitUntilCompleted];
            [producer waitUntilCompleted];
            [pred waitUntilCompleted];
            [cached waitUntilCompleted];
            gpu.discard();
            throw;
        }
    }
    if(predPrev)gpu.wait(predPrev);
    if(previous)gpu.wait(previous);
    if(lookahead)forecastRows+=p.batch;
}

void Engine::stagePrefix(IEXL3Progress progress,void *context) {
    require(valid && !stats.position && !triedOpeningReads &&
            !pager->hits && !pager->misses && !pager->bytes,
            "Use opening reads once on a fresh session");
    triedOpeningReads=true;
    stats.opening_experts=pager->stagePrefix([&](u32 loaded,u32 total) {
        return cancelled.load() || cacheState.load()==CacheState::requested ||
               (progress && progress(context,int(loaded),int(total)));
    });
    serviceCache();
}
void Engine::serviceCache() {
    u32 drop=0;
    if(cacheState.load(std::memory_order_relaxed)==CacheState::requested) {
        if(extraBanks) {
            if(deviceRoom()<MemoryPlan::warningRoom || iexl3_available_memory()<MemoryPlan::warningReserve) {
                returnExtraCache();
                extraCapacity=0;
            }
            cacheState=CacheState::ready;
            return;
        }
        drop=0;
    } else {
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR

        if(pager && pager->canShrink() && iexl3_available_memory()<(192ull<<20))
            drop=1;
        else {
            if(extraBanks && deviceRoom()<MemoryPlan::returnRoom)returnExtraCache();
            return;
        }
#else
        return;
#endif
    }
    shrinkCache(drop);
}
void Engine::shrinkCache(u32 banks) {
    gpu.releaseMemory();
    gpu.denseWeights.reset();
    memoryPressure=true;
    dropPrompt();
    extraBanks=0;
    extraCapacity=0;
    pager->shrink(banks);
    memoryCeiling=std::min<u64>(memoryCeiling,gpu.device.currentAllocatedSize+iexl3_available_memory());
    stats.cache_bytes=pager->size();
    stats.cache_slots=pager->slots();
    ++stats.cache_reductions;
    cacheState=pager->canShrink() ? CacheState::ready : CacheState::minimum;
}
void Engine::embed(const u32 *ids,u32 offset,u32 n,u32 ready) {
    auto *streams=(float *)w.streams.contents,*lex=(float *)w.ple.contents;
    float *tapped=draft ? static_cast<float *>(draft->inputs.contents) : nullptr;
    for(u32 row=0;row<ready;++row)
        for(u32 s=0;s<Streams;++s)
            std::copy_n(tapped+row*gpu.config.hidden,gpu.config.hidden,
                        streams+row*gpu.config.hc()+s*gpu.config.hidden);
    auto embed=[&](size_t i){
        const size_t j=offset+i;
        source.embeddings(ids[j],j ? ids[j-1] : prev,j>1 ? ids[j-2] : (j ? prev : prev2),
                          streams+i*gpu.config.hc(),lex+i*gpu.config.pleWidth,n<=IEXL3_MAX_BLOCK ? LateRow::lanes : 1);
        if(vision)vision->inject(stats.position+u32(j),streams+i*gpu.config.hc());
        if(tapped)std::copy_n(streams+i*gpu.config.hc(),gpu.config.hidden,tapped+i*gpu.config.hidden);
    };
    if(ready==n)return;
    if(ready+1==n)embed(ready);
    else {
        std::exception_ptr failure;
        std::mutex guard;
        auto load=[&](size_t i) {
            try { embed(i); } catch(...) {
                std::lock_guard lock(guard);
                if(!failure)failure=std::current_exception();
            }
        };
        auto *fn=&load;
        dispatch_apply(n-ready,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i){ (*fn)(i+ready); });
        if(failure)std::rethrow_exception(failure);
    }
}
void Engine::startRow(const u32 *ids,u32 row,LateRow &late) {
    const u32 hidden=gpu.config.hidden;
    auto *stream=static_cast<float *>(w.streams.contents)+size_t(row)*gpu.config.hc();
    source.tokenEmbedding(ids[row],stream);
    for(u32 s=1;s<Streams;++s)std::copy_n(stream,hidden,stream+s*hidden);
    if(draft)std::copy_n(stream,hidden,static_cast<float *>(draft->inputs.contents)+size_t(row)*hidden);
    const u32 id=ids[row],last=row ? ids[row-1] : prev,older=row>1 ? ids[row-2] : (row ? prev : prev2);
    auto *out=static_cast<float *>(w.ple.contents)+size_t(row)*gpu.config.pleWidth;
    auto *target=&late;
    dispatch_group_async(late.group,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
        try { source.lexicalRows(id,last,older,out,LateRow::lanes); }
        catch(...) { target->failure=std::current_exception(); }
    });
}
void Engine::finishTile(const u32 *ids,u32 n,float *out,bool all,bool last,const Observer &observer) {
    if(all || last) {
        mix(finalMix,n,true);
        const u32 band=std::min(n,16u);
        for(u32 start=all ? 0 : n-1;start<n;start+=band){
            const u32 count=std::min(band,n-start);
            head.apply(gpu,{w.x,size_t(start)*gpu.config.hidden*4},{w.logits,0},count);
            gpu.sync();
            if(observer.receive && observer.receive(observer.context,static_cast<const float *>(w.logits.contents),count))
                throw std::runtime_error("Logit stream interrupted");
            if(out)std::memcpy(out+(all?size_t(start)*gpu.config.vocab:0),w.logits.contents,size_t(count)*gpu.config.vocab*4);
            if(start+count<n)gpu.begin();
            else if(count>1 && !verifying)
                std::memcpy(w.logits.contents,(float *)w.logits.contents+(count-1)*gpu.config.vocab,gpu.config.vocab*4);
        }
    } else gpu.sync();
    prev2=n>1 ? ids[n-2] : prev;prev=ids[n-1];stats.position+=n;
    if(draft && !verifying)remember(n);
}
u32 Engine::tile(const u32 *ids,u32 rows,float *out,bool all,Observer &observer,u64 budget,u32 ready) {
    if(draft && draft->proposedFor!=ids[0])draft->proposedFor=gpu.config.vocab;
    if(rows<=IEXL3_MAX_BLOCK && (options.flags & (IEXL3_PIPELINE|IEXL3_LOOKAHEAD))) {
        Run p{rows,stats.position,options.context};
        p.saveFirst=verifying ? rows-1 : 0;
        LateRow late;
        const bool split=!vision && ready+1==rows;
        embed(ids,0,split ? ready : rows,ready);
        if(split)startRow(ids,ready,late);
        gpu.begin();
        pipelined(p,split ? &late : nullptr);
        finishTile(ids,rows,out,all,observer.done+rows*gpu.config.layers==observer.total,observer);
        return rows;
    }
    const u32 base=stats.position,step=options.batch;
    const bool streaming=(options.flags&IEXL3_STREAM_PREFILL) && rows>IEXL3_MAX_BLOCK;
    const bool overlap=streaming && (options.flags&IEXL3_LOOKAHEAD) && options.forecast_depth;
    PromptTiles tiles(w,*pager,draft.get());
    const bool stage=gpu.a20Pro && gpu.config.legacy() && !vision && !verifying &&
                     gpu.config.pleWidth==gpu.config.hidden && MemoryPlan::stageRoutes(step,rows);
    rows=tiles.allocate(gpu,rows,step,budget,overlap,stage);
    const u32 count=(rows+step-1)/step;
    stats.staging_bytes=std::max(stats.staging_bytes,tiles.staging);
    if(rows>stats.prompt_window) {
        stats.prompt_metal_bytes=gpu.device.currentAllocatedSize;
        stats.prompt_room_bytes=iexl3_available_memory();
    }
    stats.prompt_window=std::max(stats.prompt_window,rows);

    std::unique_ptr<Pager::Window> window;
    if(count>1 || (rows>=128 && streaming))window=std::make_unique<Pager::Window>(*pager,rows);
    PromptCommands commands[2];
    auto drain=[&](){ commands[0].drain(gpu); commands[1].drain(gpu); };
    for(u32 i=0;i<gpu.config.layers;i++)for(u32 part=0;part<count;part++) @autoreleasepool {
        if(i==2 && !part)tiles.finishLexical();
        tiles.bind(part);
        if(!part && i+3==gpu.config.layers && !vision && observer.total>128*gpu.config.layers &&
           observer.done+rows*gpu.config.layers==observer.total)requestMemory();
        auto &current=commands[part&1];
        const u32 offset=part*step;
        const u32 n=std::min(step,rows-offset);
        Run p{n,base+offset,options.context};
        p.saveFirst=verifying ? n-1 : 0;
        const bool routed=tiles.ahead() && part;
        const bool staged=routed && tiles.staged();
        const bool finalLayer=i+1==gpu.config.layers;
        Pager::Primed primed;
        if(!routed) {
            if(!i)embed(ids,offset,n);
            if((!i && !part) || (finalLayer && part))gpu.begin();
            route(i,p);
            if(overlap) {
                Command routing=gpu.commit();
                try { if(!part)primed=pager->prime(i,n); }
                catch(...) { [routing waitUntilCompleted]; throw; }
                gpu.wait(routing);
                drain();
            } else gpu.sync();
        } else if(!finalLayer) {

            if(!staged || part==1)commands[(part+1)&1].waitFront(gpu);
            if(!staged)current.drain(gpu);
        }
        if(cancelled.load())throw std::runtime_error("Generation cancelled");
        if(!part)serviceCache();

        if(!routed || finalLayer)gpu.begin();
        shared(layers[i],n);
        if(!staged) {
            const u32 until=tiles.staged() ? count : tiles.ahead() ? std::min(count,part+2) : part+1;
            for(u32 j=part+1;j<until;j++) {
                if(cancelled.load())throw std::runtime_error("Generation cancelled");
                const u32 next=j*step,len=std::min(step,rows-next);
                tiles.bind(j);
                if(!i)embed(ids,next,len);
                route(i,Run{len,base+next,options.context});
            }
            tiles.bind(part);
            current.submitFront(gpu);
        }
        const auto *routes=static_cast<const Route *>(w.routes.contents);
        try {
            if(streaming) {
                pager->prepare(i,routes,n,[&](std::span<const Work::Tile> group){
                    if(cancelled.load()) throw std::runtime_error("Generation cancelled");
                    if(!staged)gpu.begin();
                    for(const auto &tile:group)pager->encodeTile(gpu,p,w.x,w.expert,tile);
                    if(!staged)current.submitExperts(gpu);
                },overlap ? &primed : nullptr,false,window.get());
            } else pager->prepare(i,routes,n);
            if(!overlap || finalLayer)drain();
        } catch(...) {
            gpu.discard();
            throw;
        }
        if(!staged)gpu.begin();
        combine(p,streaming);
        if(i+1==gpu.config.layers) {
            const bool last=observer.done+(offset+n)*gpu.config.layers==observer.total;
            finishTile(ids+offset,n,(all && out)?out+size_t(offset)*gpu.config.vocab:out,all,last,observer);
        }
        if(observer.callback && (i+1<gpu.config.layers || part+1<count))
            observer.report(observer.done+i*rows+offset+n);
    }
    return rows;
}
void Engine::prefillVision(const u32 *ids,size_t n,const IEXL3VisionSpan *spans,size_t count,
                           IEXL3Progress progress,void *context) {
    require(valid && n && n<=options.context-stats.position,"Invalid vision prompt or context full");
    VisionPlan plan(gpu,rotary,stats.position,ids,u32(n),spans,count);
    vision=&plan;
    try {
        eval(ids,n,nullptr,0,false,progress,context);
        rotary=plan.after;
    } catch(...) {
        vision=nullptr;
        throw;
    }
    vision=nullptr;
}
void Engine::encodeImage(const float *rgb,u32 width,u32 height,uint16_t *output,size_t outputElements,
                         IEXL3Progress progress,void *context) {
    iexl3::encodeImage(gpu,modelFolder,rgb,width,height,output,outputElements,progress,context,&cancelled);
}
void Engine::eval(const u32 *ids,size_t n,float *out,size_t count,bool all,IEXL3Progress progress,void *context,IEXL3Logits receive,u32 ready) {
    require(valid,"Reset the interrupted session before continuing");
    require(ids && n>0 && n<=options.context-stats.position,"Context full. Start a new conversation.");
    require(!out || count>=size_t(gpu.config.vocab)*(all?n:1),"Logit output buffer is too small");
    for(size_t i=0;i<n;++i)require(ids[i]<gpu.config.vocab,"Invalid input token ID");
    const double t0=timeNow(),oldGpu=gpu.seconds;
    valid=false;
    Observer observer{progress,context,u32(n)*gpu.config.layers};
    observer.receive=receive;
    observer.report(0);
    serviceCache();
    ensureAttention(stats.position+u32(n));
    const u32 step=(options.flags&IEXL3_SERIAL_PREFILL)?1:options.batch;
    require(!ready || (draft && draft->screen.project && !vision && n<=IEXL3_MAX_BLOCK &&
                       ready<=n && n<=step && n<=w.capacity),"Unexpected staged draft inputs");
    const u32 required=std::min(step,u32(n));
    if(w.capacity<required){

        const u32 nextCap=std::min(step,std::bit_ceil(required));
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR

        const u64 needed=MemoryPlan::workspaceGrowth(nextCap,options.context,gpu.config)+(256ull<<20);
        while(pager && pager->canShrink() && iexl3_available_memory()<needed)shrinkCache(1);
#endif
        w=Workspace{};
        w.allocate(gpu,nextCap,options.context,all || verifying);
        if(draft && draft->inputs.length<size_t(nextCap)*gpu.config.hidden*4)
            draft->inputs=gpu.buffer(size_t(nextCap)*gpu.config.hidden*4);
    }
    if(n>IEXL3_MAX_BLOCK && n<=128 && !vision)requestMemory();
    for(u32 start=0;start<n;) @autoreleasepool {
        const u32 remaining=u32(n)-start;
        u32 length=std::min(step,remaining);
        u64 budget=0;
        if(remaining>step && (options.flags&IEXL3_STREAM_PREFILL) &&
           !(options.flags&IEXL3_SERIAL_PREFILL) && !memoryPressure) {
            const u64 used=gpu.device.currentAllocatedSize;
            const u64 space=memoryCeiling>used ? memoryCeiling-used : 0;
            const u64 room=std::min(space,iexl3_available_memory());
            budget=MemoryPlan::stagingBudget(room);
            length=MemoryPlan::promptRows(step,remaining,bool(draft),room,gpu.config);
        }
        try { length=tile(ids+start,length,(out&&all)?out+size_t(start)*gpu.config.vocab:out,all,observer,budget,ready); }
        catch(...) { gpu.discard(); throw; }
        start+=length;
        observer.done+=length*gpu.config.layers;
        observer.report(observer.done);

        serviceCache();
    }

    if(!verifying && w.capacity>IEXL3_MAX_BLOCK) {
        w.shrinkToDecode(gpu,options.context);
        if(draft && draft->inputs.length>size_t(IEXL3_MAX_BLOCK)*gpu.config.hidden*4)
            draft->inputs=gpu.buffer(size_t(IEXL3_MAX_BLOCK)*gpu.config.hidden*4);
    }
    gpu.settle();
    stats.eval_seconds+=timeNow()-t0;stats.gpu_seconds+=gpu.seconds-oldGpu;
    valid=true;
}
template<class C>
u32 Engine::draw(float temp,float topP,u32 topK,u64 &seed,C constraint) {
    require(valid && stats.position>0,"A prompt must be evaluated before sampling");
    return targetSample((const float *)w.logits.contents,temp,topP,topK,seed,constraint,
                        gpu.config.vocab,presencePenalty,seenTokens.data());
}
void Engine::setPresencePenalty(float penalty,const u32 *seen,size_t count) {
    require(std::isfinite(penalty) && penalty>=-2.f && penalty<=2.f,"Invalid presence penalty");
    require(seen || !count,"Missing seen tokens");
    for(size_t i=0;i<count;++i)require(seen[i]<gpu.config.vocab,"Seen token outside the vocabulary");
    presencePenalty=penalty;
    std::fill(seenTokens.begin(),seenTokens.end(),0);
    for(size_t i=0;i<count;++i)seenTokens[seen[i]/64]|=u64(1)<<(seen[i]%64);
}
template<class C>
u32 Engine::verifyBlock(const u32 *ids,u32 n,u32 ready,float temp,float topP,u32 topK,u64 &seed,u32 *out,C constraint) {
    require((options.flags&IEXL3_VERIFY_PAIR) && valid && stats.position,
            "Verification needs an enabled session and a prompt");
    require(n>=2 && n<=IEXL3_MAX_BLOCK && n<=options.batch && (n<3 || stats.prediction_width>=n),
            "Unsupported verification width");
    const u32 before=prev;
    verifying=true;
    try {
        eval(ids,n,nullptr,0,true,nullptr,nullptr,nullptr,ready);
        auto *logits=static_cast<float *>(w.logits.contents);
        const u32 committed=verifySamples(ids,n,logits,temp,topP,topK,seed,out,stats,constraint,
                                          gpu.config.vocab,presencePenalty,seenTokens.data());
        if(n==4) {
            ++stats.verified_quads;
            stats.accepted_quads+=committed==4;
        }
        if(n>=3) {
            ++stats.verified_triples;
            stats.accepted_triples+=committed>=3;
        }
        if(accumulate) {
            for(auto &l:layers)if(l.gdn.updates) {
                l.gdn.pending+=committed;
                require(l.gdn.pending<=Recurrent::limit,"Recurrent update overflow");
            }
        }
        if(committed<n) {

            for(u32 i=0;i<gpu.config.layers;i++)if(!gpu.config.attention(i)){
                auto &r=layers[i].gdn;
                std::swap(r.history,r.historyAt[committed-1]);
                if(!accumulate)std::swap(r.state,r.priorState);
            }
            std::swap(lexical.history,lexical.historyAt[committed-1]);
            stats.position-=n-committed;
            prev=ids[committed-1];
            prev2=committed==1 ? before : ids[committed-2];
        }

        if(!accumulate && committed>1 && committed<n) {
            const auto start=timeNow(),oldGpu=gpu.seconds;
            Run undo{committed-1};
            gpu.begin();
            for(auto &l : layers)if(l.gdn.redoQkv) {
                auto &r=l.gdn;
                gpu.launch("gdn_values",grid(gpu.config.valueWidth()/8),32,Binding{r.redoQkv,gpu.config.qkvWidth()*4},
                           Binding{r.redoDecay,gpu.config.linearValues*4},Binding{r.redoBeta,gpu.config.linearValues*4},r.state,w.heads,undo);
            }
            gpu.sync();
            stats.gpu_seconds+=gpu.seconds-oldGpu;
            stats.eval_seconds+=timeNow()-start;
        }
        if(committed>1)std::memcpy(logits,logits+(committed-1)*gpu.config.vocab,gpu.config.vocab*sizeof(float));
        if(draft)remember(committed);
        verifying=false;
        return committed;
    } catch(...) {
        gpu.discard();
        verifying=false;valid=false;
        throw;
    }
}

void Engine::requestMemory() {
    if(!gpu.denseWeights || gpu.expertWeights || iexl3_available_memory()<MemoryPlan::requestReserve)return;
    gpu.executionStats.residency_requests+=gpu.denseWeights->request();
    gpu.expertWeights=pager->requestBanks(gpu);
}

void Engine::returnExtraCache() {
    gpu.expertWeights.reset();
    extraCapacity=gpu.executionStats.cache_budget_bytes;
    pager->shrink(std::exchange(extraBanks,0));
    growthTime=timeNow()+MemoryPlan::growthPause;
    stats.cache_bytes=gpu.executionStats.cache_budget_bytes=pager->size();
    stats.cache_slots=pager->slots();
    ++gpu.executionStats.returned_caches;
}

void Engine::expandCache() {
    if(timeNow()<growthTime)return;
    if(deviceRoom()<MemoryPlan::growthRoom) {
        growthTime=timeNow()+MemoryPlan::growthRetry;
        return;
    }
    const auto target=std::exchange(extraCapacity,0);
    const auto banks=pager->bankCount();
    if(target<=stats.cache_bytes || memoryPressure || stats.cache_reductions ||
       cancelled.load() || cacheState!=CacheState::ready)return;
    const auto amount=target-stats.cache_bytes;
    const KVLayout layout(options,options.batch,gpu.config);
    const auto grow=layout.bound(options.context)-layout.bound(attentionRows);
    const auto need=amount+MemoryPlan::freeReserve+grow*(gpu.config.fullLayers()+u32(bool(draft)))+layout.bound(options.context);
    if(iexl3_available_memory()<need || gpu.device.currentAllocatedSize+amount>memoryCeiling)return;
    try {
        if(pager->extend(gpu,target)) {
            stats.cache_bytes=pager->size();
            stats.cache_slots=pager->slots();
            gpu.executionStats.cache_budget_bytes=target;
            extraBanks=pager->bankCount()-banks;
        }
    } catch(const MetalAllocation &) {
        return;
    } catch(const std::bad_alloc &) {
        return;
    }
}

template<class C>
u32 Engine::advance(u32 token,u32 limit,float temp,float topP,u32 topK,u64 &seed,u32 *out,C constraint) {
    require(valid && limit && stats.position && stats.position<options.context,"No space for another token");
    if(extraCapacity)expandCache();
    const u32 width=std::min({stats.prediction_width,limit,options.context-stats.position});
    if(width>1)ensureAttention(stats.position+width);
    if(width==1) {
        eval(&token,1,nullptr,0,false);
        out[0]=draw(temp,topP,topK,seed,constraint);
        return 1;
    }

    auto &d=*draft;
    const bool screen=bool(d.screen.signs);
    const auto stop=[&](u32 id){return id>=gpu.config.vocab || id==EOT || id==248046;};
    const bool compact=d.screen.project!=nil;
    const float firstGate=compact ? .38f : .70f,extension=compact ? .88f : .83f,keep=compact ? .65f : .80f;
    float margin=0, confidence=1;
    u32 ids[IEXL3_MAX_BLOCK]={token,0};
    const bool stage=compact && !vision && !(options.flags&IEXL3_SERIAL_PREFILL) &&
                     (options.flags&(IEXL3_LOOKAHEAD|IEXL3_PIPELINE)) && width<=options.batch && width<=w.capacity;
    u32 ready=0;
    auto predictRow=[&](u32 i,float *edge,float *prob) {
        const auto id=ids[i];
        if(!stage)return propose(id,edge,true,prob);
        const auto last=i ? ids[i-1] : prev;
        const auto older=i>1 ? ids[i-2] : (i ? prev : prev2);
        const DraftLookup input{i,id,last,older};
        const auto next=propose(id,edge,true,prob,&input);
        ready=i+1;
        return next;
    };
    try { ids[1]=predictRow(0,&margin,screen ? &confidence : nullptr); }
    catch(...) { gpu.discard(); valid=false; throw; }
    const float score=confidence*std::sqrt(.5f+.65f*recentAcceptance);
    if(screen && (stop(ids[1]) || score<firstGate)) {

        eval(&token,1,nullptr,0,false,nullptr,nullptr,nullptr,ready);
        out[0]=draw(temp,topP,topK,seed,constraint);
        recentAcceptance+=.1f*(float(out[0]==ids[1] && !stop(ids[1]))-recentAcceptance);
        realized+=.08f*(0-realized);
        ++stats.filtered_proposals;
        ++stats.filtered_first;
        return 1;
    }
    u32 n=2;
    const bool extend=screen ? score>=extension :
        recentAcceptance>=.70f && !stop(ids[1]) && margin>=1.5f;
    if(width>2 && extend) {

        std::memcpy(d.next.contents,w.streams.contents,gpu.config.hc()*4);
        std::swap(d.prev,d.next);
        const auto start=stats.position;
        try {
            ++stats.position;
            float margin2=0, second=1;
            ids[2]=predictRow(1,&margin2,screen ? &second : nullptr);
            const float pairScore=score*second;
            if(screen && (stop(ids[2]) || pairScore<keep)) {
                ++stats.filtered_proposals;
            } else {
                n=3;
                const bool more=screen ? (!compact || pairScore>=.80f) :
                    (!stop(ids[2]) && realized>=.75f && margin2>=5.f);
                if(width>3 && more) {
                    std::memcpy(d.prev.contents,w.streams.contents,gpu.config.hc()*4);
                    ++stats.position;
                    float third=1;
                    ids[3]=predictRow(2,nullptr,screen ? &third : nullptr);
                    if(screen && (stop(ids[3]) || pairScore*third<keep)) ++stats.filtered_proposals;
                    else n=4;
                }
            }
        } catch(...) {
            gpu.discard();
            stats.position=start;
            std::swap(d.prev,d.next);
            valid=false;
            throw;
        }
        stats.position=start;
        std::swap(d.prev,d.next);
        d.proposedFor=token;
    }
    u32 used=verifyBlock(ids,n,ready,temp,topP,topK,seed,out,constraint);
    realized+=.08f*(float(used-1)/float(n-1)-realized);
    recentAcceptance+=0.1f*(float(used>1)-recentAcceptance);
    if(used==n)out[used-1]=draw(temp,topP,topK,seed,constraint);
    return used;
}

template u32 Engine::draw(float,float,u32,u64 &,std::nullptr_t);
template u32 Engine::verifyBlock(const u32 *,u32,u32,float,float,u32,u64 &,u32 *,std::nullptr_t);
}

struct IEXL3 { std::unique_ptr<iexl3::Engine> engine; };
template<class F> static int guarded(IEXL3Error *err,F body) {
    @autoreleasepool {
        if(err)err->text[0]=0;
        try { body();return 0; }
        catch(const std::exception &e) {
            if(err)std::snprintf(err->text,sizeof(err->text),"%s",e.what());
        } catch(...) {
            if(err)std::snprintf(err->text,sizeof(err->text),"Unexpected inference failure");
        }
        return 1;
    }
}
extern "C" {
IEXL3Options iexl3_defaults(void) {
    return {4096,0,0,0,IEXL3_BYPASS_FILE_CACHE|IEXL3_PIPELINE|IEXL3_LOOKAHEAD|
            IEXL3_PAGE_IO|IEXL3_STREAM_PREFILL|IEXL3_AUTO_HEAD,1,6};
}
int iexl3_plan(IEXL3Options opts,uint32_t rate,uint32_t head,uint64_t available,IEXL3Plan *result,IEXL3Error *err) {
    return guarded(err,[&](){
        iexl3::require(result && rate>=4 && rate<=12 && head>=4 && head<=16,"Invalid checkpoint rates or destination");
        const auto p=iexl3::MemoryPlan::choose(opts,rate,available,head);
        const auto cache=p.cacheBudget(available-p.reserveBytes-p.denseBytes);
        *result={p.options,p.denseBytes,p.reserveBytes,cache,p.predictionWidth,
                 iexl3::KVLayout(p.options,p.options.batch).allLayers(p.predictionWidth>1)};
    });
}
IEXL3 *iexl3_open(const char *folder,const char *library,IEXL3Options opts,IEXL3Progress fn,void *user,IEXL3Error *err) {
    IEXL3 *result=nullptr;
    guarded(err,[&](){
        iexl3::require(folder && *folder,"Missing model directory");
        auto h=std::make_unique<IEXL3>();
        h->engine=std::make_unique<iexl3::Engine>(folder,library,opts,fn,user);
        result=h.release();
    });
    return result;
}
void iexl3_close(IEXL3 *h) { delete h; }
int iexl3_start_cache_trace(IEXL3 *h,IEXL3Error *err) {
    return guarded(err,[&]{iexl3::require(h,"No model");h->engine->startCacheTrace();});
}
int iexl3_replay_cache(IEXL3 *h,uint32_t mib,uint64_t *misses,IEXL3Error *err) {
    return guarded(err,[&]{iexl3::require(h && misses,"Missing cache replay output");*misses=h->engine->replayCache(mib);});
}
int iexl3_reset(IEXL3 *h,IEXL3Error *err) {return guarded(err,[&]{iexl3::require(h,"No model");h->engine->reset();});}
int iexl3_save_prompt(IEXL3 *h,IEXL3Error *err) {
    return guarded(err,[&]{iexl3::require(h,"No model");h->engine->savePrompt();});
}
int iexl3_rewind_prompt(IEXL3 *h,IEXL3Error *err) {
    return guarded(err,[&]{iexl3::require(h,"No model");h->engine->rewindPrompt();});
}
void iexl3_drop_prompt(IEXL3 *h) { if(h)h->engine->dropPrompt(); }
int iexl3_stage_prefix(IEXL3 *h,IEXL3Progress progress,void *ctx,IEXL3Error *err) {
    return guarded(err,[&]{iexl3::require(h,"No model");h->engine->stagePrefix(progress,ctx);});
}
void iexl3_cancel(IEXL3 *h) { if(h)h->engine->cancelled.store(true); }
void iexl3_clear_cancel(IEXL3 *h) { if(h)h->engine->cancelled.store(false); }
void iexl3_prepare_reply(IEXL3 *h) { if(h)h->engine->prepareReply(); }
void iexl3_finish_reply(IEXL3 *h) { if(h)h->engine->finishReply(); }
int iexl3_request_cache_reduction(IEXL3 *h) {
    if(!h || !h->engine->requestCacheReduction())return 1;
    return 0;
}
int iexl3_service_cache(IEXL3 *h,IEXL3Error *err) {
    return guarded(err,[&]{iexl3::require(h,"No model");h->engine->serviceCache();});
}
IEXL3ModelInfo iexl3_model_info(const IEXL3 *h) { return h ? h->engine->modelInfo() : IEXL3ModelInfo{}; }
IEXL3Stats iexl3_stats(const IEXL3 *h) { return h ? h->engine->telemetry() : IEXL3Stats{}; }
IEXL3ExecutionStats iexl3_execution_stats(const IEXL3 *h) { return h ? h->engine->executionStats() : IEXL3ExecutionStats{}; }
int iexl3_eval(IEXL3 *h,const uint32_t *ids,size_t n,float *out,size_t count,int all,IEXL3Error *err) {
    return guarded(err,[&]{iexl3::require(h,"No model");h->engine->eval(ids,n,out,count,all!=0);});
}
int iexl3_score_prompt(IEXL3 *h,const uint32_t *ids,size_t n,IEXL3Logits receive,void *context,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h && receive,"Expected a model and logit receiver");
        h->engine->eval(ids,n,nullptr,0,true,nullptr,context,receive);
    });
}
int iexl3_prefill(IEXL3 *h,const uint32_t *ids,size_t n,IEXL3Progress progress,void *context,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h,"No model");
        h->engine->eval(ids,n,nullptr,0,false,progress,context);
    });
}
int iexl3_prefill_vision(IEXL3 *h,const uint32_t *ids,size_t n,const IEXL3VisionSpan *spans,
                        size_t count,IEXL3Progress progress,void *context,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h,"No model");
        h->engine->prefillVision(ids,n,spans,count,progress,context);
    });
}
int iexl3_encode_image(IEXL3 *h,const float *rgb,uint32_t width,uint32_t height,
                      uint16_t *output,size_t output_elements,
                      IEXL3Progress progress,void *context,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h,"No model");
        h->engine->encodeImage(rgb,width,height,output,output_elements,progress,context);
    });
}
int iexl3_encode_image_file(const char *folder,const char *library,
                           const float *rgb,uint32_t width,uint32_t height,
                           uint16_t *output,size_t output_elements,
                           IEXL3Progress progress,void *context,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(folder && *folder,"Missing model directory");
        iexl3::GPU gpu(library);
        iexl3::encodeImage(gpu,folder,rgb,width,height,output,output_elements,progress,context);
    });
}
int iexl3_set_presence_penalty(IEXL3 *h,float penalty,const uint32_t *seen,size_t count,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h,"No model");
        h->engine->setPresencePenalty(penalty,seen,count);
    });
}
int iexl3_sample_constrained(IEXL3 *h,float temp,float topP,uint32_t k,uint64_t *seed,uint32_t *token,
                            const IEXL3Constraint *c,IEXL3Error *err) {
    return guarded(err,[&] {
        iexl3::require(h && seed && token && c && c->mask && c->accept,"Missing constraint arguments");
        *token=h->engine->draw(temp,topP,k,*seed,c);
    });
}
int iexl3_advance_constrained(IEXL3 *h,uint32_t token,uint32_t limit,float temp,float topP,uint32_t k,
                             uint64_t *seed,uint32_t *out,uint32_t *count,const IEXL3Constraint *c,IEXL3Error *err) {
    return guarded(err,[&] {
        iexl3::require(h && seed && out && count && c && c->mask && c->accept,"Missing constraint arguments");
        *count=h->engine->advance(token,limit,temp,topP,k,*seed,out,c);
    });
}
int iexl3_sample(IEXL3 *h,float temp,float topP,uint32_t k,uint64_t *seed,uint32_t *token,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h && seed && token,"Missing sampler arguments");
        *token=h->engine->draw(temp,topP,k,*seed);
    });
}
int iexl3_advance(IEXL3 *h,uint32_t token,uint32_t limit,float temp,float topP,uint32_t k,
                 uint64_t *seed,uint32_t *out,uint32_t *count,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h && seed && out && count,"Missing advance arguments");
        *count=h->engine->advance(token,limit,temp,topP,k,*seed,out);
    });
}
int iexl3_advance_scored(IEXL3 *h,uint32_t token,uint32_t limit,float temp,float topP,uint32_t k,
                        uint64_t *seed,uint32_t *out,uint32_t *count,IEXL3Target receive,void *ctx,IEXL3Error *err) {
    return guarded(err,[&]{
        iexl3::require(h && seed && out && count && receive,"Missing scored advance arguments");
        *count=h->engine->advance(token,limit,temp,topP,k,*seed,out,iexl3::TargetObserver{receive,ctx});
    });
}
const char *iexl3_error_text(const IEXL3Error *error) { return error ? error->text : ""; }
}
