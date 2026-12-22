#include <dispatch/dispatch.h>
#include <exception>
#include "Engine.hpp"
#include "Resident.hpp"
#include "ColumnBatch.h"

namespace iexl3 {
void Pager::fillDraft() {

    require(capacity==model.config.experts,"Incomplete prediction cache");
    const u32 bytes=model.config.payload(rate);
    require(bytes<=stride,"Oversized draft expert");

    constexpr u32 workers=6;
    std::array<std::exception_ptr,workers> errors{};
    auto readRange=[&](u32 block) {
        try {
            std::vector<uint8_t> scratch(bytes);
            for(u32 e=model.config.experts*block/workers;e<model.config.experts*(block+1)/workers;++e) {
                auto *ptr=dst[e/slotsPerBank]+size_t(e%slotsPerBank)*stride;
                const auto key="mtp.layers.0.mlp.experts."+std::to_string(e)+".";
                std::array<Span,12> parts;
                u32 count=0;
                for(const char *proj : {"down_proj","gate_proj","up_proj"}) {
                    const bool down=*proj=='d';
                    const auto weight=model.linear(key+proj,down ? model.config.ff : model.config.hidden,down ? model.config.hidden : model.config.ff);
                    const auto &marker=model.get(key+proj+".mul1");
                    require(weight.halfBits==rate && marker.bytes==4,"Incompatible draft experts");
                    for(const auto *t : {&weight.left,&weight.right,&marker,&weight.weight})
                        parts[count++]=*t;
                }
                gatherWeights(parts,{ptr,bytes},scratch);
            }
        } catch(...) { errors[block]=std::current_exception(); }
    };
    auto *read=&readRange;
    dispatch_apply(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                   ^(size_t i){ (*read)(u32(i)); });
    for(const auto &error:errors)if(error)std::rethrow_exception(error);
}
void Pager::persistDraft(GPU &gpu) {
    if(!gpu.resident || !gpu.resident->isWriting())return;
    for(u32 i=0;i<banks.count;++i) @autoreleasepool {
        banks.buffers[i]=gpu.resident->putRaw(0x100u+i,banks.buffers[i]);
        dst[i]=static_cast<uint8_t *>(banks.buffers[i].contents);
    }
    banks.prepare(gpu);
}
void Pager::encodeDraft(GPU &gpu,Buffer routes,Buffer x,Buffer output) {
    gpu.launch("draft_routes",grid(1),gpu.config.active,routes,work.tasks);
    encode(gpu,Run{1},x,output);
}
void Engine::loadDraft(const char *folder,bool nativeHead) {
    const auto before=stats.weights_bytes;
    source.loadDraft(folder);
    const bool useShortlist=gpu.config.hidden==2048 && stats.prediction_width>2;
    if(options.flags & IEXL3_FILE_WEIGHTS)
        gpu.resident=std::make_unique<Resident>(gpu,source,folder,options,512ull<<20,nativeHead,
                                                Resident::Store::draft,useShortlist);
    draft=std::make_unique<Draft>();
    auto &d=*draft;
    d.proposedFor=gpu.config.vocab;
    d.normH=weights("mtp.pre_fc_norm_hidden.weight",gpu.config.hc());
    d.normE=weights("mtp.pre_fc_norm_embedding.weight",gpu.config.hidden);
    d.hidden=matrix("mtp.fc_hidden",gpu.config.hidden,gpu.config.hidden,8);
    d.embed=matrix("mtp.fc_embedding",gpu.config.hidden,gpu.config.hidden,8);
    loadLayer(d.layer,3,true);
    loadMixer(d.mixer,"mtp.hyper_connection_mixer.",true);
    d.prev=gpu.buffer(gpu.config.hc()*4);
    d.next=gpu.buffer(gpu.config.hc()*4);
    d.inputs=gpu.buffer(size_t(IEXL3_MAX_BLOCK)*gpu.config.hidden*4);
    d.logits=gpu.buffer(gpu.config.vocab*4);
    const auto rate=source.linear("mtp.layers.0.mlp.experts.0.down_proj",gpu.config.ff,gpu.config.hidden).halfBits;
    require(rate>=4 && rate<=12,"Unsupported MTP expert quantization");
    const u64 budget=gpu.config.experts*alignUp(gpu.config.payload(rate),256);
    d.pager=std::make_unique<Pager>(gpu,source,1,budget,0,1,rate);
    if(d.pager->isDraftPreloaded()) {
        if(useShortlist)stats.weights_bytes+=buildScreen(true);
    } else if(useShortlist) {

        Pager *reader=d.pager.get();
        __block std::exception_ptr failure;
        auto group=dispatch_group_create();
        dispatch_group_async(group,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            try { reader->fillDraft(); }
            catch(...) { failure=std::current_exception(); }
        });
        try { stats.weights_bytes+=buildScreen(false); }
        catch(...) {
            dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
            throw;
        }
        dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
        if(failure)std::rethrow_exception(failure);
        if(gpu.resident && gpu.resident->isWriting()) @autoreleasepool {
            d.pager->persistDraft(gpu);
            d.screen.signs=gpu.resident->putRaw(0x200u,d.screen.signs);
            d.screen.scale=gpu.resident->putRaw(0x201u,d.screen.scale);
        }
    } else {
        d.pager->fillDraft();
        if(gpu.resident && gpu.resident->isWriting()) @autoreleasepool {
            d.pager->persistDraft(gpu);
        }
    }
    if(gpu.resident) {
        gpu.resident->finish();
        stats.mapped_bytes+=gpu.resident->mapped;
        stats.prepared_bytes+=gpu.resident->bytes;
        stats.reused_weights=stats.reused_weights && gpu.resident->reused;
        gpu.resident.reset();
    }
    stats.weights_bytes+=d.pager->size();
    stats.draft_bytes=stats.weights_bytes-before;
}
void Engine::draftInput(Run p,bool previous,u32 row) {
    auto &d=*draft;
    gpu.launch("draft_norm",grid(2,p.batch),32,w.streams,Binding{d.inputs,size_t(row)*gpu.config.hidden*4},d.prev,d.normH,d.normE,w.normalized,w.x,u32(previous));
    d.hidden(gpu,w.normalized,w.streams,p.batch*Streams);
    d.embed(gpu,w.x,w.result,p.batch);
    gpu.launch("draft_embed",grid(p.batch*gpu.config.hc()/128),128,w.streams,w.result);
    mix(d.layer.attn,p.batch);
}
void Engine::remember(u32 committed) {
    const double start=timeNow();
    auto &d=*draft;

    const bool carry=stats.position>committed && d.proposedFor==gpu.config.vocab;
    const u32 n=committed-1+u32(carry);
    std::memcpy(d.next.contents,static_cast<float *>(w.streams.contents)+size_t(committed-1)*gpu.config.hc(),gpu.config.hc()*4);
    if(n) {
        Run p{n,stats.position-n-1,options.context};
        gpu.begin();
        draftInput(p,carry);
        attention(d.layer.qsa,p,true);
        gpu.sync();
    }
    std::swap(d.prev,d.next);
    d.proposedFor=gpu.config.vocab;
    stats.draft_seconds+=timeNow()-start;
}

namespace {

struct Candidates {
    u32 start,count,always,buckets;
    u32 used()const{return std::min(count,always+2*buckets);}
};
}
u64 Engine::buildScreen(bool allowRead) {

    auto &s=draft->screen;
    s.binary=gpu.buffer(64*16);
    s.mag=gpu.buffer(64*4);
    s.peaks=gpu.buffer((gpu.config.vocab/128)*4);
    s.selected=gpu.buffer((gpu.config.vocab/128)*4);
    s.best=gpu.buffer((gpu.config.vocab/128)*2*sizeof(Choice));
    if(gpu.a20Pro && gpu.config.legacy() && (options.resident_bits==4 || options.resident_bits==6) && !head.kind && head.rate==8 &&
       head.slice && head.slice%128==0 && head.slice<gpu.config.vocab && head.more.size()==1) {
        static_assert(Vocab%128==0 && Vocab/128<=2048 && Vocab/128>=Draft::Screen::pages);
        s.pool=gpu.optionalKernel("sieve_page_score",128);
        s.rank=gpu.optionalKernel("sieve_top_pages8",s.groups*32);
        if(s.pool && s.rank)s.project=gpu.optionalKernel("sieve_project2",256/s.tiles);
    }
    if(!s.project)s.op=gpu.kernel((head.kind?"sieve_dot":"sieve_exl")+std::to_string(head.kind?head.kind:head.rate));
    if(allowRead && gpu.resident && !gpu.resident->isWriting()) {
        Buffer signs=gpu.resident->getRaw(0x200u,size_t(gpu.config.vocab)*256);
        Buffer scale=signs ? gpu.resident->getRaw(0x201u,size_t(gpu.config.vocab)*4) : nil;
        if(signs && scale) {
            s.signs=signs;
            s.scale=scale;
            return s.signs.length+s.scale.length;
        }
    }
    s.signs=gpu.buffer(gpu.config.vocab*256);
    s.scale=gpu.buffer(gpu.config.vocab*4);
    const auto pack=gpu.kernel("sieve_pack"+std::to_string(head.kind?head.kind:16));
    constexpr u32 band=2048, group=16;
    Buffer plain=head.kind?nil:gpu.buffer(size_t(band)*gpu.config.hidden*2);
    Buffer tmp=head.kind?nil:gpu.buffer(size_t(band)*gpu.config.hidden*4);
    for(u32 base=0,i=0;base<gpu.config.vocab;base+=head.slice,++i)@autoreleasepool {
        const u32 height=std::min(head.slice,gpu.config.vocab-base);
        const auto weights=i?head.more[i-1]:head.w;
        if(head.kind) {
            gpu.begin();
            gpu.launch(pack,grid(height),32,weights,Binding{s.signs,size_t(base)*256},Binding{s.scale,size_t(base)*4});
            gpu.sync();
        } else {
            for(u32 at=0;at<height;at+=band)@autoreleasepool {
                const u32 n=std::min(band,height-at);
                const Meta m{gpu.config.hidden,height,head.rate,at,n,16};

                if((at/band)%group==0)gpu.begin();
                gpu.unpack(m,weights,head.suh,{head.svh,size_t(base)*2},tmp,plain);
                gpu.launch(pack,grid(n),32,plain,Binding{s.signs,size_t(base+at)*256},Binding{s.scale,size_t(base+at)*4});
                if(at+n==height || (at/band+1)%group==0)gpu.sync();
            }
        }
    }
    return s.signs.length+s.scale.length;
}
u32 Engine::shortlist(float *margin,float *confidence,const DraftLookup *input) {
    auto &d=*draft;auto &s=d.screen;

    constexpr u32 keep=96,stride=16;
    gpu.launch("sieve_input",grid(64),32,w.x,s.binary,s.mag);
    u32 used=0;
    if(s.project) {
        const u32 pages=gpu.config.vocab/128;
        used=s.pages;
        gpu.launch(s.pool,grid(pages),128,s.signs,s.scale,s.binary,s.mag,s.peaks);
        gpu.launch(s.rank,grid(1),32*s.groups,s.peaks,s.selected,std::array<u32,2>{pages,used});
        gpu.launch("trellis_in",grid(gpu.config.hidden/128),32,w.x,head.suh,head.rotated,gpu.config.hidden);
        gpu.launch(s.project,grid(used),256/s.tiles,head.w,head.more[0],head.rotated,s.selected,
                   std::array<u32,2>{head.slice,gpu.config.vocab},head.svh,s.best);
    } else {
        gpu.launch("sieve_score",grid(gpu.config.vocab/8),128,s.signs,s.scale,s.binary,s.mag,d.logits);
        gpu.launch("sieve_max",grid(gpu.config.vocab/128),32,d.logits,s.peaks);
        if(!head.kind)gpu.launch("trellis_in",grid(gpu.config.hidden/128),32,w.x,head.suh,head.rotated,gpu.config.hidden);
        for(u32 i=0,base=0;base<gpu.config.vocab;base+=head.slice,i++) {
            const u32 height=std::min(head.slice,gpu.config.vocab-base);
            u32 skip=base ? 0u : std::min(keep,height/128);
            const Candidates c{base/128,height/128,skip,(height/128-skip+stride-1)/stride};
            Binding index{s.selected,size_t(used)*4};
            gpu.launch("sieve_pick",grid(c.always+c.buckets),32,s.peaks,index,c);
            const auto weights=i?head.more[i-1]:head.w;
            const u32 shape=head.kind ? 32/iexl3ColumnBatch(head.kind,1) : 8;
            gpu.launch(s.op,grid(shape,c.used()),head.kind?128:32,weights,head.kind?w.x:head.rotated,
               Binding{d.logits,size_t(base)*4},Meta{gpu.config.hidden,height,head.rate,gpu.config.vocab,1,base},index);
            used+=c.used();
        }
        gpu.launch("sieve_best",grid(used),32,d.logits,s.selected,head.kind?s.signs:head.svh,s.best,head.kind);
    }
    if(input) {
        auto command=gpu.commit();
        try {
            require(!cancelled.load(),"Generation cancelled");
            auto *out=static_cast<float *>(w.ple.contents)+input->row*gpu.config.pleWidth;
            source.lexicalRows(input->id,input->last,input->older,out,LateRow::lanes);
        } catch(...) {
            [command waitUntilCompleted];
            throw;
        }
        gpu.wait(command);
    } else gpu.sync();
    const auto *choices=static_cast<const Choice *>(s.best.contents);
    Choice first{-INFINITY,gpu.config.vocab},second=first;
    for(u32 i=0;i<2*used;i++) {
        const auto item=choices[i];
        if(item.token>=gpu.config.vocab || !std::isfinite(item.value))return gpu.config.vocab;
        if(better(item,first)){second=first;first=item;}
        else if(better(item,second))second=item;
    }
    if(margin)*margin=first.value-second.value;
    if(confidence) {

        float total=0;
        for(u32 j=0;j<2*used;j++)total+=std::exp(choices[j].value-first.value);
        *confidence=1.f/total;
    }
    return first.token;
}

u32 Engine::propose(u32 token,float *margin,bool fast,float *confidence,const DraftLookup *input) {
    require(draft && valid && stats.position>0 && stats.position+2<=options.context,
            "Prediction needs an MTP session, a prompt and room for two tokens");
    require(!cancelled.load(),"Generation cancelled");
    auto &d=*draft;
    const auto start=timeNow();
    const u32 row=input ? input->row : 0;
    require(!input || (row<IEXL3_MAX_BLOCK && fast && d.screen.project),"Invalid draft input");
    source.tokenEmbedding(token,static_cast<float *>(d.inputs.contents)+size_t(row)*gpu.config.hidden);
    Run p{1,stats.position-1,options.context};
    valid=false;
    gpu.begin();
    draftInput(p,true,row);
    attention(d.layer.qsa,p);
    gpu.launch("mix_add",grid(gpu.config.hc()/128),128,w.streams,w.result,w.inject);
    mix(d.layer.mlp,1);
    d.layer.router(gpu,w.x,w.router,1);
    gpu.launch("route_top8",grid(1),32,w.router,w.routes);
    shared(d.layer,1);
    d.pager->encodeDraft(gpu,w.routes,w.x,w.expert);
    combine(p,true);
    mix(d.mixer,1,true);
    u32 proposed;
    if(fast && d.screen.signs) {
        proposed=shortlist(margin,confidence,input);
        gpu.executionStats.compact_drafts+=d.screen.project!=nil;
    } else {
        head(gpu,w.x,d.logits,1);
        gpu.sync();
        u64 ignored=0;
        proposed=sample(static_cast<const float *>(d.logits.contents),gpu.config.vocab,0.f,1.f,1,ignored,margin);
    }
    d.proposedFor=token;
    valid=true;
    stats.draft_seconds+=timeNow()-start;
    stats.proposals++;
    return proposed;
}
}
