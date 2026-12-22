#include "Engine.hpp"
#include "Resident.hpp"
#include "Planning.hpp"
#include <mach/mach.h>
#include <sys/mman.h>
#include <os/proc.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>

extern "C" uint64_t iexl3_available_memory(void) {
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    return os_proc_available_memory();
#else
    return [NSProcessInfo processInfo].physicalMemory/2;
#endif
}
namespace iexl3 {
u64 deviceRoom() {
    static const host_t host=mach_host_self();
    vm_statistics64_data_t memory{};
    mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    if(host_statistics64(host,HOST_VM_INFO64,reinterpret_cast<host_info64_t>(&memory),&count)!=KERN_SUCCESS)return 0;
    return (u64(memory.free_count)+memory.external_page_count+memory.purgeable_count)*vm_kernel_page_size;
}
static u64 footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
    if(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&count)==KERN_SUCCESS)
        return info.phys_footprint;
    return 0;
}
void Workspace::allocate(GPU &gpu,u32 batch,u32 context,bool allLogits) {
    const auto &c=gpu.config;
    capacity=0;
    auto buf=[&](size_t n){return gpu.buffer(n*batch*4);};
    streams=buf(gpu.config.hc()); ple=buf(gpu.config.pleWidth); x=buf(gpu.config.hidden); normalized=buf(gpu.config.hc());
    low=buf(256); mixed=buf(gpu.config.hc()); inject=buf(4);
    expert=buf(c.active*c.hidden);
    auto scratch=[&](Buffer available,size_t width) {
        return batch>=128 && available.length>=width*batch*4 ? available : buf(width);
    };
    qkv=scratch(expert,std::max({c.qkvWidth(),2*c.queryWidth(),c.hc()}));
    z=scratch(mixed,c.valueWidth()); a=buf(c.linearValues); b=buf(c.linearValues);
    heads=scratch(normalized,std::max(c.queryWidth(),c.valueWidth())); result=buf(c.hidden);
    keys=scratch(normalized,c.kvWidth()); values=scratch(mixed,c.kvWidth());
    idx=buf(640); score=buf((context+3)/4); selected=buf(512);
    const size_t partialWidth=c.attentionHeads*258;
    partial=batch>=128 ? scratch(mixed,partialWidth) : gpu.buffer(128*partialWidth*4);
    guesses=gpu.buffer(2*IEXL3_MAX_BLOCK*Active*sizeof(Route));
    router=buf(gpu.config.experts); routes=buf(c.active*2); sharedGate=buf(1);
    gate=buf(gpu.config.ff); up=buf(gpu.config.ff); shared=buf(gpu.config.hidden);
    const u32 rows=allLogits || batch<=IEXL3_MAX_BLOCK ? std::min(batch,16u) : 1;
    logits=gpu.buffer(size_t(gpu.config.vocab)*4*rows);
    capacity=batch;
}
void Workspace::shrinkToDecode(GPU &gpu,u32 context) {
    if(capacity<=IEXL3_MAX_BLOCK)return;
    std::vector<float> saved;
    if(logits && logits.contents) {
        saved.resize(gpu.config.vocab);
        std::memcpy(saved.data(),logits.contents,size_t(gpu.config.vocab)*sizeof(float));
    }
    *this=Workspace{};
    allocate(gpu,IEXL3_MAX_BLOCK,context);
    if(!saved.empty())
        std::memcpy(logits.contents,saved.data(),size_t(gpu.config.vocab)*sizeof(float));
}
Matrix Engine::matrix(const std::string &key,u32 k,u32 n,u32 bits) {

    if(!bits && options.resident_bits==4 && source.expertHalfBits==4 &&
       key.ends_with("input_mix_weight_up"))bits=8;
    Matrix m;
    m.create(gpu,source.linear(key,k,n),bits ? bits : options.resident_bits);
    stats.weights_bytes+=m.bytes();
    return m;
}
Buffer Engine::weights(const std::string &key,u32 count) {
    auto v=gpu.weights(source.get(key),count);
    stats.weights_bytes+=v.length;
    return v;
}
Buffer Engine::zeros(size_t bytes) {
    auto b=gpu.buffer(bytes);
    state.push_back(b);
    return b;
}
void Engine::loadMixer(Mixer &m,const std::string &s,bool last) {
    m.gain=weights(s+"hc_norm.weight",gpu.config.hc());
    m.down=matrix(s+"input_mix_weight_down",gpu.config.hc(),256);
    m.up=matrix(s+"input_mix_weight_up",256,gpu.config.hc());
    for(u32 j=0;j<IEXL3_MAX_BLOCK;++j) {
        const std::string suffix=rowSuffix[j];
        m.input[j]=gpu.kernel("hc_in_"+suffix+std::to_string(m.down.kind));
        m.output[j]=gpu.kernel("hc_out_"+suffix+std::to_string(m.up.kind));
    }
    if(!last)m.inject=matrix(s+"block_inject_weight",gpu.config.hc(),4,16);
}
bool Engine::incrementalAttention() const {
    return gpu.a20Pro && gpu.config.legacy() && options.context>=4096 && getpagesize()==16384;
}

void Engine::resizeAttention(Attention &a,u32 rows) {
    const KVLayout layout(options,options.batch,gpu.config);
    auto grow=[&](Buffer __strong &slot,std::shared_ptr<uint8_t> &owner,u64 length,u64 maximum) {
        if(slot.length>=length)return;
        if(!slot && length==maximum) {
            slot=gpu.buffer(length);
            return;
        }
        const u64 bytes=alignUp(length,16384);
        if(!slot) {
            const u64 size=alignUp(maximum,16384);
            void *data=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
            if(data!=MAP_FAILED)owner={static_cast<uint8_t *>(data),[size](auto *p){munmap(p,size);}};
        }
        if(owner) {
            auto keep=owner;
            Buffer next=[gpu.device newBufferWithBytesNoCopy:keep.get() length:bytes options:MTLResourceStorageModeShared
                        deallocator:^(void *,NSUInteger){(void)keep;}];
            if(next) {
                slot=next;
                return;
            }
        }
        Buffer next=gpu.buffer(bytes);
        if(slot)std::memcpy(next.contents,slot.contents,slot.length);
        slot=next;
        owner.reset();
    };
    grow(a.kv,a.rows,layout.bytes(rows),layout.bytes());
    if(layout.context>2048)grow(a.compressed,a.indexRows,layout.indexBytes(rows),layout.indexBytes(layout.context));
}

void Engine::ensureAttention(u32 end) {
    if(end<=attentionRows)return;
    const KVLayout layout(options,options.batch,gpu.config);
    const auto rows=layout.growth(end,options.context);
    require(rows>=end,"Attention window exceeded");
    const u64 before=attentionRows ? layout.bound(attentionRows) : 0,after=layout.bound(rows);
    const u32 count=gpu.config.fullLayers()+u32(bool(draft));
    const u64 needed=(after-before)*count+before+(256ull<<20);
    while(true) {
        const u64 used=gpu.device.currentAllocatedSize;
        if(memoryCeiling>=used+needed && iexl3_available_memory()>=needed)break;
        require(pager->canShrink(),"Insufficient working memory to extend attention");
        shrinkCache(1);
    }
    const bool ready=std::exchange(valid,false);
    for(auto &l:layers)if(!l.gdn.state)@autoreleasepool {
        if(cancelled.load())throw std::runtime_error("Generation cancelled");
        resizeAttention(l.qsa,rows);
    }
    if(draft)@autoreleasepool { resizeAttention(draft->layer.qsa,rows); }
    attentionRows=rows;
    gpu.executionStats.bound_kv_bytes=layout.bytes(rows)*count;
    valid=ready;
}

void Engine::loadLayer(Layer &l,u32 i,bool prediction) {
    const std::string s=prediction ? "mtp.layers.0." : layer(i);
    loadMixer(l.attn,s+"attn_hyper_connection.");
    loadMixer(l.mlp,s+"mlp_hyper_connection.");
    if(i==1){
        const std::string t=s+"ple.";
        lexical.key=matrix(t+"key_proj",gpu.config.pleWidth,gpu.config.hc(),16);
        lexical.value=matrix(t+"value_proj",gpu.config.pleWidth,gpu.config.hidden,16);
        lexical.kn=weights(t+"norm_key.weight",gpu.config.hc());
        lexical.qn=weights(t+"norm_query.weight",gpu.config.hc());
        lexical.cn=weights(t+"norm_conv.weight",gpu.config.hc());
        lexical.weight=weights(t+"conv1d.weight",gpu.config.hc()*4);
        lexical.history=zeros(9*gpu.config.hc()*4);
    }
    if(!prediction && !gpu.config.attention(i)){
        auto &r=l.gdn;
        const std::string t=s+"linear_attn.";
        r.qkv=matrix(t+"in_proj_qkv",gpu.config.hidden,gpu.config.qkvWidth());
        r.z=matrix(t+"in_proj_z",gpu.config.hidden,gpu.config.valueWidth());
        r.a=matrix(t+"in_proj_a",gpu.config.hidden,gpu.config.linearValues,16);
        r.b=matrix(t+"in_proj_b",gpu.config.hidden,gpu.config.linearValues,16);
        r.out=matrix(t+"out_proj",gpu.config.valueWidth(),gpu.config.hidden);
        r.A=weights(t+"A_log",gpu.config.linearValues); r.dt=weights(t+"dt_bias",gpu.config.linearValues);
        r.weight=weights(t+"conv1d.weight",gpu.config.qkvWidth()*4);
        r.gain=weights(t+"norm.weight",128);
        r.history=zeros(3*gpu.config.qkvWidth()*4);r.state=zeros(gpu.config.linearValues*128*128*4);
    } else {
        auto &a=l.qsa;
        const std::string t=s+"self_attn.";
        a.q=matrix(t+"q_proj",gpu.config.hidden,2*gpu.config.queryWidth());
        a.k=matrix(t+"k_proj",gpu.config.hidden,gpu.config.kvWidth());
        a.v=matrix(t+"v_proj",gpu.config.hidden,gpu.config.kvWidth());
        a.out=matrix(t+"o_proj",gpu.config.queryWidth(),gpu.config.hidden);
        a.qGain=weights(t+"q_norm.weight",256);a.kGain=weights(t+"k_norm.weight",256);
        resizeAttention(a,attentionRows);
        if(options.context>2048){
            a.index=matrix(t+"indexer.index_qk_proj",gpu.config.hidden,640);
            a.idxQ=weights(t+"indexer.q_layernorm.weight",128);
            a.idxK=weights(t+"indexer.k_layernorm.weight",128);
            a.keys=gpu.buffer(indexRing(options.batch)*128*4);
        }
    }
    l.router=matrix(s+"mlp.gate",gpu.config.hidden,gpu.config.experts,16);
    l.sharedGate=matrix(s+"mlp.shared_expert_gate",gpu.config.hidden,1,16);
    l.gate=matrix(s+"mlp.shared_expert.gate_proj",gpu.config.hidden,gpu.config.ff);
    l.up=matrix(s+"mlp.shared_expert.up_proj",gpu.config.hidden,gpu.config.ff);
    l.down=matrix(s+"mlp.shared_expert.down_proj",gpu.config.ff,gpu.config.hidden);
    if(!prediction && (options.flags&IEXL3_VERIFY_PAIR))reserveRollback(l,i);
}
void Engine::reserveRollback(Layer &l,u32 i) {
    if(!i && gpu.a20Pro && gpu.config.legacy()) {
        consolidate=gpu.optionalKernel("gdn_consolidate",32);
        if(consolidate)accumulate=gpu.optionalKernel("gdn_accumulate",32);
    }
    const auto histories=std::max(2u,stats.prediction_width)-1;
    if(i==1)
        for(u32 j=0;j<histories;++j)
            lexical.historyAt[j]=zeros(9*gpu.config.hc()*4);
    if(gpu.config.attention(i))return;
    auto &r=l.gdn;
    for(u32 j=0;j<histories;++j)
        r.historyAt[j]=zeros(3*gpu.config.qkvWidth()*4);
    if(accumulate) {
        const auto &c=gpu.config;
        const auto bytes=(c.linearValues+c.linearKeys*128+c.valueWidth())*Recurrent::limit*sizeof(float);
        r.updates=gpu.buffer(bytes);
        r.spare=gpu.buffer(bytes);
        return;
    }
    r.priorState=zeros(gpu.config.linearValues*128*128*4);
    if(stats.prediction_width>=3) {
        r.redoQkv=gpu.buffer(stats.prediction_width*gpu.config.qkvWidth()*4);
        r.redoDecay=gpu.buffer(stats.prediction_width*gpu.config.linearValues*4);
        r.redoBeta=gpu.buffer(stats.prediction_width*gpu.config.linearValues*4);
    }
}
Engine::Engine(const char *folder,const char *library,IEXL3Options opts,IEXL3Progress progress,void *ctx)
    : modelFolder(folder),source(folder),gpu(library,source.config),options(opts),layers(source.config.layers) {
    const double t0=timeNow();
    constexpr u64 MiB=1ull<<20;
    const auto available=iexl3_available_memory();
    const auto projection=source.linear("lm_head",gpu.config.hidden,gpu.config.vocab);
    if(opts.flags & IEXL3_PAGE_IO) source.alignExperts(opts.read_parts==1);
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR

    const u32 deferred=(opts.flags&IEXL3_FILE_WEIGHTS) && (opts.flags&(IEXL3_MTP|IEXL3_AUTO_MTP))
        ? opts.flags&(IEXL3_MTP|IEXL3_AUTO_MTP|IEXL3_VERIFY_PAIR) : 0;
    opts.flags&=~deferred;
#endif
    const auto plan=MemoryPlan::choose(opts,source.expertHalfBits,available,projection.halfBits,source.slotBytes,gpu.config);
    options=opts=plan.options;
    stats.prediction_width=plan.predictionWidth;
    attentionRows=incrementalAttention() ? KVLayout::growth(0,opts.context) : opts.context;
    for(u32 j=0;j<IEXL3_MAX_BLOCK;++j) {
        const auto suffix=rowSuffix[j]+std::to_string(opts.resident_bits);
        gdnIn[j]=gpu.kernel("gdn_in_"+suffix);
        qsaIn[j]=gpu.kernel("qsa_in_"+suffix);
        sharedIn[j]=gpu.kernel("shared_in_"+suffix);
    }
    if(opts.flags & IEXL3_FILE_WEIGHTS)
        gpu.resident=std::make_unique<Resident>(gpu,source,folder,opts,plan.denseBytes,plan.nativeHead);
    for(u32 i=0;i<gpu.config.layers;i++) @autoreleasepool {
        if(progress && progress(ctx,int(i),gpu.config.layers+1)) throw std::runtime_error("Load cancelled");
        loadLayer(layers[i],i);
    }
    if(progress && progress(ctx,gpu.config.layers,gpu.config.layers+1)) throw std::runtime_error("Load cancelled");
    loadMixer(finalMix,"model.language_model.hyper_connection_mixer.",true);
    if(plan.nativeHead) {
        head.native(gpu,projection);
        stats.head_half_bits=projection.halfBits;
        stats.weights_bytes+=head.bytes();
    } else head=matrix("lm_head",gpu.config.hidden,gpu.config.vocab);
    if(gpu.resident) {
        gpu.resident->finish();
        stats.mapped_bytes=gpu.resident->mapped;
        stats.prepared_bytes=gpu.resident->bytes;
        stats.reused_weights=gpu.resident->reused;
        gpu.resident.reset();
    }
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    if(deferred) {
        const auto room=plan.draftAllowance(available,iexl3_available_memory(),gpu.device.currentAllocatedSize,
                                            stats.mapped_bytes,gpu.device.recommendedMaxWorkingSetSize);

        if(room>=available || (deferred&(IEXL3_MTP|IEXL3_VERIFY_PAIR))) {
            opts.flags|=deferred;
            const auto draftPlan=MemoryPlan::choose(opts,source.expertHalfBits,room,projection.halfBits,source.slotBytes,gpu.config);
            options=opts=draftPlan.options;
            stats.prediction_width=draftPlan.predictionWidth;
            if(opts.flags&IEXL3_VERIFY_PAIR)
                for(u32 i=0;i<gpu.config.layers;++i)reserveRollback(layers[i],i);
        }
    }
#endif
    if(opts.flags&IEXL3_MTP)loadDraft(folder,plan.nativeHead);
    else gpu.prefillWeights.reset();

    w.allocate(gpu,1,opts.context);
    if((opts.flags&IEXL3_LOOKAHEAD) && opts.forecast_depth) {

        forecastHistory=gpu.buffer(gpu.config.layers*64*2*gpu.config.experts*sizeof(uint16_t));
        forecastPending=gpu.buffer(IEXL3_MAX_BLOCK*gpu.config.experts*sizeof(uint16_t));
    }
    if(opts.flags & IEXL3_BYPASS_FILE_CACHE)source.bypassFileCache();
    const u64 free=iexl3_available_memory();
    const u64 guard=384*MiB+MemoryPlan::workspaceGrowth(std::min(opts.batch,256u),opts.context,gpu.config);
    const u64 allocated=gpu.device.currentAllocatedSize;
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    const bool reused=gpu.a20Pro && gpu.config.legacy() && stats.reused_weights;
    const u64 remaining=MemoryPlan::afterLoad(available,free,allocated,stats.mapped_bytes,
                                              gpu.device.recommendedMaxWorkingSetSize,reused);
#else
    const u64 remaining=MemoryPlan::afterLoad(available,free,allocated);
#endif
    memoryCeiling=allocated+remaining;
    const u64 limit=remaining>guard ? remaining-guard : 0;
    const KVLayout layout(opts,opts.batch,gpu.config);
    u64 surplus=0;
    if(gpu.a20Pro && gpu.config.legacy() && stats.mapped_bytes && !opts.cache_mib &&
       opts.context==8192 && opts.batch==1024 && !(opts.flags&(IEXL3_KV4|IEXL3_KV8)) &&
       source.expertHalfBits==5 && opts.resident_bits==6 && projection.halfBits==8) {
        u64 reserve=MemoryPlan::freeReserve+MemoryPlan::maxStaging+
                    MemoryPlan::workspaceGrowth(opts.batch,opts.context,gpu.config);
        const u64 growth=layout.bound(opts.context)-layout.bound(attentionRows);
        if(growth)reserve+=growth*(gpu.config.fullLayers()+u32(bool(draft)))+layout.bound(opts.context);
        if(remaining>reserve)surplus=remaining-reserve;
    }
    const u64 budget=plan.cacheBudget(limit);
    const u64 goal=plan.cacheBudget(limit,surplus);
    if(goal>budget)extraCapacity=goal;
    gpu.executionStats.cache_budget_bytes=budget;
    pager=std::make_unique<Pager>(gpu,source,opts.batch,budget,opts.flags&IEXL3_LOOKAHEAD ? opts.forecast_depth : 0u,
                                  opts.read_parts,0,extraCapacity!=0);
    stats.cache_bytes=pager->size(); stats.cache_slots=pager->slots();
    if(pager->canShrink())cacheState=CacheState::ready;
    stats.batch=opts.batch;
    stats.kv_bytes=layout.allLayers(bool(draft));
    gpu.executionStats.bound_kv_bytes=layout.bytes(attentionRows)*(gpu.config.fullLayers()+u32(bool(draft)));
    stats.resident_bits=opts.resident_bits;stats.expert_half_bits=source.expertHalfBits;
    seenTokens.assign((gpu.config.vocab+63)/64,0);
    reset();
    stats.load_seconds=timeNow()-t0;
    if(progress)progress(ctx,gpu.config.layers+1,gpu.config.layers+1);
}
void Engine::reset() {
    gpu.discard();pager->drain();
    forecastRows=0;
    dropPrompt();
    if((attentionRows>512 || !valid) && incrementalAttention()) {
        auto release=[](Attention &a) {
            a.kv=nil;
            a.compressed=nil;
            a.rows.reset();
            a.indexRows.reset();
        };
        for(auto &l:layers)if(!l.gdn.state)release(l.qsa);
        if(draft)release(draft->layer.qsa);
        attentionRows=0;
        gpu.executionStats.bound_kv_bytes=0;
    }
    for(Buffer b : state) std::memset(b.contents,0,b.length);
    for(auto &l:layers)l.gdn.pending=0;
    rotary={};
    std::fill(seenTokens.begin(),seenTokens.end(),0);
    stats.position=0; prev=prev2=EOT; cancelled=false; valid=true;
    recentAcceptance=realized=0.75f;
    if(draft) {
        draft->proposedFor=gpu.config.vocab;
        if(draft->inputs.length>size_t(IEXL3_MAX_BLOCK)*gpu.config.hidden*4)
            draft->inputs=gpu.buffer(size_t(IEXL3_MAX_BLOCK)*gpu.config.hidden*4);
    }
    if(w.capacity>IEXL3_MAX_BLOCK)w.shrinkToDecode(gpu,options.context);
    if(memoryPressure) {
        const auto free=iexl3_available_memory();
        memoryCeiling=std::min<u64>(memoryCeiling,gpu.device.currentAllocatedSize+free);
        memoryPressure=free<640*MemoryPlan::MiB;
    }
    serviceCache();
}
IEXL3Stats Engine::telemetry() const {
    IEXL3Stats s=stats;
    s.cache_hits=pager->hits; s.cache_misses=pager->misses; s.bytes_read=pager->bytes;
    s.read_wait_seconds=pager->waitTime;
    s.predicted_reads=pager->forecasts;s.useful_predictions=pager->saved;
    s.footprint_bytes=footprint();
    s.working_bytes=gpu.device.currentAllocatedSize;
    s.tensor_dispatches=gpu.tensorDispatches;
    s.prompt_bytes=prompt.bytes;
    return s;
}
}
