#include "Pager.hpp"
#include "Resident.hpp"
#include "PrefillOrder.hpp"
#include "OpeningOrder.hpp"
#include "LearnedOrder.hpp"
#include <dispatch/dispatch.h>
#include <numeric>

namespace iexl3 {
namespace {

struct GridSizes {
    struct alignas(16) Size { u32 x,y,z,pad=0; };
    static_assert(sizeof(Size)==16);
    Size stage[5];
    static u32 columns(u32 batch) { return batch>1 && batch<=IEXL3_MAX_BLOCK ? 32 : 16; }

    GridSizes(const ModelConfig &c,u32 batch,u32 count,u32 groups) {
        const bool narrow=batch<=IEXL3_MAX_BLOCK;
        const u32 rows=(narrow || batch>=8) ? groups : count;
        stage[0]={c.hidden/128,count,1};
        stage[1]={2*c.ff/columns(batch),rows,narrow ? 8u : 1u};
        stage[2]={c.ff/128,count,1};
        stage[3]={c.hidden/columns(batch),rows,narrow ? 2u : 1u};
        stage[4]=stage[0];
    }
};
}

SlotMap::SlotMap(u32 count,u32 keys,u32 width,bool reuse)
    : slots(count), mapping(keys), history(keys), perLayer(width),
      trackPrompts(reuse && keys<=Layers*Experts && width<=Experts) {
    require(width && count>0 && keys>=count, "Invalid expert cache bounds");
    freeSlots.reserve(count);
    survivors.reserve(count);
    double p=1.0;
    for(u32 dt=0;dt<TableSize;++dt) {
        decayTable[dt]=float(p);
        scoreTable[dt]=float(p/std::pow(AgeOffset+double(dt),AgePower));
        p*=Decay;
    }
    clear();
}
void SlotMap::bumpOpClock() noexcept {
    if(++opClock<PinnedBit)return;

    opClock=1;
    for(auto &s : slots) s.lastOp=(s.lastOp&PinnedBit) | 1u;
}
void SlotMap::clear() noexcept {

    std::fill(mapping.begin(),mapping.end(),Invalid);
    std::fill(history.begin(),history.end(),History{});
    freeSlots.clear();
    for(u32 i=u32(slots.size());i-->0;) {
        slots[i]={};
        freeSlots.push_back(i);
    }
    pinnedCount=0;
    protectFrom=Invalid;
    recordFirst=protectEarlier=staged=false;
    previousBatch=0;
    now=tokBase=lastBatch=opClock=0;
    lastLayer=Invalid;
}
void SlotMap::beginLayer(u32 layer,u32 batch,bool sameLayerTile) noexcept {
    if(sameLayerTile)return;
    if(recordFirst && layer==1 && lastLayer==0) {
        protectEarlier=protectFrom!=Invalid && previousBatch==lastBatch && previous==first;
        previousBatch=lastBatch;
        previous=first;
        recordFirst=false;
    }
    if(layer<=lastLayer) {
        tokBase+=lastBatch;
        recordFirst=trackPrompts && layer==0 && batch>=16 && batch<192;
        if(recordFirst)first.reset();
        protectFrom=(recordFirst && lastBatch>0 && lastBatch<=IEXL3_MAX_BLOCK) || (staged && batch>=16) ? perLayer : Invalid;
        staged=false;
        protectEarlier=false;
        if(protectFrom!=Invalid)
            for(size_t key=0;key<mapping.size();++key)beforePrompt[key]=mapping[key]!=Invalid;
        lastBatch=batch;
    }
    if(protectFrom!=Invalid) protectFrom=(layer+1)*perLayer;
    lastLayer=layer;
    now=tokBase+lastBatch;
}
u32 SlotMap::selectVictim() const noexcept {
    if(!freeSlots.empty())return freeSlots.back();
    return protectFrom==Invalid ? victim<false>() : victim<true>();
}
template<bool prompt>
u32 SlotMap::victim() const noexcept {
    u32 best=Invalid,bestOp=~0u,bestTier=prompt ? 1u : 0u;
    float bestScore=INFINITY;
    const u32 n=u32(slots.size());
    for(u32 i=0;i<n;++i) {
        const Slot &s=slots[i];
        if(s.lastOp&PinnedBit)continue;
        const u32 tier=prompt && s.key>=protectFrom;
        if(tier>bestTier)continue;
        const u32 dt=now>=s.lastPos ? now-s.lastPos : 0u;
        const bool fresh=prompt && protectEarlier && !beforePrompt[s.key];
        const float sc=dt<TableSize && !fresh ? s.freq*scoreTable[dt] : 0.f;
        if(tier<bestTier || sc<bestScore || (sc==bestScore && s.lastOp<bestOp)) {
            bestTier=tier;
            bestScore=sc;
            bestOp=s.lastOp;
            best=i;
        }
    }
    return best;
}
void SlotMap::shrink(const std::vector<u32> &physical,u32 count) {
    require(count && count<slots.size() && physical.size()==slots.size() && !pinnedCount,
            "Cannot resize an active expert cache");

    survivors.clear();
    for(u32 i=0;i<slots.size();++i) {
        const auto &s=slots[i];
        if(s.key!=Invalid && physical[i]<count)
            survivors.push_back({physical[i],s});
    }
    slots.resize(count);
    std::fill(mapping.begin(),mapping.end(),Invalid);
    for(auto &s : slots) s={};
    for(const auto &entry : survivors) {
        auto &s=slots[entry.physical];
        require(s.key==Invalid,"Aliased expert cache slots");
        s=entry.slot;
        mapping[s.key]=entry.physical;
    }
    freeSlots.clear();
    for(u32 i=count;i-->0;)
        if(slots[i].key==Invalid)freeSlots.push_back(i);
}
u32 SlotMap::detach(u32 key) {
    if(recordFirst && key<perLayer)first[key]=true;
    const u32 i=mapping.at(key);
    if(i!=Invalid) {
        Slot &s=slots[i];
        require(!(s.lastOp&PinnedBit),"Detaching an already pinned slot");
        s.lastOp|=PinnedBit;
        ++pinnedCount;
    }
    return i;
}
u32 SlotMap::reserve(u32 key) {
    const u32 i=selectVictim();
    require(i!=Invalid,"Expert cache too small to hold current layer");
    if(!freeSlots.empty())freeSlots.pop_back();
    Slot &s=slots[i];
    if(s.key!=Invalid)mapping[s.key]=Invalid;
    const auto &h=history.at(key);
    s.key=key;
    s.freq=h.freq;
    s.lastPos=h.lastPos;
    s.lastOp=PinnedBit;
    ++pinnedCount;
    mapping.at(key)=i;
    return i;
}
float SlotMap::decayed(const History &h,u32 pos) const noexcept {
    const u32 dt=pos>=h.lastPos ? pos-h.lastPos : 0u;
    return dt<TableSize ? h.freq*decayTable[dt] : 0.f;
}
void SlotMap::unpin(Slot &s,float freq,u32 pos) {
    require(s.lastOp&PinnedBit,"Releasing an unpinned slot");
    s.freq=freq;
    s.lastPos=pos;
    bumpOpClock();
    s.lastOp=opClock;
    --pinnedCount;
}
void SlotMap::release(u32 i,bool reused) {
    Slot &s=slots.at(i);
    auto &h=history.at(s.key);
    unpin(s,decayed(h,now)+(reused ? ProtectBonus : 1.f),now);
    h={s.freq,now};
}
void SlotMap::release(u32 i,u32 uses,float weightSum,u32 ageOffset) {
    Slot &s=slots.at(i);
    auto &h=history.at(s.key);
    const u32 pos=now>ageOffset ? now-ageOffset : 0u;
    const float u=float(std::max(uses,1u));
    const float avgW=std::clamp(weightSum/u,0.f,1.f);
    unpin(s,decayed(h,pos)+std::sqrt(u)*(1.f+WeightScale*avgW),pos);
    h={s.freq,pos};
}
void SlotMap::releaseSpeculative(u32 i) {
    Slot &s=slots.at(i);
    unpin(s,std::max(decayed(history.at(s.key),now),0.25f),now);
}
Pager::Pager(GPU &gpu,const Checkpoint &m,u32 batch,u64 budget,u32 wantedDepth,u32 draftRate,bool expand) : model(m) {
    rate=draftRate ? draftRate : m.expertHalfBits;
    stride=u32(alignUp(draftRate ? model.config.payload(rate) : m.slotBytes,256));
    slotsPerBank=u32(std::min<u64>(gpu.device.maxBufferLength,1024ull<<20)/stride);
    capacity=u32(std::min<u64>({budget/stride,slotsPerBank*IEXL3_BANKS,model.config.layers*model.config.experts}));
    if(draftRate) {
        require(capacity>=model.config.experts,"Not enough space for the prediction layer");
        capacity=model.config.experts;
        slotsPerBank=std::min(slotsPerBank,64u);
    }
    require(capacity>=model.config.requiredSlots(batch),"More available memory is needed for the expert cache");
    depth=std::min({wantedDepth,Active,capacity-model.config.requiredSlots(batch)});
    poolSize=depth ? std::min({MaxFutures,depth+6u,capacity-model.config.requiredSlots(batch)}) : 0u;

    if(!draftRate) {
        const u32 targetBanks=std::min<u32>(IEXL3_BANKS-1,12u);
        const u32 minPerBank=std::max(1u,(capacity+targetBanks-1)/targetBanks);
        slotsPerBank=std::min(slotsPerBank,minPerBank);
    }
    const u32 minimum=draftRate ? capacity : model.config.requiredSlots(batch)+poolSize;
    minimumBanks=(minimum+slotsPerBank-1)/slotsPerBank;
    map=std::make_unique<SlotMap>(capacity-poolSize,model.config,gpu.a20Pro && !draftRate);
    physical.resize(capacity-poolSize);
    std::iota(physical.begin(),physical.end(),0u);
    for(u32 j=0;j<poolSize;j++) {
        next[j].slot=capacity-poolSize+j;
        next[j].group=dispatch_group_create();
    }

    bool loadedFromDisk=draftRate && gpu.resident && !gpu.resident->isWriting();
    for(u32 i=0;i<IEXL3_BANKS;i++) @autoreleasepool {
        const u32 first=i*slotsPerBank;
        if(first>=capacity)break;
        ++banks.count;
        const size_t bankBytes=size_t(expand ? slotsPerBank : std::min(capacity-first,slotsPerBank))*stride;
        Buffer b=nil;
        if(loadedFromDisk) {
            b=gpu.resident->getRaw(0x100u+i,bankBytes);
            if(!b)loadedFromDisk=false;
        }
        banks.buffers[i]=b ? b : gpu.buffer(bankBytes,"Expert cache");
        dst[i]=static_cast<uint8_t *>(banks.buffers[i].contents);
    }
    draftPreloaded=loadedFromDisk && banks.count>0;
    banks.prepare(gpu);
    const size_t total=std::max(batch,16u)*Active;
    const size_t pairs=std::min(total,size_t(Work::limit));
    projected=gpu.buffer(pairs*2*model.config.hidden*4);

    scratch=gpu.buffer(4*std::max<size_t>(pairs*model.config.hidden,
                                         Work::hitOffset*8*2*model.config.ff));
    mid=gpu.buffer(pairs*model.config.ff*4);
    static_assert(16*Active>=2*Work::hitOffset);
    work.indirect=gpu.buffer(sizeof(GridSizes));
    work.cached=gpu.buffer(sizeof(GridSizes));
    selectCached=gpu.kernel("select_cached");
    work.tasks=gpu.buffer(total*sizeof(Task));
    work.groups=gpu.buffer(total*sizeof(Task));
    const auto suffix=std::to_string(rate);
    auto projections=[&](const std::string &prefix,const std::string &width) {
        return Projections{gpu.kernel(prefix+"gate"+width+"_"+suffix),
                           gpu.kernel(prefix+"down"+width+"_"+suffix)};
    };
    for(u32 j=0;j<IEXL3_MAX_BLOCK;++j)
        narrow[j]=projections("",j ? std::to_string(j+1) : "");
    if(gpu.a20Pro && model.config.legacy() && !draftRate && rate==5) {
        matrix={gpu.optionalKernel("fold64_gate_5",128),gpu.optionalKernel("fold64_down_5",128)};
        foldGroups=matrix.gate && matrix.down;
    }
    if(!foldGroups)matrix=projections("","8");
    scalar=projections("generic_","");
    input=gpu.kernel("expert_input"); activate=gpu.kernel("expert_activate"); finish=gpu.kernel("expert_finish");
}
Pager::~Pager() { finishReads(); }
void SlotMap::grow(u32 next) {
    const u32 before=u32(slots.size());
    require(next>before && next<=mapping.size() && !pinnedCount,"Cannot grow active slots");
    freeSlots.reserve(next);
    survivors.reserve(next);
    slots.resize(next);
    for(u32 i=next;i>before;--i)freeSlots.push_back(i-1);
}

std::unique_ptr<WeightSet> Pager::requestBanks(GPU &gpu) const {
    auto set=std::make_unique<WeightSet>(gpu.device,banks.count);
    for(u32 i=0;i<banks.count;++i)set->add(banks.buffers[i]);
    set->request();
    return set;
}
bool Pager::extend(GPU &gpu,u64 target) {
    const auto fresh=u32(target/stride);
    if(trace || anyActive() || fresh<=capacity || fresh>model.config.layers*model.config.experts ||
       fresh>slotsPerBank*IEXL3_BANKS)return false;
    require(physical.size()==capacity-poolSize,"Unexpected cache extension");
    finishReads();
    BankSet revised;
    for(u32 j=0;j<banks.count;++j) {
        require(banks.buffers[j].length==size_t(slotsPerBank)*stride,"Missing full bank");
        revised.buffers[j]=banks.buffers[j];
    }
    revised.count=(fresh+slotsPerBank-1)/slotsPerBank;
    auto pointers=dst;
    for(u32 i=banks.count;i<revised.count;++i) {
        const auto count=std::min(fresh-i*slotsPerBank,slotsPerBank);
        revised.buffers[i]=gpu.buffer(size_t(count)*stride,"Extra experts");
        pointers[i]=static_cast<uint8_t *>(revised.buffers[i].contents);
    }
    revised.prepare(gpu);
    auto slots=physical;
    slots.reserve(fresh-poolSize);
    for(u32 i=capacity;i<fresh;i++)slots.push_back(i);
    map->grow(fresh-poolSize);
    physical.swap(slots);
    dst=pointers;
    banks=std::move(revised);
    capacity=fresh;
    return true;
}

void Pager::shrink(u32 releaseBanks) {
    require(canShrink(),"The expert cache is already at its minimum");
    finishReads();
    const u32 drop=releaseBanks ? releaseBanks : std::max(1u,(banks.count+3)/4);
    const u32 target=banks.count>drop ? banks.count-drop : minimumBanks;
    const u32 keep=std::max(minimumBanks,target);
    const u32 remaining=keep*slotsPerBank;
    map->shrink(physical,remaining-poolSize);
    physical.resize(remaining-poolSize);
    std::iota(physical.begin(),physical.end(),0u);
    for(u32 j=0;j<poolSize;j++) next[j].slot=remaining-poolSize+j;
    std::fill(dst.begin()+keep,dst.end(),nullptr);
    banks.truncate(keep);
    capacity=remaining;
}
bool Pager::anyActive() const {
    return std::any_of(next.begin(),next.begin()+poolSize,[](const Future &f){ return f.active; });
}
void Pager::finishReads() {
    for(u32 j=0;j<poolSize;++j) {
        if(next[j].group) dispatch_group_wait(next[j].group,DISPATCH_TIME_FOREVER);
        next[j].active=false;
    }
}
void Pager::read(u32 id,u32 slot) const {
    model.experts[id].load(dst[slot/slotsPerBank]+size_t(slot%slotsPerBank)*stride);
}
void Pager::forecast(u32 layer,const Route *guesses,u32 batch) {
    if(!guesses || layer>=model.config.layers || !depth || !poolSize)return;

    std::array<float,Experts> scores{};
    std::array<u32,Experts> firstRank{};
    std::array<u32,Active*IEXL3_MAX_BLOCK> seen{};
    u32 nCand=0;
    const u32 rows=std::min(batch,u32(IEXL3_MAX_BLOCK));
    for(u32 b=0;b<rows;++b) {
        for(u32 r=0;r<Active;++r) {
            const auto g=guesses[b*Active+r];
            if(g.id>=model.config.experts)continue;
            const u32 key=layer*model.config.experts+g.id;
            if(map->resident(key))continue;
            const float m=std::isfinite(g.weight) && g.weight>0.f ? g.weight : 0.f;
            if(scores[g.id]==0.f) {
                seen[nCand++]=g.id;
                firstRank[g.id]=r;
            } else if(r<firstRank[g.id]) {
                firstRank[g.id]=r;
            }
            scores[g.id]+=0.43f+2.4f*m;
        }
    }
    if(!nCand)return;
    std::sort(seen.begin(),seen.begin()+nCand,[&](u32 a,u32 b) {
        if(scores[a]!=scores[b])return scores[a]>scores[b];
        if(firstRank[a]!=firstRank[b])return firstRank[a]<firstRank[b];
        return a<b;
    });
    const u32 maxIssue=rows==1 ? std::min(poolSize,depth>=6 ? Active : depth)
                               : std::min({poolSize,12u,depth*rows});
    constexpr float minScore=0.79f;
    u32 issued=0;
    for(u32 i=0;i<nCand && issued<maxIssue;++i) {
        if(scores[seen[i]]<minScore)break;
        const u32 key=layer*model.config.experts+seen[i];
        u32 slotIdx=poolSize;
        for(u32 j=0;j<poolSize;++j) {
            if(!next[j].active && dispatch_group_wait(next[j].group,DISPATCH_TIME_NOW)==0) {
                slotIdx=j;
                break;
            }
        }
        if(slotIdx==poolSize)break;
        auto *f=&next[slotIdx];
        f->key=key;
        f->active=true;
        f->ready=false;
        ++issued;
        ++forecasts;
        bytes+=model.experts[key].ioBytes;
        const u32 physSlot=f->slot;
        dispatch_group_async(f->group,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            try { read(key,physSlot); f->ready=true; }
            catch(...) {  }
        });
    }
}
bool Pager::readReserved(const Reservation *jobs,u32 count,bool protect,bool speculative) {
    if(!count)return true;
    std::atomic<bool> failed=false;
    auto load=[&](size_t i) {
        const auto [slot,key]=jobs[i];
        try { read(key,physical[slot]); }
        catch(...) { failed.store(true,std::memory_order_relaxed); }
    };
    auto *fn=&load;
    auto queue=dispatch_get_global_queue(protect ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED,0);
    dispatch_apply(count,queue,^(size_t i){ (*fn)(i); });
    if(failed.load(std::memory_order_relaxed)) {

        invalidate();
        return false;
    }
    for(u32 j=0;j<count;++j) {
        if(protect && !speculative)map->release(jobs[j].slot,true);
        else map->releaseSpeculative(jobs[j].slot);
    }
    return true;
}

u32 Pager::stagePrefix(const std::function<bool(u32,u32)> &stop) try {
    require(!trace,"Opening reads are incompatible with cache replay");
    require(!anyActive(),"Outstanding reads before the first prompt");
    if(!model.config.legacy())return 0;
    constexpr u32 ranks=24, wave=16, fill=3800;
    static_assert(std::size(OpeningOrder)==Layers && std::size(OpeningOrder[0])>=ranks);
    const u32 usual=std::min({(capacity-poolSize)/2,ranks*model.config.layers,u32((1ull<<30)/stride)});
    const u32 headroom=capacity>poolSize+64 ? capacity-poolSize-64 : usual;
    std::vector<u32> order;
    order.reserve(Layers*Experts);
    std::vector<bool> seen(Layers*Experts);
    const auto add=[&](u32 key) { if(key<seen.size() && !seen[key]) { seen[key]=true; order.push_back(key); } };
    for(u32 j=0;j<usual;++j)add((j%Layers)*Experts+OpeningOrder[j%Layers][j/Layers]);
    if(fill>usual) {
        for(u32 key : LearnedOrder)add(key);
        for(u32 rank=0;rank<std::size(PrefillOrder[0]);++rank)
            for(u32 layer=0;layer<Layers;++layer)add(layer*Experts+PrefillOrder[layer][rank]);
    }
    const u32 n=std::min({std::max(usual,std::min(fill,headroom)),u32(order.size())});
    map->staged=true;
    u32 loaded=0;
    while(loaded<n && !stop(loaded,n)) {
        const u32 count=std::min(wave,n-loaded);
        Reservation jobs[wave];
        for(u32 j=0;j<count;j++) {
            const u32 key=order[loaded+j];
            require(!map->resident(key),"Duplicate opening expert");
            jobs[j]={map->reserve(key),key};
            bytes+=model.experts[key].ioBytes;
        }

        if(!readReserved(jobs,count,true,loaded>=usual))return 0;
        loaded+=count;
    }
    return loaded;
} catch(...) {
    invalidate();
    throw;
}

u32 Pager::reservePrefill(SlotMap &cache,u32 layer,u32 batch,Reservation *jobs,const Route *guesses) const {
    if(guesses) {
        struct Likely { u32 id; float score; };
        std::array<Likely,Experts> likely{};
        for(u32 j=0;j<Experts;++j)likely[j]={j,0.f};
        for(u32 j=0;j<batch*Active;++j) {
            const auto g=guesses[j];
            if(g.id<Experts)likely[g.id].score+=.43f+2.4f*(std::isfinite(g.weight) && g.weight>0.f ? g.weight : 0.f);
        }
        std::sort(likely.begin(),likely.end(),[](const Likely &a,const Likely &b) {
            return a.score!=b.score ? a.score>b.score : a.id<b.id;
        });
        u32 count=0;
        for(const auto &item:likely) {
            if(count>=48u || item.score<.79f)break;
            const u32 key=layer*model.config.experts+item.id;
            if(cache.resident(key))continue;
            if(layer && !cache.canReserveExcept(layer-1))break;
            jobs[count++]={cache.reserve(key),key};
        }
        return count;
    }
    const u32 window=rate>6 ? std::min(120u,16+batch/8) : 32+batch/7;
    const u32 limit=std::min({batch/4,window,u32(std::size(PrefillOrder[0]))});
    u32 count=0;
    for(u32 j=0;j<limit;++j) {
        const u32 expert=PrefillOrder[layer][j], key=layer*model.config.experts+expert;
        if(cache.resident(key)) continue;
        if(layer && !cache.canReserveExcept(layer-1))break;
        jobs[count++]={cache.reserve(key),key};
    }
    return count;
}
Pager::Primed Pager::prime(u32 layer,u32 batch,const Route *guesses) {
    if(!model.config.legacy())return {};
    require(layer<model.config.layers && batch>IEXL3_MAX_BLOCK && !anyActive(),"Invalid prefill overlap");
    const double start=timeNow();
    Primed issued;
    std::array<Reservation,Experts> jobs{};
    const u32 count=reservePrefill(*map,layer,batch,jobs.data(),guesses);
    for(u32 j=0;j<count;++j) {
        const auto key=jobs[j].key;
        issued.set(key%Experts);
        bytes+=model.experts[key].ioBytes;
    }
    forecasts+=count;
    if(!readReserved(jobs.data(),count,false))issued.reset();
    waitTime+=timeNow()-start;
    return issued;
}

void Pager::startTrace() {
    require(!hits && !misses && !forecasts && !bytes && !trace && model.config.legacy(),
            "Cache replay requires a fresh Qwen4-35B session");
    trace=std::make_unique<CacheTrace>();
}

u64 Pager::replayMisses(u32 cacheMiB) const {
    require(trace && !trace->steps.empty(),"No cache trace");
    const u32 count=cacheMiB ? u32(std::min<u64>((u64(cacheMiB)<<20)/stride,Layers*Experts)) : capacity;
    require(count>=capacity,"Replay requires at least the measured cache capacity");
    SlotMap shadow(count-poolSize,model.config,map->reusesPrompts());
    u64 demand=0;
    std::array<u32,Experts> slots{};
    std::array<Reservation,Experts> jobs{};
    for(const auto &step:trace->steps) {
        const auto *events=trace->accesses.data()+step.start;
        Primed early;
        if(step.prime) {
            const auto issued=reservePrefill(shadow,step.layer,step.batch,jobs.data());
            for(u32 j=0;j<issued;++j) {
                early.set(jobs[j].key%Experts);
                shadow.releaseSpeculative(jobs[j].slot);
            }
        }
        shadow.beginLayer(step.layer,step.batch);
        for(u32 j=0;j<step.count;++j)slots[j]=shadow.detach(events[j].key);
        for(u32 j=0;j<step.count;++j) {
            const auto key=events[j].key;
            if(SlotMap::missing(slots[j])) {
                slots[j]=shadow.reserve(key);
                ++demand;
            } else if(early.test(key%Experts))++demand;
        }
        for(u32 j=0;j<step.count;++j)
            shadow.release(slots[j],events[j].uses,events[j].weight);
    }
    require(count!=capacity || demand==misses,"Cache replay does not reproduce the measured misses");
    return demand;
}

void Pager::Window::finish() {
    for(u32 j=0;j<used;j++) {
        auto &key=keys[order[j]];
        const u32 age=rows>key.lastRow+1 ? rows-1-key.lastRow : 0u;
        pager.map->release(key.slot,key.count,key.weight,age);
        key={};
    }
    done=used=0;
}

void Pager::prepare(u32 layer,const Route *routes,u32 batch,
                    const Submit &submit,const Primed *primed,bool cachedSubmitted,Window *window) try {
    const double start=timeNow();
    struct Demand { u32 id,count,slot,start; float weight; bool found; };
    std::array<Demand,Experts> d{};
    std::array<u32,Experts> keys{},read{};
    u32 unique=0, nread=0;
    for(u32 i=0;i<batch*model.config.active;i++)
        require(routes[i].id<model.config.experts && std::isfinite(routes[i].weight),"Invalid expert route");
    map->beginLayer(layer,window ? window->rows : batch,window && window->done>0);
    for(u32 i=0;i<batch*model.config.active;i++){
        const auto &r=routes[i];
        auto &v=d[r.id];
        v.weight+=r.weight;
        if(window)window->keys[r.id].lastRow=window->done+i/model.config.active;
        if(!v.count++){
            keys[unique++]=r.id; v.id=layer*model.config.experts+r.id;
            v.slot=window && window->keys[r.id].count ? window->keys[r.id].slot : map->detach(v.id);
            v.found=!SlotMap::missing(v.slot);
        }
    }
    if(trace) {
        require(!window && trace->accesses.size()<262144 && trace->steps.size()<16384,
                "Cache replay is limited to short replies");
        auto &events=trace->accesses;
        const u32 start=u32(events.size());
        trace->steps.push_back({start,unique,layer,batch,primed!=nullptr});
        for(u32 j=0;j<unique;++j) {
            const auto &v=d[keys[j]];
            events.push_back({v.id,v.count,v.weight});
        }
    }
    auto *tasks=(Task *)work.tasks.contents,*groups=(Task *)work.groups.contents;
    u32 count=0,groupCount=0;
    work.tiles.clear();
    work.tiles.emplace_back();
    for(u32 i=0;i<unique;i++){
        auto &v=d[keys[i]];
        if(!v.found) v.slot=map->reserve(v.id);
    }

    if(cachedSubmitted) {
        require(batch<=IEXL3_MAX_BLOCK && !submit && !primed,"Incompatible expert schedule");
        for(u32 j=0;j<unique;j++)if(!d[keys[j]].found)read[nread++]=keys[j];
    } else {
        auto order=keys;
        if(submit) {
            require(batch>1 && !anyActive(),"Cannot stream a speculated layer");
            std::sort(order.begin(),order.begin()+unique,[&](u32 a,u32 b) {
                if(d[a].found!=d[b].found) return d[a].found;
                return d[a].count>d[b].count;
            });
        }
        u32 wave=0;
        for(u32 i=0;i<unique;i++){
            auto &v=d[order[i]];
            if(!v.found) {
                const bool readyHits=!nread && work.tiles.back().count;
                if(submit && (readyHits || nread-wave>=(wave ? 32u : 16u))) {
                    wave=nread;
                    work.tiles.push_back({count,0,groupCount,0});
                }
                read[nread++]=order[i];
            }
            v.start=count;

            for(u32 j=0;j<v.count;) {
                const u32 left=v.count-j;
                const u32 width=Work::groupWidth(batch,left,foldGroups);
                if(work.tiles.back().count+std::min(width,left)>Work::limit) {
                    if(!v.found)wave=work.tiles.back().ready;
                    work.tiles.push_back({count,0,groupCount,0});
                }
                auto &tile=work.tiles.back();
                const u32 take=Work::groupRows(width,left,tile.count,foldGroups && batch>=8);
                j+=take;
                tile.ready=nread;
                groups[groupCount++]={tile.count,take};
                tile.count+=take;tile.groups++;
                count+=take;
            }
        }
    }
    u32 totalMiss=nread;

    std::array<Demand *,MaxFutures> matches{};
    for(u32 j=0;j<poolSize;j++) {
        if(!next[j].active)continue;
        for(u32 q=0;q<nread;q++) {
            auto &v=d[read[q]];
            if(v.id!=next[j].key) continue;
            matches[j]=&v;
            read[q]=read[--nread];
            break;
        }
        if(!matches[j])next[j].active=false;
    }
    if(cachedSubmitted) {

        for(u32 j=0;j<unique;j++) {
            auto &v=d[keys[j]];
            if(v.found)continue;
            v.start=count;
            groups[groupCount++]={count,v.count};
            count+=v.count;
        }
        const GridSizes sizes(model.config,batch,count,groupCount);
        std::memcpy(work.indirect.contents,&sizes,sizeof sizes);
    }
    auto readRange=[&](u32 first,u32 limit) {
        if(first==limit) return;
        const u32 jobs=limit-first;
        for(u32 j=first;j<limit;j++) bytes+=model.experts[d[read[j]].id].ioBytes;
        const auto load=[&](u32 i) {
            const auto &v=d[read[first+i]];
            this->read(v.id,physical[v.slot]);
        };
        if(jobs==1) load(0);
        else parallel(jobs,load);
    };
    if(!submit) readRange(0,nread);
    for(u32 j=0;j<poolSize;j++) {
        if(auto *v=matches[j]) {
            auto &f=next[j];
            dispatch_group_wait(f.group,DISPATCH_TIME_FOREVER);
            f.active=false;
            if(f.ready) {
                std::swap(physical[v->slot],f.slot);
                saved++;
            } else {

                this->read(v->id,physical[v->slot]);
                bytes+=model.experts[v->id].ioBytes;
            }
        }
    }
    for(u32 i=0;i<batch*model.config.active;i++){
        auto &v=d[routes[i].id];
        if(!cachedSubmitted || !v.found)tasks[v.start++]={ticket(v.id,v.slot),i};
    }
    if(submit) {
        u32 ready=0;
        std::span<const Work::Tile> tiles=work.tiles;
        while(!tiles.empty()) {
            readRange(ready,tiles.front().ready);
            ready=tiles.front().ready;
            size_t count=1;
            while(count<tiles.size() && tiles[count].ready==ready)++count;
            submit(tiles.first(count));
            tiles=tiles.subspan(count);
        }
    }
    for(u32 i=0;i<unique;i++){
        const auto &v=d[keys[i]];

        const bool early=primed && v.found && primed->test(keys[i]);
        if(early){++saved;++totalMiss;}
        if(window) {
            auto &key=window->keys[keys[i]];
            if(!key.count) {
                window->order[window->used++]=keys[i];
                key.slot=v.slot;
            }
            key.count+=v.count;
            key.weight+=v.weight;
        } else {
            map->release(v.slot,v.count,v.weight);
        }
    }
    if(window) {
        window->done+=batch;
        if(window->done==window->rows)window->finish();
    }
    hits+=u64(batch)*model.config.active-totalMiss; misses+=totalMiss;
    waitTime+=timeNow()-start;
} catch(...) {

    invalidate();
    throw;
}
void Pager::encodeCached(GPU &gpu,u32 layer,Run p,Buffer routes,Buffer x,Buffer output) {

    static_assert(Active*IEXL3_MAX_BLOCK==32 && Layers*Experts<65536);
    std::array<u32,Experts> table{};
    for(u32 j=0;j<model.config.experts;++j) {
        const u32 key=layer*model.config.experts+j;
        const u32 slot=map->lookup(key);
        table[j]=SlotMap::missing(slot) ? ~0u : ticket(key,slot);
    }
    constexpr size_t offset=Work::hitOffset*sizeof(Task);
    gpu.launch(selectCached,grid(1),32,routes,table,Binding{work.tasks,offset},
               Binding{work.groups,offset},work.cached,p.batch);
    encodeTile(gpu,p,x,output,{Work::hitOffset,0,Work::hitOffset,0},true);
}
void Pager::encodeTile(GPU &gpu,Run p,Buffer x,Buffer output,const Work::Tile &tile,bool indirect) {
    banks.use(gpu);
    p.stride=stride;p.slotsPerBank=slotsPerBank;p.bits2=rate;
    const bool decode=p.batch<=IEXL3_MAX_BLOCK;
    const bool grouped=tile.groups<tile.count && p.batch>=8;
    const auto &op=decode ? narrow[p.batch-1] : grouped ? matrix : scalar;
    const bool folded=foldGroups && grouped;
    const u32 threads=folded ? 128 : GridSizes::columns(p.batch)*2;
    const Binding tasks{work.tasks,tile.first*sizeof(Task)};
    const Binding groups{work.groups,tile.group*sizeof(Task)};
    GridSizes sizes(model.config,p.batch,tile.count,tile.groups);
    if(folded) {
        require(!indirect,"Invalid expert grid");
        ++gpu.executionStats.folded_expert_tiles;
        sizes.stage[1].x/=4;
        sizes.stage[3].x/=4;
    }
    auto dispatch=[&](u32 stage,Pipeline fn,u32 width,const auto &...args) {
        if(indirect) {
            Binding shape{tile.first ? work.cached : work.indirect,stage*sizeof(GridSizes::Size)};
            gpu.launch(fn,shape,width,banks.table,tasks,p,args...);
        } else {
            const auto &s=sizes.stage[stage];
            gpu.launch(fn,grid(s.x,s.y,s.z),width,banks.table,tasks,p,args...);
        }
    };
    p.splits=decode ? 8 : 1;
    dispatch(0,input,32,x,projected);
    dispatch(1,op.gate,threads,projected,scratch,groups);
    dispatch(2,activate,32,scratch,mid);
    if(decode)p.splits=2;
    dispatch(3,op.down,threads,mid,scratch,groups);
    dispatch(4,finish,32,scratch,output);
}
void Pager::encode(GPU &gpu, Run p,Buffer x,Buffer output) {
    for(const auto &tile : work.tiles) encodeTile(gpu,p,x,output,tile);
}
}
