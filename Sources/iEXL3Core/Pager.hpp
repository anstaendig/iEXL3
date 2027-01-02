#pragma once
#include "Metal.hpp"
#include <atomic>
#include <bitset>
#include <span>
#include <dispatch/dispatch.h>
namespace iexl3 {

class SlotMap {
    static constexpr u32 Invalid = ~0u;
    static constexpr u32 PinnedBit = 1u << 31;
    static constexpr u32 TableSize = 4096;
    static constexpr double Decay = 0.975;
    static constexpr double AgeOffset = 2.0;
    static constexpr double AgePower = 1.2;
    static constexpr float WeightScale = 5.0f;
    static constexpr float ProtectBonus = 4.0f;
    struct Slot { u32 key=Invalid; float freq=0.f; u32 lastPos=0, lastOp=0; };
    struct History { float freq=0.f; u32 lastPos=0; };
    struct Surviving { u32 physical; Slot slot; };
    std::vector<Slot> slots;
    std::vector<u32> mapping,freeSlots;
    std::vector<History> history;
    std::vector<Surviving> survivors;
    std::array<float,TableSize> decayTable{},scoreTable{};
    u32 perLayer;
    bool trackPrompts,recordFirst=false,protectEarlier=false;
    u32 protectFrom=Invalid,previousBatch=0;
    std::bitset<Experts> first,previous;
    std::bitset<Layers*Experts> beforePrompt;
    u32 pinnedCount=0, now=0, tokBase=0, lastBatch=0, lastLayer=Layers, opClock=0;
    template<bool prompt> u32 victim() const noexcept;
    u32 selectVictim() const noexcept;
    void bumpOpClock() noexcept;
    float decayed(const History &h,u32 pos) const noexcept;
    void unpin(Slot &s,float freq,u32 pos);
public:
    bool staged=false;
    explicit SlotMap(u32 count,u32 keys=Layers*Experts,u32 width=Experts,bool reuse=false);
    SlotMap(u32 count,const ModelConfig &c,bool reuse) : SlotMap(count,c.layers*c.experts,c.experts,reuse && c.legacy()) {}
    bool reusesPrompts() const noexcept { return trackPrompts; }
    void clear() noexcept;
    void grow(u32 next);
    void shrink(const std::vector<u32> &physical,u32 count);
    void beginLayer(u32 layer,u32 batch,bool sameLayerTile=false) noexcept;
    u32 lookup(u32 key) const { return mapping.at(key); }
    bool resident(u32 key) const { return !missing(lookup(key)); }

    u32 detach(u32 key);
    u32 reserve(u32 key);

    bool canReserveExcept(u32 layer) const {
        const u32 victim=selectVictim();
        if(victim==Invalid)return false;
        const u32 key=slots[victim].key;
        return key==Invalid || key/perLayer!=layer;
    }
    void release(u32 slot, bool reused);
    void release(u32 slot, u32 uses, float weightSum, u32 ageOffset=0);
    void releaseSpeculative(u32 slot);
    static bool missing(u32 slot) { return slot == Invalid; }
};
struct Work {

    static constexpr u32 limit=1024;
    static constexpr u32 groupWidth(u32 batch,u32 left,bool fold) {
        if(batch<=IEXL3_MAX_BLOCK)return batch;
        if(fold && batch>=8)return std::clamp(left&~7u,8u,64u);
        return left>=32 ? 32 : left>=16 ? 16 : 8;
    }
    static constexpr u32 groupRows(u32 width,u32 left,u32 used,bool fold) {
        if(fold && width>=8 && left>width && left-width<8 && used+left<=limit)
            return left;
        return std::min(width,left);
    }
    struct Tile { u32 first=0, count=0, group=0, groups=0, ready=0; };

    static constexpr u32 hitOffset=Active*IEXL3_MAX_BLOCK;
    Buffer tasks=nil,groups=nil,indirect=nil,cached=nil;
    std::vector<Tile> tiles;
};
class Pager {
    struct CacheTrace {
        struct Access { u32 key,uses; float weight; };
        struct Step { u32 start,count,layer,batch; bool prime; };
        std::vector<Access> accesses;
        std::vector<Step> steps;
    };
    std::unique_ptr<CacheTrace> trace;
    friend class PromptTiles;
    const Checkpoint &model;
    std::unique_ptr<SlotMap> map;
    BankSet banks;
    u32 capacity=0, slotsPerBank=0, stride=0, minimumBanks=0;
    u32 rate=0;
    bool draftPreloaded=false, foldGroups=false;
    std::array<uint8_t *,IEXL3_BANKS> dst{};
    struct Projections { Pipeline gate=nil,down=nil; };
    Projections narrow[IEXL3_MAX_BLOCK]{},matrix,scalar;
    Pipeline input,activate,finish,selectCached;
    Buffer projected=nil, scratch=nil, mid=nil;
    Work work;

    static constexpr u32 MaxFutures=16;
    struct Future {
        u32 key=~0u, slot=0;
        bool active=false, ready=false;
        dispatch_group_t group=nil;
    };
    std::array<Future,MaxFutures> next{};
    std::vector<u32> physical;
    u32 poolSize=0, depth=0;
    bool anyActive() const;

    u32 ticket(u32 key,u32 slot) const {
        return physical[slot] | ((model.experts[key].prefix/4)<<16);
    }
    void read(u32 id,u32 slot) const;
    struct Reservation { u32 slot,key; };
    u32 reservePrefill(SlotMap &cache,u32 layer,u32 batch,Reservation *jobs,const Route *guesses=nullptr) const;
    bool readReserved(const Reservation *jobs,u32 count,bool protect,bool speculative=false);
public:
    void finishReads();
    u64 hits=0, misses=0, bytes=0, forecasts=0, saved=0;
    double waitTime=0;
    Pager(GPU &gpu, const Checkpoint &model,u32 batch,u64 budget,u32 depth=0,u32 draftRate=0,bool expand=false);
    u32 stagePrefix(const std::function<bool(u32,u32)> &stop);
    bool isDraftPreloaded() const { return draftPreloaded; }
    void fillDraft();
    void persistDraft(GPU &gpu);
    void encodeDraft(GPU &gpu, Buffer routes, Buffer x, Buffer output);
    ~Pager();
    using Submit = std::function<void(std::span<const Work::Tile>)>;

    struct Window {
        Pager &pager;
        u32 rows,done=0,used=0;
        struct Held { u32 slot,count,lastRow; float weight; };
        std::array<Held,Experts> keys{};
        std::array<u32,Experts> order{};
        Window(Pager &owner,u32 total) : pager(owner),rows(total) {}
        ~Window() { if(used)pager.invalidate(); }
        void finish();
    };
    using Primed = std::bitset<Experts>;
    Primed prime(u32 layer,u32 batch,const Route *guesses=nullptr);
    void forecast(u32 layer,const Route *guesses,u32 batch);
    void prepare(u32 layer, const Route *routes, u32 batch,
                 const Submit &submit={},const Primed *primed=nullptr,bool cachedSubmitted=false,Window *window=nullptr);
    void encodeCached(GPU &gpu,u32 layer,Run p,Buffer routes,Buffer x,Buffer output);
    void encodeTile(GPU &gpu,Run p,Buffer x,Buffer output,const Work::Tile &tile,bool indirect=false);
    void encode(GPU &gpu,Run p,Buffer x,Buffer output);
    u64 size() const { return u64(capacity)*stride; }
    bool extend(GPU &,u64 target);
    std::unique_ptr<WeightSet> requestBanks(GPU &) const;
    void startTrace();
    u64 replayMisses(u32 cacheMiB) const;
    u32 slots() const { return capacity; }
    bool canShrink() const { return banks.count>minimumBanks; }
    void shrink(u32 releaseBanks=0);
    u32 bankCount() const { return banks.count; }
    void invalidate() { finishReads(); map->clear(); trace.reset(); }
};
}
