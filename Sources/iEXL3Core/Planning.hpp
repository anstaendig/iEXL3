#pragma once
#include "KVLayout.h"
#include "include/iEXL3.h"

namespace iexl3 {

struct MemoryPlan {
    IEXL3Options options;
    u64 denseBytes, reserveBytes;
    u32 predictionWidth;
    bool nativeHead;
    static constexpr u64 MiB = 1ull<<20;

    static constexpr u64 freeReserve=448*MiB, maxStaging=384*MiB;
    static constexpr u64 growthRoom=1700*MiB, warningRoom=1200*MiB, returnRoom=900*MiB, warningReserve=768*MiB, requestReserve=384*MiB;
    static constexpr double growthPause=30,growthRetry=2;

    constexpr u64 cacheBudget(u64 room,u64 surplus=0) const {
        if(options.cache_mib)return std::min(room,options.cache_mib*MiB);
        constexpr auto step=256*MiB;
        return std::min(room,std::clamp(surplus/step,4096*MiB/step,4608*MiB/step)*step);
    }

    static constexpr u64 afterLoad(u64 start,u64 fresh,u64 metal,u64 mapped=0,u64 workingSet=0,bool reused=false) {
        if(reused && mapped && workingSet)start=std::max(start,fresh);
        const u64 charged=metal-std::min(metal,mapped);
        const u64 room=std::min(fresh,start>charged ? start-charged : 0);
        if(!mapped || !workingSet)return room;
        return std::min(room,workingSet>metal ? workingSet-metal : 0);
    }

    u64 draftAllowance(u64 start,u64 fresh,u64 metal,u64 mapped,u64 workingSet) const {
        const u64 room=afterLoad(start,fresh,metal,mapped,workingSet);
        if(!room)return 0;
        return room+std::min({metal,denseBytes,UINT64_MAX-room});
    }

    static u64 stagingBudget(u64 freeBytes) {
        return freeBytes>freeReserve ? std::min(maxStaging,freeBytes-freeReserve) : 0;
    }

    static u64 workspaceGrowth(u32 batch,u32 context,const ModelConfig &c) {
        const u64 reuse=batch>=128 && c.legacy() ? 65536 : 0;
        return u64(batch)*(340000+c.extraRowBytes()+context-reuse);
    }

    static u64 frameBytes(u32 n,bool draft,const ModelConfig &c={}) {
        return alignUp(u64(n)*c.hc()*4,16384)+alignUp(u64(n)*c.pleWidth*4,16384)
             +(draft ? alignUp(u64(n)*c.hidden*4,16384) : 0);
    }
    static constexpr bool stageRoutes(u32 batch,u32 rows) {
        return batch==1024 && rows>=3*batch && rows<=8*batch && (rows%batch==0 || rows%batch>=128);
    }

    static u32 promptRows(u32 batch,u32 remaining,bool draft,u64 freeBytes,const ModelConfig &c={}) {
        if(remaining<=batch || u64(batch)*c.active<c.experts)
            return std::min(batch,remaining);
        const u64 spare=stagingBudget(freeBytes);
        const u64 frame=frameBytes(batch,draft,c);
        const u32 tiles=std::min({remaining/batch,32u,1+u32(spare/frame)});
        const u32 rows=tiles*batch,tail=remaining-rows;
        if(tiles<32 && tail>IEXL3_MAX_BLOCK && tail<batch &&
           frameBytes(tail,draft,c)<=spare-(tiles-1)*frame)return remaining;
        return rows;
    }

    static bool useTrellis(const IEXL3Options &opt,u32 headHalfBits) {
        return (opt.flags&IEXL3_AUTO_HEAD) && headHalfBits==8 && opt.resident_bits<=8;
    }

    static u64 weightBudget(u32 bits,u32 expertHalfBits,u32 headHalfBits,bool native) {

        u64 dense=(bits==16 ? 4900 : 600+275*bits)*MiB;
        if(bits==4 && expertHalfBits==4)dense+=81*MiB;
        if(native && headHalfBits && bits<=8) {
            const int saving=int(2*(bits+1))-int(headHalfBits);
            if(saving>0)dense-=u64(saving)*28*MiB;
            else dense+=u64(-saving)*31*MiB;
        }
        return dense;
    }

    static MemoryPlan choose(IEXL3Options opt,u32 expertHalfBits,u64 available,u32 headHalfBits=0,
                             u32 slotBytes=0,const ModelConfig &c={}) {
        c.validate();
        if(!c.hasMtp) {
            require(!(opt.flags&IEXL3_MTP),"Checkpoint has no MTP layer");
            opt.flags&=~IEXL3_AUTO_MTP;
        }
        if(!c.legacy())opt.flags&=~IEXL3_LOOKAHEAD;
        require(opt.context<=c.maxPositions,"Context exceeds max_position_embeddings");

        auto weights=[&](u32 bits,bool native) {
            const u64 base=weightBudget(bits,expertHalfBits,headHalfBits,native);
            if(c.legacy())return base;
            const u64 attention=std::max(4ull*c.valueWidth(),3ull*c.queryWidth()+2*c.kvWidth()+640);
            const u64 perLayer=4*c.hc()*256ull+c.hidden*(attention+3*c.ff);
            const u64 dense=perLayer*c.layers+u64(c.hidden)*c.vocab;
            const u64 fp16=u64(c.hidden)*(c.layers*(c.experts+2ull*c.linearValues+1)+5*c.pleWidth);
            return 600*MiB+2*fp16+dense*(bits==16 ? 16 : bits+1)/8
                +(bits==4 && expertHalfBits==4 ? u64(c.layers)*c.hc()*256 : 0);
        };
        require(opt.context>=128 && opt.context<=65536 && opt.batch<=2048 &&
                (!opt.resident_bits || opt.resident_bits==4 || opt.resident_bits==5 ||
                 opt.resident_bits==6 || opt.resident_bits==8 || opt.resident_bits==16) &&
                opt.read_parts>=1 && opt.read_parts<=8 && opt.forecast_depth<=Active,
                "Unsupported model options");
        const u32 compressed=opt.flags&(IEXL3_KV4|IEXL3_KV8);
        require(!compressed || (opt.context>=8192 && compressed!=(IEXL3_KV4|IEXL3_KV8)),
                "Choose one attention precision and at least 8192 tokens for a compressed cache");

        const auto contextFor=[&](u32 batch) {
            const u64 aux=u64(opt.context)*652*c.fullLayers();
            return aux+KVLayout(opt,batch,c).allLayers(false);
        };
        const u64 contextBytes=contextFor(opt.batch ? opt.batch : 1024);
        const auto workspaceFor=[&](u32 batch) {

            return 512*MiB+workspaceGrowth(batch,opt.context,c)+u64(batch)*10000+contextFor(batch);
        };
        const u64 rollback=std::max(72*MiB,(c.layers-c.fullLayers())*75ull*1024*c.linearValues);

        const u64 predictor=(expertHalfBits<=5 ? 416 : expertHalfBits<=8 ? 576 : 768)*MiB
                           +(c.legacy() ? 0 : u64(c.experts)*c.payload(12));
        if(!opt.resident_bits) {

            const auto room=available>contextBytes ? (available-contextBytes)/MiB : 0;
            opt.resident_bits=expertHalfBits==4 && headHalfBits!=8 ? 4 : room>=4800 ? 8 :
                              room>=4300 ? 6 : room>=4000 ? 5 : 4;

            if(expertHalfBits<=5 && headHalfBits==8 && opt.resident_bits==8 &&
               useTrellis(opt,headHalfBits)) {
                const u32 batch=opt.batch ? opt.batch : std::min(opt.context,1024u);
                const u64 target=std::min(3072u,opt.cache_mib ? opt.cache_mib : 3072u)*MiB;
                const bool draft=(opt.flags&(IEXL3_AUTO_MTP|IEXL3_MTP)) && batch>=2 &&
                                 !(opt.flags&IEXL3_SERIAL_PREFILL);
                const bool wide=draft && batch>=3 && !(opt.flags&IEXL3_PAIR_ONLY);
                const u64 side=draft ? predictor+rollback*(wide ? 2 : 1) :
                               (opt.flags&IEXL3_VERIFY_PAIR) ? rollback : 0;
                if(available<weights(8,true)+workspaceFor(batch)+side+target)
                    opt.resident_bits=6;
            }
        }
        const bool native=useTrellis(opt,headHalfBits);
        const u64 dense=weights(opt.resident_bits,native);
        if(!opt.batch) {
            const u64 floor=dense+contextBytes+1700*MiB;
            opt.batch=std::min(opt.context,available>floor+384*MiB ? 1024u : available>floor+96*MiB ? 256u : 128u);
        }
        const u64 workspace=workspaceFor(opt.batch);

        const u64 cache=std::min(1536u,opt.cache_mib ? opt.cache_mib : 1536u)*MiB;
        if(opt.flags&IEXL3_AUTO_MTP) {
            if(opt.batch>=2 && !(opt.flags&IEXL3_SERIAL_PREFILL) &&
               available>dense+workspace+rollback+predictor+cache)
                opt.flags|=IEXL3_MTP;
        }
        if(opt.flags&IEXL3_MTP)opt.flags|=IEXL3_VERIFY_PAIR;
        if(opt.flags&IEXL3_VERIFY_PAIR)
            require(opt.batch>=2 && !(opt.flags&IEXL3_SERIAL_PREFILL),"Verification needs a two-row batch");
        u64 reserve=workspace+((opt.flags&IEXL3_VERIFY_PAIR)?rollback:0)+((opt.flags&IEXL3_MTP)?predictor:0);
        u32 width=(opt.flags&IEXL3_MTP) ? 2 : 1;
        if(width==2 && !(opt.flags&IEXL3_PAIR_ONLY) && opt.batch>=3 &&
           available>dense+reserve+cache+rollback) {

            width=std::min(opt.batch,u32(IEXL3_MAX_BLOCK));
            reserve+=rollback;
        }
        require(available > reserve+dense,
                "Insufficient free memory to load this precision. Close other apps or select a smaller profile.");
        MemoryPlan plan{opt,dense,reserve,width,native};

        u64 stride=slotBytes ? slotBytes : c.payload(expertHalfBits);
        if(!slotBytes && (opt.flags&IEXL3_PAGE_IO))stride=alignUp(stride+4095,4096);
        const auto minCache=c.requiredSlots(opt.batch)*alignUp(stride,256);
        require(plan.cacheBudget(available-reserve-dense)>=minCache,
                "The expert cache cannot hold a prompt batch. Increase its limit or reduce the batch or context.");
        return plan;
    }
};
}
