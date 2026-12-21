#pragma once
#include "Metal.hpp"

namespace iexl3 {
using Position3 = std::array<u32,3>;

struct RotaryState {
    u32 base=0, count=0, skipped=0, group=~0u;
    Position3 first{};
    Position3 at(u32 row) const {
        if(row==group)return first;
        const u32 p=row-skipped;
        return {p,p,p};
    }
};
static_assert(sizeof(RotaryState)==28);

struct VisionPlan {
    Buffer positions=nil;
    const IEXL3VisionSpan *spans;
    size_t count;
    u32 start, hidden, streams;
    RotaryState after;

    VisionPlan(GPU &gpu,RotaryState prior,u32 start,const u32 *ids,u32 n,
               const IEXL3VisionSpan *spans,size_t count)
        : spans(spans),count(count),start(start),hidden(gpu.config.hidden),streams(gpu.config.streams),after(prior) {
        require(ids && spans && count && count<=n/3,"Invalid vision input");

        const u32 base=start ? (start-1)&~3u : 0;
        const u32 rows=start+n-base;
        positions=gpu.buffer(sizeof(RotaryState)+sizeof(Position3)*rows);
        auto *header=static_cast<RotaryState *>(positions.contents);
        *header={base,rows};
        auto *xyz=reinterpret_cast<Position3 *>(header+1);
        for(u32 j=base;j<start;++j)xyz[j-base]=prior.at(j);
        u32 cursor=0;
        auto textUntil=[&](u32 end) {
            for(;cursor<end;++cursor){
                u32 p=start+cursor-after.skipped;
                xyz[start+cursor-base]={p,p,p};
            }
        };
        for(size_t i=0;i<count;++i) {
            const auto &s=spans[i];
            const u32 t=s.grid_t,h=s.grid_h/2,w=s.grid_w/2;
            require(t && h && w && !(s.grid_h%2 || s.grid_w%2) && u64(t)*h<=n &&
                    u64(t)*h*w<=n,"Invalid vision grid");
            const u32 size=t*h*w;
            require(s.data && s.elements==size_t(size)*hidden && s.format<=IEXL3_VISION_FP16,
                    "Invalid visual embedding shape or format");
            require(s.offset>cursor && s.offset<n-size && ids[s.offset-1]==248053 &&
                    ids[s.offset+size]==248054,"Invalid vision token boundaries");
            textUntil(s.offset);
            const u32 p=start+cursor-after.skipped;
            for(u32 k=0;k<size;++k,++cursor) {
                require(ids[cursor]==248056,"Expected image pad");
                xyz[start+cursor-base]={p+k/(h*w),p+k/w%h,p+k%w};
            }
            after.skipped+=size-std::max({t,h,w});
        }
        textUntil(n);
        after.group=(start+n-1)&~3u;
        after.first=xyz[after.group-base];
    }

    void inject(u32 absolute,float *x) const {
        const u32 row=absolute-start;
        for(size_t i=0;i<count;++i) {
            const auto &s=spans[i];
            if(row<s.offset)return;
            const size_t index=size_t(row-s.offset)*hidden;
            if(index>=s.elements)continue;
            for(u32 k=0;k<hidden;++k) {
                uint16_t bits=s.data[index+k];
                x[k]=s.format==IEXL3_VISION_FP16 ? float(std::bit_cast<f16>(bits)) : bf16(bits);
            }
            for(u32 j=1;j<streams;++j)std::copy_n(x,hidden,x+j*hidden);
            return;
        }
    }
};
}
