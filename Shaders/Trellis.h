#pragma once
#include "Common.h"

template<uint Rate>
inline half4 symbols(device const uint *tile,uint first) {
    constexpr uint count=Rate*4;
    uint begin=first*Rate/2;
    uint wi=begin>>5, b=begin&31;
    uint last=tile[wi==0 ? count-1 : wi-1], here=tile[wi];
    uint next=tile[wi+1==count ? 0 : wi+1];

    uint before=(b==0) ? last : (last<<b)|(here>>(32-b));
    uint after=(b==0) ? here : (here<<b)|(next>>(32-b));
    uint v=(before<<16)|(after>>16);
    constexpr uint end=Rate>8 ? 24 : 16;
    uint v2=Rate>8 ? (before<<24)|(after>>8) : v;
    return half4(code(v>>(16-Rate/2)),code(v>>(16-Rate)),
                 code(v2>>(end-3*Rate/2)),code(v2>>(end-2*Rate)));
}

template<uint Rate>
inline uint2 laneWords(device const uint *tile,uint lane) {
    const uint i=((lane ? lane : 32)*4*Rate-16)>>5;
    return uint2(tile[i],tile[lane ? i+1 : 0]);
}

template<uint Rate>
__attribute__((always_inline)) inline void unpackLane(uint2 words,uint lane,thread float4 &a,thread float4 &b) {
    constexpr uint count=Rate*4;
    uint start=(lane ? lane : 32)*count-16;
    uint left=start&31;
    uint hi=words.x,lo=words.y;
    uint end=left+(count-16);
    ulong bits=(ulong(hi)<<32)|ulong(lo);
    uint v=uint(bits>>(32-left)),t=uint(bits>>(32-end));
    a=float4(code(v>>(16-Rate/2)),code(v>>(16-Rate)),
             code(v>>(16-3*Rate/2)),code(v>>(16-2*Rate)));
    b=float4(code(t>>(count-5*Rate/2)),code(t>>(count-3*Rate)),
             code(t>>(count-7*Rate/2)),code(t));
}

template<uint Rate>
inline void laneWeights(device const uint *tile,uint lane,thread float4 &a,thread float4 &b) {
    if(Rate==4) {
        uint i=lane>>1;
        uint word=tile[i];
        uint v=(lane&1) ? word : (tile[i?i-1:15]<<16)|(word>>16);
        a=float4(code(v>>14),code(v>>12),code(v>>10),code(v>>8));
        b=float4(code(v>>6),code(v>>4),code(v>>2),code(v));
    } else if(Rate==8) {
        uint word=tile[lane], prev=tile[(lane+31)&31];
        uint v=(prev<<16)|(word>>16);
        a=float4(code(v>>12),code(v>>8),code(v>>4),code(v));
        b=float4(code(word>>12),code(word>>8),code(word>>4),code(word));
    } else if(Rate==5) {
        unpackLane<5>(laneWords<5>(tile,lane),lane,a,b);
    } else if(Rate==6) {
        unpackLane<6>(laneWords<6>(tile,lane),lane,a,b);
    } else if(Rate==10 || Rate==12) {

        constexpr uint count=Rate*4;
        uint start=lane*count;
        uint i=start>>5, left=start&31;
        uint prev=tile[i ? i-1 : count-1], here=tile[i], next=tile[i+1];
        ulong live=(ulong(here)<<32)|next;
        uint v=uint((live>>(48-left))|(ulong(prev)<<(16+left)));
        uint t=uint(live>>(32-left)),u=uint(live>>(64-count-left));
        if(Rate==10) {
            a=float4(code(v>>11),code(v>>6),code(v>>1),code(t>>12));
            b=float4(code(t>>7),code(t>>2),code(u>>5),code(u));
        } else {
            a=float4(code(v>>10),code(v>>4),code(t>>14),code(t>>8));
            b=float4(code(t>>2),code(u>>12),code(u>>6),code(u));
        }
    } else if(Rate<8) {
        constexpr uint count=Rate*4;
        uint start=lane*count;
        uint i=start/32, shift=start%32;
        uint prior=tile[i ? i-1 : count-1], here=tile[i];
        uint next=tile[i+1==count ? 0 : i+1];
        uint before=shift==0 ? prior : (prior<<shift)|(here>>(32-shift));
        uint after=shift==0 ? here : (here<<shift)|(next>>(32-shift));
        uint v=(before<<16)|(after>>16);
        uint t=(before<<24)|(after>>8);
        a=float4(code(v>>(16-Rate/2)),code(v>>(16-Rate)),
                 code(v>>(16-3*Rate/2)),code(v>>(16-2*Rate)));
        b=float4(code(t>>(24-5*Rate/2)),code(t>>(24-3*Rate)),
                 code(after>>(32-7*Rate/2)),code(after>>(32-4*Rate)));
    } else {
        a=float4(symbols<Rate>(tile,lane*8));
        b=float4(symbols<Rate>(tile,lane*8+4));
    }
}
