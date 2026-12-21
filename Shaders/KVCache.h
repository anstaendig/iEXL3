#pragma once
#include "Common.h"
#include "../Sources/iEXL3Core/KVLayout.h"

template<uint Rate>
static inline void packCache(device uchar *dest,float4 v,uint lane) {
    constexpr float levels=Rate==4 ? 15.f : 255.f;
    float4 lo=simd_min(v),hi=simd_max(v);
    half4 base=half4(lo),step=half4(max((hi-float4(base))/levels,0x1.0p-14f));
    uchar4 c=uchar4(clamp(rint((v-float4(base))/float4(step)),0.f,levels));
    if(Rate==4)reinterpret_cast<device uchar2 *>(dest)[lane]=c.xy|(c.zw<<4);
    else reinterpret_cast<device uchar4 *>(dest)[lane]=c;
    if(!lane) {
        device half4 *scales=reinterpret_cast<device half4 *>(dest+16*Rate);
        scales[0]=base;scales[1]=step;
    }
}
template<uint Rate>
static inline float4 cacheValue(device const uchar *src,uint lane) {
    uchar4 c;
    if(Rate==4) {
        uchar2 z=reinterpret_cast<device const uchar2 *>(src)[lane];
        c=uchar4(z&15,z>>4);
    } else c=reinterpret_cast<device const uchar4 *>(src)[lane];
    device const half4 *f=reinterpret_cast<device const half4 *>(src+16*Rate);
    return fma(float4(c),float4(f[1]),float4(f[0]));
}

static inline uint fullOffset(uint pos,uint head,uint lane,uint ring) {
    uint slot=pos<IEXL3_KV_PREFIX_ROWS ? pos : IEXL3_KV_PREFIX_ROWS+pos%ring;
    return (KVHeads*slot+head)*128+lane;
}
template<uint Rate>
static inline uint packedOffset(uint pos,uint head,uint ring) {
    return (IEXL3_KV_PREFIX_ROWS+ring)*4*KVWidth
        +((pos-IEXL3_KV_PREFIX_ROWS)*KVHeads+head)*4*IEXL3_KV_VECTOR_BYTES(Rate);
}

template<uint Rate>
static inline void writeCache(device half *kv,uint pos,uint head,uint lane,uint ring,
                       float4 a,float4 b,float4 c,float4 d) {
    device half4 *full=reinterpret_cast<device half4 *>(kv)+fullOffset(pos,head,lane,ring);
    full[0]=half4(a); full[32]=half4(b);
    full[64]=half4(c); full[96]=half4(d);
    if(pos<IEXL3_KV_PREFIX_ROWS)return;
    constexpr uint stride=IEXL3_KV_VECTOR_BYTES(Rate);
    device uchar *row=reinterpret_cast<device uchar *>(kv)+packedOffset<Rate>(pos,head,ring);
    packCache<Rate>(row,a,lane); packCache<Rate>(row+stride,b,lane);
    packCache<Rate>(row+2*stride,c,lane); packCache<Rate>(row+3*stride,d,lane);
}

template<uint Rate>
static inline void readCache(device const half *kv,uint pos,uint count,uint head,uint lane,uint ring,
                      thread float4 &k0,thread float4 &k1,thread float4 &v0,thread float4 &v1) {

    if(pos<IEXL3_KV_PREFIX_ROWS || count-pos<=IEXL3_KV_RECENT_ROWS) {
        device const half4 *full=reinterpret_cast<device const half4 *>(kv)+fullOffset(pos,head,lane,ring);
        k0=float4(full[0]); k1=float4(full[32]);
        v0=float4(full[64]); v1=float4(full[96]);
    } else {
        constexpr uint stride=IEXL3_KV_VECTOR_BYTES(Rate);
        device const uchar *row=reinterpret_cast<device const uchar *>(kv)+packedOffset<Rate>(pos,head,ring);
        k0=cacheValue<Rate>(row,lane); k1=cacheValue<Rate>(row+stride,lane);
        v0=cacheValue<Rate>(row+2*stride,lane); v1=cacheValue<Rate>(row+3*stride,lane);
    }
}
