#pragma once
#include "Common.h"

template<uint Bits>
inline float4 affine(device const uint *w, uint i) {
    uint packed=w[i>>1], q=(packed>>((i&1)*4))&0x0f0f0f0fu;
    if(Bits==5)q|=((w[4]>>((i&1)*4+(i>>1)))&0x01010101u)<<4;
    if(Bits==6)q|=((w[4+(i>>2)]>>((i&1)*4+(i&2)))&0x03030303u)<<4;
    half2 fit=as_type<half2>(w[Bits]);
    return float4(as_type<uchar4>(q))*float(fit.x)+float(fit.y);
}
inline float4 q8(uint packed,float scale) {
    return float4(as_type<char4>(packed))*scale;
}

template<uint Bits>
inline half4 readWeight(device const uint *w, uint row, uint k, uint i) {
    if(Bits==16) return reinterpret_cast<device const half4 *>(w)[row*(k/4)+i];
    if(Bits==8){
        uint a=(row*(k/32)+i/8)*9;
        return half4(q8(w[a+i%8],as_type<float>(w[a+8])));
    }
    uint a=(row*(k/32)+i/8)*(Bits+1);
    return half4(affine<Bits>(w+a,i%8));
}
