#pragma once
#include <metal_stdlib>
using namespace metal;
#ifdef IEXL3_MODEL_SHAPE

#ifdef IEXL3_STATIC_35B
#define IEXL3_ENTRY_IMPL(name) q35_##name
#define IEXL3_ENTRY(name) IEXL3_ENTRY_IMPL(name)
constant uint D=2048, F=512, ExpertCount=256, KVHeads=2, LinearKeys=16, E=8;
#else
#define IEXL3_ENTRY(name) name
constant uint D [[function_constant(0)]];
constant uint F [[function_constant(1)]];
constant uint ExpertCount [[function_constant(2)]];
constant uint KVHeads [[function_constant(3)]];
constant uint LinearKeys [[function_constant(4)]];
constant uint E [[function_constant(5)]];
#endif
constant uint H=4*D, QueryHeads=8*KVHeads, KVWidth=256*KVHeads;
constant uint LinearValues=2*LinearKeys, ValueWidth=128*LinearValues, QKVWidth=2*ValueWidth;
constant uint ProjectionHeader=(D+F)/2+1, RateWords=D*F/64;
#else

constant uint D=2048, F=512, H=8192, E=8;
#endif
inline float sigmoid(float x) { return 1.0f/(1.0f+fast::exp(-x)); }
inline float silu(float x) { return x*sigmoid(x); }
inline float softplus(float x) { return max(x,0.f)+precise::log(1.f+precise::exp(-abs(x))); }
inline float4 read4(device const float *x, uint i) {
    return float4(x[i], x[i+32], x[i+64], x[i+96]);
}
inline float4 read4h(device const half *x, uint i) {
    return float4(x[i],x[i+32],x[i+64],x[i+96]);
}
inline void store4(device float *out, uint i, float4 x) {
    out[i]=x.x; out[i+32]=x.y; out[i+64]=x.z; out[i+96]=x.w;
}
inline float4 fwht(float4 v, uint lane) {

    #pragma clang loop unroll(full)
    for (ushort width=1; width<32; width*=2) {
        float4 other=simd_shuffle_xor(v,width);
        v=other + ((lane & width) ? -v : v);
    }
    float4 a=float4(v.x+v.y,v.x-v.y,v.z+v.w,v.z-v.w);
    return float4(a.xy+a.zw,a.xy-a.zw)*0.08838834764831845f;
}
inline half code(uint state) {
    uint p = (state & 65535u) * 0x83dcd12du;
    uint t = (p & 0x00ff00ffu) + ((p>>8) & 0x00ff00ffu);
    ushort h = ushort(0x6400u + ((t+(t>>16))&1023u));
    return fma(as_type<half>(h),as_type<half>(ushort(0x1eee)),as_type<half>(ushort(0xc931)));
}
inline uint window(device const uint *w, uint count, uint end) {
    uint idx=(end-1)>>5;
    uint shift=31-((end-1)&31);
    uint v=w[idx]>>shift;
    if (shift>16) v|=w[idx ? idx-1 : count-1]<<(32-shift);
    return v & 65535;
}
struct Meta { uint k,n,bits2,first,rows,kind; };
struct Route { uint id; float weight; };
struct Task { uint slot; uint pair; };
struct Run { uint batch, position, context, bits2, slotsPerBank, stride, splits, tasks, saveFirst, keyMask, kvRing; };
inline float bf(ushort raw) { return as_type<float>(uint(raw) << 16); }
