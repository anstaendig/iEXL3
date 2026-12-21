#define IEXL3_MODEL_SHAPE
#include "Common.h"

kernel void IEXL3_ENTRY(draft_norm)(device const float *stack [[buffer(0)]],device const float *embedded [[buffer(1)]],
    device const float *pending [[buffer(2)]],device const float *wh [[buffer(3)]],
    device const float *we [[buffer(4)]],device float *h [[buffer(5)]],device float *e [[buffer(6)]],
    constant uint &carry [[buffer(7)]],uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint n=g.x ? D : H;
    device const float *src = g.x ? embedded+(g.y+1-carry)*D :
        (g.y<carry ? pending : stack+(g.y-carry)*H);
    device const float4 *input=reinterpret_cast<device const float4 *>(src);
    device const float4 *gain=reinterpret_cast<device const float4 *>(g.x ? we : wh);
    device float4 *out=reinterpret_cast<device float4 *>((g.x ? e : h)+g.y*n);
    float sum=0;
    for(uint i=lane;i<n/4;i+=32)sum+=dot(input[i],input[i]);
    float inv=rsqrt(simd_sum(sum)/float(n)+1e-6f);
    for(uint i=lane;i<n/4;i+=32)out[i]=input[i]*inv*(1.f+gain[i]);
}
kernel void IEXL3_ENTRY(draft_embed)(device float *stacks [[buffer(0)]],device const float *add [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    stacks[i]+=add[(i/H)*D+i%D];
}
kernel void IEXL3_ENTRY(draft_routes)(device const Route *routes [[buffer(0)]],device Task *tasks [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    tasks[i]={min(routes[i].id,ExpertCount-1),i};
}
