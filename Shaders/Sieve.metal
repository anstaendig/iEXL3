#include "Packing.h"
#include "Trellis.h"

template<uint Bits>
inline void packSigns(device const uint *w,device uint *plane,device float *scale,uint row,uint lane) {
    float a=0;
    for(uint i=0;i<16;i++) {
        const half4 v=readWeight<Bits>(w,row,D,i*32+lane);
        a+=dot(abs(float4(v)),float4(1));
        uint code=uint(v.x>0) | (uint(v.y>0)<<1) | (uint(v.z>0)<<2) | (uint(v.w>0)<<3);
        uint word=code<<((lane&7)*4);
        word|=simd_shuffle_xor(word,ushort(1));
        word|=simd_shuffle_xor(word,ushort(2));
        word|=simd_shuffle_xor(word,ushort(4));
        if((lane&7)==0)plane[row*64+i*4+(lane>>3)]=word;
    }
    const float s=simd_sum(a)/float(D);
    if(!lane)scale[row]=s;
}
#define SIGN(B) \
kernel void sieve_pack##B(device const uint *w [[buffer(0)]],device uint *plane [[buffer(1)]], \
    device float *scale [[buffer(2)]],uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_simdgroup]]) { \
    packSigns<B>(w,plane,scale,row,t); \
}
SIGN(4)
SIGN(5)
SIGN(6)
SIGN(8)
SIGN(16)

kernel void sieve_input(device const float *x [[buffer(0)]],device uint4 *packed [[buffer(1)]],
    device float *scales [[buffer(2)]],uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_simdgroup]]) {
    const float v=x[32*g+t];
    const float m=max(simd_max(abs(v)),1.e-8f);
    const uint q=uint(clamp(rint((v/m+1.f)*7.5f),0.f,15.f));
    const uint4 b=simd_sum(((uint4(q)>>uint4(0,1,2,3))&1u)<<t);
    if(!t){packed[g]=b;scales[g]=m*(2.f/15.f);}
}

inline int matchBits(uint w,uint4 x) {
    const uint4 d=popcount(x^w);
    return 240-int(d.x+2*d.y+4*d.z+8*d.w);
}
kernel void sieve_score(device const uint2 *plane [[buffer(0)]],device const float *rows [[buffer(1)]],
    device const uint4 *x [[buffer(2)]],device const float2 *s [[buffer(3)]],device float *out [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]]) {
    uint4 x0=x[lane*2],x1=x[lane*2+1];
    float2 f=s[lane];
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++) {
        uint r=(g*4+sid)*2+i;
        uint2 w=plane[32*r+lane];
        float v=simd_sum(dot(f,float2(matchBits(w.x,x0),matchBits(w.y,x1))));
        if(!lane)out[r]=v*rows[r];
    }
}
kernel void sieve_max(device const float4 *s [[buffer(0)]],device float *out [[buffer(1)]],
    uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    const auto x=s[g*32+lane];
    const float m=simd_max(max(max(x.x,x.z),max(x.y,x.w)));
    if(!lane)out[g]=m;
}
kernel void sieve_pick(device const float *scores [[buffer(0)]],device uint *pages [[buffer(1)]],
    constant uint4 &p [[buffer(2)]],uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_simdgroup]]) {

    if(g<p.z){if(!t)pages[g]=p.x+g;return;}
    uint bucket=g-p.z,relative=p.z+bucket+p.w*t;
    uint id=p.x+relative;
    bool valid=relative<p.y;
    float v=valid ? scores[id] : -INFINITY;

    if(valid && (as_type<uint>(v)&0x7f800000u)==0x7f800000u)v=0.f;
    for(uint k=0;k<2;k++){
        if(g+k*p.w>=p.y)break;
        float best=simd_max(v);
        uint chosen=simd_min(v==best && valid ? id : 0xffffffffu);
        if(t==0)pages[g+k*p.w]=chosen;
        if(chosen==id){v=-INFINITY;valid=false;}
    }
}
struct Ranked { float value; uint token; };
static inline void bestTwo(float4 v,uint i,uint t,device Ranked *answers) {
    for(uint j=0;j<2;j++) {
        float m=simd_max(max(max(v.x,v.z),max(v.y,v.w)));
        const uint at=v.x==m ? i : v.y==m ? i+32 : v.z==m ? i+64 : v.w==m ? i+96 : 0xffffffffu;
        uint best=simd_min(at);
        if(!t)answers[j]=Ranked{m,best};
        if(best==at && at!=0xffffffffu)v[(best-i)/32]=-INFINITY;
    }
}
kernel void sieve_best(device const float *scores [[buffer(0)]],device const uint *pages [[buffer(1)]],
    device const half *svh [[buffer(2)]],device Ranked *answers [[buffer(3)]],constant uint &kind [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_simdgroup]]) {
    uint i=pages[g]*128+t;
    float4 v=read4(scores,i);
    if(!kind)v=fwht(v,t)*read4h(svh,i);
    bestTwo(v,i,t,answers+2*g);
}

kernel void sieve_page_score(device const uint2 *plane [[buffer(0)]],device const float *rows [[buffer(1)]],
    device const uint4 *x [[buffer(2)]],device const float2 *s [[buffer(3)]],device float *peaks [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]]) {
    threadgroup float bestSg[4];
    uint4 x0=x[lane*2u], x1=x[lane*2u+1u];
    float2 f=s[lane];
    float best=-INFINITY;
    uint base=g*128u+sid*32u;
    for(uint i=0;i<32u;i++) {
        uint r=base+i;
        uint2 w=plane[32u*r+lane];
        float v=simd_sum(dot(f,float2(matchBits(w.x,x0),matchBits(w.y,x1))))*rows[r];
        if((as_type<uint>(v)&0x7f800000u)!=0x7f800000u)best=max(best,v);
    }
    if(!lane)bestSg[sid]=best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sid && !lane)peaks[g]=max(max(bestSg[0],bestSg[1]),max(bestSg[2],bestSg[3]));
}

static inline uint orderedScore(float v) {
    const uint bits=as_type<uint>(v);
    if((bits&0x7f800000u)==0x7f800000u)return 1u;
    if((bits<<1)==0)return 0x80000000u;
    return bits>>31 ? ~bits : (bits^0x80000000u);
}
kernel void sieve_top_pages8(device const float *peaks [[buffer(0)]],device uint *picked [[buffer(1)]],
    constant uint2 &p [[buffer(2)]],uint lane [[thread_index_in_simdgroup]],uint sid [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Groups=8;
    threadgroup uint2 chosen[Groups*32];
    constexpr uint Words=2048/(32*Groups);
    uint key[Words];
    for(uint j=0;j<Words;j++) {
        const uint id=(j*Groups+sid)*32+lane;
        key[j]=id<p.x ? orderedScore(peaks[id]) : 0u;
    }
    for(uint r=0;r<p.y;r++) {
        uint at=0;
        for(uint j=1;j<Words;j++)if(key[j]>key[at])at=j;
        const uint highest=simd_max(key[at]);
        const uint mine=(at*Groups+sid)*32+lane;
        const uint page=simd_min(highest==key[at] ? mine : 0xffffffffu);
        if(!lane)chosen[sid*32+r]=uint2(highest,page);
        if(page==mine)key[at]=0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sid) {
        uint head=0;
        uint2 top=lane<Groups ? chosen[lane*32] : uint2(0,0xffffffffu);
        uint output=0xffffffffu;
        for(uint r=0;r<p.y;r++) {
            const uint high=simd_max(top.x);
            const uint page=simd_min(top.x==high ? top.y : 0xffffffffu);
            if(lane==r)output=page;
            if(page==top.y && ++head<p.y)top=chosen[lane*32+head];
        }
        uint offset=0;
        for(uint r=0;r<p.y;r++)offset+=uint(simd_shuffle(output,ushort(r))<output);
        if(lane<p.y)picked[offset]=output;
    }
}

kernel void sieve_project2(device const uint *a [[buffer(0)]],device const uint *b [[buffer(1)]],
    device const float *x [[buffer(2)]],device const uint *pages [[buffer(3)]],constant uint2 &shape [[buffer(4)]],
    device const half *svh [[buffer(5)]],device Ranked *best [[buffer(6)]],
    uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sid [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Tiles=2;
    threadgroup float answers[128];
    const uint base=pages[g]*128;
    const bool second=base>=shape.x;
    const uint stride=(second ? shape.y-shape.x : shape.x)/16;
    const uint first=(base-uint(second)*shape.x)/16+sid*Tiles;
    device const uint *weights=second ? b : a;
    float2 sum[Tiles];
    #pragma clang loop unroll(full)
    for(uint k=0;k<Tiles;k++)sum[k]=0.f;
    #pragma clang loop unroll_count(4)
    for(uint kt=0;kt<D/16;kt++) {
        const uint i=kt*16+(lane&3)*2;
        float4 v=float4(x[i],x[i+1],x[i+8],x[i+9]);
        #pragma clang loop unroll(full)
        for(uint k=0;k<Tiles;k++) {
            float4 w0,w1;
            laneWeights<8>(weights+((kt*stride+first+k)*32),lane,w0,w1);
            sum[k]+=float2(dot(v,w0),dot(v,w1));
        }
    }
    #pragma clang loop unroll(full)
    for(uint k=0;k<Tiles;k++) {
        float2 s=sum[k];
        s+=simd_shuffle_xor(s,ushort(1));
        s+=simd_shuffle_xor(s,ushort(2));
        if(!(lane&3)) {
            const uint i=(sid*Tiles+k)*16+lane/4;
            answers[i]=s.x;
            answers[i+8]=s.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sid) {
        const uint i=base+lane;
        float4 v(answers[lane],answers[32+lane],answers[64+lane],answers[96+lane]);
        bestTwo(fwht(v,lane)*read4h(svh,i),i,lane,best+2*g);
    }
}
