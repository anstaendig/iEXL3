#define IEXL3_MODEL_SHAPE
#include "Trellis.h"
#include <metal_simdgroup_matrix>
#include "../Sources/iEXL3Core/BankCount.h"

kernel void IEXL3_ENTRY(select_cached)(device const Route *actual [[buffer(0)]],constant uint *slots [[buffer(1)]],
    device Task *tasks [[buffer(2)]],device Task *groups [[buffer(3)]],
    device uint4 *dims [[buffer(4)]],constant uint &n [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint count=E*n;
    uint id=lane<count ? actual[lane].id : 0xffffffffu;
    uint ticket=id<ExpertCount ? slots[id] : 0xffffffffu;

    uint mask=0;
    for(ushort i=0;i<count;i++)mask|=uint(id==simd_shuffle(id,i))<<i;
    uint first=ctz(mask | 0x80000000u);
    uint hit=uint(ticket!=0xffffffffu);
    uint leader=uint(first==lane && hit);
    uint size=popcount(mask);
    uint ordinal=simd_prefix_exclusive_sum(leader);
    uint at=simd_prefix_exclusive_sum(leader*size);
    uint base=simd_shuffle(at,ushort(first));
    uint total=simd_sum(hit);
    uint runs=simd_sum(leader);
    if(leader)groups[ordinal]=Task{at,size};
    if(hit)tasks[base+popcount(mask&((1u<<lane)-1))]=Task{ticket,lane};

    if(lane==0) {
        uint width=n==1 ? 16 : 32;
        dims[0]=uint4(D/128,total,1,0);
        dims[1]=uint4(2*F/width,runs,8,0);
        dims[2]=uint4(F/128,total,1,0);
        dims[3]=uint4(D/width,runs,2,0);
        dims[4]=uint4(D/128,total,1,0);
    }
}

struct ExpertBanks { array<device const uint *,IEXL3_BANKS> slice [[id(0)]]; };
#define BANK_ARGS constant ExpertBanks &banks [[buffer(0)]]
#define SELECT_SLOT(slot) (banks.slice[((slot)&65535u)/p.slotsPerBank] \
    + (((slot)&65535u)%p.slotsPerBank)*(p.stride/4)+((slot)>>16))
static inline device const half *diagonal(device const uint *ptr, uint projection, uint bits2) {
    return reinterpret_cast<device const half *>(ptr+projection*(ProjectionHeader+bits2*RateWords));
}
kernel void IEXL3_ENTRY(expert_input)(BANK_ARGS, device const Task *work [[buffer(1)]],
    constant Run &p [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *out [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    Task t=work[g.y];
    device const uint *base=SELECT_SLOT(t.slot);
    uint index=g.x*128+lane;
    float4 v=read4(x,(t.pair/E)*D+index);
    float4 a=read4h(diagonal(base,1,p.bits2),index);
    float4 b=read4h(diagonal(base,2,p.bits2),index);
    store4(out,g.y*2*D+index,fwht(v*a,lane));
    store4(out,g.y*2*D+D+index,fwht(v*b,lane));
}

static inline float4 inner4(device const float *x,uint i) {
    return float4(x[i],x[i+1],x[i+8],x[i+9]);
}

kernel void IEXL3_ENTRY(trellis_in)(device const float *x [[buffer(0)]],device const half *s [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint &k [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint i=g.x*128+lane, a=g.y*k+i;
    store4(out,a,fwht(read4(x,a)*read4h(s,i),lane));
}
kernel void IEXL3_ENTRY(trellis_out)(device float *out [[buffer(0)]],device const half *s [[buffer(1)]],
    constant uint &n [[buffer(2)]],uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint i=g.x*128+lane,a=g.y*n+i;
    store4(out,a,fwht(read4(out,a),lane)*read4h(s,i));
}
template<uint Rate,uint Rows>
static inline void trellisRow(device const uint *tiles,device const float *x,device float *out,constant Meta &p,
                       uint2 g,uint lane) {
    uint n=g.x*16+(lane>>2), ks=(lane&3)*2;
    float2 sums[Rows];
    #pragma clang loop unroll(full)
    for(uint r=0;r<Rows;r++)sums[r]=0;
    #pragma clang loop unroll_count(4)
    for(uint kt=0;kt<p.k/16;kt++) {
        device const uint *w=tiles+(kt*(p.n/16)+g.x)*Rate*4;
        float4 w0,w1; laneWeights<Rate>(w,lane,w0,w1);
        #pragma clang loop unroll(full)
        for(uint r=0;r<Rows;r++) {
            float4 v=inner4(x+(g.y+r)*p.k,kt*16+ks);
            sums[r]+=float2(dot(v,w0),dot(v,w1));
        }
    }
    #pragma clang loop unroll(full)
    for(uint r=0;r<Rows;r++) {
        float2 s=sums[r]; s+=simd_shuffle_xor(s,ushort(1)); s+=simd_shuffle_xor(s,ushort(2));
        if(!(lane&3)){out[(g.y+r)*p.first+n]=s.x; out[(g.y+r)*p.first+n+8]=s.y;}
    }
}
#define TRELLIS_VARIANT(RATE,MODE,PAIR) \
kernel void IEXL3_ENTRY(trellis_mv_##MODE##RATE)(device const uint *tiles [[buffer(0)]],device const float *x [[buffer(1)]], \
    device float *out [[buffer(2)]],constant Meta &p [[buffer(3)]], \
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) { \
    trellisRow<RATE,PAIR>(tiles,x,out,p,g,lane); \
}
#define TRELLIS_MV(RATE) TRELLIS_VARIANT(RATE,,1) TRELLIS_VARIANT(RATE,pair,2) TRELLIS_VARIANT(RATE,triple,3) TRELLIS_VARIANT(RATE,quad,4)
TRELLIS_MV(4)
TRELLIS_MV(5)
TRELLIS_MV(6)
TRELLIS_MV(7)
TRELLIS_MV(8)
TRELLIS_MV(9)
TRELLIS_MV(10)
TRELLIS_MV(11)
TRELLIS_MV(12)

template<uint Rate,uint B,bool Down,bool Exact=false>
static inline void dotTile(device const uint *tiles, device const float *x, thread float2 (&sums)[B],
                    uint kt, uint nTile,uint lane,uint first,uint count,uint which) {
    const uint N=Down?D:F;
    uint ksub=2*(lane%4);
    device const uint *w=tiles+(kt*(N/16)+nTile)*(Rate*4);
    float4 w0,w1;
    laneWeights<Rate>(w,lane,w0,w1);
    #pragma clang loop unroll(full)
    for(uint r=0;r<B;r++) {
        if(r<count){
            uint offset=Down?(first+r)*F:((first+r)*2+which-1)*D;
            float4 v;
            if(Exact) {
                device const float2 *row=reinterpret_cast<device const float2 *>(x+offset+kt*16+ksub);
                v=float4(row[0],row[4]);
            } else v=inner4(x+offset,kt*16+ksub);
            sums[r]+=float2(dot(v,w0),dot(v,w1));
        }
    }
}
template<uint Rate, bool Down, uint B, bool Decode=false,bool Exact=false>
static inline void exdot(device const uint *base, device const float *x,device float *out,
    uint3 g,uint lane,constant Run &p,uint first,uint count) {
    const uint K=Down?F:D, N=Down?D:F;
    uint which=Down?0:g.x/(F/16)+1;
    uint nTile=g.x%(N/16), n=nTile*16+lane/4;
    device const uint *tiles=base+which*(ProjectionHeader+Rate*RateWords)+ProjectionHeader;
    float2 sums[B];
    #pragma clang loop unroll(full)
    for(uint r=0;r<B;r++) sums[r]=float2(0);
    const uint splits=Exact ? 1u : p.splits, z=Exact ? 0u : g.z;
    if(Decode) {

        constexpr unsigned span=(B>=3 || (Rate==4 && B==2)) ? 2 : 4;
        #pragma clang loop unroll_count(span)
        for(uint kt=g.z;kt<K/16;kt+=(Down?2u:8u)) {
            dotTile<Rate,B,Down>(tiles,x,sums,kt,nTile,lane,first,count,which);
        }
    } else {
        for(uint kt=z;kt<K/16;kt+=splits) {
            dotTile<Rate,B,Down,Exact>(tiles,x,sums,kt,nTile,lane,first,Exact?B:count,which);
        }
    }
    #pragma clang loop unroll(full)
    for(uint r=0;r<B;r++) {
        float2 s=sums[r]; s+=simd_shuffle_xor(s,ushort(1)); s+=simd_shuffle_xor(s,ushort(2));
        if((lane&3)==0 && r<count) {
            uint offset=((first+r)*splits+z)*(Down?D:2*F)+(Down?0:(which-1)*F);
            out[offset+n]=s.x; out[offset+n+8]=s.y;
        }
    }
}

template<uint Rate, bool Down, uint Rows, bool Fold=false>
static inline void expertMatrix(device const uint *base, device const float *x,device float *out,
    uint3 g, uint lane, uint first, threadgroup half *weights, uint extra=0) {
    const uint K=Down?F:D, N=Down?D:F;
    constexpr uint B=Rows/8;
    const uint xs=Down ? K : 2*K, ys=Down ? N : 2*N;
    uint which=Down?0:g.x/(F/16)+1;
    uint nTile=g.x%(N/16);
    device const uint *tiles=base+which*(ProjectionHeader+Rate*RateWords)+ProjectionHeader;
    x+=first*xs+(Down?0:(which-1)*K);
    out+=first*ys+(Down?0:(which-1)*N)+nTile*16;
    simdgroup_float8x8 c0[B], c1[B];
    #pragma clang loop unroll(full)
    for(uint r=0;r<B;r++) {
        c0[r]=simdgroup_float8x8(0.f);
        c1[r]=simdgroup_float8x8(0.f);
    }

    constexpr uint Tail=Fold ? 7 : 1;
    float2 sums[Tail];
    if(Fold)for(uint r=0;r<Tail;++r)sums[r]=float2(0);
    static_assert(!Fold || Rate==5,"Unsupported expert rate");
    uint2 next=Fold ? laneWords<5>(tiles+nTile*4*Rate,lane) : uint2(0);
    for(uint kt=0;kt<K/16;kt++) {
        device const uint *tile=tiles+(kt*(N/16)+nTile)*(Rate*4);
        float4 w0,w1;
        if(Fold) {
            uint2 current=next;
            if(kt+1<K/16)next=laneWords<5>(tile+(N/16)*(Rate*4),lane);
            unpackLane<5>(current,lane,w0,w1);
        } else laneWeights<Rate>(tile,lane,w0,w1);
        threadgroup half *block=weights+(Fold ? (kt&1u)*256u : 0u);
        threadgroup half2 *dst=reinterpret_cast<threadgroup half2 *>(block)+(lane/4)*8+lane%4;
        if(!Fold)simdgroup_barrier(mem_flags::mem_threadgroup);
        dst[0]=half2(w0.xy);
        dst[4]=half2(w0.zw);
        dst[64]=half2(w1.xy);
        dst[68]=half2(w1.zw);
        if(Fold && extra) {
            #pragma clang loop unroll(full)
            for(uint r=0;r<Tail;++r)if(r<extra) {
                float4 v=inner4(x+(Rows+r)*xs,kt*16+2*(lane%4));
                sums[r]+=float2(dot(v,w0),dot(v,w1));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint col=0;col<16;col+=8) {
            simdgroup_half8x8 wa,wb;
            simdgroup_load(wa,block+col,16,ulong2(0),true);
            simdgroup_load(wb,block+col+128,16,ulong2(0),true);
            #pragma clang loop unroll(full)
            for(uint r=0;r<B;r++) {
                simdgroup_float8x8 a;
                simdgroup_load(a,x+r*8*xs+kt*16+col,xs);
                simdgroup_multiply_accumulate(c0[r],a,wa,c0[r]);
                simdgroup_multiply_accumulate(c1[r],a,wb,c1[r]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for(uint r=0;r<B;r++) {
        simdgroup_store(c0[r],out+r*8*ys,ys);
        simdgroup_store(c1[r],out+r*8*ys+8,ys);
    }
    if(Fold && extra) {
        #pragma clang loop unroll(full)
        for(uint r=0;r<Tail;++r)if(r<extra) {
            float2 s=sums[r];
            s+=simd_shuffle_xor(s,ushort(1));
            s+=simd_shuffle_xor(s,ushort(2));
            if((lane&3u)==0) {
                uint i=(Rows+r)*ys+lane/4;
                out[i]=s.x;
                out[i+8]=s.y;
            }
        }
    }
}

#define FOLD_KERNEL(NAME,DOWN) \
kernel void IEXL3_ENTRY(NAME)(BANK_ARGS,device const Task *work [[buffer(1)]],constant Run &p [[buffer(2)]], \
    device const float *x [[buffer(3)]],device float *out [[buffer(4)]],device const uint2 *groups [[buffer(5)]], \
    uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
    uint warp [[simdgroup_index_in_threadgroup]]) { \
    g.x=g.x*4+warp; \
    uint2 chunk=groups[g.y]; \
    uint slot=work[chunk.x].slot; \
    device const uint *base=SELECT_SLOT(slot); \
    threadgroup half tiles[4][512]; \
    threadgroup half *weights=tiles[warp]; \
    uint tail=chunk.y%8; \
    if(chunk.y>=64)expertMatrix<5,DOWN,64,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y>=56)expertMatrix<5,DOWN,56,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y>=48)expertMatrix<5,DOWN,48,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y>=40)expertMatrix<5,DOWN,40,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y>=32)expertMatrix<5,DOWN,32,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y>=24)expertMatrix<5,DOWN,24,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y>=16)expertMatrix<5,DOWN,16,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y>=8)expertMatrix<5,DOWN,8,true>(base,x,out,g,lane,chunk.x,weights,tail); \
    else if(chunk.y==1)exdot<5,DOWN,1,false,true>(base,x,out,g,lane,p,chunk.x,1); \
    else if(chunk.y==2)exdot<5,DOWN,2,false,true>(base,x,out,g,lane,p,chunk.x,2); \
    else if(chunk.y==3)exdot<5,DOWN,3,false,true>(base,x,out,g,lane,p,chunk.x,3); \
    else if(chunk.y==4)exdot<5,DOWN,4,false,true>(base,x,out,g,lane,p,chunk.x,4); \
    else if(chunk.y==5)exdot<5,DOWN,5,false,true>(base,x,out,g,lane,p,chunk.x,5); \
    else if(chunk.y==6)exdot<5,DOWN,6,false,true>(base,x,out,g,lane,p,chunk.x,6); \
    else if(chunk.y==7)exdot<5,DOWN,7,false,true>(base,x,out,g,lane,p,chunk.x,7); \
}
FOLD_KERNEL(fold64_gate_5,false)
FOLD_KERNEL(fold64_down_5,true)

#define DOT_KERNEL(NAME,RATE,DOWN,BATCH) \
kernel void IEXL3_ENTRY(NAME)(BANK_ARGS, device const Task *work [[buffer(1)]],constant Run &p [[buffer(2)]], \
    device const float *x [[buffer(3)]],device float *out [[buffer(4)]], \
    device const uint2 *groups [[buffer(5)]], uint3 g [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) { \
    if(BATCH==2 || BATCH==3 || BATCH==4) g.x=2*g.x+warp; \
    uint2 chunk=BATCH<=1 ? uint2(g.y,1) : groups[g.y]; \
    if((BATCH==2 || BATCH==3 || BATCH==4) && !chunk.y)return; \
    uint slot=work[chunk.x].slot; \
    device const uint *base=SELECT_SLOT(slot); \
    threadgroup half weights[BATCH==8?256:1]; \
    if(BATCH==8 && chunk.y==32) \
        expertMatrix<RATE,DOWN,32>(base,x,out,g,lane,chunk.x,weights); \
    else if(BATCH==8 && chunk.y==16) \
        expertMatrix<RATE,DOWN,16>(base,x,out,g,lane,chunk.x,weights); \
    else if(BATCH==8 && chunk.y==8) \
        expertMatrix<RATE,DOWN,8>(base,x,out,g,lane,chunk.x,weights); \
    else if(BATCH==8 && chunk.y<=1) \
        exdot<RATE,DOWN,1>(base,x,out,g,lane,p,chunk.x,chunk.y); \
    else if(BATCH==8 && chunk.y<=2) \
        exdot<RATE,DOWN,2>(base,x,out,g,lane,p,chunk.x,chunk.y); \
    else if(BATCH==8 && chunk.y<=4) \
        exdot<RATE,DOWN,4>(base,x,out,g,lane,p,chunk.x,chunk.y); \
    else if(((BATCH==2 || BATCH==3 || BATCH==4) && chunk.y==1) || BATCH==1) \
        exdot<RATE,DOWN,1,true>(base,x,out,g,lane,p,chunk.x,1); \
    else if(BATCH==4 && chunk.y==4) \
        exdot<RATE,DOWN,4,true>(base,x,out,g,lane,p,chunk.x,4); \
    else if((BATCH==3 || BATCH==4) && chunk.y==3) \
        exdot<RATE,DOWN,3,true>(base,x,out,g,lane,p,chunk.x,3); \
    else if(BATCH==2 || BATCH==3 || BATCH==4) \
        exdot<RATE,DOWN,2,true>(base,x,out,g,lane,p,chunk.x,2); \
    else \
        exdot<RATE,DOWN,(BATCH==0?1:BATCH)>(base,x,out,g,lane,p,chunk.x,chunk.y); \
}
#define DOT_VARIANTS(RATE) \
    DOT_KERNEL(gate_##RATE,RATE,false,1) DOT_KERNEL(down_##RATE,RATE,true,1) \
    DOT_KERNEL(gate2_##RATE,RATE,false,2) DOT_KERNEL(down2_##RATE,RATE,true,2) \
    DOT_KERNEL(gate3_##RATE,RATE,false,3) DOT_KERNEL(down3_##RATE,RATE,true,3) \
    DOT_KERNEL(gate4_##RATE,RATE,false,4) DOT_KERNEL(down4_##RATE,RATE,true,4) \
    DOT_KERNEL(generic_gate_##RATE,RATE,false,0) DOT_KERNEL(generic_down_##RATE,RATE,true,0) \
    DOT_KERNEL(gate8_##RATE,RATE,false,8) DOT_KERNEL(down8_##RATE,RATE,true,8)
DOT_VARIANTS(4)
DOT_VARIANTS(5)
DOT_VARIANTS(6)
DOT_VARIANTS(7)
DOT_VARIANTS(8)
DOT_VARIANTS(9)
DOT_VARIANTS(10)
DOT_VARIANTS(11)
DOT_VARIANTS(12)

kernel void IEXL3_ENTRY(expert_activate)(BANK_ARGS,device const Task *work [[buffer(1)]],
    constant Run &p [[buffer(2)]],device const float *tmp [[buffer(3)]],
    device float *x [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint index=g.x*128+lane;
    device const uint *base=SELECT_SLOT(work[g.y].slot);
    float4 a=0,b=0;
    for(uint i=0;i<p.splits;i++) {
        uint off=(g.y*p.splits+i)*(2*F);
        a+=read4(tmp,off+index); b+=read4(tmp,off+F+index);
    }
    a=fwht(a,lane)*read4h(diagonal(base,1,p.bits2),D+index);
    b=fwht(b,lane)*read4h(diagonal(base,2,p.bits2),D+index);
    float4 v=(a/(1.0f+fast::exp(-a)))*b*read4h(diagonal(base,0,p.bits2),index);
    store4(x,g.y*F+index,fwht(v,lane));
}
kernel void IEXL3_ENTRY(expert_finish)(BANK_ARGS,device const Task *work [[buffer(1)]],
    constant Run &p [[buffer(2)]],device const float *tmp [[buffer(3)]],
    device float *out [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint index=g.x*128+lane;
    Task t=work[g.y]; device const uint *base=SELECT_SLOT(t.slot);
    float4 v=0;
    for(uint i=0;i<p.splits;i++) v+=read4(tmp,(g.y*p.splits+i)*D+index);
    store4(out,t.pair*D+index,fwht(v,lane)*read4h(diagonal(base,0,p.bits2),F+index));
}
kernel void IEXL3_ENTRY(moe_combine)(device const float *expert [[buffer(0)]],device const Route *routes [[buffer(1)]],
    device const float *shared [[buffer(2)]],device const float *gate [[buffer(3)]],
    device const float *inject [[buffer(4)]],device float *streams [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    uint t=i/D, k=i%D;
    float sum=sigmoid(gate[t])*shared[i];
    for(uint j=t*E;j<t*E+E;j++) sum+=routes[j].weight*expert[j*D+k];
    for(uint s=0;s<4;s++) streams[t*H+s*D+k]+=sum*inject[4*t+s];
}
static inline void select_routes(device const float *logits,device Route *out,uint row,uint lane) {
    float x[8], top[8];
    uint id[8];
    #pragma clang loop unroll(full)
    for(uint j=0;j<8;j++) x[j]=j*32<ExpertCount ? logits[ExpertCount*row+j*32+lane] : -INFINITY;
    float sum=0;
    for(uint k=0;k<E;k++) {
        float best=-INFINITY;uint idx=0;
        #pragma clang loop unroll(full)
        for(uint j=0;j<8;j++) if(x[j]>best){best=x[j];idx=j;}
        float peak=simd_max(best);
        uint winner=simd_min(best==peak ? idx*32+lane : 256u);
        if((winner&31)==lane) x[idx]=-INFINITY;
        id[k]=winner;
        top[k]=(k==0 ? 1.f : fast::exp(peak-logits[ExpertCount*row+id[0]]));
        sum+=top[k];
    }
    if(lane<E) out[row*E+lane]=Route{id[lane],top[lane]/sum};
}
kernel void IEXL3_ENTRY(route_top8)(device const float *logits [[buffer(0)]],device Route *out [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    select_routes(logits,out,row,lane);
}

struct ForecastEntry { half4 keys[64], errors[64]; };
struct ForecastIndex { uint layer, seen; };

static inline void normalized_router(device const float4 *input,thread float4 &a,thread float4 &b,uint lane) {
    a=input[lane]; b=input[lane+32];
    float mean=simd_sum(dot(a+b,float4(1)))*(1.f/256.f);
    a-=mean; b-=mean;
    float inv=rsqrt(max(simd_sum(dot(a,a)+dot(b,b))*(1.f/256.f),1.e-6f));
    a*=inv; b*=inv;
}
kernel void IEXL3_ENTRY(forecast_routes)(device const float4 *logits [[buffer(0)]],device Route *out [[buffer(1)]],
    constant ForecastIndex &p [[buffer(2)]],device const ForecastEntry *history [[buffer(3)]],
    device half4 *pending [[buffer(4)]],uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint g [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 partial[8][64];
    threadgroup float totals[8];
    float4 a,b;
    normalized_router(logits+row*64,a,b,lane);
    if(!g) {
        pending[row*64+lane]=half4(a);
        pending[row*64+lane+32]=half4(b);
    }

    history+=64*p.layer;
    float4 da=0,db=0;
    float total=0;
    for(uint i=g;i<min(p.seen,64u);i+=8) {
        float score=simd_sum(dot(a,float4(history[i].keys[lane]))+dot(b,float4(history[i].keys[lane+32])));
        float weight=fast::exp(fma(score,.125f,-24.f));
        total+=weight;
        da=fma(weight,float4(history[i].errors[lane]),da);
        db=fma(weight,float4(history[i].errors[lane+32]),db);
    }
    if(!lane)totals[g]=total;
    partial[g][lane]=da; partial[g][lane+32]=db;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(g)return;
    total=0; da=0; db=0;
    for(uint i=0;i<8;i++) {
        total+=totals[i];
        da+=partial[i][lane]; db+=partial[i][lane+32];
    }
    float gain=.75f/max(total,1e-28f);
    float4 x=a+da*gain, y=b+db*gain;
    uint winId=0;
    float winScore=0.f;
    for(uint k=0;k<E;k++) {
        float best=-INFINITY;uint idx=0;
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++) if(x[j]>best){best=x[j];idx=j;}
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++) if(y[j]>best){best=y[j];idx=j+128;}
        float peak=simd_max(best);
        uint winner=simd_min(best==peak ? idx+lane*4 : 256u);
        if(((winner>>2)&31)==lane) {
            if(idx<4)x[idx]=-INFINITY;
            else y[idx-128]=-INFINITY;
        }
        if(lane==k){winId=winner;winScore=peak;}
    }
    float ninth=-INFINITY;
    #pragma clang loop unroll(full)
    for(uint j=0;j<4;j++) ninth=max(ninth,max(x[j],y[j]));
    float cut8=simd_max(ninth);
    if(lane<E)out[row*E+lane]=Route{winId,max(0.f,winScore-cut8)};
}

kernel void IEXL3_ENTRY(route_and_record)(device const float *logits [[buffer(0)]],device Route *out [[buffer(1)]],
    constant ForecastIndex &p [[buffer(2)]],device ForecastEntry *history [[buffer(3)]],
    device const half4 *pending [[buffer(4)]],uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    select_routes(logits,out,row,lane);
    float4 a,b;
    normalized_router(reinterpret_cast<device const float4 *>(logits)+row*64,a,b,lane);
    history+=64*p.layer+((p.seen+row)&63);
    half4 x=pending[64*row+lane], y=pending[64*row+lane+32];
    history->keys[lane]=x; history->keys[lane+32]=y;
    history->errors[lane]=half4(a-float4(x));
    history->errors[lane+32]=half4(b-float4(y));
}

kernel void IEXL3_ENTRY(silu_product)(device float *a [[buffer(0)]],device const float *b [[buffer(1)]],
    uint i [[thread_position_in_grid]]){a[i]=silu(a[i])*b[i];}

#define SHORT_TRELLIS(RATE) \
kernel void IEXL3_ENTRY(sieve_exl##RATE)(device const uint *tiles [[buffer(0)]],device const float *x [[buffer(1)]], \
    device float *out [[buffer(2)]],constant Meta &p [[buffer(3)]],device const uint *pages [[buffer(4)]], \
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) { \
    uint block=(pages[g.y]*128-p.kind)/16+g.x; \
    trellisRow<RATE,1>(tiles,x,out,p,uint2(block,0),lane); \
}
SHORT_TRELLIS(4)
SHORT_TRELLIS(5)
SHORT_TRELLIS(6)
SHORT_TRELLIS(7)
SHORT_TRELLIS(8)
SHORT_TRELLIS(9)
SHORT_TRELLIS(10)
SHORT_TRELLIS(11)
SHORT_TRELLIS(12)
