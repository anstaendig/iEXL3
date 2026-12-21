#define IEXL3_MODEL_SHAPE
#include "KVCache.h"
static inline float4 rotary(float4 a, uint t, uint lane) {
    float theta=float(t)*precise::exp2(-23.253496664211536f*float(lane)/32.f);
    float c=precise::cos(theta),s=precise::sin(theta);
    return float4(a.x*c-a.y*s,a.y*c+a.x*s,a.zw);
}

static inline uint visionPosition(constant uint *table,uint row,uint lane) {
    uint axis=lane%3;
    if(table[1])return table[7+3*(row-table[0])+axis];
    return row==table[3] ? table[4+axis] : row-table[2];
}

template<uint Rate>
static inline void projectHeads(device float *q,device const float *k,device const float *v,
    device const float *wq,device const float *wk,device half *kv,
    constant Run &p,uint2 g,uint lane,uint pos) {
    g.x+=p.tasks;
    bool isK=g.x>=QueryHeads;
    uint start=isK ? g.y*KVWidth+(g.x-QueryHeads)*256 : g.y*QueryHeads*512+g.x*512;
    device const float *src=(isK ? k : q)+start;
    device const float *w=isK?wk:wq;
    float4 a=read4(src,lane), b=read4(src,128+lane);
    float scale=rsqrt(simd_sum(dot(a,a)+dot(b,b))*(1.f/256.f)+1e-6f);
    a=rotary(a*scale*(1.f+read4(w,lane)),pos,lane);
    b*=scale*(1.f+read4(w,lane+128));
    if(isK) {
        if(Rate==16) {
            uint j=(p.position+g.y)*2*KVWidth+(g.x-QueryHeads)*256+lane;
            for(uint i=0;i<4;i++) {
                kv[j+i*32]=half(a[i]); kv[j+128+i*32]=half(b[i]);
                kv[j+KVWidth+i*32]=half(v[start+lane+32*i]);
                kv[j+KVWidth+128+i*32]=half(v[start+lane+128+32*i]);
            }
        } else {
            writeCache<Rate>(kv,p.position+g.y,g.x-QueryHeads,lane,p.kvRing,a,b,
                             read4(v,start+lane),read4(v,start+128+lane));
        }
    } else {
        store4(q,start+lane,a); store4(q,start+128+lane,b);
    }
}
#define QK(Rate,Suffix) \
kernel void IEXL3_ENTRY(qsa_qk##Suffix)(device float *q [[buffer(0)]],device const float *k [[buffer(1)]], \
    device const float *v [[buffer(2)]],device const float *wq [[buffer(3)]], \
    device const float *wk [[buffer(4)]],device half *kv [[buffer(5)]], \
    constant Run &p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    projectHeads<Rate>(q,k,v,wq,wk,kv,p,g,lane,p.position+g.y); }
QK(16,)
QK(8,_k8)
QK(4,_k4)
#undef QK
#define QK(Rate,Suffix) \
kernel void IEXL3_ENTRY(vision_qk##Suffix)(device float *q [[buffer(0)]],device const float *k [[buffer(1)]], \
    device const float *v [[buffer(2)]],device const float *wq [[buffer(3)]], \
    device const float *wk [[buffer(4)]],device half *kv [[buffer(5)]], \
    constant Run &p [[buffer(6)]],constant uint *xyz [[buffer(7)]],uint2 g [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    projectHeads<Rate>(q,k,v,wq,wk,kv,p,g,lane,visionPosition(xyz,p.position+g.y,lane)); }
QK(16,)
QK(8,_k8)
QK(4,_k4)
#undef QK

static inline void indexHeads(device float *qk,device const float *weight,device float *keys,constant Run &p,uint2 g,uint lane,uint pos) {
    uint i=g.y*640+g.x*128+lane;
    float4 a=read4(qk,i);
    if(g.x==4) {
        store4(keys,((p.position+g.y)&p.keyMask)*128+lane,a);
    } else {
        float inv=rsqrt(simd_sum(dot(a,a))*(1.f/128.f)+1e-6f);
        store4(qk,i,rotary(a*inv*(1.f+read4(weight,lane)),pos,lane));
    }
}
kernel void IEXL3_ENTRY(qsa_index)(device float *qk [[buffer(0)]],device const float *weight [[buffer(1)]],
    device float *keys [[buffer(2)]],constant Run &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    indexHeads(qk,weight,keys,p,g,lane,p.position+g.y);
}
kernel void IEXL3_ENTRY(vision_index)(device float *qk [[buffer(0)]],device const float *weight [[buffer(1)]],
    device float *keys [[buffer(2)]],constant Run &p [[buffer(3)]],constant uint *xyz [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    indexHeads(qk,weight,keys,p,g,lane,visionPosition(xyz,p.position+g.y,lane));
}
static inline void poolKeys(device const float *keys,device const float *weight,device float *compressed,constant Run &p,uint group,uint lane,uint pos) {
    uint t=(p.position/4+group)*4;
    float4 a=0;
    for(uint i=0;i<4;i++) a+=read4(keys,((t+i)&p.keyMask)*128+lane)*.25f;
    float inv=rsqrt(simd_sum(dot(a,a))*(1.f/128.f)+1e-6f);
    store4(compressed,t*32+lane,rotary(a*inv*(1.f+read4(weight,lane)),pos,lane));
}
kernel void IEXL3_ENTRY(qsa_pool)(device const float *keys [[buffer(0)]],device const float *weight [[buffer(1)]],
    device float *compressed [[buffer(2)]],constant Run &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    poolKeys(keys,weight,compressed,p,group,lane,(p.position/4+group)*4);
}
kernel void IEXL3_ENTRY(vision_pool)(device const float *keys [[buffer(0)]],device const float *weight [[buffer(1)]],
    device float *compressed [[buffer(2)]],constant Run &p [[buffer(3)]],constant uint *xyz [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    poolKeys(keys,weight,compressed,p,group,lane,visionPosition(xyz,(p.position/4+group)*4,lane));
}

template<uint Q,uint K>
static inline void tile_score(device const float *qk,device const float *compressed,
    device uint *scores, constant Run &p,uint2 g,uint lane) {
    uint y=g.y*Q,x=g.x*K;
    uint complete=(p.position+p.batch)/4, ceiling=(p.position+min(y+Q,p.batch))/4;
    if(ceiling<=512 || x>=ceiling)return;
    float4 k[K];
    #pragma clang loop unroll(full)
    for(uint col=0;col<K;col++) k[col]=read4(compressed,min(complete-1,x+col)*128+lane);
    #pragma clang loop unroll(full)
    for(uint row=0;row<Q;row++){
        uint count=(p.position+y+row+1)/4;
        if(y+row>=p.batch || count<=512 || x>=count) continue;
        float s[K];
        #pragma clang loop unroll(full)
        for(uint col=0;col<K;col++) s[col]=0;
        #pragma clang loop unroll(full)
        for(uint h=0;h<4;h++) {
            float4 a=read4(qk,(y+row)*640+h*128+lane);
            #pragma clang loop unroll(full)
            for(uint col=0;col<K;col++) s[col]+=max(0.f,simd_sum(dot(a,k[col])));
        }
        if(!lane) {
            #pragma clang loop unroll(full)
            for(uint col=0;col<K;col++) if(x+col<count) scores[(y+row)*((p.context+3)/4)+x+col]=as_type<uint>(s[col]);
        }
    }
}
#define TILE(Q,K) \
kernel void IEXL3_ENTRY(qsa_score_##Q##K)(device const float *qk [[buffer(0)]],device const float *compressed [[buffer(1)]], \
    device uint *scores [[buffer(2)]],constant Run &p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) {tile_score<Q,K>(qk,compressed,scores,p,g,lane);}
TILE(1,4)
TILE(4,4)
TILE(4,8)

kernel void IEXL3_ENTRY(qsa_select)(device const uint *scores [[buffer(0)]],device uint *ids [[buffer(1)]],
    constant Run &p [[buffer(2)]],uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint count=(p.position+t+1)/4;
    if(count<=512) return;
    device const uint *s=scores+t*((p.context+3)/4);
    uint threshold=0, rank=512;
    for(uint bit=0x40000000u;bit;bit>>=1){
        uint test=threshold|bit, n=0;
        for(uint i=lane;i<count;i+=32) n+=uint(s[i]>=test);
        if(simd_sum(n)>=rank) threshold=test;
    }
    uint greater=0;
    for(uint i=lane;i<count;i+=32) greater+=uint(s[i]>threshold);
    uint need=rank-simd_sum(greater), used=0, offset=0;
    for(uint i=0;i<count;i+=32) {
        uint j=i+lane, x=j<count ? s[j] : 0;
        uint tie=uint(j<count && x==threshold);
        uint tieRank=used+simd_prefix_exclusive_sum(tie);
        uint keep=uint(j<count && (x>threshold || (tie && tieRank<need)));
        uint dest=offset+simd_prefix_exclusive_sum(keep);
        if(keep && dest<512) ids[t*512+dest]=j;
        used+=simd_sum(tie); offset+=simd_sum(keep);
    }
}

template<uint W,uint N>
static inline void cached_select(device const uint *scores,device uint *ids,constant Run &p,
      uint t,uint lane,uint group,threadgroup uint2 *sums) {
    constexpr uint S=W/32;
    uint count=(p.position+t+1)/4;
    if(count<=512 || count>W*N) return;
    device const uint *s=scores+t*((p.context+3)/4);
    uint start=group*(32*N), stop=min(start+32*N,count);
    uint keys[N];
    uint lo=0xffffffffu,hi=0;
    #pragma clang loop unroll(full)
    for(uint i=0;i<N;++i) {
        uint j=start+lane+32*i, x=j<count ? s[j]:0;
        keys[i]=x;
        lo=min(lo,j<count ? x : 0xffffffffu);hi=max(hi,x);
    }
    lo=simd_min(lo);hi=simd_max(hi);
    if(!lane)sums[group]=uint2(lo,hi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 v=sums[lane%S];
    lo=simd_min(v.x);hi=simd_max(v.y);

    while(lo<hi) {
        uint test=(lo+hi+1)>>1,n=0;
        #pragma clang loop unroll(full)
        for(uint i=0;i<N;++i)n+=uint(keys[i]>=test);
        n=simd_sum(n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!lane)sums[group].x=n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint exact=simd_sum(lane<S ? sums[lane].x : 0u);
        if(exact>=512)lo=test; else hi=test-1;
    }
    uint threshold=lo;
    uint2 local=0;
    #pragma clang loop unroll(full)
    for(uint i=0;i<N;++i) {
        uint x=keys[i];local+=uint2(uint(x>threshold),uint(start+lane+32*i<count && x==threshold));
    }
    local=simd_sum(local);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!lane)sums[group]=local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 c=lane<S ? sums[lane] : uint2(0);
    uint need=512-simd_sum(c.x);
    uint2 prefix=simd_sum(lane<group ? c : uint2(0));

    uint used=prefix.y,offset=prefix.x+min(used,need);
    for(uint i=start;i<stop;i+=32){
        uint j=i+lane, x=j<stop ? s[j] : 0;
        uint tie=uint(j<stop && x==threshold);
        uint tieRank=used+simd_prefix_exclusive_sum(tie);
        uint keep=uint(j<stop && (x>threshold || (tie && tieRank<need)));
        uint dest=offset+simd_prefix_exclusive_sum(keep);
        if(keep && dest<512) ids[t*512+dest]=j;
        used+=simd_sum(tie); offset+=simd_sum(keep);
    }
}
#define HOLD(W,N) \
kernel void IEXL3_ENTRY(qsa_rank_##W##_##N)(device const uint *s [[buffer(0)]],device uint *ids [[buffer(1)]], \
    constant Run &p [[buffer(2)]],uint t [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]],uint group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint2 sums[W/32]; cached_select<W,N>(s,ids,p,t,lane,group,sums); }
HOLD(256,4)
HOLD(256,8)
HOLD(256,16)
HOLD(512,16)
HOLD(512,32)

template<uint G,uint Rate>
static inline void multihead(device const float *q,device const half *kv,
    device const uint *ids,device float *partial,constant Run &p,uint3 g,uint lane) {
    uint head=g.x*G,t=g.y, split=g.z, start=t*QueryHeads*512+head*512+lane;
    uint count=p.position+t+1, full=count/4, total=min(full,512u)*4+count%4;
    uint active=(p.batch>=2 && p.batch<=4) ? min(p.splits,(count+31)/32) : p.splits;
    if(split>=active)return;
    float4 q0[G],q1[G],a[G],b[G];
    float m[G],den[G];
    #pragma clang loop unroll(full)
    for(uint i=0;i<G;++i) {
        q0[i]=read4(q,start+512*i); q1[i]=read4(q,start+512*i+128);
        m[i]=-INFINITY; den[i]=0; a[i]=0; b[i]=0;
    }
    for(uint j=split;j<total;j+=active) {
        uint pos=full<=512 ? j : (j<2048 ? ids[t*512+j/4]*4+j%4 : full*4+j%4);
        float4 k0,k1,v0,v1;
        if(Rate==16) {
            uint begin=pos*2*KVWidth+(head/8)*256+lane;
            k0=read4h(kv,begin); k1=read4h(kv,begin+128);
            v0=read4h(kv,begin+KVWidth); v1=read4h(kv,begin+KVWidth+128);
        } else readCache<Rate>(kv,pos,count,head/8,lane,p.kvRing,k0,k1,v0,v1);
        #pragma clang loop unroll(full)
        for(uint i=0;i<G;++i) {
            float score=simd_sum(dot(q0[i],k0)+dot(q1[i],k1))*0.0625f;
            float m1=max(m[i],score);
            float decay=fast::exp(m[i]-m1),w=fast::exp(score-m1);
            den[i]=den[i]*decay+w;

            a[i]=fma(v0,float4(w),a[i]*decay);
            b[i]=fma(v1,float4(w),b[i]*decay);
            m[i]=m1;
        }
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<G;++i) {
        uint off=((t*QueryHeads+head+i)*p.splits+split)*258;
        store4(partial,off+lane,a[i]);store4(partial,off+128+lane,b[i]);
        if(!lane){ partial[off+256]=m[i];partial[off+257]=den[i]; }
    }
}
#define MHA(G,Rate,Suffix) \
kernel void IEXL3_ENTRY(qsa_attention_##G##Suffix)(device const float *q [[buffer(0)]],device const half *kv [[buffer(1)]], \
    device const uint *ids [[buffer(2)]],device float *partial [[buffer(3)]], \
    constant Run &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) {multihead<G,Rate>(q,kv,ids,partial,p,g,lane);}
MHA(1,16,)
MHA(2,16,)
MHA(4,16,)
MHA(1,8,_k8)
MHA(2,8,_k8)
MHA(4,8,_k8)
MHA(1,4,_k4)
MHA(2,4,_k4)
MHA(4,4,_k4)
#undef MHA

kernel void IEXL3_ENTRY(qsa_prompt)(device const float *q [[buffer(0)]],device const half *kv [[buffer(1)]],
    device const uint *ids [[buffer(2)]],device float *partial [[buffer(3)]],
    constant Run &p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint G=4;
#define EACH_HEAD(i,...) { constexpr uint i=0; __VA_ARGS__ } { constexpr uint i=1; __VA_ARGS__ } \
                         { constexpr uint i=2; __VA_ARGS__ } { constexpr uint i=3; __VA_ARGS__ }
    uint head=g.x*G,t=g.y, start=t*QueryHeads*512+head*512+lane;
    uint count=p.position+t+1, full=count/4, total=min(full,512u)*4+count%4;
    float4 q0[G],q1[G],a[G],b[G];
    float4 m,den;
    EACH_HEAD(i,
        q0[i]=read4(q,start+512*i); q1[i]=read4(q,start+512*i+128);
        m[i]=-INFINITY; den[i]=0; a[i]=0; b[i]=0;
    )
    for(uint j=0;j<total;j+=4) {
        uint first=full<=512 ? j : (j<2048 ? ids[t*512+j/4]*4 : full*4);
        #pragma clang loop unroll(full)
        for(uint k=0;k<4;++k) {
            if(k && j+k>=total)break;
            uint pos=first+k;
            uint begin=pos*2*KVWidth+(head/8)*256+lane;
            float4 k0=read4h(kv,begin),k1=read4h(kv,begin+128);
            float4 v0=read4h(kv,begin+KVWidth),v1=read4h(kv,begin+KVWidth+128);
            float4 score;
            EACH_HEAD(i,score[i]=simd_sum(dot(q0[i],k0)+dot(q1[i],k1))*0.0625f;)
            if(all(score<=m)) {
                float4 w=fast::exp(score-m);
                den+=w;
                EACH_HEAD(i,
                    a[i]=fma(v0,float4(w[i]),a[i]);
                    b[i]=fma(v1,float4(w[i]),b[i]);
                )
            } else {
                float4 next=max(score,m);
                float4 w=fast::exp(score-next),decay=fast::exp(m-next);
                den=den*decay+w;
                m=next;
                EACH_HEAD(i,
                    a[i]=fma(v0,float4(w[i]),a[i]*decay[i]);
                    b[i]=fma(v1,float4(w[i]),b[i]*decay[i]);
                )
            }
        }
    }
    EACH_HEAD(i,
        uint off=(t*QueryHeads+head+i)*258;
        store4(partial,off+lane,a[i]);store4(partial,off+128+lane,b[i]);
        if(!lane){ partial[off+256]=m[i];partial[off+257]=den[i]; }
    )
#undef EACH_HEAD
}

kernel void IEXL3_ENTRY(qsa_merge)(device const float *q [[buffer(0)]],device const float *partial [[buffer(1)]],
    device float *y [[buffer(2)]],constant Run &p [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint base=head*p.splits*258;
    uint active=(p.batch>=2 && p.batch<=4) ? min(p.splits,(p.position+(head/QueryHeads)+32)/32) : p.splits;
    float m=partial[base+256];
    for(uint j=1;j<active;j++) m=max(m,partial[base+j*258+256]);
    float den=0;float4 a=0,b=0;
    for(uint j=0;j<active;j++) {
        uint off=base+j*258;
        float w=fast::exp(partial[off+256]-m);
        den+=w*partial[off+257]; a+=w*read4(partial,off+lane); b+=w*read4(partial,off+128+lane);
    }
    uint gate=head*512+256+lane;
    store4(y,head*256+lane,a/(den*(1.f+fast::exp(-read4(q,gate)))));
    store4(y,head*256+128+lane,b/(den*(1.f+fast::exp(-read4(q,gate+128)))));
}
