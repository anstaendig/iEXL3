#define IEXL3_MODEL_SHAPE
#include "Common.h"

kernel void IEXL3_ENTRY(stream_norm)(device const float *x [[buffer(0)]],device const float *weight [[buffer(1)]],
    device float *y [[buffer(2)]],uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint i=group*D, a=(group&3)*D;
    device const float4 *v=reinterpret_cast<device const float4 *>(x+i);
    float ss=0;
    for(uint k=lane;k<D/4;k+=32) ss+=dot(v[k],v[k]);
    float inv=rsqrt(simd_sum(ss)*(1.f/D)+1e-6f);
    device const float4 *w=reinterpret_cast<device const float4 *>(weight+a);
    device float4 *out=reinterpret_cast<device float4 *>(y+i);
    for(uint k=lane;k<D/4;k+=32) out[k]=v[k]*inv*(w[k]+1.f);
}

kernel void IEXL3_ENTRY(stream_norm_short)(device const float4 *x [[buffer(0)]],device const float4 *weight [[buffer(1)]],
    device float4 *y [[buffer(2)]],uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint Span=512;
    threadgroup float square[Span];
    uint i=group*Span+tid, w=(group&3)*Span+tid;
    float4 a=x[i], b=x[i+256];
    square[tid]=dot(a,a);
    square[tid+256]=dot(b,b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32){
        float ss=0;
        #pragma clang loop unroll(full)
        for(uint k=0;k<Span;k+=32)ss+=square[tid+k];
        float inv=rsqrt(simd_sum(ss)*(1.f/D)+1e-6f);
        if(!tid)square[0]=inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale=square[0];
    y[i]=a*scale*(weight[w]+1.f);
    y[i+256]=b*scale*(weight[w+256]+1.f);
}
kernel void IEXL3_ENTRY(mix_silu)(device float *v [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    v[i]=silu(v[i]*0.25f);
}
kernel void IEXL3_ENTRY(mix_streams)(device const float *x [[buffer(0)]],device const float *gate [[buffer(1)]],
    device float *out [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint base=i/D*H+i%D;
    float sum=0;
    for(uint j=base;j<base+H;j+=D) sum+=x[j]*sigmoid(gate[j]);
    out[i]=sum*0.25f;
}
kernel void IEXL3_ENTRY(mix_weights)(device float *inject [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    inject[i]=2.f*sigmoid(0.25f*inject[i]);
}
kernel void IEXL3_ENTRY(mix_add)(device float *streams [[buffer(0)]],device const float *x [[buffer(1)]],
    device const float *inject [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    streams[i]+=x[i/H*D+i%D]*inject[i/D];
}
kernel void IEXL3_ENTRY(ple_gate)(device const float *key [[buffer(0)]],device const float *query [[buffer(1)]],
    device const float *value [[buffer(2)]],device float *out [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint start=group*D;
    float dotp=0;
    for(uint i=lane;i<D;i+=32) dotp+=key[start+i]*query[start+i];
    float d=simd_sum(dotp)*(D==2048 ? 0.02209708691207961f : rsqrt(float(D)));
    float s=d==0 ? 0.f : copysign(sqrt(max(abs(d),1e-6f)),d);
    float gate=sigmoid(s);
    for(uint i=lane;i<D;i+=32) out[start+i]=value[(group/4)*D+i]*gate;
}

kernel void IEXL3_ENTRY(ple_convolve)(device const float *x [[buffer(0)]],device const float *v [[buffer(1)]],
    device const float *w [[buffer(2)]],device float *history [[buffer(3)]],
    device float *streams [[buffer(4)]],constant Run &p [[buffer(5)]],
    device float *saved [[buffer(6)]],device float *second [[buffer(7)]],device float *third [[buffer(8)]],
    uint2 g [[thread_position_in_grid]]) {
    uint c=g.x, base=((p.position+g.y)%3)*3*H+c;
    float a=history[base],b=history[base+H],d=history[base+2*H];
    if(p.saveFirst>1 && g.y==2){second[base]=a;second[base+H]=b;second[base+2*H]=d;}
    if(p.saveFirst && g.y!=0){saved[base]=a;saved[base+H]=b;saved[base+2*H]=d;}
    float4 coeff=reinterpret_cast<device const float4 *>(w)[c];
    for(uint t=g.y;t<p.batch;t+=3) {
        uint j=t*H+c; float z=x[j];
        streams[j]+=v[j]+silu(dot(float4(a,b,d,z),coeff));
        a=b;b=d;d=z;
        if(p.saveFirst>2 && t<3){third[base]=a;third[base+H]=b;third[base+2*H]=d;}
        if(p.saveFirst>1 && t<2){second[base]=a;second[base+H]=b;second[base+2*H]=d;}
        if(p.saveFirst && !t){saved[base]=a;saved[base+H]=b;saved[base+2*H]=d;}
    }
    history[base]=a;history[base+H]=b;history[base+2*H]=d;
}
kernel void IEXL3_ENTRY(gdn_convolve)(device float *x [[buffer(0)]],device const float *w [[buffer(1)]],
    device float *h [[buffer(2)]],constant Run &p [[buffer(3)]],
    device float *saved [[buffer(4)]],device float *second [[buffer(5)]],device float *third [[buffer(6)]],
    uint c [[thread_position_in_grid]]) {
    float a=h[c],b=h[c+QKVWidth],d=h[c+2*QKVWidth];
    float4 coeff=reinterpret_cast<device const float4 *>(w)[c];
    for(uint t=0;t<p.batch;t++){
        uint i=t*QKVWidth+c; float z=x[i];
        x[i]=silu(dot(float4(a,b,d,z),coeff));a=b;b=d;d=z;
        if(p.saveFirst>2 && t==2){third[c]=a;third[c+QKVWidth]=b;third[c+2*QKVWidth]=d;}
        if(p.saveFirst>1 && t==1){second[c]=a;second[c+QKVWidth]=b;second[c+2*QKVWidth]=d;}
        if(p.saveFirst && !t){saved[c]=a;saved[c+QKVWidth]=b;saved[c+2*QKVWidth]=d;}
    }
    h[c]=a;h[c+QKVWidth]=b;h[c+2*QKVWidth]=d;
}
kernel void IEXL3_ENTRY(gdn_normalize)(device float *qkv [[buffer(0)]],device float *decay [[buffer(1)]],
    device float *beta [[buffer(2)]],device const float *A [[buffer(3)]],device const float *bias [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint start=g.y*QKVWidth+g.x*128;
    float4 v=read4(qkv,start+lane);
    float norm=rsqrt(simd_sum(dot(v,v))+1e-6f);
    store4(qkv,start+lane,v*(g.x<LinearKeys ? norm*0.08838834764831845f : norm));
    if(!lane) {
        uint i=g.y*LinearValues+g.x;
        decay[i]=precise::exp(-precise::exp(A[g.x])*softplus(decay[i]+bias[g.x]));
        beta[i]=sigmoid(beta[i]);
    }
}

namespace {
static inline void gdnPrefix(thread float4 *s,device const float *log,uint pending,uint head,uint i,uint lane) {
    for(uint t=0;t<pending;t++) {
        const uint base=t*(LinearValues+LinearKeys*128+ValueWidth);
        float4 k=read4(log,base+LinearValues+(head/2)*128+lane);
        float f=log[base+head];
        #pragma clang loop unroll(full)
        for(uint r=0;r<8;r++) {
            s[r]*=f;
            s[r]+=k*log[base+LinearValues+LinearKeys*128+i+r];
        }
    }
}

template<bool Verify,bool Deferred=false>
static inline void updateHead(device const float *qkv,device const float *decay,device const float *beta,
    device float *state,device float *out,constant Run &p,
    device float *saved,uint group,uint lane,
    device float *prior=nullptr,uint pending=0,uint offset=0) {
    constexpr uint Width=8;
    const uint head=group%LinearValues, i=head*128+(group/LinearValues)*Width, start=(head/2)*128+lane;
    float4 s[Width];
    #pragma clang loop unroll(full)
    for(uint r=0;r<Width;r++)s[r]=read4(state,(i+r)*128+lane);
    if(Deferred && pending) {
        gdnPrefix(s,prior,pending,head,i,lane);
        if(p.saveFirst && !offset) {
            #pragma clang loop unroll(full)
            for(uint r=0;r<Width;r++)store4(state,(i+r)*128+lane,s[r]);
        }
    }
    for(uint t=0;t<p.batch;t++) {
        const uint j=t*QKVWidth+start;
        float4 q=read4(qkv,j),k=read4(qkv,j+LinearKeys*128);
        float f=decay[t*LinearValues+head], gain=beta[t*LinearValues+head];
        float residual[Width],o[Width];
        #pragma clang loop unroll(full)
        for(uint r=0;r<Width;r++) {
            s[r]*=f;
            float v=qkv[t*QKVWidth+ValueWidth+i+r];
            residual[r]=(v-simd_sum(dot(k,s[r])))*gain;
        }
        #pragma clang loop unroll(full)
        for(uint r=0;r<Width;r++) {
            s[r]+=k*residual[r];
            o[r]=simd_sum(dot(q,s[r]));
        }
        if(Deferred && p.saveFirst) {
            const uint base=(t+offset)*(LinearValues+LinearKeys*128+ValueWidth);
            device float *log=offset ? prior : saved;
            if(group<LinearValues) {
                if(!(head&1))store4(log,base+LinearValues+start,k);
                if(!lane)log[base+head]=f;
            }
            if(!lane) {
                #pragma clang loop unroll(full)
                for(uint r=0;r<Width;r++)log[base+LinearValues+LinearKeys*128+i+r]=residual[r];
            }
        }
        if(Verify && t==0){
            #pragma clang loop unroll(full)
            for(uint r=0;r<Width;r++)store4(saved,(i+r)*128+lane,s[r]);
        }
        if(!lane) {
            #pragma clang loop unroll(full)
            for(uint r=0;r<Width;r++)out[t*ValueWidth+i+r]=o[r];
        }
    }
    if(!Deferred || !p.saveFirst) {
        #pragma clang loop unroll(full)
        for(uint r=0;r<Width;r++)store4(state,(i+r)*128+lane,s[r]);
    }
}
}
kernel void IEXL3_ENTRY(gdn_consolidate)(device float *state [[buffer(0)]],device const float *log [[buffer(1)]],
    constant uint &pending [[buffer(2)]],uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    const uint head=group%LinearValues,i=head*128+(group/LinearValues)*8;
    float4 s[8];
    #pragma clang loop unroll(full)
    for(uint r=0;r<8;r++)s[r]=read4(state,(i+r)*128+lane);
    gdnPrefix(s,log,pending,head,i,lane);
    #pragma clang loop unroll(full)
    for(uint r=0;r<8;r++)store4(state,(i+r)*128+lane,s[r]);
}
kernel void IEXL3_ENTRY(gdn_accumulate)(device const float *qkv [[buffer(0)]],device const float *decay [[buffer(1)]],
    device const float *beta [[buffer(2)]],device float *state [[buffer(3)]],
    device float *out [[buffer(4)]],constant Run &p [[buffer(5)]],
    device float *prior [[buffer(6)]],device float *next [[buffer(7)]],
    constant uint &pending [[buffer(8)]],constant uint &offset [[buffer(9)]],
    uint i [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    updateHead<false,true>(qkv,decay,beta,state,out,p,next,i,lane,prior,pending,offset);
}
kernel void IEXL3_ENTRY(gdn_values)(device const float *qkv [[buffer(0)]],device const float *decay [[buffer(1)]],
    device const float *beta [[buffer(2)]],device float *state [[buffer(3)]],
    device float *out [[buffer(4)]],constant Run &p [[buffer(5)]],
    uint i [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    updateHead<false>(qkv,decay,beta,state,out,p,state,i,lane);
}
kernel void IEXL3_ENTRY(gdn_verify)(device const float *qkv [[buffer(0)]],device const float *decay [[buffer(1)]],
    device const float *beta [[buffer(2)]],device float *state [[buffer(3)]],
    device float *out [[buffer(4)]],constant Run &p [[buffer(5)]],
    device float *saved [[buffer(6)]],
    uint i [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    updateHead<true>(qkv,decay,beta,state,out,p,saved,i,lane);
}

kernel void IEXL3_ENTRY(gdn_gate)(device float *x [[buffer(0)]],device const float *z [[buffer(1)]],
    device const float *w [[buffer(2)]],uint i [[threadgroup_position_in_grid]],
    uint l [[thread_index_in_simdgroup]]) {
    uint j=i*128+l;
    float4 v=read4(x,j),g=read4(z,j);
    float inv=rsqrt(simd_sum(dot(v,v))*(1.f/128.f)+1e-6f);
    store4(x,j,v*inv*read4(w,l)/(1.f+fast::exp(-g)));
}
