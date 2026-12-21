#define IEXL3_MODEL_SHAPE
#include "../Sources/iEXL3Core/ColumnBatch.h"
#include "Packing.h"
#include <metal_simdgroup_matrix>

template<uint Rows>
static inline float4 products(float4 weights,device const float4 *x,uint i,uint span) {
    float4 v=0;
    #pragma clang loop unroll(full)
    for(uint r=0;r<Rows;r++)v[r]=dot(weights,x[r*span+i]);
    return v;
}
template<uint Bits,uint Rows,uint Unroll=1>
static inline float4 dotrows(device const uint *w, device const float *x, uint k, uint n, uint lane, uint stride=32) {
    float4 sum=0;
    device const float4 *v=reinterpret_cast<device const float4 *>(x);
    if(Bits==16) {
        device const half4 *wt=reinterpret_cast<device const half4 *>(w)+n*(k/4);
        for(uint i=lane;i<k/4;i+=stride) sum+=products<Rows>(float4(wt[i]),v,i,k/4);
    } else if(Bits==8) {
        uint off=n*(k/32)*9;
        #pragma clang loop unroll_count(Unroll)
        for(uint i=lane;i<k/4;i+=stride) {
            uint a=off+9*(i/8);
            sum+=products<Rows>(q8(w[a+i%8],as_type<float>(w[a+8])),v,i,k/4);
        }
    } else {
        uint off=n*(k/32)*(Bits+1);
        #pragma clang loop unroll_count(Unroll)
        for(uint i=lane;i<k/8;i+=stride) {
            uint a=off+(Bits+1)*(i/4);
            sum+=products<Rows>(affine<Bits>(w+a,2*(i%4)),v,2*i,k/4)+products<Rows>(affine<Bits>(w+a,2*(i%4)+1),v,2*i+1,k/4);
        }
    }
    return simd_sum(sum);
}

template<uint Bits,uint Rows>
static inline void dotColumns(device const uint *w,device const float *x,device float *y,
                       uint k,uint n,uint stride,uint lane) {
    constexpr uint Columns=iexl3ColumnBatch(Bits,Rows);
    if(Columns==1) {
        float4 v=dotrows<Bits,Rows>(w,x,k,n,lane);
        if(!lane) {
            #pragma clang loop unroll(full)
            for(uint r=0;r<Rows;r++)y[n+r*stride]=v[r];
        }
        return;
    }
    const auto input=reinterpret_cast<device const float4 *>(x);
    const uint words=(k/32)*(Bits+1);
    float4 sum[Columns];
    #pragma clang loop unroll(full)
    for(uint o=0;o<Columns;o++)sum[o]=0;
    for(uint i=lane;i<(Bits==8?k/4:k/8);i+=32) {
        #pragma clang loop unroll(full)
        for(uint o=0;o<Columns;o++) {
            device const uint *row=w+(n+o)*words;
            if(Bits==8) {
                uint a=9*(i/8);
                sum[o]+=products<Rows>(q8(row[a+i%8],as_type<float>(row[a+8])),input,i,k/4);
            } else {
                const auto group=row+(i/4)*(Bits+1);
                sum[o]+=products<Rows>(affine<Bits>(group,2*(i%4)),input,2*i,k/4)
                       +products<Rows>(affine<Bits>(group,2*(i%4)+1),input,2*i+1,k/4);
            }
        }
    }
    #pragma clang loop unroll(full)
    for(uint o=0;o<Columns;o++) {
        float4 v=simd_sum(sum[o]);
        if(!lane) {
            #pragma clang loop unroll(full)
            for(uint r=0;r<Rows;r++)y[n+o+r*stride]=v[r];
        }
    }
}
#define GEMV(NM,BITS,ROWS) \
kernel void IEXL3_ENTRY(NM)(device const uint *w [[buffer(0)]],device const float *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant Meta &p [[buffer(3)]], \
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]]) { \
    uint n=g.x*4+simd; if(n>=p.n)return; \
    constexpr uint columns=iexl3ColumnBatch(BITS,ROWS); \
    if(columns>1 && iexl3ProjectionBatch(BITS,p.rows,p.n)==columns){ \
        dotColumns<BITS,ROWS>(w,x,y,p.k,n*columns,p.first,lane);return; \
    } \
    float4 val=dotrows<BITS,ROWS>(w,x+g.y*p.k,p.k,n,lane); \
    if(!lane){y[g.y*p.first+n]=val.x; if(ROWS>1)y[p.first+n]=val.y; if(ROWS>2)y[2*p.first+n]=val.z; if(ROWS>3)y[3*p.first+n]=val.w;} \
}
GEMV(gemv4,4,1)
GEMV(gemv5,5,1)
GEMV(gemv6,6,1)
GEMV(gemv8,8,1)
GEMV(gemv16,16,1)
GEMV(gemv_pair4,4,2)
GEMV(gemv_triple4,4,3)
GEMV(gemv_quad4,4,4)
GEMV(gemv_pair5,5,2)
GEMV(gemv_triple5,5,3)
GEMV(gemv_quad5,5,4)
GEMV(gemv_pair6,6,2)
GEMV(gemv_triple6,6,3)
GEMV(gemv_quad6,6,4)
GEMV(gemv_pair8,8,2)
GEMV(gemv_triple8,8,3)
GEMV(gemv_quad8,8,4)
GEMV(gemv_pair16,16,2)
GEMV(gemv_triple16,16,3)
GEMV(gemv_quad16,16,4)

template<uint Bits>
static inline void matmul(device const uint *w,device const float *x,device float *y,constant Meta &p,
    threadgroup half *a,threadgroup half *b,threadgroup float *out,uint2 g,uint tid,uint sg) {
    uint m=g.y*16, n=g.x*32;
    simdgroup_float8x8 c0(0.0f),c1(0.0f);
    device const float4 *v=reinterpret_cast<device const float4 *>(x);
    for(uint kt=0;kt<p.k;kt+=32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r=tid/8, col=tid%8;
        reinterpret_cast<threadgroup half4 *>(a)[tid] = (m+r<p.rows) ? half4(v[((m+r)*p.k+kt)/4+col]) : half4(0);
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++) {
            uint row=n+r+j*16;
            reinterpret_cast<threadgroup half4 *>(b)[tid+j*128] = readWeight<Bits>(w,row,p.k,kt/4+col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint u=0;u<32;u+=8) {
            simdgroup_half8x8 ax,ay,bx;
            simdgroup_load(ax,a+u,32);
            simdgroup_load(ay,a+256+u,32);
            simdgroup_load(bx,b+sg*256+u,32,ulong2(0),true);
            simdgroup_multiply_accumulate(c0,ax,bx,c0);
            simdgroup_multiply_accumulate(c1,ay,bx,c1);
        }
    }
    simdgroup_store(c0,out+sg*8,32);
    simdgroup_store(c1,out+256+sg*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<512;i+=128) if(m+i/32<p.rows) y[(m+i/32)*p.first+n+i%32]=out[i];
}
#define GEMM(NM,BITS) \
kernel void IEXL3_ENTRY(NM)(device const uint *w [[buffer(0)]],device const float *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant Meta &p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup half a[512], b[1024]; threadgroup float o[512]; \
    matmul<BITS>(w,x,y,p,a,b,o,g,t,sg); \
}
GEMM(gemm4,4)
GEMM(gemm5,5)
GEMM(gemm6,6)
GEMM(gemm8,8)
GEMM(gemm16,16)

template<uint Bits,uint Rows>
static inline void hcIn(device const uint *down,device const uint *gate,
    device const float *x,device float *low,device float *inject,
    threadgroup float4 *sum,uint row,uint tid) {
    if(row<128){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            float4 partial=dotrows<Bits,Rows,(Bits==8&&Rows<=2 ? 2 : 8)>(down,x,H,row*2+j,tid,256);
            if((tid&31)==0)sum[tid/32+j*8]=partial;
        }
    } else {
        float4 partial=dotrows<16,Rows>(gate,x,H,row-128,tid,256);
        if((tid&31)==0)sum[tid/32]=partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<(row<128 ? 64u:32u)){
        uint i=tid%32, j=tid/32;
        float4 total=simd_sum(i<8 ? sum[i+j*8] : float4(0.f))*0.25f;
        if(!i) {
            #pragma clang loop unroll(full)
            for(uint r=0;r<Rows;r++){
                if(row<128)low[256*r+row*2+j]=silu(total[r]);
                else inject[4*r+row-128]=2.f*sigmoid(total[r]);
            }
        }
    }
}
template<uint Bits,uint Rows>
static inline void hcOut(device const uint *up,device const float *low,
    device const float *norm,device float *out,uint col,uint lane) {
    float4 total=0;
    #pragma clang loop unroll(full)
    for(uint s=0;s<4;s++) {
        uint j=s*D+col;
        float4 gate=dotrows<Bits,Rows,2>(up,low,256,j,lane);
        #pragma clang loop unroll(full)
        for(uint r=0;r<Rows;r++)total[r]+=norm[H*r+j]*sigmoid(gate[r]);
    }
    if(!lane) {
        #pragma clang loop unroll(full)
        for(uint r=0;r<Rows;r++)out[r*D+col]=0.25f*total[r];
    }
}
#define HC_VARIANT(BITS,MODE,ROWS) \
kernel void IEXL3_ENTRY(hc_in_##MODE##BITS)(device const uint *down [[buffer(0)]],device const uint *gate [[buffer(1)]], \
    device const float *x [[buffer(2)]],device float *low [[buffer(3)]],device float *inject [[buffer(4)]], \
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float4 sum[16]; hcIn<BITS,ROWS>(down,gate,x,low,inject,sum,row,tid); \
} \
kernel void IEXL3_ENTRY(hc_out_##MODE##BITS)(device const uint *up [[buffer(0)]],device const float *low [[buffer(1)]], \
    device const float *norm [[buffer(2)]],device float *out [[buffer(3)]], \
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    hcOut<BITS,ROWS>(up,low,norm,out,i/32,lane); \
}
HC_VARIANT(4,,1)
HC_VARIANT(5,,1)
HC_VARIANT(6,,1)
HC_VARIANT(8,,1)
HC_VARIANT(16,,1)
HC_VARIANT(4,pair,2)
HC_VARIANT(4,triple,3)
HC_VARIANT(4,quad,4)
HC_VARIANT(5,pair,2)
HC_VARIANT(5,triple,3)
HC_VARIANT(5,quad,4)
HC_VARIANT(6,pair,2)
HC_VARIANT(6,triple,3)
HC_VARIANT(6,quad,4)
HC_VARIANT(8,pair,2)
HC_VARIANT(8,triple,3)
HC_VARIANT(8,quad,4)
HC_VARIANT(16,pair,2)
HC_VARIANT(16,triple,3)
HC_VARIANT(16,quad,4)

template<uint Bits, uint Rows>
static inline void projectedRow(device const uint *w, device const float *x, device float *y,
                         uint row, uint stride, uint lane) {
    float4 value=dotrows<Bits,Rows>(w,x,D,row,lane);
    if(!lane) {
        y[row]=value.x;
        if(Rows>1)y[stride+row]=value.y;
        if(Rows>2)y[2*stride+row]=value.z;
        if(Rows>3)y[3*stride+row]=value.w;
    }
}

template<uint Bits, uint Rows, bool Gdn>
static inline void inputs(device const float *x, device const uint *a, device const uint *b,
    device const uint *c, device const uint *d, device float *y0, device float *y1,
    device float *y2, device float *y3, uint i, uint lane) {
    constexpr uint columns=iexl3ColumnBatch(Bits,Rows);
    const uint first=Gdn ? QKVWidth : QueryHeads*512;
    const uint controls=(QKVWidth+ValueWidth)/columns;
    if(i<first/columns) dotColumns<Bits,Rows>(a,x,y0,D,i*columns,first,lane);
    else if(Gdn) {
        if(i<controls) dotColumns<Bits,Rows>(b,x,y1,D,i*columns-first,ValueWidth,lane);
        else if(i<controls+LinearValues) projectedRow<16,Rows>(c,x,y2,i-controls,LinearValues,lane);
        else projectedRow<16,Rows>(d,x,y3,i-controls-LinearValues,LinearValues,lane);
    } else {
        i-=first/columns;
        if(i<KVWidth) projectedRow<Bits,Rows>(b,x,y1,i,KVWidth,lane);
        else if(i<2*KVWidth) projectedRow<Bits,Rows>(c,x,y2,i-KVWidth,KVWidth,lane);
        else projectedRow<Bits,Rows>(d,x,y3,i-2*KVWidth,640,lane);
    }
}
#define PROJECTIONS(NM,BITS,ROWS,GDN) \
kernel void IEXL3_ENTRY(NM)(device const float *x [[buffer(0)]],device const uint *a [[buffer(1)]], \
    device const uint *b [[buffer(2)]],device const uint *c [[buffer(3)]],device const uint *d [[buffer(4)]], \
    device float *y0 [[buffer(5)]],device float *y1 [[buffer(6)]],device float *y2 [[buffer(7)]], \
    device float *y3 [[buffer(8)]],uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) { \
    inputs<BITS,ROWS,GDN>(x,a,b,c,d,y0,y1,y2,y3,tid/32,lane); \
}

template<uint Bits, uint Rows>
static inline void sharedActivation(device const float *x,device const uint *a,device const uint *b,
    device const uint *gate,device float *act,device float *s,uint row,uint lane) {
    if(row<F) {
        float4 g=dotrows<Bits,Rows>(a,x,D,row,lane);
        float4 u=dotrows<Bits,Rows>(b,x,D,row,lane);
        if(!lane) {
            act[row]=silu(g.x)*u.x;
            if(Rows>1)act[row+F]=silu(g.y)*u.y;
            if(Rows>2)act[row+2*F]=silu(g.z)*u.z;
            if(Rows>3)act[row+3*F]=silu(g.w)*u.w;
        }
    } else if(row==F) projectedRow<16,Rows>(gate,x,s,0,1,lane);
}

#define SHARED(NM,BITS,ROWS) \
kernel void IEXL3_ENTRY(NM)(device const float *x [[buffer(0)]],device const uint *a [[buffer(1)]], \
    device const uint *b [[buffer(2)]],device const uint *gate [[buffer(3)]],device float *act [[buffer(4)]], \
    device float *s [[buffer(5)]],uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) { \
    sharedActivation<BITS,ROWS>(x,a,b,gate,act,s,tid/32,lane); \
}
#define INPUTS(BITS) \
    PROJECTIONS(gdn_in_##BITS,BITS,1,true) PROJECTIONS(qsa_in_##BITS,BITS,1,false) SHARED(shared_in_##BITS,BITS,1) \
    PROJECTIONS(gdn_in_pair##BITS,BITS,2,true) PROJECTIONS(qsa_in_pair##BITS,BITS,2,false) SHARED(shared_in_pair##BITS,BITS,2) \
    PROJECTIONS(gdn_in_quad##BITS,BITS,4,true) PROJECTIONS(qsa_in_quad##BITS,BITS,4,false) SHARED(shared_in_quad##BITS,BITS,4) \
    PROJECTIONS(gdn_in_triple##BITS,BITS,3,true) PROJECTIONS(qsa_in_triple##BITS,BITS,3,false) SHARED(shared_in_triple##BITS,BITS,3)
INPUTS(4)
INPUTS(5)
INPUTS(6)
INPUTS(8)
INPUTS(16)

#define SHORT_MV(B) \
kernel void IEXL3_ENTRY(sieve_dot##B)(device const uint *w [[buffer(0)]],device const float *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant Meta &p [[buffer(3)]],device const uint *pages [[buffer(4)]], \
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
    uint sid [[simdgroup_index_in_threadgroup]]) { \
    uint col=(g.x*4+sid)*iexl3ColumnBatch(B,1); \
    uint row=(pages[g.y]*128-p.kind)+col; \
    dotColumns<B,1>(w,x,y,D,row,p.first,lane); \
}
SHORT_MV(4)
SHORT_MV(5)
SHORT_MV(6)
SHORT_MV(8)
SHORT_MV(16)
