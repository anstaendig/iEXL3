#include "../Shaders/Packing.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace mpp::tensor_ops;

template<typename Tile>
inline void storeTile(thread Tile &c,device float *y,constant Meta &p,uint m,uint n) {
    constexpr uint M=32, N=32;
    using C=extents<int,N,M>;
    if(m+M<=p.rows) {
        auto dst=tensor<device float,C,tensor_inline>(y+m*p.first+n,C{},array<int,2>{1,int(p.first)});
        c.store(dst);
    } else {
        for(uint i=0;i<c.get_capacity();i++)if(c.is_valid_element(i)){
            auto rc=c.get_multidimensional_index(i);
            if(m+uint(rc[1])<p.rows)y[(m+rc[1])*p.first+n+rc[0]]=c[i];
        }
    }
}

template<uint Bits>
inline void tensorTile(device const uint *w,device const float *x,device float *y,constant Meta &p,
     threadgroup half *a,threadgroup half *b,uint2 g,uint tid) {
    constexpr uint M=32, N=32, K=32;
    constexpr auto desc=matmul2d_descriptor(M,N,K,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    using A=extents<int,K,M>;
    using B=extents<int,K,N>;
    auto lhs=tensor<threadgroup half,A,tensor_inline>(a,A{});
    auto rhs=tensor<threadgroup half,B,tensor_inline>(b,B{});
    uint m=g.y*M, n=g.x*N;
    auto c=op.get_destination_cooperative_tensor<decltype(lhs),decltype(rhs),float>();
    for(uint i=0;i<c.get_capacity();i++) c[i]=0.f;
    device const float4 *v=reinterpret_cast<device const float4 *>(x);
    for(uint kt=0;kt<p.k;kt+=K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint i=tid;i<M*(K/4);i+=128) {
            uint r=m+i/(K/4);
            reinterpret_cast<threadgroup half4 *>(a)[i] = r<p.rows ? half4(v[(r*p.k+kt)/4+i%(K/4)]) : half4(0);
        }
        #pragma clang loop unroll(full)
        for(uint i=tid;i<N*(K/4);i+=128)
            reinterpret_cast<threadgroup half4 *>(b)[i] = readWeight<Bits>(w,n+i/(K/4),p.k,kt/4+i%(K/4));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(lhs,rhs,c);
    }
    storeTile(c,y,p,m,n);
}

#define PREFILL(BITS) \
kernel void tensor_gemm##BITS(device const uint *w [[buffer(0)]],device const float *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant Meta &p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint t [[thread_index_in_threadgroup]]) { \
    threadgroup half a[1024], b[1024]; \
    tensorTile<BITS>(w,x,y,p,a,b,g,t); \
}
PREFILL(4)
PREFILL(5)
PREFILL(6)
PREFILL(8)
PREFILL(16)


template<uint Bits>
inline void promptWeights(device const uint *w,threadgroup half *b,uint n,uint k,uint kt,uint t) {
    threadgroup half4 *dest=reinterpret_cast<threadgroup half4 *>(b);
    if(Bits==4 || Bits==6) {
        const uint col=2*(t%4), row=n+t/4;
        dest[2*t]=readWeight<Bits>(w,row,k,kt/4+col);
        dest[2*t+1]=readWeight<Bits>(w,row,k,kt/4+col+1);
    } else {
        for(uint i=t;i<256;i+=128)dest[i]=readWeight<Bits>(w,n+i/8,k,kt/4+i%8);
    }
}

template<uint Bits>
inline void promptPanel(device const uint *w,device const float *x,device float *y,constant Meta &p,
     threadgroup half *data,uint2 g,uint t) {
    constexpr auto desc=matmul2d_descriptor(32,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    using Shape=extents<int,32,32>;
    using Tile=tensor<threadgroup half,Shape,tensor_inline>;
    const uint m=g.y*64, n=g.x*64;
    const bool second=m+32<p.rows;
    auto c00=op.get_destination_cooperative_tensor<Tile,Tile,float>();
    auto c01=op.get_destination_cooperative_tensor<Tile,Tile,float>();
    auto c10=op.get_destination_cooperative_tensor<Tile,Tile,float>();
    auto c11=op.get_destination_cooperative_tensor<Tile,Tile,float>();
    #pragma clang loop unroll(full)
    for(uint i=0;i<c00.get_capacity();i++) {
        c00[i]=0.f;
        c01[i]=0.f;
        c10[i]=0.f;
        c11[i]=0.f;
    }
    device const float4 *v=reinterpret_cast<device const float4 *>(x);
    for(uint kt=0;kt<p.k;kt+=32) {
        threadgroup half *bank=data+((kt/32)&1)*4096;
        threadgroup half4 *a=reinterpret_cast<threadgroup half4 *>(bank);
        #pragma clang loop unroll(full)
        for(uint i=t;i<512;i+=128) {
            const uint row=m+i/8, col=kt/4+i%8;
            a[i]=row<p.rows ? half4(v[row*(p.k/4)+col]) : half4(0);
        }
        promptWeights<Bits>(w,bank+2048,n,p.k,kt,t);
        promptWeights<Bits>(w,bank+3072,n+32,p.k,kt,t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Tile a0(bank,Shape{}),a1(bank+1024,Shape{}),b0(bank+2048,Shape{}),b1(bank+3072,Shape{});
        op.run(a0,b0,c00);
        op.run(a0,b1,c01);
        op.run(a1,b0,c10);
        op.run(a1,b1,c11);
    }
    storeTile(c00,y,p,m,n);
    storeTile(c01,y,p,m,n+32);
    if(second) {
        storeTile(c10,y,p,m+32,n);
        storeTile(c11,y,p,m+32,n+32);
    }
}

#define PANEL(BITS) \
kernel void tensor_panel##BITS(device const uint *w [[buffer(0)]],device const float *x [[buffer(1)]], \
    device float *y [[buffer(2)]],constant Meta &p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint t [[thread_index_in_threadgroup]]) { \
    threadgroup half data[8192]; \
    promptPanel<BITS>(w,x,y,p,data,g,t); \
}
PANEL(4)
PANEL(6)
PANEL(16)
