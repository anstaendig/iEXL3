#include "Trellis.h"

inline float4 pair_fwht(float4 a,uint lane) {
    float4 v=float4(a.x+a.y,a.x-a.y,a.z+a.w,a.z-a.w);
    #pragma clang loop unroll(full)
    for(ushort i=1;i<=2;i*=2) v=simd_shuffle_xor(v,i)+((lane&i)?-v:v);
    v=float4(v.xy+v.zw,v.xy-v.zw);
    #pragma clang loop unroll(full)
    for(ushort i=4;i<=16;i*=2) v=simd_shuffle_xor(v,i)+((lane&i)?-v:v);
    return v*0.08838834764831845f;
}

inline void decode_pair(device const uint *tile,uint i,uint rate,thread float4 &a,thread float4 &b) {
    switch(rate) {
    case 8: laneWeights<8>(tile,i,a,b); break;
    case 10: laneWeights<10>(tile,i,a,b); break;
    case 12: laneWeights<12>(tile,i,a,b); break;
    case 16: {
        uint x=tile[2*i],y=tile[2*i+1],prev=tile[(2*i+63)&63];
        a=float4(code((prev<<8)|(x>>24)),code(x>>16),code(x>>8),code(x));
        b=float4(code((x<<8)|(y>>24)),code(y>>16),code(y>>8),code(y));
        break;
    }
    default:
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++) {
            a[j]=code(window(tile,rate*4,(i*8+j+1)*rate/2));
            b[j]=code(window(tile,rate*4,(i*8+j+5)*rate/2));
        }
    }
}

kernel void unpack_input(device const uint *src [[buffer(0)]],device const half *suh [[buffer(1)]],
    device float4 *tmp [[buffer(2)]],constant Meta &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],uint row [[simdgroup_index_in_threadgroup]]) {
    threadgroup float plane[128][16];
    const uint pair=lane&3, subgroup=lane/4;
    device const uint *tile=src+((g.x*8+subgroup)*(p.n/16)+g.y+p.first/16)*(4*p.bits2);
    const uint i=4*row+pair;
    float4 va,vb;
    decode_pair(tile,i,p.bits2,va,vb);
    const uint c=subgroup*16+pair*2, x=g.x*128+c;
    const float4 scales=float4(suh[x],suh[x+1],suh[x+8],suh[x+9]);
    const float4 a=pair_fwht(va,lane)*scales;
    const float4 b=pair_fwht(vb,lane)*scales;
    plane[c][row]=a.x;plane[c+1][row]=a.y;plane[c+8][row]=a.z;plane[c+9][row]=a.w;
    plane[c][row+8]=b.x;plane[c+1][row+8]=b.y;plane[c+8][row+8]=b.z;plane[c+9][row+8]=b.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(uint j=0;j<2;j++) {
        const uint col=t/4+64*j,r=(t&3)*4;
        tmp[(g.x*128+col)*(p.rows/4)+g.y*4+(t&3)]=float4(plane[col][r],plane[col][r+1],
                                                    plane[col][r+2],plane[col][r+3]);
    }
}
kernel void unpack_output(device const float *tmp [[buffer(0)]], device const half *svh [[buffer(1)]],
    device half4 *plain [[buffer(2)]],constant Meta &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],uint threadCol [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 tile[32][8];
    const uint i=g.y*128+lane;
    const uint col=g.x*8+threadCol;
    tile[lane][threadCol]=half4(fwht(read4(tmp,col*p.rows+i),lane)*read4h(svh,p.first+i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<64) {
        uint r=t>>1,j=(t&1)*4;
        const half4 a=tile[r][j],b=tile[r][j+1],c=tile[r][j+2],d=tile[r][j+3];
        const uint off=(g.y*128+r)*(p.k/4)+g.x*2+(t&1);
        plain[off]=half4(a.x,b.x,c.x,d.x);
        plain[off+8*p.k]=half4(a.y,b.y,c.y,d.y);
        plain[off+16*p.k]=half4(a.z,b.z,c.z,d.z);
        plain[off+24*p.k]=half4(a.w,b.w,c.w,d.w);
    }
}

kernel void bf_to_half(device ushort *words [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    words[i]=as_type<ushort>(half(bf(words[i])));
}

kernel void pack_resident(device const half *in [[buffer(0)]], device uint *out [[buffer(1)]],
    constant Meta &p [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float x=in[32*g+lane];
    if(p.kind==8) {
        float scale=max(simd_max(abs(x))/127.f, 0x1p-24f);
        int q=clamp(int(rint(x/scale)),-127,127);
        uint v=(uint(q)&255u)<<((lane&3)*8);
        v|=simd_shuffle_xor(v,ushort(1));
        v|=simd_shuffle_xor(v,ushort(2));
        if((lane&3)==0) out[9*g+lane/4]=v;
        if(!lane) out[9*g+8]=as_type<uint>(scale);
    } else {
        const float levels=float((1u<<p.kind)-1u);
        float low=simd_min(x), high=simd_max(x), scale=max((high-low)/levels,0x1p-24f);
        float mean=simd_sum(x)*(1.f/32.f);
        for(int iter=0;iter<3;iter++) {
            float q=clamp(rint((x-low)/scale),0.f,levels);
            float qm=simd_sum(q)*(1.f/32.f);
            float var=simd_sum((q-qm)*(q-qm));
            float cov=simd_sum((x-mean)*(q-qm));
            if(var>1e-6f){scale=max(cov/var,0x1p-24f);low=mean-qm*scale;}
        }
        half2 ab=half2(scale,low);
        uint q=uint(clamp(rint((x-float(ab.y))/max(float(ab.x),0x1p-24f)),0.f,levels));

        uint first=(p.kind+1)*g;
        const uint shift=(lane&3u)*8+(lane&4u);
        uint v=(q&15u)<<shift;
        v|=simd_shuffle_xor(v,ushort(1));
        v|=simd_shuffle_xor(v,ushort(2));
        v|=simd_shuffle_xor(v,ushort(4));
        if((lane&7)==0) out[first+lane/8]=v;
        if(!lane) out[first+p.kind]=as_type<uint>(ab);
        if(p.kind==5) {
            uint high=simd_sum((q>>4)<<(shift+(lane>>3)));
            if(!lane) out[first+4]=high;
        }else if(p.kind==6) {
            uint bits=(q>>4)<<(shift+((lane>>2)&2));
            uint lo=simd_sum(lane<16 ? bits:0u), hi=simd_sum(lane>=16 ? bits:0u);
            if(!lane){out[first+4]=lo;out[first+5]=hi;}
        }
    }
}
kernel void decode_check(device const uint *w [[buffer(0)]],device float *out [[buffer(1)]],
    constant uint &bits2 [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    out[i]=float(code(window(w,bits2*4,(i+1)*bits2/2)));
}
kernel void code_check(device float *out [[buffer(0)]],uint i [[thread_position_in_grid]]) {out[i]=code(i);}
