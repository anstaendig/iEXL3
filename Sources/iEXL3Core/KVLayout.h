#pragma once

#define IEXL3_KV_PREFIX_ROWS 128u
#define IEXL3_KV_RECENT_ROWS 512u
#define IEXL3_KV_FULL_BYTES 2048u
#define IEXL3_KV_VECTOR_BYTES(bits) (16u * (bits) + 16u)

#ifndef __METAL_VERSION__
#include "ModelConfig.hpp"
#include "include/iEXL3.h"

namespace iexl3 {
struct KVLayout {
    const u32 context, bits, ring, full, rowBytes;
    KVLayout(IEXL3Options options,u32 batch,const ModelConfig &config={})
        : context(options.context),
          bits((options.flags&IEXL3_KV4) ? 4 : (options.flags&IEXL3_KV8) ? 8 : 16),
          ring(bits==16 ? 0 : IEXL3_KV_RECENT_ROWS+batch), full(config.fullLayers()), rowBytes(4*config.kvWidth()) {}

    static constexpr u32 growth(u32 count,u32 limit) {
        return std::min(limit,count<=8192 ? std::bit_ceil(std::max(count,512u)) : (count+8191)/8192*8192);
    }
    static constexpr u64 indexBytes(u32 count) {return u64((count+3)/4)*128*sizeof(float);}
    u64 bytes(u32 count) const {
        if(bits==16)return u64(count)*rowBytes;
        return u64(IEXL3_KV_PREFIX_ROWS+ring)*rowBytes
              +u64(count-IEXL3_KV_PREFIX_ROWS)*(rowBytes/256)*IEXL3_KV_VECTOR_BYTES(bits);
    }
    u64 bytes() const { return bytes(context); }
    u64 bound(u32 count) const {
        return alignUp(bytes(count),16384)+(context>2048 ? alignUp(indexBytes(count),16384) : 0);
    }
    u64 allLayers(bool draft) const { return (full+u32(draft))*bytes(); }
};
}
#endif
