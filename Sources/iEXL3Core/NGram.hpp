#pragma once
#include "Math.hpp"

namespace iexl3::ng4 {

inline constexpr char Magic[]="RILLNG41";
constexpr size_t Meta=4376, Rows=160003584, Header=8+Meta;
constexpr size_t SourceMeta=21248, SourceHeader=SourceMeta+Meta;
constexpr size_t Input=130, Output=66;
constexpr size_t FileBytes=Header+Output*Rows;
static_assert(FileBytes==10560240928ull);

constexpr uint16_t Cuts[]={208,278,329,372,410,445,478,511,544,577,612,650,693,744,814};
constexpr float Values[]={-2.33126783f,-1.76763904f,-1.38407278f,-1.07425725f,
    -0.804501235f,-0.559935153f,-0.331540048f,-0.109475277f,0.112590335f,0.33465904f,
    0.563050151f,0.807626367f,1.07740974f,1.38713813f,1.7707479f,2.33396554f};

inline const std::array<uint8_t,65536> &lookup() {
    static const auto table=[] {
        std::array<uint8_t,65536> codes{};
        for(u32 i=0;i<65536;i++) {
            const u32 word=i*0x83dcd12du;
            const u32 sum=(word&255)+((word>>8)&255)+((word>>16)&255)+(word>>24);
            codes[i]=uint8_t(std::upper_bound(std::begin(Cuts),std::end(Cuts),sum)-std::begin(Cuts));
        }
        return codes;
    }();
    return table;
}

inline void pack(const uint8_t *src,uint8_t *dst,size_t rows) {
    const auto &code=lookup();
    for(size_t row=0;row<rows;row++,src+=Input,dst+=Output) {
        dst[0]=src[0];dst[1]=src[1];
        u32 prev=src[Input-1];
        for(u32 j=2;j<Input;j+=2) {
            const u32 a=src[j], b=src[j+1];
            dst[1+j/2]=code[(prev<<8)|a] | (code[(a<<8)|b]<<4);
            prev=b;
        }
    }
}

inline void expand(const uint8_t *src,float *target) {
    f16 value;
    std::memcpy(&value,src,sizeof(value));
    const float scale=value;
    require(std::isfinite(scale),"Invalid NG4 row scale");
    for(u32 i=0;i<64;i++){
        uint8_t pair=src[2+i];
        target[2*i]=scale*Values[pair&15];
        target[2*i+1]=scale*Values[pair>>4];
    }
}
}
