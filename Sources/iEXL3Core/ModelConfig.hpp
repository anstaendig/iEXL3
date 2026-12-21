#pragma once
#include "Math.hpp"
#include <string_view>

namespace iexl3 {

struct ModelConfig {
    u32 hidden=Hidden, layers=Layers, experts=Experts, ff=FF, vocab=Vocab;
    u32 interval=4, maxPositions=1048576;
    u32 active=Active;
    bool hasMtp=true;
    static constexpr u32 streams=Streams, eos=EOT, pleWidth=16*Head;
    u32 attentionHeads=16, kvHeads=2, linearKeys=16, linearValues=32;
    static constexpr u32 headDim=256, linearDim=128;
    constexpr u32 kvWidth() const { return kvHeads*headDim; }
    constexpr u32 queryWidth() const { return attentionHeads*headDim; }
    constexpr u32 valueWidth() const { return linearValues*linearDim; }
    constexpr u32 qkvWidth() const { return 2*valueWidth(); }
    static constexpr u32 indexBudget=2048, indexRatio=4, indexDim=128;
    static constexpr ModelConfig qwen4_35b() { return {}; }
    static ModelConfig parse(std::string_view json);
    constexpr u32 hc() const { return hidden*streams; }
    constexpr bool attention(u32 i) const { return (i+1)%interval==0; }
    constexpr u32 fullLayers() const { return layers/interval; }
    constexpr bool legacy() const {
        return hidden==Hidden && layers==Layers && experts==Experts && ff==FF && vocab==Vocab && interval==4 &&
               kvHeads==2 && linearKeys==16 && active==Active;
    }
    constexpr u32 payload(u32 rate) const {
        return expertPayload(rate,hidden,ff);
    }
    constexpr u32 requiredSlots(u32 batch) const { return std::min(batch*active,experts); }

    constexpr u64 extraRowBytes() const {
        return 128ull*(std::max(hidden,Hidden)-Hidden)
             + 32ull*(std::max(queryWidth(),4096u)-4096)
             + 16ull*(std::max(valueWidth(),4096u)-4096);
    }
    void validate() const {
        require(hidden>=1024 && hidden<=4096 && hidden%256==0,"hidden_size must be 1024...4096 in 256-channel token blocks");
        require(layers>=2 && layers<=128,"num_hidden_layers must be 2...128");
        require(interval && interval<=layers,"Invalid full_attention_interval");
        require(experts==128 || experts==256,"num_experts must be 128 or 256");
        require(active>=1 && active<=Active,"num_experts_per_tok must be 1...8");
        require(kvHeads>=1 && kvHeads<=4 && attentionHeads==8*kvHeads,
                "Expected 1...4 num_key_value_heads with eight query heads per KV head");
        require(linearKeys>=4 && linearKeys<=32 && linearKeys%2==0 && linearValues==2*linearKeys,
                "Expected 4...32 even linear_num_key_heads and twice as many value heads");
        require(ff>=128 && ff%128==0 && ff<=hidden/2,"moe_intermediate_size must be a multiple of 128 up to hidden_size/2");
        require(vocab>=Vocab && vocab<=524288 && vocab%128==0,"Invalid vocab_size for Qwen4 tokens or rotated head");
        require(maxPositions>=128,"Invalid max_position_embeddings");
    }
};
}
