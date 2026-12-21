#pragma once
#include "Metal.hpp"

namespace iexl3 {
inline void scoreGroups(GPU &gpu,Buffer q,Buffer keys,Buffer scores,const Run &p) {
    const u32 count=(p.position+p.batch)/4;
    if(p.batch<=4)
        gpu.launch("qsa_score_14",grid((count+3)/4,p.batch),32,q,keys,scores,p);
    else if(count<=2048)
        gpu.launch("qsa_score_44",grid((count+3)/4,(p.batch+3)/4),32,q,keys,scores,p);
    else
        gpu.launch("qsa_score_48",grid((count+7)/8,(p.batch+3)/4),32,q,keys,scores,p);
}

inline void selectGroups(GPU &gpu,Buffer scores,Buffer selected,const Run &p) {
    const auto count=(p.position+p.batch)/4;

    const u32 threads=count<=4096 ? 256 : 512;
    const auto name=count<=1024 ? "qsa_rank_256_4" : count<=2048 ? "qsa_rank_256_8" :
                    count<=4096 ? "qsa_rank_256_16" : count<=8192 ? "qsa_rank_512_16" : "qsa_rank_512_32";
    const auto pipeline=gpu.kernel(name);
    if(pipeline.maxTotalThreadsPerThreadgroup>=threads)
        gpu.launch(pipeline,grid(p.batch),threads,scores,selected,p);
    else
        gpu.launch("qsa_select",grid(p.batch),32,scores,selected,p);
}

inline void attend(GPU &gpu,Buffer q,Buffer kv,Buffer selected,Buffer partial,const Run &p,u32 bits=16) {

    const bool paired=p.batch<=4 && p.position+p.batch>=512;
    const u32 heads=p.batch>=128 ? 4 : paired ? 2 : 1;
    if(heads==4 && bits==16 && p.splits==1 && gpu.a20Pro && gpu.config.legacy()) {
        if(auto prompt=gpu.optionalKernel("qsa_prompt",32))
            return gpu.launch(prompt,grid(gpu.config.attentionHeads/heads,p.batch),32,q,kv,selected,partial,p);
    }
    const auto name=bits==4 ? (heads==4 ? "qsa_attention_4_k4" : heads==2 ? "qsa_attention_2_k4" : "qsa_attention_1_k4") :
                    bits==8 ? (heads==4 ? "qsa_attention_4_k8" : heads==2 ? "qsa_attention_2_k8" : "qsa_attention_1_k8") :
                              (heads==4 ? "qsa_attention_4" : heads==2 ? "qsa_attention_2" : "qsa_attention_1");
    gpu.launch(name,grid(gpu.config.attentionHeads/heads,p.batch,p.splits),32,q,kv,selected,partial,p);
}
}
