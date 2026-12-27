#include "include/iEXL3.h"
#include "Constraint.hpp"
#include "Engine.hpp"
#include "Pager.hpp"
#include "Planning.hpp"
#include "ShardHeader.hpp"
#include "Vision.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace iexl3 {
static NSMutableDictionary *configFixture(unsigned hidden = 2048, unsigned layers = 40, unsigned experts = 256) {
    NSMutableArray *layerTypes = [NSMutableArray arrayWithCapacity:layers];
    for (unsigned i = 0; i < layers; i++)
        [layerTypes addObject:((i + 1) % 4 == 0) ? @"full_attention" : @"linear_attention"];
    NSMutableDictionary *textConfig = [[NSMutableDictionary alloc] initWithDictionary:@{
        @"attention_bias": @NO, @"attention_dropout": @(0.0), @"bos_token_id": @(248044),
        @"dtype": @"bfloat16", @"eos_token_id": @(248044), @"full_attention_interval": @(4),
        @"hc_count": @(4), @"hc_lowrank": @(256), @"head_dim": @(256), @"heads_per_ngram": @(8),
        @"hidden_act": @"silu", @"hidden_size": @(hidden), @"indexer_budget": @(2048),
        @"indexer_compress_ratio": @(4), @"indexer_head_dim": @(128), @"indexer_kv_heads": @(1),
        @"indexer_n_heads": @(4), @"initializer_range": @(0.02), @"layer_types": layerTypes,
        @"linear_conv_kernel_dim": @(4), @"linear_key_head_dim": @(128),
        @"linear_num_key_heads": @(16), @"linear_num_value_heads": @(32),
        @"linear_value_head_dim": @(128), @"make_ngram_vocab_size_divisible_by": @(512),
        @"mamba_ssm_dtype": @"float32", @"max_position_embeddings": @(1048576),
        @"model_type": @"qwen4_moe_text", @"moe_intermediate_size": @(512),
        @"mtp": @{@"hybrid": @YES, @"layer_types": @[@"full_attention"],
                 @"mtp_use_hidden_state_from_layer": [NSNull null],
                 @"num_hidden_layers": @(1), @"rope_theta": @(10000000)},
        @"mtp_num_hidden_layers": @(1), @"mtp_use_dedicated_embeddings": @NO,
        @"ngram_size": @(3), @"ngram_vocab_size_base": @(10000000),
        @"num_attention_heads": @(16), @"num_experts": @(experts), @"num_experts_per_tok": @(8),
        @"num_hidden_layers": @(layers), @"num_key_value_heads": @(2),
        @"output_gate_type": @"sigmoid", @"output_router_logits": @NO,
        @"pad_token_id": [NSNull null], @"partial_rotary_factor": @(0.25),
        @"ple_conv_kernel_size": @(4), @"ple_embed_dim": @(2048), @"ple_layer_ids": @[@(2)],
        @"rms_norm_eps": @(1e-6),
        @"rope_parameters": @{@"mrope_interleaved": @YES, @"mrope_section": @[@(11), @(11), @(10)],
                              @"partial_rotary_factor": @(0.25), @"rope_theta": @(10000000),
                              @"rope_type": @"default"},
        @"router_aux_loss_coef": @(0.001), @"shared_expert_intermediate_size": @(512),
        @"split_ngram_parts": @(128), @"tie_word_embeddings": @NO, @"use_cache": @YES,
        @"vocab_size": @(248320),
    }];
    NSMutableDictionary *quantizationConfig = [[NSMutableDictionary alloc] initWithDictionary:@{
        @"quant_method": @"exl3", @"version": @"1.6.9", @"bits": @(2.65), @"head_bits": @(4),
        @"calibration": @{@"rows": @(384), @"cols": @(4096)}, @"out_scales": @"auto",
        @"codebook": @"mul1", @"vision_bits": @(6), @"mtp_bits": @(2),
    }];
    return [[NSMutableDictionary alloc] initWithDictionary:@{
        @"model_type": @"qwen4_moe", @"text_config": textConfig,
        @"quantization_config": quantizationConfig,
    }];
}

static bool rejects(auto action) {
    try { action(); }
    catch (const std::runtime_error &) { return true; }
    return false;
}

static ModelConfig parseFixture(NSDictionary *root) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:root options:0 error:nil];
    return ModelConfig::parse({static_cast<const char *>(data.bytes), data.length});
}

static void checkConfig() {
    const auto ref = parseFixture(configFixture());
    require(ref.legacy() && ref.hc() == Hc && ref.fullLayers() == 10 && ref.eos == EOT &&
            ref.active == Active && ref.pleWidth == Hidden && ref.maxPositions == 1048576,
            "Reference configuration differs from Qwen4-35B-A3B");
    constexpr u32 strides[] = {0, 0, 0, 0, 801804, 998412, 1195020, 1391628,
                               1588236, 1784844, 1981452, 2178060, 2374668};
    for (u32 rate = 4; rate <= 12; rate++)
        require(ref.payload(rate) == strides[rate], "Changed expert stride");

    auto root = configFixture();
    NSMutableDictionary *flat = [root[@"text_config"] mutableCopy];
    flat[@"quantization_config"] = root[@"quantization_config"];
    require(parseFixture(flat).legacy(), "Flat text configuration");

    NSDictionary *bad = @{
        @"hidden_size": @1152, @"moe_intermediate_size": @127, @"num_hidden_layers": @129,
        @"num_experts": @257, @"num_experts_per_tok": @9, @"num_attention_heads": @15,
        @"num_key_value_heads": @0, @"linear_num_value_heads": @31, @"head_dim": @128,
        @"linear_key_head_dim": @64, @"linear_conv_kernel_dim": @0, @"hc_count": @YES,
        @"ple_layer_ids": @[@1], @"layer_types": @[], @"full_attention_interval": @0,
        @"indexer_budget": @1024, @"eos_token_id": @0, @"vocab_size": @248320.5,
        @"indexer_compress_ratio": [NSNull null], @"rope_parameters": @[],
        @"max_position_embeddings": @4294967296
    };
    for (NSString *key in bad) {
        auto invalid = configFixture();
        NSMutableDictionary *text = invalid[@"text_config"];
        text[key] = bad[key];
        require(rejects([&] { (void)parseFixture(invalid); }), "Accepted invalid config field");
    }
    for (NSDictionary *layout in @[@{@"mrope_interleaved": @NO}, @{@"mrope_interleaved": @(1)},
                                   @{@"mrope_section": @[@(12), @(10), @(10)]}, @{@"mrope_section": @[@"11", @(11), @(10)]}]) {
        auto variant = configFixture();
        NSMutableDictionary *text = variant[@"text_config"];
        NSMutableDictionary *rope = [text[@"rope_parameters"] mutableCopy];
        [rope addEntriesFromDictionary:layout];
        text[@"rope_parameters"] = rope;
        require(rejects([&] { (void)parseFixture(variant); }), "Accepted a rotary layout the shaders do not implement");
    }
}

static void checkPlanningAndSlots() {
    for(u32 limit:{4096u,4993u,8192u,8400u,16384u,65536u,262144u})for(u32 flags:{0u,u32(IEXL3_KV4),u32(IEXL3_KV8)}) {
        IEXL3Options opts{};
        opts.context=limit;
        opts.flags=flags;
        const KVLayout layout(opts,1024);
        u32 previous=0;
        for(u32 rows=0;rows<=limit;rows++) {
            const u32 chosen=KVLayout::growth(rows,limit);
            require(chosen>=std::max(rows,512u) && chosen>=previous && chosen<=limit &&
                    chosen-rows<8192 && KVLayout::growth(chosen,limit)==chosen,
                    "Incorrect KV growth step");
            if(chosen==previous)continue;
            const auto occupied=layout.bound(chosen);
            const auto entry=flags ? IEXL3_KV_VECTOR_BYTES(layout.bits)*8u : 2048u;
            const u64 actual=flags ? 1664ull*2048+(chosen-128)*entry : u64(chosen)*entry;
            require(actual==layout.bytes(chosen) && actual+KVLayout::indexBytes(chosen)<=occupied &&
                    occupied%16384==0 && occupied<=layout.bound(limit) &&
                    (!previous || occupied>=layout.bound(previous)),
                    "Incorrect KV growth allocation");
            previous=chosen;
        }
        require(previous==limit && layout.allLayers(true)==11*layout.bytes(previous),"Incomplete KV growth");
    }
    static_assert(Work::groupRows(32,39,985,true)==39 && Work::groupRows(32,39,986,true)==32);
    static_assert(Work::groupRows(16,24,0,true)==16 && Work::groupRows(16,23,0,false)==16);
    static_assert(Work::groupRows(4,7,0,true)==4);
    static_assert([] {
        for(u32 left=1;left<=Work::limit;++left) {
            const u32 width=Work::groupWidth(Work::limit,left,true);
            const auto n=Work::groupRows(width,left,0,true);
            if(n!=(left<72 ? left : 64u))return false;
            if(width>64 || width<8 || width%8 || n>=width+8)return false;
            if(Work::groupWidth(Work::limit,left,false)!=(left>=32 ? 32u : left>=16 ? 16u : 8u))return false;
        }
        return true;
    }());
    static_assert([]{
        constexpr auto m=MemoryPlan::MiB;
        MemoryPlan plan{};
        if(plan.cacheBudget(5600*m)!=4096*m || plan.cacheBudget(5600*m,4352*m-1)!=4096*m ||
           plan.cacheBudget(5600*m,4352*m)!=4352*m || plan.cacheBudget(5600*m,UINT64_MAX)!=4608*m ||
           plan.cacheBudget(2100*m,4608*m)!=2100*m)return false;
        plan.options.cache_mib=2048;
        if(plan.cacheBudget(5600*m,4608*m)!=2048*m)return false;
        plan.options.cache_mib=5120;
        return plan.cacheBudget(5600*m,4608*m)==5120*m;
    }());
    static_assert(MemoryPlan::afterLoad(3140, 2600, 1581) == 1559);
    static_assert(MemoryPlan::afterLoad(3140, 2600, 1581, 1383, 9000) == 2600);
    static_assert(MemoryPlan::afterLoad(3140, 2600, 1581, 1383, 3500) == 1919);
    static_assert(MemoryPlan::afterLoad(3140, 2600, 1581, 1383, 1500) == 0);
    static_assert(MemoryPlan::afterLoad(3800, 5900, 2100, 1700, 8192) == 3400);
    static_assert(MemoryPlan::afterLoad(3800, 5900, 2100, 1700, 8192, true) == 5500);
    static_assert(MemoryPlan::afterLoad(3800, 5900, 2100, 1700, 7200, true) == 5100);
    static_assert(MemoryPlan::afterLoad(5900, 3200, 2100, 1700, 8192, true) == 3200);
    static_assert(!MemoryPlan::stageRoutes(512,3072) && !MemoryPlan::stageRoutes(1024,3071) &&
                  MemoryPlan::stageRoutes(1024,3072) && !MemoryPlan::stageRoutes(1024,3199) &&
                  MemoryPlan::stageRoutes(1024,3200) && MemoryPlan::stageRoutes(1024,7296) &&
                  MemoryPlan::stageRoutes(1024,8192) && !MemoryPlan::stageRoutes(1024,9216));
    require(MemoryPlan::workspaceGrowth(127,4096,{})==127ull*(340000+4096) &&
            MemoryPlan::workspaceGrowth(128,4096,{})==128ull*(340000+4096-65536),
            "Prompt scratch savings below the reuse threshold");
    for(bool draft : {false,true}) {
        const auto tight=448*MemoryPlan::MiB+MemoryPlan::frameBytes(576,draft);
        require(MemoryPlan::promptRows(1024,1600,draft,tight)==1600 &&
                MemoryPlan::promptRows(1024,1600,draft,tight-1)==1024,"Single tile plus tail");
        const auto room=448*MemoryPlan::MiB+2*MemoryPlan::frameBytes(1024,draft)+MemoryPlan::frameBytes(580,draft);
        require(MemoryPlan::promptRows(1024,3652,draft,room)==3652 &&
                MemoryPlan::promptRows(1024,3652,draft,room-1)==3072 &&
                MemoryPlan::promptRows(1024,3076,draft,room)==3072 &&
                MemoryPlan::promptRows(1024,3077,draft,room)==3077 &&
                MemoryPlan::promptRows(1024,2048,draft,448*MemoryPlan::MiB)==1024 &&
                MemoryPlan::promptRows(128,8192,draft,1024*MemoryPlan::MiB)==4096,
                "Prompt staging exceeded its byte or tile budget");
    }

    auto options = iexl3_defaults();
    options.flags |= IEXL3_AUTO_MTP;
    auto plan = [&](u32 rate, u64 mib) {
        return MemoryPlan::choose(options, rate, mib * MemoryPlan::MiB);
    };
    require(plan(5, 3900).options.resident_bits == 4 &&
            plan(5, 4200).options.resident_bits == 5 &&
            plan(5, 4600).options.resident_bits == 6, "Adaptive resident precision");
    const auto roomy = plan(5, 7000);
    require(roomy.options.resident_bits == 8 && (roomy.options.flags & IEXL3_MTP) &&
            (roomy.options.flags & IEXL3_VERIFY_PAIR) && roomy.predictionWidth == 4,
            "Automatic prediction omitted rollback");
    options.resident_bits = 16;
    require(rejects([&] { (void)plan(5, 4500); }), "Explicit precision was silently reduced");

    SlotMap wide(8, 32);
    for (u32 key = 0; key < 24; key++) {
        const u32 uses = key == 0 ? 2 : 1;
        wide.release(wide.reserve(key), uses, float(uses) * 0.125f);
    }
    require(wide.resident(0) && !wide.resident(1) && wide.resident(23),
            "Reused expert was lost to scan");

    for(bool reuse : {false,true}) {
        for(u32 batch : {15u,16u,191u,192u}) {
            SlotMap map(3,12,4,reuse);
            map.beginLayer(0,2);
            map.release(map.reserve(1),5,4.f);
            map.release(map.reserve(2),2,1.f);
            map.beginLayer(1,2);
            map.release(map.reserve(4),1,0.f);
            map.beginLayer(0,batch);
            map.release(map.reserve(3),4,2.f);
            bool retain=reuse && batch>=16 && batch<192;
            require(map.resident(4)==retain && map.resident(2)!=retain,"Prompt eviction order");
            map.beginLayer(1,batch);
            map.beginLayer(0,1);
            map.release(map.reserve(0),1,1.f);
            require(!map.resident(4),"Prompt eviction policy leaked into decode");
        }
    }

    for(bool same : {false,true}) {
        SlotMap map(4,8,4,true);
        map.beginLayer(0,32);
        require(SlotMap::missing(map.detach(1)),"Unexpected initial hit");
        map.release(map.reserve(1),4,2.f);
        map.beginLayer(1,32);
        map.release(map.reserve(4),1,0.f);
        map.beginLayer(0,1);
        map.release(map.reserve(0),1,0.f);
        map.beginLayer(1,1);
        map.release(map.reserve(5),1,0.f);
        map.beginLayer(0,32);
        map.release(map.detach(same ? 1 : 0),4,2.f);
        map.beginLayer(1,32);
        map.release(map.reserve(6),32,24.f);
        map.release(map.reserve(7),32,24.f);
        require(map.resident(6)!=same,"Repeated prompt eviction hint");
    }

    SlotMap weighted(4, 32);
    weighted.beginLayer(0, 1);
    weighted.release(weighted.reserve(0), 1, 0.40f);
    weighted.release(weighted.reserve(1), 1, 0.03f);
    weighted.release(weighted.reserve(2), 1, 0.20f);
    weighted.release(weighted.reserve(3), 1, 0.10f);
    weighted.release(weighted.reserve(4), 1, 0.15f);
    require(!weighted.resident(1) && weighted.resident(0),
            "Router weight did not prioritize higher-weight expert");
}

static void checkWorkspace(GPU &gpu) {
    Workspace w;
    w.allocate(gpu,128,4096,false);
    require(w.qkv==w.expert && w.heads==w.normalized && w.keys==w.normalized &&
            w.values==w.mixed && w.z==w.mixed && w.partial==w.mixed &&
            w.qkv!=w.z && w.keys!=w.values && w.heads!=w.partial,"Prompt scratch lifetimes");
    const size_t row=size_t(gpu.config.vocab)*sizeof(float);
    require(w.logits.length>=row && w.logits.length<2*row,"Final logit allocation");
    w.shrinkToDecode(gpu,4096);
    require(w.qkv!=w.expert && w.keys!=w.heads && w.mixed!=w.partial &&
            w.logits.length>=IEXL3_MAX_BLOCK*row,"Decode and verification scratch");
    w.allocate(gpu,128,4096,true);
    require(w.logits.length>=16*row,"Full logit allocation");
}

static void checkVision(GPU &gpu) {
    std::vector<uint16_t> data(8 * Hidden, 0x3f80);
    std::fill_n(data.data() + 7 * Hidden, Hidden, 0x4000);
    IEXL3VisionSpan span{data.data(), data.size(), 1, 2, 4, 4, IEXL3_VISION_BF16};
    u32 ids[] = {248053, 248056, 248056, 248056, 248056, 248056, 248056, 248056, 248056, 248054};
    VisionPlan plan(gpu, {}, 3, ids, 10, &span, 1);
    auto *xyz = reinterpret_cast<Position3 *>(static_cast<RotaryState *>(plan.positions.contents) + 1);
    require(xyz[4] == Position3{4, 4, 4} && xyz[7] == Position3{4, 5, 5} &&
            xyz[8] == Position3{5, 4, 4} && xyz[12] == Position3{6, 6, 6} &&
            plan.after.at(13) == Position3{7, 7, 7}, "Vision grid or text delta");
    std::array<float, Hc> result{};
    plan.inject(3, result.data());
    require(result.front() == 0, "Overrode delimiter");
    plan.inject(11, result.data());
    require(std::all_of(result.begin(), result.end(), [](float x) { return x == 2; }),
            "Visual residual streams");
    span.format = IEXL3_VISION_FP16;
    plan.inject(4, result.data());
    require(result.back() == 1.875f, "FP16 visual row");
    ids[3] = 42;
    require(rejects([&] { VisionPlan invalid(gpu, {}, 3, ids, 10, &span, 1); }), "Accepted malformed pad sequence");
}

struct TestConstraint {
    u32 step = 0;
    u32 history[4]{};
    IEXL3Constraint hook() {
        return {this, [](void *user, u64 *bits, u32 vocab) {
            require(vocab == Vocab, "Wrong mask width");
            auto &s = *static_cast<TestConstraint *>(user);
            const u32 offset = s.step ? 1 + s.history[s.step - 1] % 5 : 0;
            bits[1 + s.step] = u64(3) << offset;
            return 0;
        }, [](void *user, u32 token) {
            auto &s = *static_cast<TestConstraint *>(user);
            require(s.step < 4, "Speculative constraint advance");
            s.history[s.step++] = token;
        }};
    }
};

static void checkConstraint() {
    std::vector<float> rows(4 * Vocab);
    for (u32 i = 0; i < rows.size(); ++i) rows[i] = float(i % 19) * .01f;
    rows[0] = 1000;
    for (float t : {0.f, .85f}) {
        std::vector<u64> allowed(Vocab / 64);
        constexpr u32 ids[] = {2, 63, 64, 127, 9001, Vocab - 1};
        float compact[6];
        for (u32 i = 0; i < 6; ++i) {
            allowed[ids[i] / 64] |= u64(1) << (ids[i] % 64);
            compact[i] = rows[ids[i]];
        }
        u64 a = 17, b = a;
        const auto dense = sample(compact, 6, t, .80f, 4, a);
        const auto sparse = sample<true>(rows.data(), Vocab, t, .80f, 4, b, nullptr, allowed.data());
        require(sparse == ids[dense] && a == b, "Constraint changed tie, top-k or nucleus order");

        TestConstraint serial, block;
        auto ha = serial.hook(), hb = block.hook();
        u64 x = 123, y = x;
        u32 guess[4] = {42}, out[4]{};
        for (u32 i = 0; i < 3; ++i) {
            const auto tok = targetSample(rows.data() + i * Vocab, t, .95f, 20, x, &ha);
            require(tok / 64 == i + 1, "Masked top-k admitted forbidden token");
            guess[i + 1] = (i + 1 == 3) ? 0 : tok;
        }
        IEXL3Stats stats{};
        const auto n = verifySamples(guess, 4, rows.data(), t, .95f, 20, y, out, stats, &hb);
        require(n == 3 && x == y && block.step == 3 && stats.accepted_pairs == 2,
                "Constraint rollback or RNG mismatch");
        require(std::equal(out, out + n, serial.history) && std::equal(out, out + n, block.history),
                "Constraint serial/block mismatch");

        std::vector<u64> bits(Vocab / 64, 0);
        require(rejects([&] { sample<true>(rows.data(), Vocab, t, .95f, 20, y, nullptr, bits.data()); }),
                "Empty mask must fail");
        bits[EOT / 64] = u64(1) << (EOT % 64);
        require(sample<true>(rows.data(), Vocab, t, .95f, 20, y, nullptr, bits.data()) == EOT,
                "Singleton mask lost stop token");
    }

    std::vector<float> penRows(4 * Vocab, 0.f);
    for (u32 r = 0; r < 4; ++r) {
        penRows[r * Vocab + 5] = 3.0f;
        penRows[r * Vocab + 1000] = 2.2f;
        penRows[r * Vocab + 2000] = 1.6f;
    }
    std::vector<u64> seenPos((Vocab + 63) / 64, 0);
    seenPos[5 / 64] |= u64(1) << (5 % 64);
    u64 seedPos = 99;
    require(sample(penRows.data(), Vocab, 0.f, .8f, 20, seedPos, nullptr, nullptr, 1.5f, seenPos.data()) == 1000,
            "Positive presence penalty failed to suppress seen token");
    std::vector<u64> seenNeg((Vocab + 63) / 64, 0);
    seenNeg[2000 / 64] |= u64(1) << (2000 % 64);
    u64 seedNeg = 99;
    require(sample(penRows.data(), Vocab, 0.f, .8f, 20, seedNeg, nullptr, nullptr, -2.0f, seenNeg.data()) == 2000,
            "Negative presence penalty failed to boost seen token");

    for (float t : {0.f, .7f}) {
        std::vector<u64> serialSeen((Vocab + 63) / 64, 0), blockSeen((Vocab + 63) / 64, 0);
        u64 sx = 321, bx = sx;
        u32 guess[4] = {42}, serialOut[4]{}, blockOut[4]{};
        for (u32 i = 0; i < 3; ++i) {
            const auto tok = targetSample(penRows.data() + i * Vocab, t, .8f, 20, sx, nullptr, Vocab, 1.5f, serialSeen.data());
            serialOut[i] = tok;
            guess[i + 1] = (i == 2) ? 0 : tok;
        }
        IEXL3Stats st{};
        struct Records { const float *rows; const u32 *ids; u32 count; u64 seed; };
        Records saved{penRows.data(), serialOut, 0, 0};
        TargetObserver observer{[](void *ctx, const float *row, u32 width, u32 token, u64 seed) {
            auto &trace = *static_cast<Records *>(ctx);
            require(trace.count < 3 && width == Vocab && row == trace.rows + trace.count * Vocab &&
                    token == trace.ids[trace.count], "Scored a rejected or incorrect row");
            ++trace.count;
            trace.seed = seed;
        }, &saved};
        const auto n = verifySamples(guess, 4, penRows.data(), t, .8f, 20, bx, blockOut, st, observer, Vocab,
                                     1.5f, blockSeen.data());
        require(saved.count == n && saved.seed == sx, "Incomplete scored verification");
        require(n == 3 && sx == bx && st.accepted_pairs == 2, "Presence penalty MTP parity or RNG mismatch");
        require(std::equal(blockOut, blockOut + n, serialOut) && serialSeen == blockSeen,
                "Presence penalty serial/block token or seen-set mismatch");
    }
}

static void checkSlotShrink() {
    SlotMap map(8,8,4);
    std::array<u32,8> slots{};
    for(u32 k=0;k<8;++k)slots[k]=map.reserve(k);
    const std::array<u32,8> moved{8,2,8,0,8,3,1,8};
    std::vector<u32> physical(8,8);
    for(u32 k=0;k<8;++k)physical[slots[k]]=moved[k];
    for(u32 i=0;i<8;++i)map.release(i,false);
    map.shrink(physical,4);
    for(u32 k=0;k<8;++k)
        require(moved[k]<4 ? map.resident(k)&&map.lookup(k)==moved[k] : !map.resident(k),
                "Shrink kept, dropped or remapped the wrong expert");
    require(rejects([&]{map.shrink(std::vector<u32>(4,0),4);}),"Shrink accepted an invalid target size");
    map.grow(6);
    for(u32 k=0;k<8;++k)
        require(map.resident(k)==(moved[k]<4),"Growth after a shrink lost an expert");
    std::array<bool,6> used{};
    for(u32 k=0;k<8;++k)if(moved[k]<4)used[moved[k]]=true;
    for(u32 k : {0u,2u}) {
        const u32 slot=map.reserve(k);
        require(slot<6 && !used[slot],"Growth after a shrink reused an occupied slot");
        used[slot]=true;
        map.release(slot,false);
    }
}

static void checkShardHeader() {
    ShardHeader header("{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[248320,2048],\"data_offsets\":[0,1017118720]},\"model.norm.weight\":{\"dtype\":\"F32\",\"shape\":[2048],\"data_offsets\":[1017118720,1017126912]}}");
    require(header.scan(1017126912),"Shard header scan failed");
    require(header.tensors.size()==2,"Shard header tensor count mismatch");
    require(header.tensors[0].name=="model.embed_tokens.weight"&&header.tensors[0].type=="BF16"&&
            header.tensors[0].rank==2&&header.tensors[0].dims[0]==248320&&
            header.tensors[0].first==0&&header.tensors[0].limit==1017118720,
            "Shard header entry mismatch");
    require(header.tensors[1].name=="model.norm.weight"&&header.tensors[1].rank==1&&
            header.tensors[1].dims[0]==2048,"Shard header second entry mismatch");
    require(header.experts.empty(),"Shard header reported unexpected experts");
    ShardHeader malformed("{\"x\":{\"dtype\":\"BF16\",\"shape\":[4]}");
    require(!malformed.scan(4),"Malformed shard header accepted");
    ShardHeader metadata("{\"__metadata__\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}");
    require(!metadata.scan(2),"Shard header accepted __metadata__");
}

static void checkShardExperts() {
    const ModelConfig c{};
    const char *ops[]={"down_proj","gate_proj","up_proj"},*parts[]={"suh","svh","mul1","trellis"},*types[]={"F16","F16","I32","I16"};
    std::string text="{";
    u64 at=0;
    for(u32 j=0;j<12;++j) {
        const u32 k=j<4 ? c.ff : c.hidden,n=j<4 ? c.hidden : c.ff,part=j%4;
        std::string shape;
        u64 size=4;
        if(part<2) { shape=std::to_string(part ? n : k); size=2ull*(part ? n : k); }
        if(part==3) { shape=std::to_string(k/16)+","+std::to_string(n/16)+",32"; size=u64(k)*n*4/16; }
        text+=std::string(j ? "," : "")+"\"model.language_model.layers.3.mlp.experts.7."+ops[j/4]+"."+parts[part]+
              "\":{\"dtype\":\""+types[part]+"\",\"shape\":["+shape+"],\"data_offsets\":["+
              std::to_string(at)+","+std::to_string(at+size)+"]}";
        at+=size;
    }
    text+="}";
    ShardHeader header(text);
    require(header.scan(at) && header.experts.size()==1 && header.experts[0].key==3*c.experts+7 &&
            header.experts[0].rate==4 && header.experts[0].first==0 && header.tensors.empty(),
            "Shard header expert group mismatch");
    ShardHeader truncated(text);
    require(!truncated.scan(at-1),"Shard header accepted an expert beyond the file");
    std::string swapped=text;
    swapped.replace(swapped.find("gate_proj"),9,"up_proj__");
    ShardHeader misordered(swapped);
    require(!misordered.scan(at),"Shard header accepted a misordered expert group");
}

static void checkKernels(const char *path) {
    IEXL3Error error{};
    IEXL3KernelChecks checks{};
    if (iexl3_check_kernels(path, &checks, &error)) throw std::runtime_error(error.text);
    GPU gpu(path);
    auto confirm = [](id<MTLLibrary> library, const std::string &name, bool ran) {
        require([library.functionNames containsObject:@(name.c_str())], "Missing shader " + name);
        if (!ran) printf("Skipped %s: this GPU cannot run it\n", name.c_str());
    };
    NSURL *base = [NSURL fileURLWithPath:@(path)];
    id<MTLLibrary> library = [gpu.device newLibraryWithURL:base error:nil];
    confirm(library, "qsa_prompt", checks.prompt_attention);
    confirm(library, "vit_attention72", checks.vision_attention);
    for (auto name : {"gdn_accumulate", "gdn_consolidate"}) confirm(library, name, checks.recurrent_updates);
    for (auto name : {"sieve_page_score", "sieve_top_pages8", "sieve_project2"})
        confirm(library, name, checks.draft_shortlist);
    for (auto name : {"fold64_gate_5", "fold64_down_5"}) confirm(library, name, checks.folded_experts);

    NSURL *tensors = [base.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"IEXL3Tensor.metallib"];
    library = [gpu.device newLibraryWithURL:tensors error:nil];
    if (!library) {
        puts("Skipped tensor kernels: IEXL3Tensor.metallib is absent or needs a newer system");
        return;
    }
    for (u32 bits : {4u, 5u, 6u, 8u, 16u})
        confirm(library, "tensor_gemm" + std::to_string(bits), gpu.tensorKernel(bits) != nil);
    for (u32 bits : {4u, 6u, 16u})
        confirm(library, "tensor_panel" + std::to_string(bits), checks.panel_bits >> bits & 1);
}
}

int main(int argc, char **argv) {
    bool cpuOnly = false;
    const char *library = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--cpu-only") cpuOnly = true;
        else if (!library) library = argv[i];
    }
    if (!cpuOnly && !library) return 2;
    @autoreleasepool {
        try {
            if (!cpuOnly) iexl3::checkKernels(library);
            iexl3::checkConfig();
            iexl3::checkPlanningAndSlots();
            iexl3::checkSlotShrink();
            iexl3::checkShardHeader();
            iexl3::checkShardExperts();
            if (!cpuOnly) {
                iexl3::GPU gpu(library);
                iexl3::checkWorkspace(gpu);
                iexl3::checkVision(gpu);
            }
            iexl3::checkConstraint();
            puts(cpuOnly ? "CoreTests passed (CPU only)" : "CoreTests passed");
        } catch (const std::exception &e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    return 0;
}
