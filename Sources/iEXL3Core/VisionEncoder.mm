#import <Foundation/Foundation.h>
#include "VisionEncoder.hpp"
#include <cmath>
#include <cstring>

namespace iexl3 {
namespace {

struct VitPosParams {
    u32 tokens, dim, mergedW, gridH, gridW, side, isBf16;
};

struct VitNormParams {
    u32 rows, dim;
};

struct VitBiasParams {
    u32 rows, cols, activeCols;
};

struct VitRopeParams {
    u32 tokens, heads, headDim, mergedW;
};

struct VitAttnParams {
    u32 tokens, heads, headDim;
    float scale;
};

static_assert(sizeof(VitPosParams) == 28 && sizeof(VitNormParams) == 8 &&
              sizeof(VitBiasParams) == 12 && sizeof(VitRopeParams) == 16 &&
              sizeof(VitAttnParams) == 16);

struct VisionConfig {
    u32 depth{}, hidden{}, intermediate{}, heads{}, headDim{};
    u32 patchSize{}, mergeSize{}, temporalPatchSize{};
    u32 numPosEmbeds{}, posSide{}, outHidden{}, inChannels{};
};

static NSDictionary *parseJsonDict(NSData *data) {
    require(data != nil, "Missing vision metadata");
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    require([obj isKindOfClass:NSDictionary.class], "Malformed vision JSON");
    return (NSDictionary *)obj;
}

static u64 parseU64(id v) {
    require([v isKindOfClass:NSNumber.class] &&
            CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID() &&
            [v longLongValue] >= 0 &&
            [v doubleValue] == double([v unsignedLongLongValue]),
            "Invalid vision integer field");
    return [v unsignedLongLongValue];
}

static u32 parseU32Field(NSDictionary *dict, NSString *key) {
    id v = dict[key];
    require(v != nil, std::string("Missing vision config field ") + key.UTF8String);
    u64 n = parseU64(v);
    require(n <= UINT32_MAX, std::string("Vision config overflow ") + key.UTF8String);
    return u32(n);
}

static VisionConfig readVisionConfig(const std::string &folder) {
    @autoreleasepool {
        File file(folder + "/config.json");
        require(file.length <= 1024 * 1024, "Oversized config.json");
        std::string json(file.length, '\0');
        file.read(json.data(), 0, json.size());
        NSDictionary *root = parseJsonDict([NSData dataWithBytes:json.data() length:json.size()]);
        NSDictionary *vc = root[@"vision_config"];
        require([vc isKindOfClass:NSDictionary.class], "Missing vision_config in config.json");
        VisionConfig c{};
        c.depth = parseU32Field(vc, @"depth");
        c.hidden = parseU32Field(vc, @"hidden_size");
        c.intermediate = parseU32Field(vc, @"intermediate_size");
        c.heads = parseU32Field(vc, @"num_heads");
        c.patchSize = parseU32Field(vc, @"patch_size");
        c.mergeSize = parseU32Field(vc, @"spatial_merge_size");
        c.temporalPatchSize = parseU32Field(vc, @"temporal_patch_size");
        c.numPosEmbeds = parseU32Field(vc, @"num_position_embeddings");
        c.outHidden = parseU32Field(vc, @"out_hidden_size");
        c.inChannels = vc[@"in_channels"] ? parseU32Field(vc, @"in_channels") : 3u;
        NSDictionary *tc = [root[@"text_config"] isKindOfClass:NSDictionary.class] ? root[@"text_config"] : root;
        require(c.outHidden == parseU32Field(tc, @"hidden_size"), "Vision out_hidden_size must equal the text hidden_size");
        require(c.depth > 0 && c.heads > 0 && c.hidden > 0 && c.hidden % c.heads == 0,
                "Invalid vision hidden_size or num_heads");
        c.headDim = c.hidden / c.heads;
        c.posSide = u32(std::lround(std::sqrt(double(c.numPosEmbeds))));
        require(c.patchSize == 16 && c.mergeSize == 2 && c.temporalPatchSize == 2 && c.inChannels == 3,
                "Unsupported vision patch or merge geometry");
        require(c.headDim <= 128 && c.headDim % 4 == 0, "Unsupported vision head_dim");
        require(c.posSide > 0 && c.posSide * c.posSide == c.numPosEmbeds,
                "Invalid num_position_embeddings");
        require(c.hidden % 32 == 0 && c.outHidden % 32 == 0, "Unaligned vision dimensions");
        require(c.depth <= 512 && c.hidden <= 16384 && c.intermediate <= 524288 && c.outHidden <= 16384 &&
                c.numPosEmbeds <= 67108864 && u64(c.numPosEmbeds)*c.hidden <= UINT32_MAX,
                "Vision dimensions exceed supported bounds");
        return c;
    }
}

class VisionIndex {
    std::vector<std::unique_ptr<File>> files;
    std::unordered_map<std::string, Tensor> tensors;

public:
    explicit VisionIndex(const std::string &folder) {
        @autoreleasepool {
            NSString *dir = [NSString stringWithUTF8String:folder.c_str()];
            NSArray *items = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil];
            require(items != nil, "Cannot list checkpoint directory");
            NSArray *ordered = [items sortedArrayUsingSelector:@selector(compare:)];
            u32 scanned = 0;
            for (NSString *item in ordered) {
                if (!([item hasPrefix:@"model-"] && [item hasSuffix:@".safetensors"])) continue;
                require(scanned < 12, "Unexpected number of shards");
                ++scanned;
                auto file = std::make_unique<File>(folder + "/" + item.UTF8String);
                u64 header = 0;
                file->read(&header, 0, 8);
                require(header > 1 && header <= (32ull << 20) && header <= file->length - 8,
                        "Invalid safetensors header length");
                const u64 base = header + 8;
                NSMutableData *data = [NSMutableData dataWithLength:header];
                file->read(data.mutableBytes, 8, header);
                NSDictionary *meta = parseJsonDict(data);
                bool used = false;
                for (NSString *name in meta) {
                    if (![name hasPrefix:@"model.visual."]) continue;
                    NSDictionary *desc = meta[name];
                    require([desc isKindOfClass:NSDictionary.class] && name.length < 256,
                            "Invalid vision tensor record");
                    NSArray *span = desc[@"data_offsets"];
                    NSArray *shape = desc[@"shape"];
                    NSString *dtype = desc[@"dtype"];
                    require([span isKindOfClass:NSArray.class] && span.count == 2 &&
                            [shape isKindOfClass:NSArray.class] && shape.count <= 5 &&
                            [dtype isKindOfClass:NSString.class],
                            "Invalid vision tensor descriptor");
                    u64 a = parseU64(span[0]), b = parseU64(span[1]);
                    require(a <= b && b <= file->length - base, "Vision tensor outside shard");
                    Tensor t;
                    t.file = file.get();
                    t.offset = base + a;
                    t.bytes = b - a;
                    t.type = dtype.UTF8String;
                    u64 size = (t.type == "F16" || t.type == "BF16" || t.type == "I16") ? 2 :
                               (t.type == "I64") ? 8 :
                               (t.type == "I32" || t.type == "F32") ? 4 : 0;
                    require(size != 0, "Unsupported vision tensor dtype " + t.type);
                    for (id dim in shape) {
                        u64 x = parseU64(dim);
                        require(x <= (1ull << 30) && (!x || size <= file->length / x),
                                "Oversized vision tensor");
                        t.dims.push_back(u32(x));
                        size *= x;
                    }
                    require(size == t.bytes, "Vision tensor length mismatch");
                    require(tensors.size() < 150000, "Too many tensor entries");
                    require(tensors.emplace(name.UTF8String, std::move(t)).second,
                            "Duplicate vision tensor");
                    used = true;
                }
                if (used) files.push_back(std::move(file));
            }
            require(!tensors.empty(), "Checkpoint does not contain model.visual weights");
        }
    }

    const Tensor &get(const std::string &key) const {
        auto it = tensors.find(key);
        require(it != tensors.end(), "Missing vision tensor " + key);
        return it->second;
    }

    const Tensor &get(const std::string &key, const std::vector<u32> &shape) const {
        const auto &t = get(key);
        require(t.dims == shape, "Wrong shape for vision tensor " + key);
        return t;
    }

    Projection linear(const std::string &key) const {
        Projection p{};
        if (tensors.contains(key + ".trellis")) {
            const auto &w = get(key + ".trellis");
            const auto &suh = get(key + ".suh");
            const auto &svh = get(key + ".svh");
            const auto &mul1 = get(key + ".mul1");
            require(suh.type == "F16" && suh.dims.size() == 1 &&
                    svh.type == "F16" && svh.dims.size() == 1 &&
                    mul1.type == "I32",
                    "Invalid vision EXL3 factors " + key);
            p.k = suh.dims[0];
            p.n = svh.dims[0];
            require(p.k % 128 == 0 && p.n % 128 == 0 &&
                    w.type == "I16" && w.dims.size() == 3 &&
                    w.dims[0] == p.k / 16 && w.dims[1] == p.n / 16 &&
                    w.dims[2] >= 16 && w.dims[2] <= 128 && w.dims[2] % 8 == 0,
                    "Invalid vision trellis " + key);
            p.weight = w;
            p.left = suh;
            p.right = svh;
            p.halfBits = w.dims[2] / 8;
        } else {
            const auto &w = get(key + ".weight");
            require((w.type == "F16" || w.type == "BF16") && w.dims.size() == 2,
                    "Invalid vision dense weight " + key);
            p.n = w.dims[0];
            p.k = w.dims[1];
            p.weight = w;
            p.halfBits = 0;
        }
        require(p.k % 32 == 0 && p.n % 32 == 0, "Unaligned vision projection " + key);
        return p;
    }
};

struct VisionRunner {
    GPU &gpu;
    const VisionIndex &index;
    Pipeline mm = nil;
    Pipeline tensorMM = nil, panelMM = nil;
    struct Stage {
        Buffer raw = nil, left = nil, right = nil, bias = nil;
        Command command = nil;
    };
    Stage stages[4];
    u32 depth = 1, cursor = 0;
    Buffer tmp = nil;
    Buffer fp16w = nil;
    static constexpr u32 Band = 512;

    VisionRunner(GPU &g, const VisionIndex &idx, u32 tokens) : gpu(g), index(idx) {
        mm = gpu.kernel("gemm16");
        tensorMM = gpu.tensorKernel(16);
        if (tensorMM && gpu.config.legacy() && tokens > 32) panelMM = gpu.tensorKernel(16, true);
    }

    ~VisionRunner() {
        for (auto &stage : stages) [stage.command waitUntilCompleted];
    }

    void wait(Stage &stage) {
        if (stage.command) {
            gpu.wait(stage.command);
            stage.command = nil;
        }
    }

    void drain() {
        for (auto &stage : stages) wait(stage);
    }

    void serialize() {
        drain();
        depth = 1;
        cursor = 0;
        for (u32 i = 1; i < std::size(stages); ++i) stages[i] = {};
    }

    Stage &acquire() {
        auto &stage = stages[cursor];
        wait(stage);
        return stage;
    }

    void submit() {
        if (depth == 1) gpu.sync();
        else {
            stages[cursor].command = gpu.commit();
            cursor = (cursor + 1) % depth;
        }
    }

    void ensure(__strong Buffer &b, size_t bytes, const char *label) {
        if (!b || b.length < bytes) b = gpu.buffer(bytes, label);
    }

    void loadFloats(const std::string &key, u32 count, __strong Buffer &dst, const char *label) {
        const auto &t = index.get(key, {count});
        ensure(dst, size_t(count) * 4, label);
        t.floats(static_cast<float *>(dst.contents), count);
    }

    void dispatchGemm(Buffer w, Binding x, Binding y, u32 k, u32 rowsBand, u32 fullN, u32 batchRows) {
        const Meta gm{k, rowsBand, 0, fullN, batchRows, 16};
        if (tensorMM && batchRows >= 16 && rowsBand % 32 == 0 && k % 32 == 0) {
            const bool panel = panelMM && rowsBand % 64 == 0 && batchRows > 32;
            const u32 span = panel ? 64 : 32;
            gpu.launch(panel ? panelMM : tensorMM, grid(rowsBand / span, (batchRows + span - 1) / span), 128, w, x, y, gm);
            ++gpu.tensorDispatches;
            if (panel) ++gpu.executionStats.panel_dispatches;
        } else {
            gpu.launch(mm, grid(rowsBand / 32, (batchRows + 15) / 16), 128, w, x, y, gm);
        }
    }

    template <class Epilogue>
    void project(const std::string &key, Binding x, Binding y, u32 batchRows,
                 u32 expectedK, u32 maxN, u32 *outN, Epilogue &&epilogue) {
        const Projection p = index.linear(key);
        require(p.k == expectedK, "Unexpected vision projection K for " + key);
        require(p.n <= maxN, "Vision projection N exceeds destination width for " + key);
        if (outN) *outN = p.n;
        if (depth > 1 && (!p.halfBits || p.weight.bytes > (8u << 20))) serialize();
        auto &stage = acquire();
        loadFloats(key + ".bias", p.n, stage.bias, "ViT bias");
        const u32 band = std::min(p.n, Band);
        ensure(fp16w, size_t(band) * p.k * 2, "ViT fp16w");
        if (p.halfBits) {
            auto &raw = stage.raw, &suh = stage.left, &svh = stage.right;
            ensure(raw, p.weight.bytes, "ViT raw");
            ensure(suh, p.left.bytes, "ViT suh");
            ensure(svh, p.right.bytes, "ViT svh");
            ensure(tmp, size_t(band) * p.k * 4, "ViT tmp");
            p.weight.load(raw.contents);
            p.left.load(suh.contents);
            p.right.load(svh.contents);
            gpu.begin();
            for (u32 at = 0; at < p.n; at += band) {
                const u32 rowsBand = std::min(band, p.n - at);
                const Meta um{p.k, p.n, p.halfBits, at, rowsBand, 16};
                gpu.unpack(um, raw, suh, {svh, 0}, tmp, fp16w);
                dispatchGemm(fp16w, x, {y.buffer, y.offset + size_t(at) * 4},
                             p.k, rowsBand, p.n, batchRows);
            }
            epilogue(p.n, stage.bias);
            submit();
        } else {
            for (u32 at = 0; at < p.n; at += band) {
                const u32 rowsBand = std::min(band, p.n - at);
                p.weight.file->read(fp16w.contents,
                                    p.weight.offset + size_t(at) * p.k * 2,
                                    size_t(rowsBand) * p.k * 2);
                gpu.begin();
                if (p.weight.type == "BF16")
                    gpu.launch("bf_to_half", grid(rowsBand * p.k / 32), 32, fp16w);
                dispatchGemm(fp16w, x, {y.buffer, y.offset + size_t(at) * 4},
                             p.k, rowsBand, p.n, batchRows);
                if (at + rowsBand == p.n) epilogue(p.n, stage.bias);
                gpu.sync();
            }
        }
    }

    void layerNorm(const std::string &prefix, Buffer x, Buffer y, u32 rows, u32 dim) {
        auto &stage = acquire();
        loadFloats(prefix + ".weight", dim, stage.raw, "ViT norm weight");
        loadFloats(prefix + ".bias", dim, stage.bias, "ViT norm bias");
        const VitNormParams np{rows, dim};
        gpu.begin();
        gpu.launch("vit_layernorm", grid(rows), 256, x, stage.raw, stage.bias, y, np);
        submit();
    }
};

}

void encodeImage(GPU &gpu, const std::string &folder,
                 const float *rgb, u32 width, u32 height,
                 uint16_t *output, size_t outputElements,
                 IEXL3Progress progress, void *context,
                 const std::atomic<bool> *cancelled) {
    @autoreleasepool {
        require(rgb && output, "Missing vision input or output buffer");
        require(width >= 32 && height >= 32 && width % 32 == 0 && height % 32 == 0,
                "Image dimensions must be multiples of 32 and at least 32x32");
        require(u64(width) * u64(height) <= (1ull << 24), "Image exceeds maximum pixel limit");

        const VisionConfig cfg = readVisionConfig(folder);
        const u32 gridH = height / cfg.patchSize;
        const u32 gridW = width / cfg.patchSize;
        const u32 mergedH = gridH / cfg.mergeSize;
        const u32 mergedW = gridW / cfg.mergeSize;
        const u32 numTokens = gridH * gridW;
        const u32 numMerged = mergedH * mergedW;
        const size_t expectedOut = size_t(numMerged) * cfg.outHidden;
        require(outputElements == expectedOut, "Vision output buffer must hold exactly one embedding per merged patch");

        auto checkCancel = [&]() {
            if (cancelled && cancelled->load(std::memory_order_relaxed))
                throw std::runtime_error("Vision encoding cancelled");
        };
        auto report = [&](u32 step) {
            checkCancel();
            if (progress && progress(context, int(step), int(cfg.depth + 1)))
                throw std::runtime_error("Vision encoding cancelled");
        };

        VisionIndex index(folder);
        VisionRunner run(gpu, index, numTokens);

        const u32 patchDim = cfg.inChannels * cfg.patchSize * cfg.patchSize;
        Buffer hidden = gpu.buffer(size_t(numTokens) * cfg.hidden * 4, "ViT hidden");

        try {
            {
                const auto &pwT = index.get("model.visual.patch_embed.proj.weight",
                                            {cfg.hidden, cfg.inChannels, cfg.temporalPatchSize,
                                             cfg.patchSize, cfg.patchSize});
                require(pwT.type == "F16" || pwT.type == "BF16", "Invalid patch_embed weight dtype");
                const bool isBf16 = pwT.type == "BF16";
                std::vector<uint16_t> rawW(pwT.bytes / 2);
                pwT.load(rawW.data());
                Buffer patchW = gpu.buffer(size_t(cfg.hidden) * patchDim * 2, "ViT patchW");
                auto *dstW = static_cast<f16 *>(patchW.contents);
                const u32 hw = cfg.patchSize * cfg.patchSize;
                for (u32 o = 0; o < cfg.hidden; ++o) {
                    for (u32 c = 0; c < cfg.inChannels; ++c) {
                        const size_t b0 = ((size_t(o) * cfg.inChannels + c) * 2) * hw;
                        const size_t b1 = b0 + hw;
                        const size_t dst = size_t(o) * patchDim + size_t(c) * hw;
                        for (u32 p = 0; p < hw; ++p) {
                            const float v0 = isBf16 ? bf16(rawW[b0 + p]) : float(std::bit_cast<f16>(rawW[b0 + p]));
                            const float v1 = isBf16 ? bf16(rawW[b1 + p]) : float(std::bit_cast<f16>(rawW[b1 + p]));
                            dstW[dst + p] = f16(v0 + v1);
                        }
                    }
                }
                rawW.clear();
                rawW.shrink_to_fit();

                Buffer patches = gpu.buffer(size_t(numTokens) * patchDim * 4, "ViT patches");
                auto *pDst = static_cast<float *>(patches.contents);
                for (u32 idx = 0; idx < numTokens; ++idx) {
                    const u32 m = idx >> 2;
                    const u32 b = idx & 3u;
                    const u32 ph = ((m / mergedW) << 1) + (b >> 1);
                    const u32 pw = ((m % mergedW) << 1) + (b & 1u);
                    float *row = pDst + size_t(idx) * patchDim;
                    for (u32 dy = 0; dy < cfg.patchSize; ++dy) {
                        const size_t yOff = size_t(ph * cfg.patchSize + dy) * width;
                        for (u32 dx = 0; dx < cfg.patchSize; ++dx) {
                            const float *px = rgb + (yOff + pw * cfg.patchSize + dx) * 3;
                            const u32 off = dy * cfg.patchSize + dx;
                            row[off] = px[0];
                            row[hw + off] = px[1];
                            row[2 * hw + off] = px[2];
                        }
                    }
                }

                Buffer bias = nil;
                run.loadFloats("model.visual.patch_embed.proj.bias", cfg.hidden, bias, "ViT bias");
                const auto &posT = index.get("model.visual.pos_embed.weight",
                                             {cfg.numPosEmbeds, cfg.hidden});
                require(posT.type == "BF16" || posT.type == "F16", "Invalid pos_embed dtype");
                Buffer posEmbed = gpu.buffer(posT.bytes, "ViT pos_embed");
                posT.load(posEmbed.contents);
                const VitPosParams posParams{
                    numTokens, cfg.hidden, mergedW, gridH, gridW, cfg.posSide,
                    posT.type == "BF16" ? 1u : 0u
                };
                gpu.begin();
                run.dispatchGemm(patchW, {patches, 0}, {hidden, 0},
                                 patchDim, cfg.hidden, cfg.hidden, numTokens);
                gpu.launch("vit_pos_embed", grid(numTokens, (cfg.hidden + 255) / 256), 256,
                           hidden, bias, posEmbed, posParams);
                gpu.sync();
            }

            const u32 rotDim = cfg.headDim / 2;
            const u32 halfRot = rotDim / 2;
            Buffer invFreq = gpu.buffer(size_t(halfRot) * 4, "ViT inv_freq");
            auto *invPtr = static_cast<float *>(invFreq.contents);
            for (u32 k = 0; k < halfRot; ++k)
                invPtr[k] = float(std::pow(10000.0, -2.0 * double(k) / double(rotDim)));

            const auto firstFc1 = index.linear("model.visual.blocks.0.mlp.linear_fc1");
            const u32 mlpWidth = std::max(firstFc1.n, 3u * cfg.hidden);
            require(u64(numTokens) * std::max(mlpWidth, cfg.intermediate) <= UINT32_MAX,
                    "Vision activations exceed 32-bit kernel indexing");
            Buffer normed = gpu.buffer(size_t(numTokens) * cfg.hidden * 4, "ViT normed");
            Buffer work = gpu.buffer(size_t(numTokens) * mlpWidth * 4, "ViT work");
            const size_t qBytes = size_t(numTokens) * cfg.hidden * 4;
            const Binding qBind{work, 0};
            const Binding kBind{work, qBytes};
            const Binding vBind{work, 2 * qBytes};
            const VitRopeParams ropeParams{numTokens, cfg.heads, cfg.headDim, mergedW};
            const VitAttnParams attnParams{
                numTokens, cfg.heads, cfg.headDim, 1.f / std::sqrt(float(cfg.headDim))
            };
            const VitBiasParams hiddenBias{numTokens, cfg.hidden, cfg.hidden};
            const u32 ropeThreads = rotDim <= 32 ? 32u : 64u;
            Pipeline attention = nil;
            u32 queries = 4;
            constexpr u32 threads = 128;
            if (gpu.a20Pro) {
                if (firstFc1.halfBits && iexl3_available_memory() > (384ull << 20))
                    run.depth = std::size(run.stages);
                if (cfg.headDim == 72 && numTokens >= 16) {
                    attention = gpu.optionalKernel("vit_attention72",threads);
                    if (attention) queries = 16;
                }
            }
            if (!attention) attention = gpu.kernel("vit_attention");
            for (u32 l = 0; l < cfg.depth; ++l) @autoreleasepool {
                checkCancel();
                if (run.depth > 1 && iexl3_available_memory() < (192ull << 20)) run.serialize();
                const std::string blk = "model.visual.blocks." + std::to_string(l) + ".";
                run.layerNorm(blk + "norm1", hidden, normed, numTokens, cfg.hidden);

                run.project(blk + "attn.q_proj", {normed, 0}, qBind, numTokens, cfg.hidden, cfg.hidden, nullptr,
                            [&](u32 n, Buffer bias) {
                                require(n == cfg.hidden, "Unexpected q_proj width");
                                gpu.launch("vit_add_bias", grid(numTokens, (n + 255) / 256), 256,
                                           qBind, bias, hiddenBias);
                            });
                run.project(blk + "attn.k_proj", {normed, 0}, kBind, numTokens, cfg.hidden, cfg.hidden, nullptr,
                            [&](u32 n, Buffer bias) {
                                require(n == cfg.hidden, "Unexpected k_proj width");
                                gpu.launch("vit_add_bias", grid(numTokens, (n + 255) / 256), 256,
                                           kBind, bias, hiddenBias);
                            });
                run.project(blk + "attn.v_proj", {normed, 0}, vBind, numTokens, cfg.hidden, cfg.hidden, nullptr,
                            [&](u32 n, Buffer bias) {
                                require(n == cfg.hidden, "Unexpected v_proj width");
                                gpu.launch("vit_add_bias", grid(numTokens, (n + 255) / 256), 256,
                                           vBind, bias, hiddenBias);
                                gpu.launch("vit_rope_2d", grid(numTokens, cfg.heads), ropeThreads,
                                           qBind, kBind, invFreq, ropeParams);
                                gpu.launch(attention, grid((numTokens + queries - 1) / queries, cfg.heads), threads,
                                           qBind, kBind, vBind, normed, attnParams);
                            });
                run.project(blk + "attn.proj", {normed, 0}, qBind, numTokens, cfg.hidden, cfg.hidden, nullptr,
                            [&](u32 n, Buffer bias) {
                                require(n == cfg.hidden, "Unexpected attn.proj width");
                                gpu.launch("vit_add_residual_bias", grid(numTokens, (n + 255) / 256), 256,
                                           hidden, qBind, bias, hiddenBias);
                            });

                run.layerNorm(blk + "norm2", hidden, normed, numTokens, cfg.hidden);
                u32 fc1N = 0;
                run.project(blk + "mlp.linear_fc1", {normed, 0}, {work, 0}, numTokens, cfg.hidden, mlpWidth, &fc1N,
                            [&](u32 n, Buffer bias) {
                                require(n >= cfg.intermediate && n <= mlpWidth,
                                        "Unexpected mlp.linear_fc1 width");
                                const VitBiasParams bp{numTokens, n, cfg.intermediate};
                                gpu.launch("vit_bias_gelu_tanh", grid(numTokens, (n + 255) / 256), 256,
                                           work, bias, bp);
                            });
                run.project(blk + "mlp.linear_fc2", {work, 0}, {normed, 0}, numTokens, fc1N, cfg.hidden, nullptr,
                            [&](u32 n, Buffer bias) {
                                require(n == cfg.hidden, "Unexpected mlp.linear_fc2 width");
                                gpu.launch("vit_add_residual_bias", grid(numTokens, (n + 255) / 256), 256,
                                           hidden, normed, bias, hiddenBias);
                            });
                report(l + 1);
            }

            work = nil;
            invFreq = nil;
            run.layerNorm("model.visual.merger.norm", hidden, normed, numTokens, cfg.hidden);
            hidden = nil;

            const u32 mergedDim = cfg.hidden * cfg.mergeSize * cfg.mergeSize;
            Buffer m1 = gpu.buffer(size_t(numMerged) * mergedDim * 4, "ViT merger1");
            u32 m1N = 0;
            run.project("model.visual.merger.linear_fc1", {normed, 0}, {m1, 0}, numMerged, mergedDim, mergedDim, &m1N,
                        [&](u32 n, Buffer bias) {
                            require(n == mergedDim, "Unexpected merger.linear_fc1 width");
                            const VitBiasParams bp{numMerged, n, n};
                            gpu.launch("vit_bias_gelu", grid(numMerged, (n + 255) / 256), 256,
                                       m1, bias, bp);
                        });
            normed = nil;

            Buffer m2 = gpu.buffer(size_t(numMerged) * cfg.outHidden * 4, "ViT merger2");
            Buffer outFp16 = gpu.buffer(expectedOut * 2, "ViT out_fp16");
            run.project("model.visual.merger.linear_fc2", {m1, 0}, {m2, 0}, numMerged, m1N, cfg.outHidden, nullptr,
                        [&](u32 n, Buffer bias) {
                            require(n == cfg.outHidden, "Unexpected merger.linear_fc2 width");
                            const VitBiasParams bp{numMerged, n, n};
                            gpu.launch("vit_bias_to_fp16", grid(numMerged, (n + 255) / 256), 256,
                                       m2, bias, outFp16, bp);
                        });
            run.drain();
            std::memcpy(output, outFp16.contents, expectedOut * 2);
            report(cfg.depth + 1);
        } catch (...) {
            gpu.discard();
            throw;
        }
    }
}

}
