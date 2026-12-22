#pragma once
#if defined(__OBJC__) && !__has_feature(objc_arc)
#error "iEXL3Core requires Objective-C ARC"
#endif
#include "ModelConfig.hpp"
#include <map>
#include <memory>
#include <unordered_map>
#include <span>
#include <string_view>

namespace iexl3 {
struct File {
    int fd = -1;
    u32 index = 0;
    u64 length = 0;
    explicit File(const std::string &name);
    ~File();
    File(const File &) = delete;
    File &operator=(const File &) = delete;
    void read(void *bytes, u64 offset, size_t count) const;
};
struct Span {
    const File *file = nullptr;
    u64 offset = 0, bytes = 0;
    void load(void *out) const { file->read(out, offset, bytes); }
};

void gatherWeights(std::span<const Span> parts,std::span<uint8_t> output,std::span<uint8_t> scratch);
struct Tensor : Span {
    std::string type;
    std::vector<u32> dims;
    void floats(float *out, size_t count) const;
};
struct Projection {
    Tensor weight, left, right;
    u32 k{}, n{}, halfBits{};
};
struct Expert {
    std::array<Span,3> piece{};
    u32 count = 0, prefix = 0, ioBytes = 0;
    void load(void *dst,u32 part=0,u32 total=1) const;
};
class Checkpoint {
    friend class Resident;
    std::vector<std::unique_ptr<File>> files;
    std::unordered_map<std::string,Tensor> tensors;
    bool loadShard(const std::string &path,bool compact=false);
    void loadPackedTable(const std::string &path);
    void indexExperts();
    void indexEmbeddings();
    NGrams hashes;
    Tensor tokens;
    u32 tokenBits = 0;
    bool packedTable = false;
    std::array<Tensor,128> ngrams;
    std::vector<float> signs;
    std::array<float,ModelConfig::pleWidth> bias{};
public:
    const ModelConfig config;
    std::vector<Expert> experts;
    u32 expertHalfBits = 0, expertBytes = 0, slotBytes = 0;
    enum class Reader { automatic, compact, json };
    explicit Checkpoint(const std::string &path,Reader reader=Reader::automatic);
    const Tensor &get(const std::string &key) const;
    const Tensor &get(const std::string &key, std::vector<u32> shape) const;
    Projection linear(const std::string &key, u32 k, u32 n) const;
    void loadDraft(const std::string &folder);
    void tokenEmbedding(u32 id,float *out) const;
    void bypassFileCache() const;
    void alignExperts(bool realign=false);
    void lexicalRows(u32 id,u32 prev,u32 prev2,float *ple,u32 lanes=1) const;
    void embeddings(u32 id, u32 prev, u32 prev2, float *x, float *ple, u32 lanes=1) const;
};
inline std::string layer(u32 i) { return "model.language_model.layers." + std::to_string(i) + "."; }
}
