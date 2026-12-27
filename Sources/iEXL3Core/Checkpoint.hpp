#pragma once
#if defined(__OBJC__) && !__has_feature(objc_arc)
#error "iEXL3Core requires Objective-C ARC"
#endif
#include "ModelConfig.hpp"
#include <dispatch/dispatch.h>
#include <exception>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <span>
#include <string_view>

namespace iexl3 {
template<class Body>
void parallel(u32 count,const Body &body) {
    std::exception_ptr failure;
    std::mutex guard;
    const auto run=[&](u32 i) {
        try { body(i); }
        catch(...) {
            std::lock_guard lock(guard);
            if(!failure)failure=std::current_exception();
        }
    };
    dispatch_apply(count,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i){ run(u32(i)); });
    if(failure)std::rethrow_exception(failure);
}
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
#ifdef __OBJC__
NSDictionary *dictionary(NSData *data);
u64 number(id v);
std::string readConfig(const std::string &folder);
NSMutableData *shardHeader(const File &file);
Tensor tensorRecord(const File &file, u64 base, NSString *name, NSDictionary *desc);
#endif
struct Projection {
    Tensor weight, left, right;
    u32 k{}, n{}, halfBits{};
};
struct Expert {
    std::array<Span,3> piece{};
    u32 count = 0, prefix = 0, ioBytes = 0;
    void load(void *dst) const;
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
    u32 expertHalfBits = 0, slotBytes = 0;
    explicit Checkpoint(const std::string &path);
    const Tensor &get(const std::string &key) const;
    const Tensor &get(const std::string &key, std::vector<u32> shape) const;
    Projection linear(const std::string &key, u32 k, u32 n) const;
    void loadDraft(const std::string &folder);
    void tokenEmbedding(u32 id,float *out) const;
    void bypassFileCache() const;
    void alignExperts();
    void lexicalRows(u32 id,u32 prev,u32 prev2,float *ple,u32 lanes=1) const;
    void embeddings(u32 id, u32 prev, u32 prev2, float *x, float *ple, u32 lanes=1) const;
};
inline std::string layer(u32 i) { return "model.language_model.layers." + std::to_string(i) + "."; }
}
