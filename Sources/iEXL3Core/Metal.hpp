#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "Checkpoint.hpp"
#include "BankCount.h"
#include "include/iEXL3.h"
#include <chrono>
#include <cstdio>
#include <functional>
#include <type_traits>
#include <utility>
namespace iexl3 {
class Resident;
struct MetalAllocation : std::runtime_error {
    MetalAllocation() : std::runtime_error("Metal allocation failed. Reduce the cache or context length.") {}
};
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
struct Binding {
    __unsafe_unretained Buffer buffer;
    size_t offset;
};
struct Meta { u32 k{}, n{}, bits2{}, first{}, rows{}, kind{}; };
struct Route { u32 id; float weight; };
struct Task { u32 slot, pair; };
struct Run { u32 batch{}, position{}, context{}, bits2{}, slotsPerBank{}, stride{}, splits{}, tasks{}, saveFirst{}, keyMask=~0u, kvRing{}; };
static_assert(sizeof(Meta)==24 && sizeof(Run)==44 && sizeof(Task)==8 && sizeof(Route)==8);

inline u32 indexRing(u32 batch) { return std::bit_ceil(batch+3u); }
inline double timeNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline MTLSize grid(size_t x,size_t y=1,size_t z=1) { return MTLSizeMake(x,y,z); }
inline void checkMetal(bool ok, NSError *error, const char *description) {
    if (!ok) throw std::runtime_error(std::string(description) + (error ? ": " + std::string(error.localizedDescription.UTF8String) : ""));
}
template<class F> int guarded(IEXL3Error *err,F body) {
    @autoreleasepool {
        if(err)err->text[0]=0;
        try { body();return 0; }
        catch(const std::exception &e) {
            if(err)std::snprintf(err->text,sizeof(err->text),"%s",e.what());
        } catch(...) {
            if(err)std::snprintf(err->text,sizeof(err->text),"Unexpected inference failure");
        }
        return 1;
    }
}
struct BankSet {
    std::array<Buffer,IEXL3_BANKS> buffers{};
    u32 count=0;
    Buffer table=nil;
    id<MTLArgumentEncoder> args=nil;
    void prepare(class GPU &);

    void truncate(u32 keep);
    void use(class GPU &);
};
class WeightSet {
    id<MTLResidencySet> weights API_AVAILABLE(macos(15.0)) =nil;
    struct Request;
    std::shared_ptr<Request> loading;
public:
    WeightSet(id<MTLDevice> device,u32 count);
    WeightSet(const WeightSet &)=delete;
    void add(Buffer b);
    bool request();
    void finish() { loading.reset(); }
};
class GPU {
    friend struct BankSet;
    id<MTLLibrary> library, tensors=nil;
    id<MTLCommandQueue> queue;
    Command pending;
    id<MTLComputeCommandEncoder> encoder;
    std::unordered_map<std::string,Pipeline> kernels;
    id<MTLSharedEvent> finished=nil, opened=nil;
    u64 finishTicket=0, openTicket=0;
    std::unordered_map<const void *,u64> tickets;
    std::vector<Command> unchecked;
    static constexpr double pollLimit=0.004;
    inline void bind(u32 i, Buffer buf) { [encoder setBuffer:buf offset:0 atIndex:i]; }
    inline void bind(u32 i, Binding b) { [encoder setBuffer:b.buffer offset:b.offset atIndex:i]; }
    template<class T> inline void bind(u32 i, const T &value) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        [encoder setBytes:&value length:sizeof(T) atIndex:i];
    }
public:
    const ModelConfig config;
    id<MTLDevice> device;
    std::unique_ptr<Resident> resident;
    bool a20Pro=false;
    std::unique_ptr<WeightSet> denseWeights,expertWeights;
    void releaseMemory() {
        if(denseWeights)denseWeights->finish();
        expertWeights.reset();
    }
    double seconds = 0;
    u64 tensorDispatches = 0;
    IEXL3ExecutionStats executionStats{};
    explicit GPU(const char *lib,ModelConfig shape={});
    id<MTLFunction> function(NSString *name);
    GPU(const GPU &) = delete;
    GPU &operator=(const GPU &) = delete;
    ~GPU();
    Pipeline kernel(const std::string &name);
    Pipeline optionalKernel(const std::string &name,u32 threads);
    Pipeline tensorKernel(u32 bits,bool panel=false);
    Buffer buffer(size_t n, const char *label = nullptr);
    Buffer weights(const Tensor &t, size_t count);
    template<class... Ts> inline void launch(Pipeline p,Binding indirect,u32 threads,const Ts &...args) {
        [encoder setComputePipelineState:p];
        u32 i=0;
        (bind(i++,args), ...);
        [encoder dispatchThreadgroupsWithIndirectBuffer:indirect.buffer
                                  indirectBufferOffset:indirect.offset
                                  threadsPerThreadgroup:grid(threads)];
    }
    void begin(u64 ticket=0);
    u64 gate() { return opened ? ++openTicket : 0; }
    void open(u64 ticket) { if(opened && opened.signaledValue<ticket)opened.signaledValue=ticket; }
    void openAll() { open(openTicket); }
    bool ready(Command command) const;
    void settle();
    void unpack(const Meta &m,Buffer raw,Buffer left,Binding right,Buffer tmp,Buffer output);
    void discard();
    Command commit();
    void wait(Command command);
    void sync() { wait(commit()); }
    template<class... Ts> inline void launch(Pipeline p, MTLSize groups, u32 threads,const Ts &...args) {
        [encoder setComputePipelineState:p];
        u32 i=0;
        (bind(i++,args), ...);
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:grid(threads)];
    }
    template<class... Ts> inline void launch(const char *name, MTLSize groups, u32 threads,const Ts &...args) {
        launch(kernel(name),groups,threads,args...);
    }
};
inline constexpr const char *rowSuffix[]={"","pair","triple","quad"};
static_assert(std::size(rowSuffix)==IEXL3_MAX_BLOCK);
struct Matrix {
    Buffer w = nil;
    Buffer suh=nil,svh=nil,rotated=nil;

    std::vector<Buffer> more;
    u32 k=0, n=0, kind=0, slice=0,rate=0;
    u64 bytes() const {
        u64 total=w.length+suh.length+svh.length;
        for (auto part : more) total+=part.length;
        return total;
    }
    Pipeline mv[IEXL3_MAX_BLOCK]{}, mm=nil, tensorMM=nil, panelMM=nil;
    void loadVectors(GPU &gpu);
    void native(GPU &gpu, const Projection &p);
    void create(GPU &gpu, const Projection &p, u32 bits);
    void apply(GPU &gpu, Binding x, Binding y, u32 rows) const;
    void operator()(GPU &gpu, Buffer x, Buffer y, u32 rows) const { apply(gpu,{x,0},{y,0},rows); }
};
}
