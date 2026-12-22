#include "ColumnBatch.h"
#include "Metal.hpp"
#include <TargetConditionals.h>
#include "Resident.hpp"

namespace iexl3 {
WeightSet::WeightSet(id<MTLDevice> device,u32 count) {
    if(@available(macOS 15.0,iOS 18.0,*)) {
        auto desc=[MTLResidencySetDescriptor new];
        desc.initialCapacity=count;
        weights=[device newResidencySetWithDescriptor:desc error:nullptr];
    }
}
void WeightSet::add(Buffer b) {
    if(@available(macOS 15.0,iOS 18.0,*))if(weights && b)[weights addAllocation:b];
}
struct WeightSet::Request {
    id<MTLResidencySet> set API_AVAILABLE(macos(15.0));
    NSArray *allocations;
    explicit Request(id<MTLResidencySet> weights) API_AVAILABLE(macos(15.0))
        : set(weights),allocations(weights.allAllocations) {}
    ~Request() {
        if(@available(macOS 15.0,iOS 18.0,*)) @autoreleasepool { [set endResidency]; }
    }
};

bool WeightSet::request() {
    if(@available(macOS 15.0,iOS 18.0,*)) {
        if(!weights || loading)return false;
        [weights commit];
        auto hold=loading=std::make_shared<Request>(weights);
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            @autoreleasepool { [hold->set requestResidency]; }
        });
        return true;
    }
    return false;
}

void BankSet::prepare(GPU &gpu) {
    id<MTLFunction> fn=gpu.function(@"expert_input");
    args=[fn newArgumentEncoderWithBufferIndex:0];
    if(!args)throw MetalAllocation();
    require(args.encodedLength,"Expert argument buffer unavailable");
    table=gpu.buffer(args.encodedLength,"Expert pointers");
    [args setArgumentBuffer:table offset:0];
    for(u32 i=0;i<buffers.size();++i)
        [args setBuffer:buffers[i<count ? i : 0] offset:0 atIndex:i];
}
void BankSet::truncate(u32 keep) {
    require(keep && keep<=count,"Invalid cache bank count");

    for(u32 i=keep;i<count;i++) {
        [args setBuffer:buffers[0] offset:0 atIndex:i];
        buffers[i]=nil;
    }
    count=keep;
}
void BankSet::use(GPU &gpu) {
    __unsafe_unretained id<MTLResource> resources[IEXL3_BANKS];
    for(u32 i=0;i<count;++i)resources[i]=buffers[i];
    [gpu.encoder useResources:resources count:count usage:MTLResourceUsageRead];
}
GPU::GPU(const char *path,ModelConfig shape) : config(shape) {
    config.validate();
    device = MTLCreateSystemDefaultDevice();
    require(device != nil, "A Metal GPU is required");
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR && !TARGET_OS_MACCATALYST
    a20Pro=[device supportsFamily:MTLGPUFamilyApple10] && [device.name isEqualToString:@"Apple A20 Pro GPU"];
#endif
    NSError *error = nil;
    NSURL *resolved = nil;
    if (path && *path) {
        resolved = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        library = [device newLibraryWithURL:resolved error:&error];
    } else {
        resolved = [NSBundle.mainBundle URLForResource:@"iEXL3" withExtension:@"metallib"];
        library = resolved ? [device newLibraryWithURL:resolved error:&error] : [device newDefaultLibrary];
    }
    checkMetal(library != nil,error,"Could not open IEXL3 shaders");
    if(!config.legacy()) {
        auto router=[library newFunctionWithName:@"select_cached"];
        require(router.functionConstantsDictionary.count>=4,"Rebuild IEXL3 shaders for configurable models");
    }
    if(@available(macOS 26.0, iOS 26.0, *)) {
        NSURL *url = resolved ?
            [[resolved URLByDeletingLastPathComponent]
                URLByAppendingPathComponent:@"IEXL3Tensor.metallib"] :
            [NSBundle.mainBundle URLForResource:@"IEXL3Tensor" withExtension:@"metallib"];
        if((!url || ![NSFileManager.defaultManager fileExistsAtPath:url.path]) && (!path || !*path))
            url = [NSBundle.mainBundle URLForResource:@"IEXL3Tensor" withExtension:@"metallib"];
        if(url && [NSFileManager.defaultManager fileExistsAtPath:url.path])
            tensors=[device newLibraryWithURL:url error:nullptr];
    }
    queue = [device newCommandQueue];
    require(queue != nil, "Unable to allocate Metal command queue");
    if(a20Pro) {
        finished=[device newSharedEvent];
        opened=[device newSharedEvent];
        require(finished && opened,"Unable to allocate Metal shared events");
    }
}
GPU::~GPU() { discard(); }
static void spinPause() {
#if defined(__arm64__)
    __builtin_arm_wfe();
#endif
}
void GPU::discard() {
    if (encoder) [encoder endEncoding];
    encoder=nil;pending=nil;
    openAll();
    for(Command c : unchecked)[c waitUntilCompleted];
    unchecked.clear();
    tickets.clear();
}

Pipeline GPU::optionalKernel(const std::string &name,u32 threads) {
    try {
        auto op=kernel(name);
        return op.maxTotalThreadsPerThreadgroup>=threads ? op : nil;
    } catch (const std::runtime_error &) {
        return nil;
    }
}

Pipeline GPU::tensorKernel(u32 bits,bool panel) {
    if(!tensors || (panel && (!a20Pro || (bits!=4 && bits!=6 && bits!=16))))return nil;
    const auto key=(panel ? "tensor_panel" : "tensor_gemm")+std::to_string(bits);
    auto it=kernels.find(key);
    if(it!=kernels.end())return it->second;
    @autoreleasepool {
        auto fn=[tensors newFunctionWithName:[NSString stringWithUTF8String:key.c_str()]];
        Pipeline p=fn ? [device newComputePipelineStateWithFunction:fn error:nullptr] : nil;
        if(p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<128)p=nil;
        kernels.emplace(key,p);
        return p;
    }
}
id<MTLFunction> GPU::function(NSString *name) {
    if(config.legacy()) {
        auto fixed=[library newFunctionWithName:[@"q35_" stringByAppendingString:name]];
        if(fixed)return fixed;
    }
    auto values=[MTLFunctionConstantValues new];
    const u32 dims[]={config.hidden,config.ff,config.experts,config.kvHeads,config.linearKeys,config.active};
    [values setConstantValues:dims type:MTLDataTypeUInt withRange:NSMakeRange(0,std::size(dims))];
    NSError *error=nil;
    auto fn=[library newFunctionWithName:name constantValues:values error:&error];
    checkMetal(fn!=nil,error,name.UTF8String);
    return fn;
}
Pipeline GPU::kernel(const std::string &key) {
    auto it = kernels.find(key);
    if (it != kernels.end()) return it->second;
    @autoreleasepool {
        NSString *name = [NSString stringWithUTF8String:key.c_str()];
        auto fn = function(name);
        require(fn != nil, "Missing shader " + key);
        NSError *err = nil;
        auto p = [device newComputePipelineStateWithFunction:fn error:&err];
        checkMetal(p != nil,err,key.c_str());
        require(p.threadExecutionWidth==32, "This engine needs 32-lane Apple SIMD groups");
        kernels.emplace(key,p);
        return p;
    }
}
Buffer GPU::buffer(size_t n, const char *label) {
    if(!n || n>device.maxBufferLength)
        throw std::runtime_error(std::string(label ? label : "Metal buffer")+" requires "+
            std::to_string(n)+" bytes. The device limit is "+std::to_string(device.maxBufferLength)+".");
    Buffer b = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) throw MetalAllocation();
    if (label) b.label = [NSString stringWithUTF8String:label];
    return b;
}
Buffer GPU::weights(const Tensor &t, size_t count) {
    Buffer b = buffer(count*sizeof(float));
    t.floats((float *)b.contents,count);
    return b;
}

void GPU::unpack(const Meta &m,Buffer raw,Buffer left,Binding right,Buffer tmp,Buffer output) {
    require(m.k%128==0 && m.n%128==0 && m.first%128==0 && m.rows%128==0 &&
            m.first<=m.n && m.rows<=m.n-m.first && m.bits2>=2 && m.bits2<=16,
            "Invalid trellis conversion band");
    launch("unpack_input",grid(m.k/128,m.rows/16),256,raw,left,tmp,m);
    launch("unpack_output",grid(m.k/8,m.rows/128),256,tmp,right,output,m);
}
void GPU::begin(u64 ticket) {
    require(!pending && !encoder,"Unbalanced command encoding");
    pending = [queue commandBuffer];
    if(ticket)[pending encodeWaitForEvent:opened value:ticket];
    encoder = [pending computeCommandEncoder];
    require(encoder!=nil,"Metal refused a compute pass");
}
Command GPU::commit() {
    require(encoder != nil, "No command to submit");
    [encoder endEncoding]; encoder=nil;
    Command c = pending; pending=nil;
    if(finished) {
        [c encodeSignalEvent:finished value:++finishTicket];
        tickets[(__bridge const void *)c]=finishTicket;
    }
    [c commit];
    return c;
}
bool GPU::ready(Command c) const {
    const auto entry=tickets.find((__bridge const void *)c);
    return entry==tickets.end() ? c.status==MTLCommandBufferStatusCompleted : finished.signaledValue>=entry->second;
}
void GPU::settle() {
    for(Command c : std::exchange(unchecked,{})) {
        [c waitUntilCompleted];
        checkMetal(c.status==MTLCommandBufferStatusCompleted,c.error,"Metal compute failed");
        seconds += c.GPUEndTime - c.GPUStartTime;
    }
}
void GPU::wait(Command c) {
    if(const auto entry=tickets.find((__bridge const void *)c);entry!=tickets.end()) {
        const double limit=timeNow()+pollLimit;
        while(!ready(c) && c.status!=MTLCommandBufferStatusError && timeNow()<limit)spinPause();
        const bool done=ready(c);
        tickets.erase(entry);
        if(done) {
            settle();
            unchecked.push_back(c);
            return;
        }
    }
    settle();
    [c waitUntilCompleted];
    checkMetal(c.status==MTLCommandBufferStatusCompleted,c.error,"Metal compute failed");
    seconds += c.GPUEndTime - c.GPUStartTime;
}
static void readTiles(const Projection &p,Buffer raw,u32 base,u32 height) {
    if(height==p.n) p.weight.load(raw.contents);
    else {

        const size_t bytesPerColumn=p.halfBits;
        for(u32 i=0;i<p.k/16;i++)
            p.weight.file->read((uint8_t *)raw.contents+i*height*bytesPerColumn,
                p.weight.offset+(size_t(i)*p.n+base)*bytesPerColumn,height*bytesPerColumn);
    }
}
void Matrix::loadVectors(GPU &gpu) {
    for(u32 j=0;j<IEXL3_MAX_BLOCK;++j) {
        const std::string prefix=kind ? (j ? "gemv_" : "gemv") : "trellis_mv_";
        mv[j]=gpu.kernel(prefix+rowSuffix[j]+std::to_string(kind ? kind : rate));
    }
}
void Matrix::native(GPU &gpu,const Projection &p) {
    k=p.k;n=p.n;kind=0;rate=p.halfBits;
    require(k%128==0 && n%128==0 && rate>=4 && rate<=12,"Invalid native EXL3 projection");
    const size_t bytes=size_t(k)*rate/16;
    const size_t limit=std::min<size_t>(gpu.device.maxBufferLength,128ull<<20);
    slice=u32(std::min<size_t>(n,limit/bytes/128*128));
    require(slice>0,"Metal cannot hold one EXL3 vocabulary slice");
    loadVectors(gpu);
    suh=gpu.buffer(k*2); svh=gpu.buffer(n*2);
    rotated=gpu.buffer(k*4*16);
    p.left.load(suh.contents);p.right.load(svh.contents);
    for(u32 base=0;base<n;base+=slice) {
        u32 height=std::min(slice,n-base);
        Buffer raw=gpu.resident ? gpu.resident->get(p,0,base,height*bytes) : nil;
        if(!raw) {
            raw=gpu.buffer(height*bytes,"Trellis vocabulary");
            readTiles(p,raw,base,height);
            if(gpu.resident) raw=gpu.resident->put(p,0,base,raw);
        }
        if(!base)w=raw; else more.push_back(raw);
    }
}
void Matrix::create(GPU &gpu, const Projection &p, u32 bits) {
    k=p.k; n=p.n; kind=bits;
    require(k%32==0 && (kind==16 || kind==8 || kind==6 || kind==5 || kind==4), "Invalid resident matrix");
    size_t rowSize = kind==16 ? k*2 : (k/32)*4*(kind+1);
    loadVectors(gpu);
    mm=gpu.kernel("gemm"+std::to_string(kind));
    tensorMM=n>=256 ? gpu.tensorKernel(kind) : nil;
    panelMM=tensorMM && gpu.config.legacy() && n%64==0 ? gpu.tensorKernel(kind,true) : nil;
    if(p.halfBits) require(k%128==0 && n%128==0,"Invalid rotated projection width");
    const size_t rawRow=p.halfBits ? size_t(k)*p.halfBits/16 : 0;
    const size_t limit=std::min<size_t>(gpu.device.maxBufferLength,128ull<<20);
    const size_t width=std::max(rowSize,rawRow);
    slice=u32(std::min<size_t>(n,limit/width/128*128));
    require(slice>0,"Metal cannot hold one 128-row weight slice");
    more.clear();
    for(u32 base=0;base<n;base+=slice) @autoreleasepool {
        const u32 height=std::min(slice,n-base);
        Buffer weight=gpu.resident ? gpu.resident->get(p,bits,base,rowSize*height) : nil;
        if(weight) {
            if(base==0) w=weight; else more.push_back(weight);
            continue;
        }
        weight=gpu.buffer(rowSize*height,"Resident weight");
        auto publish=[&] {
            if(gpu.resident) weight=gpu.resident->put(p,bits,base,weight);
            if(base==0) w=weight; else more.push_back(weight);
        };
        if(!p.halfBits && bits==16 && p.weight.type=="F16"){
            p.weight.file->read(weight.contents,p.weight.offset+base*rowSize,height*rowSize);
            publish();
            continue;
        }
        Buffer raw=nil, left=nil, right=nil;
        if(p.halfBits) {
            raw=gpu.buffer(rawRow*height,"Trellis staging");
            readTiles(p,raw,base,height);
            left=gpu.buffer(k*2); right=gpu.buffer(height*2);
            p.left.load(left.contents);
            p.right.file->read(right.contents,p.right.offset+base*2,height*2);
        }
        const u32 band=std::min(height,std::max(128u,(4u*1024*1024/k/128)*128));
        Buffer plain=gpu.buffer(size_t(band)*k*2);
        Buffer tmp=p.halfBits ? gpu.buffer(size_t(band)*k*4) : nil;
        for(u32 at=0; at<height; at+=band) @autoreleasepool {
            const u32 rows=std::min(band,height-at);
            Meta m{k,height,p.halfBits,at,rows,bits};
            if(!p.halfBits)
                p.weight.file->read(plain.contents,p.weight.offset+size_t(base+at)*k*2,size_t(rows)*k*2);
            gpu.begin();
            if(p.halfBits){
                gpu.unpack(m,raw,left,{right,0},tmp,plain);
            } else if(p.weight.type=="BF16") {
                gpu.launch("bf_to_half",grid(rows*k/32),32,plain);
            }
            if(bits!=16) gpu.launch("pack_resident",grid(rows*k/32),32,plain,Binding{weight,at*rowSize},m);
            gpu.sync();
            if(bits==16) std::memcpy((uint8_t *)weight.contents+at*rowSize,plain.contents,rows*rowSize);
        }
        publish();
    }
}
void Matrix::apply(GPU &gpu, Binding x, Binding y, u32 rows) const {
    require(rows>0,"Empty matrix application");
    const auto widthIndex=rows<=IEXL3_MAX_BLOCK ? rows-1 : 0;
    if(!kind) {
        require(rows<=16,"Native projection batch exceeds workspace");
        gpu.launch("trellis_in",grid(k/128,rows),32,x,suh,rotated,k);
        for(u32 base=0,i=0;base<n;base+=slice,i++) {
            const u32 height=std::min(slice,n-base);
            const Meta m{k,height,rate,n,rows,0};
            gpu.launch(mv[widthIndex],grid(height/16,rows<=IEXL3_MAX_BLOCK ? 1 : rows),32,i ? more[i-1] : w,rotated,
                       Binding{y.buffer,y.offset+size_t(base)*4},m);
        }
        gpu.launch("trellis_out",grid(n/128,rows),32,y,svh,n);
        return;
    }

    auto run=[&](Buffer weight,u32 base,u32 height) {
        const Meta m{k,height,0,n,rows,kind};
        Binding dest{y.buffer,y.offset+size_t(base)*4};
        const u32 minimum=height>=4096 ? 128 : height>=1024 ? 384 : height>=512 ? 512 : 1024;
        if(tensorMM && rows>=minimum && height%32==0) {
            const bool panel=panelMM && height%64==0;
            const u32 size=panel ? 64 : 32;
            gpu.launch(panel ? panelMM : tensorMM,grid(height/size,(rows+size-1)/size),128,weight,x,dest,m);
            ++gpu.tensorDispatches;
            if(panel)++gpu.executionStats.panel_dispatches;
        } else if(rows>=8 && height%32==0) gpu.launch(mm,grid(height/32,(rows+15)/16),128,weight,x,dest,m);
        else {
            const auto width=4*iexl3ProjectionBatch(kind,rows,height);
            gpu.launch(mv[widthIndex],grid((height+width-1)/width,rows<=IEXL3_MAX_BLOCK ? 1 : rows),
                       128,weight,x,dest,m);
        }
    };
    if(more.empty()){run(w,0,n);return;}
    run(w,0,slice);
    u32 base=slice;
    for(Buffer weight : more){
        run(weight,base,std::min(slice,n-base));
        base+=slice;
    }
}
}
