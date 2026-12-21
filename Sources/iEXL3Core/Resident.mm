#include "Resident.hpp"
#include "include/iEXL3.h"
#include <atomic>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

namespace iexl3 {
namespace {
constexpr u64 Page = 16384, Capacity = 1024;
constexpr u64 Magic = 0x31534e45444c4c52;
constexpr auto Ready = ".iexl3-resident", Building = ".iexl3-building";
constexpr auto DraftReady = ".iexl3-draft", DraftBuilding = ".iexl3-draft-building";
using Digest = std::array<unsigned char,CC_SHA256_DIGEST_LENGTH>;
Digest digest(const void *p,size_t n) {
    Digest d{};
    if(n > UINT32_MAX || !CC_SHA256(p,CC_LONG(n),d.data())) return {};
    return d;
}
struct Key {
    u64 sourceOffset;
    u32 file, k, n, halfBits, bits, first;
    bool operator==(const Key &) const = default;
};
Key identify(const Projection &p,u32 bits,u32 first) {
    return {p.weight.offset, p.weight.file->index, p.k, p.n, p.halfBits, bits, first};
}
Key identifyRaw(u64 tag) {
    return {tag, ~0u, 0, 0, 0, 0, 0};
}
struct Entry {
    Key key;
    u64 offset, length;
    Digest data;
};
struct Header {
    u64 magic=Magic, size=0, count=0;
    Digest model;
    Entry parts[Capacity];
    Digest seal;
    void sign() { seal=digest(this,offsetof(Header,seal)); }
};
constexpr auto Base = alignUp(sizeof(Header),Page);
bool writeAll(int fd,const void *src,size_t bytes,u64 offset) {
    const auto *p=static_cast<const uint8_t *>(src);
    while(bytes){
        const auto n=pwrite(fd,p,bytes,off_t(offset));
        if(n<0 && errno==EINTR) continue;
        if(n<=0) return false;
        bytes-=n; p+=n; offset+=n;
    }
    return true;
}
bool belongs(int dir,const char *name) {
    int fd=openat(dir,name,O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW);
    if(fd<0) return errno==ENOENT;
    struct stat s{};
    u64 tag=0;
    const bool owned=fstat(fd,&s)==0 && S_ISREG(s.st_mode) && s.st_nlink==1 &&
             pread(fd,&tag,sizeof(tag),0)==sizeof(tag) && tag==Magic;
    close(fd);
    return owned;
}
}

struct Resident::Contents {
    GPU &gpu;
    std::unique_ptr<WeightSet> weights;
    const char *readyName=Ready, *buildingName=Building;
    int dir=-1, fd=-1;
    bool writing=false, valid=false;
    std::shared_ptr<uint8_t> region;
    u64 cursor=0;
    Header info{};
    Contents(GPU &g,const char *ready,const char *building)
        : gpu(g),readyName(ready),buildingName(building) {}
    ~Contents() {
        if(writing && dir>=0) unlinkat(dir,buildingName,0);
        if(fd>=0)close(fd);
        if(dir>=0)close(dir);
    }
    bool check(Digest model) {
        struct stat st{};
        if(fstat(fd,&st) || !S_ISREG(st.st_mode) ||
           pread(fd,&info,sizeof(info),0)!=sizeof(info) || info.model!=model ||
           info.magic!=Magic || !info.count || info.count>Capacity || st.st_size<0 ||
           info.size!=u64(st.st_size) || info.size>(6ull<<30) ||
           info.seal!=digest(&info,offsetof(Header,seal))) return false;
        u64 end=Base;
        for(u64 i=0;i<info.count;i++) {
            const auto &e=info.parts[i];
            if(!e.length || e.length>info.size || e.offset!=end) return false;
            end+=alignUp(e.length,Page);
        }
        if(end!=info.size) return false;

        const auto size=info.size;
        auto *data=static_cast<uint8_t *>(mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0));
        if(data==MAP_FAILED)return false;
        region={data,[size](void *p){munmap(p,size);}};
        std::atomic<bool> ok{true};
        auto *status=&ok;
        const auto check=[&](size_t i) {
            if(!status->load())return;
            const auto &e=info.parts[i];
            if(e.data!=digest(data+e.offset,e.length))status->store(false);
        };
        dispatch_apply(info.count,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                       ^(size_t i){check(i);});
        return ok.load();
    }
    Buffer map(const Entry &e) {
        size_t span=alignUp(e.length,Page);
        if(span>gpu.device.maxBufferLength) return nil;
        if(!writing) {
            auto keep=region;
            Buffer b=[gpu.device newBufferWithBytesNoCopy:keep.get()+e.offset length:span
                        options:MTLResourceStorageModeShared deallocator:^(void *,NSUInteger){(void)keep;}];
            if(weights)weights->add(b);
            return b;
        }
        auto *p=mmap(nullptr,span,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,off_t(e.offset));
        if(p==MAP_FAILED) return nil;

        Buffer b=[gpu.device newBufferWithBytesNoCopy:p length:span options:MTLResourceStorageModeShared
                     deallocator:^(void *address,NSUInteger n){ munmap(address,n); }];
        if(!b)munmap(p,span);
        return b;
    }
};

Resident::Resident(GPU &gpu,const Checkpoint &checkpoint,const char *folder,const IEXL3Options &opts,u64 space,
                   bool nativeHead,Store kind,bool useShortlist) {
    auto mainWeights=std::move(gpu.prefillWeights);
    const char *readyName=kind==Store::draft ? DraftReady : Ready;
    const char *buildingName=kind==Store::draft ? DraftBuilding : Building;

    const auto *table=checkpoint.ngrams[0].file;
    const std::string prefix=layer(1)+"ple.ple_embedding.ngram_embedding.";
    const bool separate=std::none_of(checkpoint.tensors.begin(),checkpoint.tensors.end(),
        [&](const auto &entry){return entry.second.file==table && !entry.first.starts_with(prefix);});

    std::vector<u64> signature={Magic,kind==Store::draft ? 6ull : 5ull,opts.resident_bits,u64(nativeHead),
                                u64(opts.context>2048),
                                gpu.device.registryID,gpu.device.maxBufferLength};
    const auto &c=checkpoint.config;
    if(!c.legacy())signature.insert(signature.end(),{c.hidden,c.layers,c.experts,c.ff,c.vocab,c.interval,c.kvHeads,c.linearKeys,c.active});
    if(kind==Store::draft)signature.push_back(u64(useShortlist));
    for(const auto &file:checkpoint.files) {
        if(separate && file.get()==table)continue;
        struct stat s{};
        if(fstat(file->fd,&s))return;
        signature.insert(signature.end(),{u64(s.st_dev),s.st_ino,file->length,
            u64(s.st_mtimespec.tv_sec),u64(s.st_mtimespec.tv_nsec),
            u64(s.st_ctimespec.tv_sec),u64(s.st_ctimespec.tv_nsec)});
    }
    auto model=digest(signature.data(),signature.size()*sizeof(u64));
    auto s=std::make_unique<Contents>(gpu,readyName,buildingName);
    s->dir=open(folder,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if(s->dir<0 || flock(s->dir,LOCK_EX|LOCK_NB) || !belongs(s->dir,readyName))return;
    if(belongs(s->dir,buildingName))unlinkat(s->dir,buildingName,0);
    s->fd=openat(s->dir,readyName,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    if(s->fd>=0) {
        if(s->check(model)) {
            bytes=s->info.size;
            if(gpu.a20Pro && gpu.config.legacy() && (opts.resident_bits==4 || opts.resident_bits==6) && nativeHead &&
               bytes<=((kind==Store::draft ? 384ull : (opts.resident_bits==6 ? 2048ull : 1536ull))<<20)) {
                s->weights=kind==Store::draft ? std::move(mainWeights) :
                    std::make_unique<WeightSet>(gpu.device,u32(s->info.count));
            }
            s->valid=true;
            reused=true;
            store=std::move(s);
            return;
        }
        s->region.reset();
        close(s->fd);s->fd=-1;
    }
    struct statfs fs{};
    if(fstatfs(s->dir,&fs) || u64(fs.f_bavail)*fs.f_bsize < space+(2ull<<30))return;
    s->fd=openat(s->dir,buildingName,O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if(s->fd<0)return;
    s->writing=true;
    if(!writeAll(s->fd,&Magic,sizeof(Magic),0))return;
    s->info={};
    s->info.model=model;
    s->info.size=Base;
    s->valid=true;
    store=std::move(s);
}
Resident::~Resident()=default;
bool Resident::isWriting() const { return store && store->valid && store->writing; }

Buffer Resident::get(const Projection &p,u32 bits,u32 first,size_t length) {
    if(!store || !store->valid || store->writing)return nil;
    auto &s=*store;
    auto &header=s.info;
    if(s.cursor>=header.count || header.parts[s.cursor].key!=identify(p,bits,first) ||
       header.parts[s.cursor].length!=length) {
        s.valid=false;
        reused=false;
        return nil;
    }
    Buffer b=s.map(header.parts[s.cursor++]);
    if(b)mapped+=b.length;
    return b;
}
Buffer Resident::put(const Projection &p,u32 bits,u32 first,Buffer value) {
    if(!store || !store->valid || !store->writing)return value;
    auto &s=*store;
    auto &h=s.info;
    if(h.count>=Capacity){s.valid=false;return value;}
    auto &e=h.parts[h.count++];
    e={identify(p,bits,first),h.size,value.length,digest(value.contents,value.length)};
    h.size+=alignUp(e.length,Page);
    if(!writeAll(s.fd,value.contents,e.length,e.offset) || ftruncate(s.fd,off_t(h.size))) {
        s.valid=false;
        return value;
    }
    Buffer b=s.map(e);
    if(!b)return value;
    mapped+=b.length;
    return b;
}
Buffer Resident::getRaw(u64 tag,size_t length) {
    if(!store || !store->valid || store->writing)return nil;
    auto &s=*store;
    auto &header=s.info;
    if(s.cursor>=header.count || header.parts[s.cursor].key!=identifyRaw(tag) ||
       header.parts[s.cursor].length!=length) {
        s.valid=false;
        reused=false;
        return nil;
    }
    Buffer b=s.map(header.parts[s.cursor++]);
    if(b)mapped+=b.length;
    return b;
}
Buffer Resident::putRaw(u64 tag,Buffer value) {
    if(!store || !store->valid || !store->writing)return value;
    auto &s=*store;
    auto &h=s.info;
    if(h.count>=Capacity){s.valid=false;return value;}
    auto &e=h.parts[h.count++];
    e={identifyRaw(tag),h.size,value.length,digest(value.contents,value.length)};
    h.size+=alignUp(e.length,Page);
    if(!writeAll(s.fd,value.contents,e.length,e.offset) || ftruncate(s.fd,off_t(h.size))) {
        s.valid=false;
        return value;
    }
    Buffer b=s.map(e);
    if(!b)return value;
    mapped+=b.length;
    return b;
}
void Resident::finish() {
    if(!store)return;
    auto &s=*store;
    reused=reused && s.valid && s.cursor==s.info.count && mapped+Base==s.info.size;
    if(s.weights && reused)
        s.gpu.prefillWeights=std::move(s.weights);
    if(s.writing && s.valid && s.info.count) {
        s.info.sign();
        if(writeAll(s.fd,&s.info,sizeof(s.info),0) && fsync(s.fd)==0 &&
           renameat(s.dir,s.buildingName,s.dir,s.readyName)==0) {
            s.writing=false;
            bytes=s.info.size;
        }
    }
    store.reset();
}
}
