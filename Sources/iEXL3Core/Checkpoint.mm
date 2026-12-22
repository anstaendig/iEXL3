#import <Foundation/Foundation.h>
#include "Checkpoint.hpp"
#include "NGram.hpp"
#include "ShardHeader.hpp"
#include "include/iEXL3.h"
#include <cerrno>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>

extern "C" int iexl3_pack_ng4(const uint8_t *input,size_t count,uint8_t *output,size_t capacity) {
    using namespace iexl3::ng4;
    if(!input || !output || !count || count%Input || capacity!=count/Input*Output) return 1;
    pack(input,output,count/Input);
    return 0;
}

namespace iexl3 {
File::File(const std::string &path) {
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd != -1, "Cannot open " + path + " (" + std::strerror(errno) + ")");
    struct stat s{};
    if (fstat(fd, &s) || !S_ISREG(s.st_mode) || s.st_size < 8) {
        close(fd);
        throw std::runtime_error("Invalid model file " + path);
    }
    length = u64(s.st_size);

    (void)fcntl(fd, F_RDAHEAD, 0);
}
File::~File() { if (fd >= 0) close(fd); }
void File::read(void *dst, u64 offset, size_t count) const {
    require(offset <= length && count <= length - offset, "Read exceeds model file");
    auto *p = static_cast<uint8_t *>(dst);
    while (count) {
        const auto n = ::pread(fd, p, count, off_t(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error(n ? "Model read failed" : "Truncated model file");
        p += n; count -= n; offset += n;
    }
}
void gatherWeights(std::span<const Span> parts,std::span<uint8_t> output,std::span<uint8_t> scratch) {
    require(!parts.empty(),"Missing weight spans");
    const auto *file=parts.front().file;
    u64 lo=parts.front().offset,hi=0;
    size_t remaining=output.size();
    bool same=true;
    for(const auto &part:parts) {
        require(part.file && part.bytes && part.bytes<=remaining &&
                part.offset<=part.file->length && part.bytes<=part.file->length-part.offset,
                "Invalid weight span");
        lo=std::min(lo,part.offset);
        hi=std::max(hi,part.offset+part.bytes);
        remaining-=part.bytes;
        same&=part.file==file;
    }
    require(!remaining,"Incomplete weight spans");
    const bool packed=same && hi-lo==output.size() && scratch.size()>=output.size();
    if(packed)file->read(scratch.data(),lo,output.size());
    for(const auto &part:parts) {
        if(packed)std::memcpy(output.data(),scratch.data()+(part.offset-lo),part.bytes);
        else part.load(output.data());
        output=output.subspan(part.bytes);
    }
}

void Tensor::floats(float *out, size_t count) const {
    require((type == "F16" || type == "BF16") && bytes == count * 2, "Unexpected weight shape or dtype");
    std::vector<uint16_t> buf(count);
    load(buf.data());
    for (size_t i = 0; i < count; ++i)
        out[i] = type == "BF16" ? bf16(buf[i]) : float(std::bit_cast<f16>(buf[i]));
}
void Expert::load(void *dst,u32 part,u32 total) const {
    auto *p = static_cast<uint8_t *>(dst);
    if(prefix%4) {
        require(total==1 && count==1,"Unexpected expert alignment");
        piece[0].load(p);
        std::memmove(p+(prefix&~3u),p+prefix,piece[0].bytes-prefix);
        return;
    }
    if(total>1) {
        if(count==1) {
            const Span &s=piece[0];

            auto cut=[&](u32 i){
                return i==0 ? s.offset : i==total ? s.offset+s.bytes :
                    alignUp(s.offset+(s.bytes*i)/total,4096);
            };
            const u64 start=cut(part),end=cut(part+1);
            s.file->read(p+(start-s.offset),start,end-start);
            return;
        }
        if(part) return;
    }
    for (u32 i = 0; i < count; ++i) { piece[i].load(p); p += piece[i].bytes; }
}
static NSDictionary *dictionary(NSData *data) {
    require(data != nil, "Missing model metadata");
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    require([obj isKindOfClass:NSDictionary.class], "Malformed model JSON");
    return (NSDictionary *)obj;
}
static u64 number(id v) {
    require([v isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID() &&
            [v longLongValue] >= 0 &&
            [v doubleValue] == double([v unsignedLongLongValue]), "Invalid tensor dimension or offset");
    return [v unsignedLongLongValue];
}
bool Checkpoint::loadShard(const std::string &path,bool compact) {
    File *file = files.emplace_back(std::make_unique<File>(path)).get();
    file->index = u32(files.size()-1);
    u64 header = 0;
    file->read(&header, 0, 8);
    require(header > 1 && header <= (32ull << 20) && header <= file->length-8, "Invalid safetensors header length");
    const u64 base = header + 8;
    @autoreleasepool {
        NSMutableData *data = [NSMutableData dataWithLength:header];
        file->read(data.mutableBytes, 8, header);
        auto record=[&](std::string_view name, std::string_view type, auto dims, u64 a, u64 b) {
            require(a <= b && b <= file->length - base, "Tensor lies outside its shard");
            Tensor t;
            t.file = file; t.offset = base + a; t.bytes = b - a; t.type = type;
            u64 size = t.type == "F16" || t.type == "BF16" || t.type == "I16" ? 2 :
                       t.type == "I64" ? 8 : t.type == "I32" || t.type == "F32" ? 4 : 0;
            require(size != 0, "Unsupported safetensors dtype " + t.type);
            for(u64 x:dims) {
                require(x <= (1ull << 30) && (!x || size <= file->length / x), "Oversized tensor");
                t.dims.push_back(u32(x)); size *= x;
            }
            require(size == t.bytes, "Tensor length mismatch");
            require(tensors.emplace(name, std::move(t)).second, "Duplicate tensor");
        };
        if(compact) {
            ShardHeader table({static_cast<const char *>(data.bytes),size_t(header)},config);
            if(!table.scan(file->length-base))return false;
            for(const auto &item:table.experts) {
                Expert &e=experts[item.key];
                require(!e.count,"Duplicate expert");
                if(!expertHalfBits)expertHalfBits=item.rate;
                require(expertHalfBits==item.rate,"Mixed routed expert rates");
                e.piece[0]={file,base+item.first,config.payload(item.rate)};
                e.count=1;
            }
            for(const auto &t:table.tensors)
                record(t.name,t.type,std::span(t.dims).first(t.rank),t.first,t.limit);
            return true;
        }
        NSDictionary *meta = dictionary(data);
        require(meta.count < 150000, "Too many tensor entries");
        for (NSString *name in meta) {
            if ([name isEqualToString:@"__metadata__"] || [name hasPrefix:@"model.visual."]) continue;
            NSDictionary *desc = meta[name];
            require([desc isKindOfClass:NSDictionary.class] && name.length < 256, "Invalid tensor record");
            NSArray *span = desc[@"data_offsets"], *shape = desc[@"shape"];
            NSString *dtype = desc[@"dtype"];
            require([span isKindOfClass:NSArray.class] && span.count == 2 &&
                    [shape isKindOfClass:NSArray.class] && shape.count <= 5 &&
                    [dtype isKindOfClass:NSString.class], "Invalid tensor descriptor");
            u64 a = number(span[0]), b = number(span[1]);
            std::array<u64,5> dims{};
            size_t rank=0;
            for (id dim in shape)dims[rank++]=number(dim);
            record(name.UTF8String,dtype.UTF8String,std::span(dims).first(rank),a,b);
        }
    }
    return true;
}
void Checkpoint::loadPackedTable(const std::string &path) {
    File *file=files.emplace_back(std::make_unique<File>(path)).get();
    file->index=u32(files.size()-1);
    char magic[8];
    file->read(magic,0,sizeof(magic));
    require(file->length==ng4::FileBytes && !std::memcmp(magic,ng4::Magic,sizeof(magic)),
            "Invalid IEXL3 n-gram table");
    const auto ng=layer(1)+"ple.ple_embedding.ngram_embedding.";
    u64 offset=8;
    auto add=[&](const std::string &key,const char *type,std::vector<u32> shape,u64 bytes) {
        Tensor tensor{{file,offset,bytes},type,std::move(shape)};
        require(tensors.emplace(ng+key,std::move(tensor)).second,"More than one n-gram table");
        offset+=bytes;
    };
    add("head_bias","F16",{16,Head},4096);
    add("head_offsets","I64",{16},128);
    add("head_vocab_sizes","I64",{16},128);
    add("layer_multipliers","I64",{3},24);
    for(u32 i=0;i<128;i++)add("shard_"+std::to_string(i)+".ng4","I16",
                                {1250028,33},1250028ull*ng4::Output);
    require(offset==file->length,"Invalid packed n-gram offsets");
    packedTable=true;
}
static bool sections(id value) {
    if(![value isKindOfClass:NSArray.class] || [value count]!=3) return false;
    const long long expected[]={11,11,10};
    for(NSUInteger i=0;i<3;i++) {
        id n=value[i];
        if(![n isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)n)==CFBooleanGetTypeID() ||
           [n doubleValue]!=double(expected[i]) || strcmp([n objCType],@encode(double))==0) return false;
    }
    return true;
}
ModelConfig ModelConfig::parse(std::string_view json) {
    auto root=dictionary([NSData dataWithBytes:json.data() length:json.size()]);
    NSDictionary *t=root[@"text_config"] ?: root;
    NSDictionary *q=root[@"quantization_config"];
    require([t isKindOfClass:NSDictionary.class] && [q isKindOfClass:NSDictionary.class] &&
            ([root[@"model_type"] isEqual:@"qwen4_moe"] ||
             (t==root && [root[@"model_type"] isEqual:@"qwen4_moe_text"])) &&
            [q[@"quant_method"] isEqual:@"exl3"] && [q[@"codebook"] isEqual:@"mul1"],
            "Expected Qwen4 MoE text with EXL3 mul1 weights");
    require(!t[@"model_type"] || [t[@"model_type"] isEqual:@"qwen4_moe_text"] ||
            (t==root && [t[@"model_type"] isEqual:@"qwen4_moe"]),"Unsupported text model_type");
    auto field=[&](NSString *key) -> u32 {
        NSNumber *n=t[key];
        require([n isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)n)!=CFBooleanGetTypeID() &&
                n.doubleValue>=0 && n.doubleValue<=UINT32_MAX && n.doubleValue==n.unsignedIntValue,
                std::string("Invalid or missing integer ")+key.UTF8String);
        return n.unsignedIntValue;
    };
    ModelConfig c;
    c.hidden=field(@"hidden_size");
    c.layers=field(@"num_hidden_layers");
    c.experts=field(@"num_experts");
    c.ff=field(@"moe_intermediate_size");
    c.vocab=field(@"vocab_size");
    c.interval=field(@"full_attention_interval");
    c.maxPositions=field(@"max_position_embeddings");
    c.active=field(@"num_experts_per_tok");
    c.attentionHeads=field(@"num_attention_heads");
    c.kvHeads=field(@"num_key_value_heads");
    c.linearKeys=field(@"linear_num_key_heads");
    c.linearValues=field(@"linear_num_value_heads");
    c.validate();
    c.hasMtp=t[@"mtp_num_hidden_layers"] && field(@"mtp_num_hidden_layers")!=0;
    if(c.hasMtp) {
        NSDictionary *mtp=t[@"mtp"];
        require(field(@"mtp_num_hidden_layers")==1 && [mtp isKindOfClass:NSDictionary.class] &&
                [mtp[@"num_hidden_layers"] isEqual:@1] && [mtp[@"layer_types"] isEqual:@[@"full_attention"]] &&
                [mtp[@"rope_theta"] isEqual:@10000000] && [mtp[@"hybrid"] isEqual:@YES] &&
                [t[@"mtp_use_dedicated_embeddings"] isEqual:@NO],"Unsupported MTP layout");
    }
    auto fixed=[&](NSString *key,u32 expected) {
        require(field(key)==expected,std::string("Unsupported ")+key.UTF8String+" (expected "+std::to_string(expected)+")");
    };
    fixed(@"shared_expert_intermediate_size",c.ff);
    fixed(@"hc_count",streams);
    fixed(@"hc_lowrank",256);
    fixed(@"head_dim",headDim);
    fixed(@"linear_key_head_dim",linearDim);
    fixed(@"linear_value_head_dim",linearDim);
    fixed(@"linear_conv_kernel_dim",4);
    fixed(@"indexer_head_dim",indexDim);
    fixed(@"indexer_budget",indexBudget);
    fixed(@"indexer_compress_ratio",indexRatio);
    fixed(@"indexer_kv_heads",1);
    fixed(@"indexer_n_heads",4);
    fixed(@"ple_embed_dim",pleWidth);
    fixed(@"ple_conv_kernel_size",4);
    fixed(@"heads_per_ngram",8);
    fixed(@"ngram_size",3);
    fixed(@"split_ngram_parts",128);
    fixed(@"ngram_vocab_size_base",10000000);
    fixed(@"make_ngram_vocab_size_divisible_by",512);
    fixed(@"eos_token_id",eos);
    fixed(@"bos_token_id",eos);
    require([t[@"ple_layer_ids"] isEqual:@[@2]],"Expected ple_layer_ids [2]");
    require([t[@"hidden_act"] isEqual:@"silu"] && [t[@"output_gate_type"] isEqual:@"sigmoid"] &&
            [t[@"rms_norm_eps"] isEqual:@1e-6] && [t[@"attention_bias"] isEqual:@NO] &&
            [t[@"tie_word_embeddings"] isEqual:@NO],"Unsupported activation, normalization, attention bias or tied embeddings");
    NSDictionary *rope=t[@"rope_parameters"];
    require([rope isKindOfClass:NSDictionary.class] && [rope[@"rope_type"] isEqual:@"default"] &&
            [rope[@"rope_theta"] isEqual:@10000000] && [rope[@"partial_rotary_factor"] isEqual:@0.25] &&
            [t[@"partial_rotary_factor"] isEqual:@0.25] &&
            (!rope[@"mrope_interleaved"] || rope[@"mrope_interleaved"]==(__bridge id)kCFBooleanTrue) &&
            (!rope[@"mrope_section"] || sections(rope[@"mrope_section"])),"Unsupported rotary parameters");
    NSArray *types=t[@"layer_types"];
    require([types isKindOfClass:NSArray.class] && types.count==c.layers,"Invalid layer_types length");
    for(u32 i=0;i<c.layers;i++)
        require([types[i] isEqual:(c.attention(i) ? @"full_attention" : @"linear_attention")],
                "Unsupported layer_types at layer "+std::to_string(i));
    return c;
}
static ModelConfig readModelConfig(const std::string &path) {
    @autoreleasepool {
        File file(path+"/config.json");
        require(file.length<=1024*1024,"Oversized config.json");
        std::string json(file.length,'\0');
        file.read(json.data(),0,json.size());
        return ModelConfig::parse(json);
    }
}
Checkpoint::Checkpoint(const std::string &path,Reader reader) : config(readModelConfig(path)) {
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:path.c_str()];
        auto *items = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil];
        NSArray *ordered = [items sortedArrayUsingSelector:@selector(compare:)];

        bool compact=reader!=Reader::json;
        for(;;) {
            bool complete=true;
            if(compact)experts.resize(config.layers*config.experts);
            for (NSString *item in ordered) {
                if ([item isEqualToString:@"ngram.ng4"]) {
                    loadPackedTable(path + "/ngram.ng4");
                    continue;
                }
                const bool model=[item hasPrefix:@"model-"] && [item hasSuffix:@".safetensors"];
                if(model || [item isEqualToString:@"ngram_embedding.safetensors"]) {
                    require(files.size() < 12, "Unexpected number of shards");
                    if(!loadShard(path + "/" + item.UTF8String,model && compact)) {
                        complete=false;
                        break;
                    }
                }
            }
            if(complete)break;
            require(reader!=Reader::compact,"Unexpected safetensors header layout");
            compact=false;
            tensors.clear();experts.clear();files.clear();expertHalfBits=0;packedTable=false;
        }
        if(compact) {
            require(std::all_of(experts.begin(),experts.end(),[](const auto &e){return e.count==1;}),
                    "Missing packed expert");
            for(const auto &pair:tensors)
                require(pair.first.find(".experts.")==std::string::npos,"Duplicate expert record");
        }
        indexExperts();
        indexEmbeddings();

        std::erase_if(tensors, [](const auto &kv) { return kv.first.find(".experts.") != std::string::npos; });
        tensors.rehash(0);
    }
}
const Tensor &Checkpoint::get(const std::string &key) const {
    const auto it = tensors.find(key);
    if (it == tensors.end()) throw std::runtime_error("Missing tensor " + key);
    return it->second;
}
const Tensor &Checkpoint::get(const std::string &key, std::vector<u32> shape) const {
    const auto &t = get(key);
    if (t.dims != shape) throw std::runtime_error("Wrong dimensions for " + key);
    return t;
}
Projection Checkpoint::linear(const std::string &key, u32 k, u32 n) const {
    Projection p{};
    p.k = k; p.n = n;
    if (tensors.contains(key+".weight")) {
        p.weight = get(key+".weight", {n,k});
        require(p.weight.type=="F16" || p.weight.type=="BF16", "Invalid dense weight " + key);
    } else {
        const auto &w = get(key+".trellis");
        require(w.type == "I16" && w.dims.size()==3 && w.dims[0]==k/16 && w.dims[1]==n/16 &&
                w.dims[2] >= 16 && w.dims[2] <= 128 && !(w.dims[2]%8), "Invalid trellis " + key);
        p.weight = w; p.halfBits = w.dims[2]/8;
        p.left = get(key+".suh", {k}); p.right = get(key+".svh", {n});
        require(p.left.type=="F16" && p.right.type=="F16" && get(key+".mul1").type=="I32",
                "Unsupported codebook or diagonal factors");
    }
    return p;
}
void Checkpoint::indexExperts() {
    experts.resize(config.layers * config.experts);
    for (u32 l = 0; l < config.layers; ++l) for (u32 e = 0; e < config.experts; ++e) {
        auto &ex = experts[l*config.experts+e];
        if(ex.count)continue;
        std::string key = layer(l)+"mlp.experts."+std::to_string(e)+".";
        for (const char *name : {"down_proj","gate_proj","up_proj"}) {
            const bool down = *name == 'd';
            auto p = linear(key + name, down ? config.ff : config.hidden, down ? config.hidden : config.ff);
            if (!expertHalfBits) expertHalfBits = p.halfBits;
            require(p.halfBits == expertHalfBits && p.halfBits >= 4 && p.halfBits <= 12, "Mixed or unsupported routed expert rates");
            const auto &marker = get(key+name+".mul1");
            require(p.left.file == p.weight.file && p.right.file == p.left.file && marker.file == p.left.file &&
                    p.right.offset == p.left.offset+p.left.bytes && marker.offset == p.right.offset+p.right.bytes &&
                    marker.bytes == 4 && p.weight.offset == marker.offset+4, "Unexpected EXL3 projection packing");
            Span span{p.left.file,p.left.offset,p.left.bytes+p.right.bytes+4+p.weight.bytes};
            if (ex.count && ex.piece[ex.count-1].file == span.file &&
                ex.piece[ex.count-1].offset + ex.piece[ex.count-1].bytes == span.offset)
                ex.piece[ex.count-1].bytes += span.bytes;
            else ex.piece[ex.count++] = span;
        }
    }
    slotBytes = expertBytes = config.payload(expertHalfBits);
    for(auto &expert:experts) expert.ioBytes=expertBytes;
}
void Checkpoint::alignExperts(bool realign) {

    constexpr u32 page=4096;
    for(auto &e : experts) {
        auto &s=e.piece[0];
        if(e.count!=1 || (s.offset%4 && !realign))continue;
        const u32 prefix=s.offset%page;
        const u64 bytes=alignUp(s.bytes+prefix,page);
        if(s.offset-prefix+bytes>s.file->length)continue;
        e.prefix=prefix; e.ioBytes=u32(bytes);
        s.offset-=prefix; s.bytes=bytes;
        slotBytes=std::max(slotBytes,u32(bytes));
    }
}
void Checkpoint::indexEmbeddings() {
    const std::string base = "model.language_model.embed_tokens";
    const u32 blocks=config.hidden/256;
    tokens = get(base+".trellis");
    require(tokens.type=="I16" && tokens.dims.size()==2 && tokens.dims[0]==config.vocab &&
            tokens.dims[1]>blocks && (tokens.dims[1]-blocks)%(config.hidden/16)==0 && tokens.dims[1]<=blocks*129, "Bad token table");
    tokenBits = (tokens.dims[1]-blocks)/(config.hidden/16);
    signs.resize(config.hidden);
    get(base+".signs",{blocks,256}).floats(signs.data(),config.hidden);
    auto ng = layer(1)+"ple.ple_embedding.ngram_embedding.";
    auto vector = [&](const char *key, auto &out) {
        auto &v = get(ng+key, {u32(out.size())});
        require(v.type == "I64", "Bad n-gram metadata");
        v.load(out.data());
    };
    vector("head_offsets", hashes.base); vector("head_vocab_sizes", hashes.size);
    vector("layer_multipliers", hashes.multiplier);
    for (u32 h = 0; h < 16; ++h)
        require(hashes.size[h] && hashes.size[h] <= 160003584 &&
                hashes.base[h] <= 160003584 - hashes.size[h], "Bad n-gram head range");
    get(ng+"head_bias", {16,Head}).floats(bias.data(),bias.size());
    for (u32 i = 0; i < 128; ++i) {
        ngrams[i] = get(ng+"shard_"+std::to_string(i)+(packedTable ? ".ng4" : ".trellis"),
                        {1250028,packedTable ? 33u : 65u});
        require(ngrams[i].type=="I16", "Expected a supported n-gram table");
    }
}
void Checkpoint::bypassFileCache() const {

    for(const auto &file : files) {
        bool routed=false;
        for(const auto &e : experts)
            for(u32 j=0;j<e.count;++j) if(e.piece[j].file==file.get())routed=true;
        if(routed) require(fcntl(file->fd,F_NOCACHE,1)==0,"F_NOCACHE failed");
    }
}
void Checkpoint::loadDraft(const std::string &folder) {
    loadShard(folder+"/mtp"+std::to_string(expertHalfBits/2)+".safetensors");
}
void Checkpoint::tokenEmbedding(u32 id,float *x) const {
    require(id < config.vocab, "Out-of-vocabulary token");
    uint16_t src[16*129];
    tokens.file->read(src,tokens.offset + u64(id)*tokens.dims[1]*2,tokens.dims[1]*2);
    for (u32 g = 0; g < config.hidden/256; ++g) {
        float *v = x + g*256;
        ring<256>(src + g*(16*tokenBits+1), tokenBits, v);
        hadamard<256>(v);
        for (u32 i = 0; i < 256; ++i) v[i] *= signs[g*256+i];
    }
}
void Checkpoint::embeddings(u32 id, u32 prev, u32 prev2, float *x, float *ple, u32 lanes) const {
    tokenEmbedding(id,x);
    for (u32 s = 1; s < Streams; ++s) std::copy_n(x, config.hidden, x+s*config.hidden);
    lexicalRows(id,prev,prev2,ple,lanes);
}
void Checkpoint::lexicalRows(u32 id,u32 prev,u32 prev2,float *ple,u32 lanes) const {
    const auto rows = hashes.rows(id, prev, prev2);
    const auto load=[&](u32 h) {
        uint16_t src[65];
        const auto &t = ngrams[rows[h]/1250028];
        const auto bytes=packedTable ? ng4::Output : ng4::Input;
        t.file->read(src,t.offset + (rows[h]%1250028)*bytes,bytes);
        if(packedTable)ng4::expand(reinterpret_cast<const uint8_t *>(src),ple+h*Head);
        else ring<Head>(src,8,ple+h*Head);
        for (u32 j = h*Head; j < (h+1)*Head; ++j) ple[j] += bias[j];
    };
    if(lanes<2) {
        for(u32 h=0;h<16;++h)load(h);
        return;
    }
    std::exception_ptr failure;
    std::mutex guard;
    const auto readLane=[&](u32 lane) {
        try { for(u32 h=lane;h<16;h+=lanes)load(h); }
        catch(...) {
            std::lock_guard lock(guard);
            if(!failure)failure=std::current_exception();
        }
    };
    const auto *run=&readLane;
    dispatch_apply(lanes,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t lane) { (*run)(u32(lane)); });
    if(failure)std::rethrow_exception(failure);
}
}
