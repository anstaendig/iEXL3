#include "Metal.hpp"
#include "include/iEXL3.h"
#include <random>
#include <cstdio>

namespace iexl3 {

void testLexicalGate(GPU &gpu) {
    constexpr float factors[]={-1.f,0.f,1.f,-1.f/64,1.f/64,-1e-10f,1e-10f,-1.f/4096};
    constexpr u32 groups=std::size(factors);
    auto key=gpu.buffer(groups*Hidden*4),query=gpu.buffer(key.length);
    auto value=gpu.buffer(groups/4*Hidden*4),output=gpu.buffer(key.length);
    auto *x=static_cast<float *>(key.contents);
    auto *q=static_cast<float *>(query.contents);
    auto *v=static_cast<float *>(value.contents);
    auto *y=static_cast<float *>(output.contents);
    for(u32 i=0;i<groups*Hidden;++i) {
        x[i]=(i&1) ? -1.f : 1.f;
        q[i]=x[i]*factors[i/Hidden];
        y[i]=NAN;
        if(i<groups/4*Hidden)v[i]=(int(i%37)-18)/16.f;
    }
    gpu.begin();
    gpu.launch("ple_gate",grid(groups),32,key,query,value,output);
    gpu.sync();
    for(u32 j=0;j<groups;++j) {
        const double dot=factors[j]*std::sqrt(double(Hidden));
        const double root=std::sqrt(std::max(std::abs(dot),1e-6));
        const double gate=1.0/(1.0+std::exp(dot<0 ? root : dot>0 ? -root : 0));
        for(u32 i=0;i<Hidden;++i) {
            double expected=gate*v[(j/4)*Hidden+i];
            require(std::abs(y[j*Hidden+i]-expected)<2e-5,"Metal n-gram gate mismatch");
        }
    }
}
void testCodebook(GPU &gpu) {
    auto output=gpu.buffer(65536*4);
    auto src=gpu.buffer(64*4);
    std::mt19937 rng(358);
    auto *w=(u32 *)src.contents;
    auto *y=(float *)output.contents;
    gpu.begin(); gpu.launch("code_check",grid(2048),32,output); gpu.sync();
    for(u32 i=0;i<65536;i++) {
        if(y[i]!=mul1(i)) throw std::runtime_error("mul1 mismatch at state "+std::to_string(i));
    }
    for(u32 bits=4;bits<=16;bits++) {
        for(u32 i=0;i<bits*4;i++) w[i]=rng();
        gpu.begin(); gpu.launch("decode_check",grid(8),32,src,output,bits); gpu.sync();
        for(u32 i=0;i<256;i++) require(y[i]==mul1(tileState(w,bits,i)),"Trellis ring boundary mismatch");
    }
}
static bool testVisionAttention(GPU &gpu) {
    auto wide=gpu.optionalKernel("vit_attention72",128);
    if(!wide)return false;
    std::mt19937 gen(349);
    constexpr u32 width=72;
    struct Params { u32 tokens,heads,columns; float scale; };
    for(u32 tokens:{19u,256u,1024u}) @autoreleasepool {
        const u32 heads=tokens==1024 ? 2 : 16;
        const Params p{tokens,heads,width,1.f/std::sqrt(float(width))};
        const size_t count=size_t(tokens)*heads*width,bytes=count*sizeof(float);
        auto values=gpu.buffer(3*bytes);
        auto *data=static_cast<float *>(values.contents);
        for(size_t i=0;i<3*count;i++)data[i]=i<width ? 0.f : float(int(gen()%8193)-4096)/2048;
        auto control=gpu.buffer(bytes+256),result=gpu.buffer(bytes+256);
        std::memset(control.contents,0x55,control.length);
        std::memset(result.contents,0xff,result.length);
        const Binding k{values,bytes},v{values,2*bytes};
        gpu.begin();
        gpu.launch("vit_attention",grid((tokens+3)/4,heads),128,values,k,v,control,p);
        gpu.launch(wide,grid((tokens+15)/16,heads),128,values,k,v,result,p);
        gpu.sync();
        require(!std::memcmp(control.contents,result.contents,bytes),"Metal vision attention mismatch");
        auto *tail=static_cast<uint8_t *>(result.contents)+bytes;
        for(size_t i=0;i<256;i++)require(tail[i]==0xff,"Invalid vision attention write");
    }
    return true;
}

static bool testAccumulation(GPU &gpu) {
    auto acc=gpu.optionalKernel("gdn_accumulate",32);
    auto finish=gpu.optionalKernel("gdn_consolidate",32);
    if(!acc || !finish)return false;
    std::mt19937 rng(48197);
    const auto &c=gpu.config;
    const auto stateBytes=c.linearValues*128*128*4;
    const auto deltaBytes=(c.linearValues+c.linearKeys*128+c.valueWidth())*4;
    auto b=[&](size_t n){return gpu.buffer(n);};
    Buffer x=b(c.qkvWidth()*16),f=b(c.linearValues*16),g=b(f.length);
    Buffer initial=b(stateBytes),actual=b(stateBytes),expected=b(stateBytes);
    Buffer batchFull=b(stateBytes),first=b(stateBytes);
    Buffer y=b(c.valueWidth()*16+256),control=b(y.length);
    auto fill=[&](Buffer buf,float scale,float base) {
        auto dst=static_cast<float *>(buf.contents);
        for(u32 j=0;j<buf.length/4;++j)dst[j]=base+float(int(rng()%2049)-1024)*scale;
    };
    auto same=[&](Buffer a,Buffer b,size_t bytes,const char *label) {
        require(a.length>=bytes && b.length>=bytes && !std::memcmp(a.contents,b.contents,bytes),label);
    };
    auto pad=[&](Buffer a){std::memset(a.contents,0x53,a.length);};
    auto guard=[&](Buffer a,size_t valid) {
        auto data=static_cast<uint8_t *>(a.contents);
        for(size_t j=valid;j<a.length;++j)require(data[j]==0x53,"GDN tail overwritten");
    };
    const auto groups=grid(c.valueWidth()/8);
    for(u32 limit:{4u,8u,12u}) {
        Buffer active=b(limit*deltaBytes+256),other=b(active.length);
        u32 pending=0,appends=0,swaps=0,finals=0;
        fill(initial,1.f/2048,0);
        std::memcpy(actual.contents,initial.contents,stateBytes);
        std::memcpy(expected.contents,initial.contents,stateBytes);
        for(auto pair:std::array<std::array<u32,2>,20>{{
            {2,1},{3,2},{2,2},{4,3},{4,4},{3,2},{2,1},{2,1},{4,1},{3,3},
            {4,4},{4,4},{4,4},{4,4},{2,2},{3,1},{1,1},{4,3},{4,2},{1,1}}}) {
            const auto [width,keep]=pair;
            const bool append=width>1 && pending>0 && pending+width<=limit;
            if(append)++appends;
            if(width>1 && pending && !append)++swaps;
            if(width==1 && pending)++finals;
            std::memcpy(first.contents,expected.contents,stateBytes);
            std::memcpy(initial.contents,actual.contents,stateBytes);
            pad(other);
            pad(control);
            pad(y);
            std::memset(static_cast<uint8_t *>(active.contents)+pending*deltaBytes,0x53,active.length-pending*deltaBytes);
            fill(x,1.f/8192,0);
            fill(f,1.f/4096,.75f);
            fill(g,1.f/2048,.5f);
            Run p{width};
            p.saveFirst=width-1;
            gpu.begin();
            gpu.launch("gdn_values",groups,32,x,f,g,first,control,Run{width});
            gpu.launch(acc,groups,32,x,f,g,actual,y,p,active,other,pending,append ? pending : 0u);
            gpu.launch("gdn_values",groups,32,x,f,g,expected,batchFull,Run{keep});
            gpu.sync();
            same(y,control,y.length,"Accumulated GDN output changed");
            guard(y,c.valueWidth()*4*width);
            guard(active,(pending+(append ? width : 0))*deltaBytes);
            guard(other,(!append && width>1 ? width : 0)*deltaBytes);
            if(append) {
                same(initial,actual,stateBytes,"Unexpected state store");
                pending+=keep;
            } else if(width>1) {
                std::swap(active,other);
                pending=keep;
            } else pending=0;
            require(pending<=limit,"Recorded updates exceeded capacity");
            std::memcpy(batchFull.contents,actual.contents,stateBytes);
            if(pending) {
                gpu.begin();
                gpu.launch(finish,groups,32,batchFull,active,pending);
                gpu.sync();
            }
            same(expected,batchFull,stateBytes,"Accumulated recurrent state differs");
        }
        require(appends && swaps && finals==2 && !pending,"Missing accumulation case");
    }
    return true;
}

static bool testPromptAttention(GPU &gpu) {
    auto prompt=gpu.optionalKernel("qsa_prompt",32);
    if(!prompt)return false;
    const u32 heads=gpu.config.attentionHeads;
    constexpr u32 rows=128,position=2031;
    auto q=gpu.buffer(rows*heads*512*sizeof(float));
    auto kv=gpu.buffer((position+rows)*gpu.config.kvHeads*512*sizeof(_Float16));
    auto ids=gpu.buffer(rows*512*sizeof(u32));
    auto control=gpu.buffer(rows*heads*258*sizeof(float));
    auto result=gpu.buffer(control.length);
    std::mt19937 gen(394);
    auto value=[&](){return float(int(gen()%8193)-4096)/1024;};
    for(size_t i=0;i<q.length/sizeof(float);++i)
        static_cast<float *>(q.contents)[i]=i%(512*heads)<512 ? 0.f : value();
    for(size_t i=0;i<kv.length/sizeof(_Float16);++i)
        static_cast<_Float16 *>(kv.contents)[i]=_Float16(value());
    for(u32 row=0;row<rows;++row)for(u32 j=0;j<512;++j)
        static_cast<u32 *>(ids.contents)[row*512+j]=j+u32(j>=row && (position+row+1)/4>512);
    for(u32 start:{0u,position}) {
        const Run p{rows,start,4096,0,0,0,1};
        std::memset(result.contents,0xff,result.length);
        gpu.begin();
        gpu.launch("qsa_attention_4",grid(heads/4,rows),32,q,kv,ids,control,p);
        gpu.launch(prompt,grid(heads/4,rows),32,q,kv,ids,result,p);
        gpu.sync();
        require(!std::memcmp(control.contents,result.contents,result.length),"Metal prompt attention mismatch");
    }
    return true;
}
static bool testShortlist(GPU &gpu) {
    constexpr u32 groups=8,tiles=2,take=32;
    auto pool=gpu.optionalKernel("sieve_page_score",128);
    auto rank=gpu.optionalKernel("sieve_top_pages8",32*groups);
    auto project=gpu.optionalKernel("sieve_project2",256/tiles);
    if(!pool || !rank || !project)return false;
    std::mt19937 rng(193);
    constexpr u32 pages=41,cut=19,height=128*pages,total=Vocab/128;
    auto peaks=gpu.buffer(total*4),chosen=gpu.buffer(take*4+4);
    auto *scores=static_cast<float *>(peaks.contents);
    auto *ids=static_cast<u32 *>(chosen.contents);
    auto confirm=[&](u32 count) {
        std::vector<u32> order(count);
        for(u32 i=0;i<count;i++)order[i]=i;
        std::partial_sort(order.begin(),order.begin()+take,order.end(),[&](u32 a,u32 b) {
            return scores[a]!=scores[b] ? scores[a]>scores[b] : a<b;
        });
        std::sort(order.begin(),order.begin()+take);
        require(std::equal(order.begin(),order.begin()+take,ids) && ids[take]==~0u,"Wrong draft shortlist");
    };
    for(u32 j=0;j<4;j++) {
        for(u32 i=0;i<total;i++)scores[i]=j==0 ? (i&1 ? -0.f : 0.f) : j==1 ? float(i/8) :
            j==2 ? -float((i%8)+1) : float(int(rng()%2049)-1024);
        std::memset(ids,255,chosen.length);
        gpu.begin();
        gpu.launch(rank,grid(1),32*groups,peaks,chosen,std::array<u32,2>{total,take});
        gpu.sync();
        confirm(total);
    }
    auto signs=gpu.buffer(height*256),scale=gpu.buffer(height*4),x=gpu.buffer(Hidden*4);
    auto bits=gpu.buffer(64*16),mag=gpu.buffer(64*4),out=gpu.buffer(height*4),expected=gpu.buffer(pages*4);
    auto a=gpu.buffer(cut*128*Hidden/2),b=gpu.buffer((pages-cut)*128*Hidden/2);
    auto all=gpu.buffer(pages*4),svh=gpu.buffer(height*2);
    auto old=gpu.buffer(2*pages*sizeof(Choice)),sample=gpu.buffer((2*take+1)*sizeof(Choice));
    auto fill=[&](Buffer buf){for(u32 i=0;i<buf.length/4;i++)static_cast<u32 *>(buf.contents)[i]=rng();};
    fill(a);fill(b);fill(signs);
    for(u32 i=0;i<height;i++) {
        static_cast<float *>(scale.contents)[i]=float(1+rng()%64)/512.f;
        static_cast<f16 *>(svh.contents)[i]=i&1 ? .125f : -.125f;
    }
    for(u32 i=0;i<pages;i++)static_cast<u32 *>(all.contents)[i]=i;
    for(u32 i=0;i<Hidden;i++)static_cast<float *>(x.contents)[i]=float(int(rng()%513)-256)/256.f;
    std::memset(ids,255,chosen.length);
    std::memset(sample.contents,255,sample.length);
    gpu.begin();
    gpu.launch("sieve_input",grid(64),32,x,bits,mag);
    gpu.launch("sieve_score",grid(height/8),128,signs,scale,bits,mag,out);
    gpu.launch("sieve_max",grid(pages),32,out,expected);
    gpu.launch(pool,grid(pages),128,signs,scale,bits,mag,peaks);
    gpu.launch(rank,grid(1),32*groups,peaks,chosen,std::array<u32,2>{pages,take});
    for(u32 start : {0u,cut}) {
        const u32 n=start ? pages-cut : cut;
        gpu.launch("sieve_exl8",grid(8,n),32,start ? b : a,x,Binding{out,size_t(start)*128*4},
                   Meta{Hidden,n*128,8,height,1,start*128},Binding{all,size_t(start)*4});
    }
    gpu.launch("sieve_best",grid(pages),32,out,all,svh,old,0u);
    gpu.sync();
    require(!std::memcmp(expected.contents,scores,expected.length),"Draft page scores changed");
    confirm(pages);
    gpu.begin();
    gpu.launch(project,grid(take),256/tiles,a,b,x,chosen,std::array<u32,2>{cut*128,height},svh,sample);
    gpu.sync();
    auto *ref=static_cast<Choice *>(old.contents);
    auto *actual=static_cast<Choice *>(sample.contents);
    for(u32 j=0;j<take;j++)
        require(!std::memcmp(ref+2*ids[j],actual+2*j,2*sizeof(Choice)),"Draft projection changed");
    require(actual[2*take].token==~0u,"Draft projection overflow");
    return true;
}

static u32 testProjection(GPU &gpu) {
    u32 panels=0;
    std::mt19937 rng(197);
    constexpr u32 n=256,k=256,rows=69;
    auto x=gpu.buffer(k*rows*4), y=gpu.buffer(n*rows*4);
    auto lhs=gpu.buffer(k*2), rhs=gpu.buffer(n*2);
    auto t=gpu.buffer(k*n*2), tmp=gpu.buffer(k*n*4), raw=gpu.buffer(k*n*2);
    auto *a=(float *)x.contents,*b=(float *)y.contents;
    auto *l=(f16 *)lhs.contents,*r=(f16 *)rhs.contents;
    for(u32 i=0;i<k*rows;i++) a[i]=float(f16(int(rng()%201-100)*0.01f));
    for(u32 i=0;i<k;i++) l[i]=(rng()&1) ? 1.f : -1.f;
    for(u32 i=0;i<n;i++) r[i]=(rng()&1) ? 0.125f : -0.125f;
    std::vector<float> expected(k*n), first(k), reference(n);
    for(u32 rate=2;rate<=16;rate++) @autoreleasepool {
        auto words=(u32 *)raw.contents;
        for(u32 i=0;i<k*n*rate/64;i++) words[i]=rng();
        Meta m{k,n,rate,0,n,16};
        gpu.begin();
        gpu.unpack(m,raw,lhs,{rhs,0},tmp,t);
        gpu.sync();
        for(u32 i=0;i<k;i++) first[i]=a[i]*l[i];
        for(u32 i=0;i<k;i+=128) hadamard<128>(&first[i]);
        std::fill(reference.begin(),reference.end(),0);

        for(u32 j=0;j<n/16;j++) for(u32 i=0;i<k/16;i++) {
            float tile[256];
            decodeTile(words+(i*(n/16)+j)*4*rate,rate,tile);
            for(u32 row=0;row<16;row++) for(u32 c=0;c<16;c++)
                reference[j*16+row]+=tile[row*16+c]*first[i*16+c];
        }
        for(u32 i=0;i<n;i+=128) hadamard<128>(&reference[i]);
        for(u32 i=0;i<n;i++) reference[i]*=r[i];
        if(rate>=4 && rate<=12) {
            Matrix direct;
            direct.k=k;direct.n=n;direct.rate=rate;direct.slice=n;
            direct.loadVectors(gpu);
            direct.suh=lhs; direct.svh=rhs;direct.w=raw;direct.rotated=tmp;
            gpu.begin();
            direct(gpu,x,y,IEXL3_MAX_BLOCK);
            gpu.sync();
            for(u32 i=0;i<n;i++)require(std::abs(b[i]-reference[i])<0.00004f,
                                         "Native vocabulary projection disagrees with scalar transform");
            std::vector<float> batched(b,b+n*IEXL3_MAX_BLOCK);
            gpu.begin();
            for(u32 j=0;j<IEXL3_MAX_BLOCK;j++)direct.apply(gpu,{x,j*k*4},{y,j*n*4},1);
            gpu.sync();
            require(std::equal(batched.begin(),batched.end(),b),"Native vocabulary row stride mismatch");
            for(u32 count=2;count<IEXL3_MAX_BLOCK;++count) {
                std::fill_n(b,count*n,NAN);
                gpu.begin();
                direct(gpu,x,y,count);
                gpu.sync();
                require(std::equal(batched.begin(),batched.begin()+count*n,b),"Vocabulary projection mismatch");
            }
        }
        for(u32 bits : {16,8,6,5,4}) {
            Matrix mat;
            mat.kind=bits; mat.k=k; mat.n=n;
            mat.loadVectors(gpu);
            mat.mm=gpu.kernel("gemm"+std::to_string(bits));
            mat.w=bits==16 ? t : gpu.buffer(n*k*2);
            m.kind=bits;
            gpu.begin();
            if(bits!=16) gpu.launch("pack_resident",grid(n*k/32),32,t,mat.w,m);
            mat(gpu,x,y,1);
            gpu.sync();
            double e2=0,n2=0;
            for(u32 i=0;i<n;i++) {
                e2+=std::pow(reference[i]-b[i],2); n2+=std::pow(reference[i],2);
            }
            require(std::sqrt(e2/n2)<(bits==16 ? 0.001 : bits==8 ? 0.015 : bits==6 ? 0.035 : bits==5 ? 0.065 : 0.13),"Projection reconstruction error");
            gpu.begin();
            mat(gpu,x,y,rows); gpu.sync();
            std::vector<float> mm(b,b+rows*n);

            if(auto pipeline=gpu.tensorKernel(bits)) {
                std::fill_n(b,rows*n,NAN);
                gpu.begin();
                gpu.launch(pipeline,grid(n/32,(rows+31)/32),128,mat.w,x,y,Meta{k,n,0,n,rows,bits});
                gpu.sync();
                for(u32 i=0;i<rows*n;i++)
                    require(std::abs(b[i]-mm[i])<0.008f,"TensorOps and SIMD matrices disagree");
                if(auto panel=gpu.tensorKernel(bits,true)) {
                    std::vector<float> expected(b,b+rows*n);
                    for(u32 height : {37u,rows}) {
                        std::fill_n(b,rows*n,NAN);
                        gpu.begin();
                        gpu.launch(panel,grid(n/64,(height+63)/64),128,mat.w,x,y,Meta{k,n,0,n,height,bits});
                        gpu.sync();
                        require(!std::memcmp(b,expected.data(),height*n*sizeof(float)),"Tensor panel mismatch");
                        for(u32 i=height*n;i<rows*n;++i)require(std::isnan(b[i]),"Invalid tensor panel write");
                    }
                    panels|=1u<<bits;
                }
            }
            gpu.begin();
            for(u32 i=0;i<rows;i++) mat.apply(gpu,{x,i*k*4},{y,i*n*4},1);
            gpu.sync();
            for(u32 i=0;i<n*rows;i++) require(std::abs(b[i]-mm[i])<0.008f,"Matrix tile and decode disagree");
            const std::vector<float> scalar(b,b+IEXL3_MAX_BLOCK*n);
            for(u32 count=2;count<=IEXL3_MAX_BLOCK;++count) {
                std::fill_n(b,count*n,NAN);
                gpu.begin();
                mat(gpu,x,y,count);
                gpu.sync();
                require(std::equal(scalar.begin(),scalar.begin()+count*n,b),"Batched dense projection mismatch");
            }
        }
    }
    return panels;
}

static bool testFoldedRows(GPU &gpu,BankSet &banks,Task slot,u32 bytes,std::mt19937 gen) {
    std::vector<Task> split,folded;
    u32 count=0;
    for(u32 width=0;width<=64;width+=8)for(u32 extra=0;extra<8;++extra) {
        for(u32 left=width;left;) {
            const u32 n=left>=32 ? 32 : left>=16 ? 16 : 8;
            split.push_back({count+width-left,n});
            left-=n;
        }
        if(extra)split.push_back({count+width,extra});
        if(width+extra)folded.push_back({count,width+extra});
        count+=width+extra;
    }
    const Run p{count,0,4096,5,1,bytes,1,count};
    auto tasks=gpu.buffer(count*sizeof(Task)),groups=gpu.buffer(split.size()*sizeof(Task));
    std::fill_n(static_cast<Task *>(tasks.contents),count,slot);
    auto x=gpu.buffer(count*2*Hidden*sizeof(float));
    auto *v=static_cast<float *>(x.contents);
    for(u32 i=0;i<count*2*Hidden;i++)v[i]=(int(gen()%20001)-10000)*0.000123f;
    for(bool down:{false,true}) {
        const std::string op=down ? "down" : "gate";
        auto candidate=gpu.optionalKernel("fold64_"+op+"_5",128);
        if(!candidate)return false;
        const u32 cols=down ? Hidden : 2*gpu.config.ff;
        const u32 size=count*cols*sizeof(float);
        auto reference=gpu.buffer(size+256),result=gpu.buffer(size+256);
        auto run=[&](Pipeline fn,u32 threads,Buffer y,const std::vector<Task> &table) {
            std::memset(y.contents,0x55,y.length);
            std::memcpy(groups.contents,table.data(),table.size()*sizeof(Task));
            gpu.begin();
            banks.use(gpu);
            gpu.launch(fn,grid(cols*2/threads,u32(table.size())),threads,banks.table,tasks,p,x,y,groups);
            gpu.sync();
        };
        run(gpu.kernel(op+"8_5"),32,reference,split);
        run(candidate,128,result,folded);
        require(!std::memcmp(reference.contents,result.contents,size+256),"Folded expert mismatch in "+op);
    }
    return true;
}

static bool testExpertRows(GPU &gpu) {
    bool folded=false;
    const u32 hidden=gpu.config.hidden,ff=gpu.config.ff;
    const u32 header=(hidden+ff)/2+1;
    std::mt19937 gen(4097);
    constexpr u32 offset=3;
    auto tasks=gpu.buffer(sizeof(Task)),groups=gpu.buffer(sizeof(Task));
    *(Task *)tasks.contents={(offset<<16)|(IEXL3_BANKS-1),0};
    auto x=gpu.buffer(32*hidden*2*4);
    auto *values=(float *)x.contents;
    for(u32 i=0;i<32*hidden*2;i++)values[i]=int(gen()%129-64)*(1.f/64);
    auto dst=gpu.buffer(32*2*hidden*4);
    for(u32 bits=4;bits<=(gpu.config.legacy()?12u:4u);bits++) @autoreleasepool {
        const u32 stride=header+bits*hidden*ff/64;
        auto raw=gpu.buffer(4*(stride*3+offset));
        BankSet banks;
        banks.count=IEXL3_BANKS;
        auto decoy=gpu.buffer(raw.length);
        for(auto &b : banks.buffers)b=decoy;
        banks.buffers.back()=raw;
        banks.prepare(gpu);
        auto *base=(u32 *)raw.contents+offset;
        for(u32 i=0;i<stride*3;i++)base[i]=gen();

        if(bits==5)
            folded=testFoldedRows(gpu,banks,*static_cast<Task *>(tasks.contents),u32(raw.length),gen);
        constexpr std::pair<u32,u32> shapes[]={{1,1},{2,1},{2,2},{3,1},{3,2},{3,3},{4,1},{4,2},{4,3},{4,4},
            {8,1},{8,2},{8,3},{8,4},{8,5},{8,6},{8,7},{8,8},{8,16},{8,32}};
        for(bool down : {false,true})for(const auto &[batch,rows] : shapes) {
            const bool narrow=batch>=2 && batch<=IEXL3_MAX_BLOCK;
            *(Task *)groups.contents={0,rows};
            const u32 k=down?ff:hidden, n=down?hidden:ff;
            const u32 cols=down?hidden:ff*2;
            const u32 splits=batch==8 ? 1 : down ? 2 : 8;
            const std::string name=std::string(down?"down":"gate")+
                (batch==1 ? "" : std::to_string(batch))+"_"+std::to_string(bits);
            const Run p{std::max(batch,rows),0,4096,bits,1,u32(raw.length),splits,rows};
            auto *out=(float *)dst.contents;
            std::fill_n(out,dst.length/4,NAN);
            gpu.begin();
            banks.use(gpu);
            gpu.launch(gpu.kernel(name),grid(cols/(narrow?32:16),1,splits),narrow?64:32,
                       banks.table,tasks,p,x,dst,groups);
            gpu.sync();
            for(u32 row=0; row<rows; row++) {
                for(u32 col : {0u,7u,8u,15u,119u,n-1,cols-1,cols/2+13}) {
                    u32 proj=down?0:1+col/n;
                    u32 j=col%n;
                    const float *v=values+(down?row*ff:(2*row+proj-1)*hidden);
                    float partial[8]={};
                    for(u32 i=0;i<k;i++) {
                        const u32 *tile=base+proj*stride+header+((i/16)*(n/16)+j/16)*bits*4;
                        const u32 lane=(j%8)*4+(i%8)/2;
                        const u32 index=lane*8+4*((j%16)/8)+2*((i%16)/8)+i%2;
                        const u32 end=(index+1)*bits/2;
                        u32 state=0;
                        for(u32 bit=0;bit<16;bit++) {
                            u32 b=(end+128*bits-16+bit)%(128*bits);
                            state=2*state+((tile[b/32]>>(31-b%32))&1);
                        }
                        partial[(i/16)%splits]+=v[i]*mul1(uint16_t(state));
                    }
                    for(u32 s=0;s<splits;s++) {
                        const float got=out[(row*splits+s)*cols+col];
                        require(std::abs(got-partial[s])<0.00025f,"Fused expert projection mismatch in "+name);
                    }
                }
            }
        }
    }
    return folded;
}
}

extern "C" int iexl3_check_kernels(const char *lib, IEXL3KernelChecks *checks, IEXL3Error *err) {
    @autoreleasepool {
        if(err)err->text[0]=0;
        if(checks)*checks={};
        try {
            iexl3::GPU gpu(lib);
            IEXL3KernelChecks tested{};
            iexl3::testLexicalGate(gpu);
            iexl3::testCodebook(gpu);
            tested.recurrent_updates=iexl3::testAccumulation(gpu);
            tested.prompt_attention=iexl3::testPromptAttention(gpu);
            tested.vision_attention=iexl3::testVisionAttention(gpu);
            tested.draft_shortlist=iexl3::testShortlist(gpu);
            tested.panel_bits=iexl3::testProjection(gpu);
            tested.folded_experts=iexl3::testExpertRows(gpu);
            if(checks)*checks=tested;
            return 0;
        } catch(const std::exception &exc) {
            if(err) snprintf(err->text,sizeof(err->text),"%s",exc.what());
        } catch(...) {
            if(err) snprintf(err->text,sizeof(err->text),"Unexpected self-test failure");
        }
        return 1;
    }
}

extern "C" int iexl3_self_test(const char *lib, IEXL3Error *err) {
    return iexl3_check_kernels(lib,nullptr,err);
}
