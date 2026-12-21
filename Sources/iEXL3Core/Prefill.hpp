#pragma once
#include "Engine.hpp"
#include "Planning.hpp"

namespace iexl3 {

class PromptTiles {
    Workspace &w;
    Work &work;
    Draft *draft;
    struct Frame { Buffer streams,ple,inputs; };
    std::vector<Frame> frames;
    struct Routing {
        Buffer x,inject,routes,tasks,groups;
        u64 bytes() const {
            u64 n=0;
            for(Buffer b:{x,inject,routes,tasks,groups})n+=alignUp(u64(b.length),16384);
            return n;
        }
    };
    Routing original{},alternate{};
    std::vector<Routing> later;
    bool active=false;
public:
    u64 staging=0;

    PromptTiles(Workspace &workspace,Work &jobs,Draft *predictor)
        : w(workspace),work(jobs),draft(predictor) {}
    PromptTiles(Workspace &workspace,Pager &pager,Draft *predictor)
        : PromptTiles(workspace,pager.work,predictor) {}
    PromptTiles(const PromptTiles &)=delete;
    PromptTiles &operator=(const PromptTiles &)=delete;
    ~PromptTiles() { bind(0); }
    bool ahead() const { return alternate.x!=nil; }
    bool staged() const { return active; }
    void finishLexical() { active=!later.empty(); }

    u32 allocate(GPU &gpu,u32 rows,u32 step,u64 budget,bool overlap,bool stage) {
        if(rows<=step)return rows;
        frames.reserve((rows+step-1)/step);
        frames.push_back({w.streams,w.ple,draft ? draft->inputs : nil});
        for(u32 offset=step;offset<rows;offset+=step) {
            const u32 n=std::min(step,rows-offset);
            const auto bytes=MemoryPlan::frameBytes(n,bool(draft),gpu.config);
            if(staging+bytes>budget)return offset;
            try {
                frames.push_back({gpu.buffer(n*gpu.config.hc()*4),gpu.buffer(n*gpu.config.pleWidth*4),
                                  draft ? gpu.buffer(n*gpu.config.hidden*4) : nil});
            } catch(const std::runtime_error &) {

                return offset;
            }
            staging+=bytes;
        }
        if(!overlap)return rows;
        original={w.x,w.inject,w.routes,work.tasks,work.groups};
        const auto extra=original.bytes();
        if(staging+extra>budget)return rows;
        auto allocateRoute=[&](Buffer x) -> Routing {
            return {x,gpu.buffer(w.inject.length),gpu.buffer(w.routes.length),
                    gpu.buffer(work.tasks.length),gpu.buffer(work.groups.length)};
        };
        try {
            alternate=allocateRoute(gpu.buffer(w.x.length));
            staging+=extra;
            const auto count=frames.size()-2;
            const auto metadata=extra-alignUp(u64(w.x.length),16384);
            if(stage && count && staging+count*metadata<=budget) {
                std::vector<Routing> pending(count);
                for(size_t j=0;j<count;j++)pending[j]=allocateRoute(frames[j+2].ple);
                later=std::move(pending);
                staging+=count*metadata;
            }
        } catch(const std::runtime_error &) {
            return rows;
        }
        return rows;
    }
    void bind(u32 i) {
        if(frames.empty())return;
        const auto &f=frames[i];
        w.streams=f.streams;
        w.ple=f.ple;
        if(draft)draft->inputs=f.inputs;
        if(ahead()) {
            const auto &r=staged() && i>=2 ? later[i-2] : (i&1)?alternate:original;
            w.x=r.x;
            w.inject=r.inject;
            w.routes=r.routes;
            work.tasks=r.tasks;
            work.groups=r.groups;
        }
    }
};

class PromptCommands {
    Command front=nil;
    std::vector<Command> experts;
public:
    void submitFront(GPU &gpu) {
        require(!front && experts.empty(),"Prompt buffers still in use");
        front=gpu.commit();
    }
    void submitExperts(GPU &gpu) {

        experts.emplace_back();
        experts.back()=gpu.commit();
    }
    void waitFront(GPU &gpu) {
        require(front!=nil,"Missing prompt router");
        gpu.wait(front);
        front=nil;
    }
    void drain(GPU &gpu) {
        if(front)waitFront(gpu);
        for(auto c:experts)gpu.wait(c);
        experts.clear();
    }
    ~PromptCommands() {

        [front waitUntilCompleted];
        for(auto c:experts)[c waitUntilCompleted];
    }
};
}
