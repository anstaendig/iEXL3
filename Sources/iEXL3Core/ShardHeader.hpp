#pragma once
#include "ModelConfig.hpp"
#include <charconv>
#include <string_view>

namespace iexl3 {

struct ShardHeader {
    using View=std::string_view;
    View text;
    ModelConfig config;
    explicit ShardHeader(View header,ModelConfig c={}):text(header),config(c) {}
    struct Entry {
        View name,type;
        std::array<u32,5> dims{};
        u32 rank=0;
        u64 first=0,limit=0;
    };

    bool take(View literal) {
        if(!text.starts_with(literal))return false;
        text.remove_prefix(literal.size());
        return true;
    }

    bool word(View &v) {
        size_t length=text.find('"');
        if(!length || length>=256)return false;
        v=text.substr(0,length);
        for(unsigned char c:v)
            if(!(c=='.'||c=='_'||(c>='0'&&c<='9')||(c>='A'&&c<='Z')||(c>='a'&&c<='z')))return false;
        text.remove_prefix(length+1);
        return true;
    }

    static bool integer(View &input,auto &out) {
        if(input.empty())return false;
        const auto begin=input.data();
        auto [p,ec]=std::from_chars(begin,begin+input.size(),out);
        if(ec!=std::errc{} || (*begin=='0' && p!=begin+1))return false;
        input.remove_prefix(p-begin);
        return true;
    }

    bool entry(Entry &e) {
        e={};
        if(!take("\"") || !word(e.name) || !take(":{\"dtype\":\"") || !word(e.type) ||
           !take(",\"shape\":["))return false;
        if(!text.starts_with(']'))do {
            if(e.rank>=e.dims.size() || !integer(text,e.dims[e.rank++]))return false;
        } while(take(","));
        return take("],\"data_offsets\":[") && integer(text,e.first) &&
               take(",") && integer(text,e.limit) && take("]}");
    }

    struct Range { u32 key,rate; u64 first; };
    std::vector<Entry> tensors;
    std::vector<Range> experts;

    bool group(const Entry &initial,u64 bytes) {
        constexpr View start="model.language_model.layers.", middle=".mlp.experts.";
        if(!initial.name.starts_with(start))return false;
        auto rest=initial.name.substr(start.size());
        u32 layer,id;
        if(!integer(rest,layer) || layer>=config.layers || !rest.starts_with(middle))return false;
        rest.remove_prefix(middle.size());
        if(!integer(rest,id) || id>=config.experts)return false;
        const auto prefix=initial.name.substr(0,initial.name.size()-rest.size());
        constexpr View op[]={".down_proj.",".gate_proj.",".up_proj."};
        constexpr View suffix[]={"suh","svh","mul1","trellis"};
        constexpr View type[]={"F16","F16","I32","I16"};
        u64 at=initial.first;
        u32 rate=0;
        for(u32 j=0;j<12;j++) {
            Entry item;
            if(!j)item=initial;
            else if(!take(",") || !entry(item))return false;
            const auto part=j%4;
            if(!item.name.starts_with(prefix) || item.type!=type[part] ||
               item.first!=at || item.limit<at || item.limit>bytes)return false;
            auto field=item.name.substr(prefix.size());
            if(!field.starts_with(op[j/4]) || field.substr(op[j/4].size())!=suffix[part])return false;
            const u32 k=j<4 ? config.ff : config.hidden, n=j<4 ? config.hidden : config.ff;
            const auto size=item.limit-at;
            if(part<2) {
                const auto dim=part==0 ? k : n;
                if(item.rank!=1 || item.dims[0]!=dim || size!=2*dim)return false;
            } else if(part==2) {
                if(item.rank || size!=4)return false;
            } else {
                if(!rate)rate=item.dims[2]/8;
                if(item.rank!=3 || item.dims[0]!=k/16 || item.dims[1]!=n/16 ||
                   rate<4 || rate>12 || item.dims[2]!=rate*8 || size!=u64(k)*n*rate/16)return false;
            }
            at=item.limit;
        }
        experts.push_back({layer*config.experts+id,rate,initial.first});
        return true;
    }

    bool scan(u64 bytes) {
        if(!take("{"))return false;
        u32 count=0;
        do {
            Entry e;
            if(!entry(e))return false;
            if(e.name.find(".experts.")!=View::npos) {
                if(!group(e,bytes))return false;
                count+=12;
            } else {
                if(e.name=="__metadata__")return false;
                if(!e.name.starts_with("model.visual."))tensors.push_back(e);
                count++;
            }
            if(count>=150000)return false;
        } while(take(","));
        return take("}") && text.find_first_not_of(" \n\t\r")==View::npos;
    }
};
}
