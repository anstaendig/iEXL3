#pragma once
#include "Metal.hpp"
#include "include/iEXL3.h"

namespace iexl3 {

class Resident {
    struct Contents;
    std::unique_ptr<Contents> store;
public:
    struct Key {
        u64 sourceOffset;
        u32 file, k, n, halfBits, bits, first;
        bool operator==(const Key &) const = default;
    };
    enum class Store { trunk, draft };
    Resident(GPU &, const Checkpoint &, const char *folder, const IEXL3Options &, u64 space,
             bool nativeHead, Store kind=Store::trunk, bool useShortlist=false);
    ~Resident();
    Resident(const Resident &) = delete;
    Resident &operator=(const Resident &) = delete;
    Buffer get(const Projection &p, u32 bits, u32 first, size_t size);
    Buffer put(const Projection &p, u32 bits, u32 first, Buffer value);
    Buffer getRaw(u64 tag, size_t size);
    Buffer putRaw(u64 tag, Buffer value);
    bool isWriting() const;
    void finish();
    u64 mapped=0, bytes=0;
    bool reused=false;
private:
    Buffer get(const Key &key, size_t size);
    Buffer put(const Key &key, Buffer value);
};
}
