#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace iexl3 {
using u32 = uint32_t;
using u64 = uint64_t;
using f16 = _Float16;

constexpr u32 Hidden = 2048, Vocab = 248320, Layers = 40, Streams = 4;
constexpr u32 Experts = 256, Active = 8, FF = 512, EOT = 248044;
constexpr u32 Head = 128, Hc = Hidden * Streams;
inline void require(bool valid, const std::string &message) {
    if (!valid) throw std::runtime_error(message);
}
inline void require(bool valid, const char *message) {
    if (!valid) throw std::runtime_error(message);
}
constexpr u64 alignUp(u64 n, u64 alignment) { return (n + alignment - 1) / alignment * alignment; }

constexpr u32 expertPayload(u32 halfBits,u32 hidden=Hidden,u32 ff=FF) {
    return 3 * (2*(hidden+ff) + 4 + (hidden*ff/16)*halfBits);
}
constexpr u32 requiredSlots(u32 batch) { return std::min(batch*Active,Experts); }
inline float bf16(uint16_t word) { return std::bit_cast<float>(u32(word) << 16); }
inline float mul1(uint16_t state) {
    const u32 p = u32(state) * 0x83dcd12du;
    const u32 sum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
    const float a = std::bit_cast<f16>(uint16_t(0x1eee));
    const float b = std::bit_cast<f16>(uint16_t(0xc931));
    return float(f16(std::fma(float(1024 + sum), a, b)));
}

inline uint16_t tileState(const u32 *words, u32 halfBits, u32 index) {
    const u32 end = (index + 1) * halfBits / 2;
    const u32 n = halfBits * 4;
    const u32 wi = (end - 1) >> 5, shift = 32 - ((end - 1) % 32 + 1);
    const u64 pair = (u64(words[wi ? wi - 1 : n - 1]) << 32) | words[wi];
    return uint16_t(pair >> shift);
}
inline void decodeTile(const u32 *words, u32 halfBits, float *matrix) {
    for (u32 p = 0; p < 256; ++p) {
        const u32 lane = p / 8, j = p % 8;
        const u32 k = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1);
        const u32 n = lane / 4 + 8 * (j / 4);
        matrix[n * 16 + k] = mul1(tileState(words, halfBits, p));
    }
}
template<size_t N> inline void hadamard(float *v) {
    static_assert(std::has_single_bit(N));
    for (size_t s = 1; s < N; s *= 2)
        for (size_t i = 0; i < N; i += 2*s)
            for (size_t j = i; j < i+s; ++j) {
                const float a = v[j], b = v[j+s];
                v[j] = a+b; v[j+s] = a-b;
            }
    for (size_t i = 0; i < N; ++i) v[i] *= 1.f / std::sqrt(float(N));
}

template<size_t N>
inline void ring(const uint16_t *src, u32 bits, float *y) {
    const float scale = std::bit_cast<f16>(src[0]);
    require(bits && bits <= 8 && std::isfinite(scale), "Invalid embedding ring");
    const auto *words = src + 1;
    auto symbol = [=](u32 i) {
        const u32 bit = i * bits;
        const u32 lo = words[bit/16], hi = words[(bit/16 + 1) % (N * bits / 16)];
        return ((lo | (hi << 16)) >> (bit % 16)) & ((1u << bits) - 1);
    };
    u32 state = 0;
    for (u32 i = N - (15 + bits) / bits; i < N; ++i) state = (state << bits) | symbol(i);
    for (u32 i = 0; i < N; ++i) {
        state = (state << bits) | symbol(i);
        y[i] = scale * mul1(uint16_t(state));
    }
}
struct NGrams {
    std::array<u64,3> multiplier{};
    std::array<u64,16> size{}, base{};
    std::array<u32,16> rows(u32 id, u32 prev, u32 prev2) const {
        if (prev == EOT) prev2 = EOT;
        u64 hash = multiplier[0]*id ^ multiplier[1]*prev;
        std::array<u32,16> result;
        for (u32 i = 0; i < 16; ++i) {
            if (i == 8) hash ^= multiplier[2]*prev2;
            result[i] = u32(base[i] + hash % size[i]);
        }
        return result;
    }
};
struct Choice { float value; u32 token; };
inline bool better(Choice a, Choice b) {
    return a.value > b.value || (a.value == b.value && a.token < b.token);
}
template<bool masked=false>
inline u32 sample(const float *logits, u32 vocab, float temp, float topP, u32 topK, u64 &seed,
                  float *margin=nullptr, const u64 *bits=nullptr, float presencePenalty=0.f, const u64 *seen=nullptr) {
    require(vocab && topK > 0 && topK <= 256 && topP > 0 && topP <= 1 &&
            temp >= 0 && std::isfinite(temp) &&
            std::isfinite(presencePenalty) && presencePenalty >= -2.f && presencePenalty <= 2.f,
            "Invalid sampler settings");
    const u32 k = temp == 0 ? 1 : std::min(topK, vocab);
    const u64 *activeSeen = presencePenalty == 0.f ? nullptr : seen;

    const u32 keep=margin ? std::max(k,std::min(2u,vocab)) : k;
    std::array<Choice,256> best;
    std::fill_n(best.begin(), keep, Choice{-std::numeric_limits<float>::infinity(), 0});
    auto consider = [&](u32 i) {
        float x=logits[i];
        if (activeSeen && (activeSeen[i / 64] & (u64(1) << (i % 64)))) x -= presencePenalty;
        if (x <= best[keep-1].value) return;
        u32 pos = keep-1;
        while (pos && best[pos-1].value < x) { best[pos] = best[pos-1]; --pos; }
        best[pos] = {x, i};
    };
    if constexpr(masked) {

        for(u32 base=0;base<vocab;base+=64) {
            for(u64 word=bits[base/64];word;word&=word-1) {
                const u32 id=base+std::countr_zero(word);
                if(id>=vocab)break;
                require(std::isfinite(logits[id]),"Non-finite logit");
                consider(id);
            }
        }
        require(std::isfinite(best[0].value),"Constraint permits no tokens");
    } else {
        u32 i=0;
#if defined(__aarch64__)

        const float bonus = (activeSeen && presencePenalty < 0.f) ? -presencePenalty : 0.f;
        uint32x4_t largest=vdupq_n_u32(0);
        for(;i<(vocab & ~15u);i+=16) {
            const auto block=vld1q_f32_x4(logits+i);
            const auto magnitude=[](float32x4_t x){return vreinterpretq_u32_f32(vabsq_f32(x));};
            const auto &v=block.val;
            const auto left=vmaxq_u32(magnitude(v[0]),magnitude(v[1]));
            const auto right=vmaxq_u32(magnitude(v[2]),magnitude(v[3]));
            largest=vmaxq_u32(largest,vmaxq_u32(left,right));
            const auto peak=vmaxq_f32(vmaxq_f32(v[0],v[1]),vmaxq_f32(v[2],v[3]));
            if(vmaxvq_f32(peak)+bonus>best[keep-1].value)
                for(u32 j=0;j<16;++j) consider(i+j);
        }
        require(vmaxvq_u32(largest)<0x7f800000,"Non-finite logit");
#endif
        for(;i<vocab;++i) {
            if (!std::isfinite(logits[i])) throw std::runtime_error("Non-finite logit");
            consider(i);
        }
    }
    if(margin)*margin=keep<2 ? 0.f : best[0].value-best[1].value;
    if (k == 1) return best[0].token;
    const float peak = best[0].value;
    double total = 0;
    for (u32 i = 0; i < k; ++i) {
        best[i].value = std::exp((best[i].value - peak)/temp);
        total += best[i].value;
    }
    double mass = 0;
    u32 n = 0;
    do { mass += best[n++].value; } while (n < k && mass < topP*total);
    u64 z = (seed += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    double r = double((z ^ (z >> 31)) >> 11) * 0x1p-53 * mass;
    for (u32 i = 0; i < n; ++i) if ((r -= best[i].value) <= 0) return best[i].token;
    return best[n-1].token;
}
}
