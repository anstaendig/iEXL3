#include "Common.h"

struct VitPosParams {
    uint tokens, dim, mergedW, gridH, gridW, side, isBf16;
};

struct VitNormParams {
    uint rows, dim;
};

struct VitBiasParams {
    uint rows, cols, activeCols;
};

struct VitRopeParams {
    uint tokens, heads, headDim, mergedW;
};

struct VitAttnParams {
    uint tokens, heads, headDim;
    float scale;
};

inline float vit_load16(ushort v, uint isBf16) {
    return isBf16 ? bf(v) : float(as_type<half>(v));
}

inline float vit_erf(float x) {
    float s = x < 0.f ? -1.f : 1.f;
    float a = abs(x);
    float t = 1.f / (1.f + 0.3275911f * a);
    float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.f - p * exp(-a * a));
}

kernel void vit_pos_embed(
    device float *hidden [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device const ushort *pos [[buffer(2)]],
    constant VitPosParams &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint idx = g.x;
    uint d = g.y * 256u + tid;
    if (idx >= p.tokens || d >= p.dim) return;
    uint m = idx >> 2;
    uint b = idx & 3u;
    uint mh = m / p.mergedW;
    uint mw = m % p.mergedW;
    uint ph = (mh << 1) + (b >> 1);
    uint pw = (mw << 1) + (b & 1u);
    float fy = p.gridH == 1u ? 0.f : float(ph) * float(p.side - 1u) / float(p.gridH - 1u);
    float fx = p.gridW == 1u ? 0.f : float(pw) * float(p.side - 1u) / float(p.gridW - 1u);
    uint y0 = uint(floor(fy));
    uint y1 = min(y0 + 1u, p.side - 1u);
    float wy = fy - float(y0);
    uint x0 = uint(floor(fx));
    uint x1 = min(x0 + 1u, p.side - 1u);
    float wx = fx - float(x0);
    float w00 = (1.f - wy) * (1.f - wx);
    float w01 = (1.f - wy) * wx;
    float w10 = wy * (1.f - wx);
    float w11 = wy * wx;
    uint i00 = (y0 * p.side + x0) * p.dim + d;
    uint i01 = (y0 * p.side + x1) * p.dim + d;
    uint i10 = (y1 * p.side + x0) * p.dim + d;
    uint i11 = (y1 * p.side + x1) * p.dim + d;
    float pe = w00 * vit_load16(pos[i00], p.isBf16)
             + w01 * vit_load16(pos[i01], p.isBf16)
             + w10 * vit_load16(pos[i10], p.isBf16)
             + w11 * vit_load16(pos[i11], p.isBf16);
    hidden[idx * p.dim + d] += bias[d] + pe;
}

kernel void vit_layernorm(
    device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant VitNormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float shared[8];
    device const float *src = x + row * p.dim;
    device float *dst = y + row * p.dim;
    float sum = 0.f;
    for (uint d = tid; d < p.dim; d += 256u) sum += src[d];
    sum = simd_sum(sum);
    if (lane == 0u) shared[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < 8u ? shared[lane] : 0.f;
        v = simd_sum(v);
        if (lane == 0u) shared[0] = v / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float diff = src[d] - mean;
        var += diff * diff;
    }
    var = simd_sum(var);
    if (lane == 0u) shared[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < 8u ? shared[lane] : 0.f;
        v = simd_sum(v);
        if (lane == 0u) shared[0] = rsqrt(v / float(p.dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = shared[0];
    for (uint d = tid; d < p.dim; d += 256u)
        dst[d] = (src[d] - mean) * inv * weight[d] + bias[d];
}

kernel void vit_add_bias(
    device float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant VitBiasParams &p [[buffer(2)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint r = g.x;
    uint c = g.y * 256u + tid;
    if (r < p.rows && c < p.cols) x[r * p.cols + c] += bias[c];
}

kernel void vit_add_residual_bias(
    device float *hidden [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    constant VitBiasParams &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint r = g.x;
    uint c = g.y * 256u + tid;
    if (r < p.rows && c < p.cols) hidden[r * p.cols + c] += delta[r * p.cols + c] + bias[c];
}

kernel void vit_bias_gelu_tanh(
    device float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant VitBiasParams &p [[buffer(2)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint r = g.x;
    uint c = g.y * 256u + tid;
    if (r >= p.rows || c >= p.cols) return;
    if (c >= p.activeCols) {
        x[r * p.cols + c] = 0.f;
        return;
    }
    float v = x[r * p.cols + c] + bias[c];
    float u = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.f, 15.f);
    x[r * p.cols + c] = 0.5f * v * (1.f + tanh(u));
}

kernel void vit_bias_gelu(
    device float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant VitBiasParams &p [[buffer(2)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint r = g.x;
    uint c = g.y * 256u + tid;
    if (r >= p.rows || c >= p.cols) return;
    float v = x[r * p.cols + c] + bias[c];
    x[r * p.cols + c] = 0.5f * v * (1.f + vit_erf(v * 0.7071067811865475f));
}

kernel void vit_bias_to_fp16(
    device const float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device half *out [[buffer(2)]],
    constant VitBiasParams &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint r = g.x;
    uint c = g.y * 256u + tid;
    if (r < p.rows && c < p.cols) out[r * p.cols + c] = half(x[r * p.cols + c] + bias[c]);
}

kernel void vit_rope_2d(
    device float *q [[buffer(0)]],
    device float *k [[buffer(1)]],
    device const float *invFreq [[buffer(2)]],
    constant VitRopeParams &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint idx = g.x;
    uint h = g.y;
    uint rotDim = p.headDim >> 1;
    uint halfRot = rotDim >> 1;
    if (idx >= p.tokens || h >= p.heads || tid >= rotDim) return;
    uint m = idx >> 2;
    uint b = idx & 3u;
    uint ph = ((m / p.mergedW) << 1) + (b >> 1);
    uint pw = ((m % p.mergedW) << 1) + (b & 1u);
    float angle = tid < halfRot ? float(ph) * invFreq[tid] : float(pw) * invFreq[tid - halfRot];
    float c = precise::cos(angle);
    float s = precise::sin(angle);
    uint base = (idx * p.heads + h) * p.headDim;
    float q0 = q[base + tid];
    float q1 = q[base + tid + rotDim];
    q[base + tid] = q0 * c - q1 * s;
    q[base + tid + rotDim] = q1 * c + q0 * s;
    float k0 = k[base + tid];
    float k1 = k[base + tid + rotDim];
    k[base + tid] = k0 * c - k1 * s;
    k[base + tid + rotDim] = k1 * c + k0 * s;
}

kernel void vit_attention(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant VitAttnParams &p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float kTile[16 * 128];
    threadgroup float vTile[16 * 128];
    uint qIdx = g.x * 4u + sg;
    uint h = g.y;
    uint stride = p.heads * p.headDim;
    uint hOff = h * p.headDim;
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    if (qIdx < p.tokens) {
        uint qBase = qIdx * stride + hOff;
        if (lane < p.headDim) q0 = q[qBase + lane];
        if (lane + 32u < p.headDim) q1 = q[qBase + lane + 32u];
        if (lane + 64u < p.headDim) q2 = q[qBase + lane + 64u];
        if (lane + 96u < p.headDim) q3 = q[qBase + lane + 96u];
    }
    float mCur = -INFINITY;
    float lCur = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (uint base = 0u; base < p.tokens; base += 16u) {
        uint tileLen = min(16u, p.tokens - base);
        uint total = tileLen * p.headDim;
        for (uint i = tid; i < total; i += 128u) {
            uint t = i / p.headDim;
            uint d = i % p.headDim;
            uint src = (base + t) * stride + hOff + d;
            kTile[t * 128u + d] = k[src];
            vTile[t * 128u + d] = v[src];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qIdx < p.tokens) {
            for (uint t = 0u; t < tileLen; ++t) {
                uint off = t * 128u;
                float dsum = 0.f;
                if (lane < p.headDim) dsum += q0 * kTile[off + lane];
                if (lane + 32u < p.headDim) dsum += q1 * kTile[off + lane + 32u];
                if (lane + 64u < p.headDim) dsum += q2 * kTile[off + lane + 64u];
                if (lane + 96u < p.headDim) dsum += q3 * kTile[off + lane + 96u];
                float score = simd_sum(dsum) * p.scale;
                float mNew = max(mCur, score);
                float alpha = lCur == 0.f ? 0.f : exp(mCur - mNew);
                float prob = exp(score - mNew);
                lCur = lCur * alpha + prob;
                mCur = mNew;
                if (lane < p.headDim) a0 = a0 * alpha + prob * vTile[off + lane];
                if (lane + 32u < p.headDim) a1 = a1 * alpha + prob * vTile[off + lane + 32u];
                if (lane + 64u < p.headDim) a2 = a2 * alpha + prob * vTile[off + lane + 64u];
                if (lane + 96u < p.headDim) a3 = a3 * alpha + prob * vTile[off + lane + 96u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qIdx < p.tokens) {
        float invL = 1.f / lCur;
        uint dst = qIdx * stride + hOff;
        if (lane < p.headDim) out[dst + lane] = a0 * invL;
        if (lane + 32u < p.headDim) out[dst + lane + 32u] = a1 * invL;
        if (lane + 64u < p.headDim) out[dst + lane + 64u] = a2 * invL;
        if (lane + 96u < p.headDim) out[dst + lane + 96u] = a3 * invL;
    }
}

kernel void vit_attention72(
    device const float *q [[buffer(0)]],
    device const float4 *k [[buffer(1)]],
    device const float4 *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant VitAttnParams &p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 keys[32 * 18], values[32 * 18];
    constexpr uint cols = 72;
    const uint stride = p.heads * cols;
    const uint column = g.y * cols;
    const uint first = (g.x * 4u + sg) * 4u;
    const uint last = min(lane, 7u);
    float4 x = 0.f, y = 0.f, z = 0.f;
    for (uint j = 0; j < 4u; ++j) {
        uint at = min(first + j, p.tokens - 1) * stride + column;
        x[j] = q[at + lane];
        y[j] = q[at + 32u + lane];
        z[j] = lane < 8u ? q[at + 64u + last] : 0.f;
    }
    float4 high = 0.f, sum = 0.f;
    float4 a = 0.f, b = 0.f, c = 0.f;
    for (uint base = 0; base < p.tokens; base += 16) {
        const uint live = min(16u, p.tokens - base);
        const uint bank = (base & 16u) * 18u;
        for (uint i = tid; i < live * 18; i += 128u) {
            uint src = (base + i / 18u) * (stride / 4u) + column / 4u + i % 18u;
            keys[bank + i] = k[src];
            values[bank + i] = v[src];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *kt = reinterpret_cast<threadgroup float *>(keys + bank);
        threadgroup float *vt = reinterpret_cast<threadgroup float *>(values + bank);
        for (uint i = 0; i < live; ++i) {
            uint off = i * cols;
            float4 part = x * kt[off + lane];
            part += y * kt[off + 32u + lane];
            part += z * kt[off + 64u + last];
            float4 score = simd_sum(part) * p.scale;
            const bool firstKey = base == 0u && i == 0u;
            float4 next = firstKey ? score : max(high, score);
            float4 alpha = firstKey ? 0.f : exp(high - next);
            float4 prob = exp(score - next);
            high = next;
            sum = sum * alpha + prob;
            a = a * alpha + prob * vt[off + lane];
            b = b * alpha + prob * vt[off + 32u + lane];
            c = c * alpha + prob * vt[off + 64u + last];
        }
    }
    float4 inverse = 1.f / sum;
    for (uint j = 0; j < 4u; ++j) {
        if (first + j >= p.tokens) break;
        uint at = (first + j) * stride + column;
        out[at + lane] = a[j] * inverse[j];
        out[at + 32u + lane] = b[j] * inverse[j];
        if (lane < 8u) out[at + 64u + lane] = c[j] * inverse[j];
    }
}
