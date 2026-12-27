# How iEXL3 Works

iEXL3 is a zero-dependency local inference runtime engineered for **Qwen4-35B-A3B** (and config-driven Qwen4-family EXL3 Mixture-of-Experts checkpoints) on the **Apple A20 Pro** (iPhone). This document explains the architecture, math, kernel design, storage pipeline, speculative rollback, and memory-safety mechanisms inside `Shaders/`, `Accelerators/`, `Sources/iEXL3Core/`, `Sources/iEXL3Kit/`, `Sources/iEXL3Server/`, and `Sources/iEXL3CLI/`.

For CLI flags, OpenAI wire payloads, and API signatures, see [`docs/reference.md`](reference.md). For verified Apple A20 Pro results plus `iEXL3Lab` reproduction steps, see [`docs/benchmarks.md`](benchmarks.md).

The Duo optimizations require a physical iOS device with the measured GPU name `Apple A20 Pro GPU` and support for Apple GPU family 10. Other GPUs and unrecognized names keep the existing dispatch and cache policies. The fast paths still check model geometry, library support and memory limits where applicable.

![How iEXL3 executes Qwen4-35B-A3B on Apple A20 Pro hardware: NVMe flash, unified memory and the 7-core GPU](assets/a20-pro-execution.svg)

---

## 1. Core Problem & Design Philosophy

Running a 35-billion-parameter MoE checkpoint on an 8–12 GB mobile device without degrading model quality is simultaneously a **flash-bandwidth**, **register-decoding**, and **dirty-memory accounting** problem:

- **Per-token working set vs. total footprint:** Qwen4-35B-A3B has `40` layers and `256` routed experts per layer (`10,240` routed experts total), activating `8` routed experts plus `1` shared dense expert per layer (`320` routed expert evaluations per token, `~3B` active parameters). At `2.5 bpw` (**Balanced `2.65`**, `998,412 B` per expert), a single token touches **`304.7 MiB`** of raw routed expert weights alongside a **`20.80 GB`** (`10.56 GB` in NG4 Storage Saver) disk-mapped history n-gram embedding table (`160,003,584` rows).
- **Why naive mmap or low-bit affine fails:** Mapping `34+ GB` of weights randomly thrash VM pages and trigger iOS Jetsam terminations when pages dirty or crowd Unified Memory, while aggressive 2–3 bit uniform affine quantization severely distorts full-vocabulary probability distributions (raising BF16 KL divergence above `0.75` nats).
- **Three non-negotiable invariants:**
  1. **In-register EXL3 fidelity, flash-streamed MoE:** Resident dense matrices and the optional MTP draft sidecar live in read-only, file-backed clean `mmap` regions (`0` bytes of private dirty weight RAM), while routed EXL3 experts stream from NVMe flash into a bounded 17-bank Metal cache and decode directly inside GPU registers.
  2. **Strict bit-identical parity:** Every systems optimization — 17-bank caching, 12-bank gentle shrinking, 4 KiB NVMe page alignment, KNN-corrected route forecasting, `-DIEXL3_STATIC_35B` vs. dynamic function-constant specialization, CPU grammar masking, and 4-row Multi-Token Prediction (MTP) rollback — preserves **bit-identical output tokens, target logits, and RNG state** compared against 1-row serial execution. All 8 router-selected experts always execute in rank order.
  3. **Zero external runtime dependencies:** Built exclusively on Swift 6, C++20 / Objective-C++, Metal 3.1 (plus optional Metal 4 TensorOps), `Foundation`, and `Network.framework`.

---

## 2. Forward Pass & Model Anatomy

Qwen4-35B-A3B couples a 4-stream **Hyper-Connection** residual backbone (`H = 4 × D = 8,192` at `D = 2,048`) with a 40-layer hybrid `10 × [3× Linear GDN + 1× Sparse QSA]` stack (`full_attention_interval = 4`) and per-layer `1 shared + top-8 of 256` MoE routing.

```mermaid
flowchart TD
    Tok["Token ID t + 2-Token Hash History"] --> Emb["Token Embedding + 16 N-Gram Rows (16 x 128, NG8 / NG4)"]
    Emb --> HC0["Expand to 4 Hyper-Connection Streams (H = 4 x D = 8192)"]
    HC0 --> Loop["Layers l = 0..39: stream_norm + hc_in -> D"]
    Loop --> Branch{"(l + 1) mod 4 == 0?"}
    Branch -- "No (30 GDN Layers)" --> GDN["PLE Gate/Conv (l=1) + GDN Causal Conv (k=4) + FP32 128x128 Delta Recurrence"]
    Branch -- "Yes (10 QSA Layers)" --> QSA["QSA 16Q / 2KV (head_dim=256) + 1D RoPE or [11,11,10] 3D mRoPE + Top-512 4-Key Group Indexer"]
    GDN --> HCMix1["hc_out + mix_streams"]
    QSA --> HCMix1
    HCMix1 --> MoEIn["stream_norm + hc_in -> Router (FP16, top-8 of 256)"]
    MoEIn --> Shared["Shared Dense Expert (D x F, Resident Clean-Mmap)"]
    MoEIn --> Routed["Top-8 Routed EXL3 Experts (17-Bank Paged Metal Cache)"]
    Shared --> Combine["moe_combine (Exact Rank-Ordered Accumulation) + hc_out + mix_streams"]
    Routed --> Combine
    Combine --> Next{"More Layers?"}
    Next -- "l < 39" --> Loop
    Next -- "l == 39" --> Head["Final Stream Norm + Native K4 EXL3 or Dense Vocab Head (248,320 Logits)"]
    Head --> Sample["Deterministic Full-Vocab CPU Sampler (+ Optional 248,320-Bit TokenMask)"]
```

### Step-by-Step Execution (`Sources/iEXL3Core/Engine.mm`)

1. **Token & History N-Gram Lookup ([`NGram.hpp`](../Sources/iEXL3Core/NGram.hpp), [`Vision.hpp`](../Sources/iEXL3Core/Vision.hpp)):**
   - Each token reads its `D`-wide base embedding plus **16 history-dependent n-gram rows** (8 bigram and 8 trigram heads, `128` channels each = `2,048` values) hashed from the current token and two preceding tokens (`bos`/`eos = 248044` resets hash history).
   - Supports either the original 8-bit `ngram_embedding.safetensors` (`130 B/row`: 128 int8 + FP16 scale, `20.80 GB`) or Storage Saver `ngram.ng4` (`66 B/row`: 16-entry per-row codebook + 64 packed byte pairs via [`SmallTable.swift`](../Sources/iEXL3Kit/Models/SmallTable.swift) / `iexl3_pack_ng4`, `10.56 GB`).
   - When external vision spans are present (`iexl3_prefill_vision`), lexical n-gram lookup still uses the token stream while `<|image_pad|>` (`248056`) embeddings across all 4 residual streams are replaced in place by projected BF16/FP16 ViT rows before copying predictor inputs.
2. **4-Stream Hyper-Connections ([`State.metal`](../Shaders/State.metal), [`Dense.metal`](../Shaders/Dense.metal)):**
   - Instead of a single `D`-wide residual vector, the model carries `4` parallel streams (`4 × D`). Around every attention/recurrence sublayer and every MoE sublayer, `stream_norm` normalizes each stream, `hc_in_*` projects and mixes the 4 streams through a `256`-channel low-rank bottleneck into a single `D`-wide sublayer input, and `hc_out_*` + `mix_streams` apply four learned stream gains, a `0.25` scale, and four injection gates to update the streams.
3. **30 Gated Delta Net (GDN) Recurrence Layers + PLE ([`State.metal`](../Shaders/State.metal)):**
   - Layer index `1` (`ple_layer_ids = [2]` one-based) applies Per-Layer Embedding lexical gating and width-4 causal convolution (`ple_gate`, `ple_convolve`, `9` rows of delay-line history).
   - Every GDN layer (`30` of `40` layers on 35B) projects into `J = 16` key heads and `U = 32` value heads (`128` channels each), runs a width-4 causal short convolution (`gdn_convolve`, retaining 3 preceding FP32 rows), normalizes Q/K (`gdn_normalize`), and updates an **O(1) FP32 delta-rule state matrix** (`32 × 128 × 128` floats = `2 MiB` per GDN layer, `60 MiB` total across 30 layers) via `gdn_values` and `gdn_gate`. Context growth adds zero bytes to GDN layers.
4. **10 Sparse Grouped-Query Attention (QSA) Layers & 3D mRoPE ([`Attention.metal`](../Shaders/Attention.metal), [`Attention.hpp`](../Sources/iEXL3Core/Attention.hpp)):**
   - Uses `Q = 16` query heads (interleaved with sigmoid output gates inside `512`-channel blocks) and `K = 2` KV heads (`head_dim = 256`).
   - **1D RoPE & Interleaved `[11, 11, 10]` 3D mRoPE:** Partial rotary factor `0.25` rotates the first `64` of `256` channels (`32` channel pairs `(i, i+32)` with `theta = 10,000,000`). Text tokens use one scalar coordinate on all axes (`qsa_qk`). Visual turns (`vision_qk`) assign explicit `(t, y, x)` triples to `<|vision_start|>` (`P-1`), merged patches (`t = P + k/(h*w)`, `y = P + (k/w) mod h`, `x = P + k mod w`), and `<|vision_end|>` (`P + max(T, h, w)`), shifting subsequent text by `D_next = D + max(T, h, w) - N`. Only a **28-byte inline `RotaryState`** persists during decode (`0 MiB` extra tensor RAM), tracking the cumulative skip delta plus the start coordinate of any 4-key indexer group straddling an image boundary.
   - **Top-512 4-Key Group Indexer:** Above `2,048` tokens, an indexer (`4` query heads, `1` key head, `128` dim) averages every completed group of `4` consecutive raw index keys (`qsa_pool` / `vision_pool`), rotates the pooled key at the group's first physical position, scores all completed groups (`qsa_score_*`), and deterministically selects the **top-512 groups** (`2,048` historical tokens, breaking ties by earlier position in `qsa_select` / `qsa_rank_*`) plus the unpooled causal tail (`<= 3` + current batch rows).
   - The native 35B prompt path on A20 Pro iPhones processes each group in position order, loading one index for four positions. For a single split and at least 128 rows of FP16 KV, the four query heads skip rescaling when none of their maxima changes. The same KV layout and selected positions serve shorter batches, verification and draft history. Missing kernels and compressed KV use the standard path.
5. **Shared Dense + Top-8 Routed EXL3 MoE ([`Experts.metal`](../Shaders/Experts.metal)):**
   - `route_top8` evaluates the FP16 `256 × D` router, masks unused lanes if `X < 256`, picks the top `A = 8` experts (breaking ties toward smaller expert IDs), and normalizes weights.
   - The shared dense expert (`gate`, `up`, `down` of width `F = 512`) runs from resident weights while all `8` routed experts evaluate directly from compressed EXL3 tiles (`expert_input`, `gate*` / `down*`, `expert_activate`, `expert_finish`) and combine in strict rank `0..7` order (`moe_combine`) so floating-point addition never depends on cache hit/miss subsets.
   - For the original 35B geometry on A20 Pro iPhones, the 2.5-bit routed prompt kernel groups rows for one expert in multiples of eight through 64. One group can include up to seven further rows using the original dot-product order. As the GPU processes one tile, it loads the next packed words. Groups stay inside the 1,024-pair task tile. Both 128-thread kernels must be available. Older libraries use the ordinary 8, 16 and 32-row projections. The 1–4 row decode path is unchanged.
   - The same devices can retain separate tile routing buffers for text windows of 3,072 through 8,192 rows, with at least 128 rows in the last tile. The batch size must be 1,024. Streaming and lookahead must both be active. The first two layers alternate between two sets of routing buffers. Once the second layer has consumed the lexical inputs, later tiles reuse those buffers for their routing activations. While the pager reads experts for the first tile, Metal runs its shared expert and routes the rest of the window. Later tiles keep their own task lists and route outputs, so the engine can encode them without waiting for the previous tile to release a routing buffer. Each layer still processes tiles in token order. If the remaining staging budget or an allocation falls short, the engine uses two alternating buffers or processes one tile at a time.
6. **Native K4 Vocabulary Head & Deterministic CPU Sampler ([`Math.hpp`](../Sources/iEXL3Core/Math.hpp), [`Constraint.hpp`](../Sources/iEXL3Core/Constraint.hpp)):**
   - Projects into `V = 248,320` logits using either the checkpoint's native 4-bit EXL3 trellis head (`IEXL3_AUTO_HEAD` on `2.65`, `K2`, `3.17`, avoiding re-quantization loss and saving `60–303 MiB`) or the resident dense head.
   - Sampling runs on CPU in FP32 with NEON acceleration (or bitset scanning when constrained), deterministic tie-breaking by lowest token ID, top-k / top-p / temperature scaling, and strictly one PRNG advance per sampled multi-candidate token.

---

## 3. EXL3 Trellis Quantization & GPU Kernel Architecture

### In-Register EXL3 Trellis & Zero-LDS 128-Point Hadamard

EXL3 quantizes linear projections by applying random sign flips (`su`, `sv` half-precision diagonal vectors) and **128-point Walsh-Hadamard transforms** to both input and output blocks so weight coordinates become near-Gaussian, then encoding `16 × 16` weight tiles (`256` weights) along a **tail-biting 16-bit trellis ring**.

- **Zero-Threadgroup 128-Point `fwht` ([`Shaders/Common.h`](../Shaders/Common.h)):** Each 32-lane Apple GPU SIMD group holds `128` floats (`float4` per lane at stride `32`: indices `lane + {0, 32, 64, 96}`). Five unrolled `simd_shuffle_xor` butterfly stages (`width = 1, 2, 4, 8, 16`) followed by a local 4-element butterfly and orthonormal scale `1 / sqrt(128) = 0.08838834764831845f` compute the entire 128-point transform in registers with **zero threadgroup memory and zero barriers**.
- **Branchless Multiply-and-Sum Codebook (`code` in [`Shaders/Common.h`](../Shaders/Common.h)):** Each trellis state (`16` bits) maps to a Gaussian reconstruction level without lookup tables or branches:
  ```metal
  uint p = (state & 65535u) * 0x83dcd12du;
  uint t = (p & 0x00ff00ffu) + ((p >> 8) & 0x00ff00ffu);
  ushort h = ushort(0x6400u + ((t + (t >> 16)) & 1023u));
  return fma(as_type<half>(h), as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
  ```
  Multiplying the 16-bit state by `0x83dcd12d` and summing the four output bytes approximates a Gaussian via the Irwin-Hall / byte-popsum distribution, packed directly into an IEEE binary16 mantissa (`0x6400 + 10-bit sum`) and rescaled with a single FP16 `fma`.
- **Specialized Cyclic Bit-Ring Unpackers ([`Shaders/Trellis.h`](../Shaders/Trellis.h)):** A `16 × 16` tile at `Rate = 2 × bpw` half-bits stores `Rate * 4` 32-bit words where symbol `0` depends on the final `16` bits of symbol `255` (tail-biting wrap). `laneWeights<Rate>` provides unrolled, single-load/dual-load register paths for `2.0`, `2.5`, `3.0`, `4.0`, `5.0`, and `6.0 bpw` (`Rate = 4, 5, 6, 8, 10, 12`) plus a general half-integer `symbols<Rate>` fallback. Every expert stores `down`, `gate`, and `up` contiguously (`3 × (2(D+F) + 4 + D·F·Rate/16)` bytes = `998,412 B` at `2.5 bpw`).

### Resident Dense Packing & Dual Metal Specialization

- **Interleaved Dense Group Formats ([`Shaders/Packing.h`](../Shaders/Packing.h), [`Shaders/Prepare.metal`](../Shaders/Prepare.metal)):** On first load, non-routed matrices (attention/GDN projections, Hyper-Connection mixers, shared experts, and dense heads) convert once in tiles (`unpack_input` → `unpack_output` → `pack_resident`) into 32-weight groups:
  - `Q4` / `Q5` / `Q6`: Low-nibble words interleave two 4-element lanes so `(packed >> ((i & 1) * 4)) & 0x0f0f0f0f` unpacks directly to `uchar4`, OR-ing 1-bit (`Bits == 5`) or 2-bit (`Bits == 6`) high planes from trailing words and applying per-group FP16 `(scale, bias)`.
  - `Q8`: `8` packed `char4` words plus `1` FP32 scale (`36 B` per 32 weights). `FP16`: raw `half4`.
- **Dual Static-35B & Dynamic Function-Constant Compilation ([`Tools/metal.sh`](../Tools/metal.sh), [`Shaders/Common.h`](../Shaders/Common.h)):** The five shape-dependent Metal files (`Attention.metal`, `Dense.metal`, `Draft.metal`, `Experts.metal`, `State.metal`) define `IEXL3_MODEL_SHAPE` and compile **twice** into `iEXL3.metallib`:
  1. `-DIEXL3_STATIC_35B`: Emits `q35_*` entry points with compile-time constants (`D=2048, F=512, ExpertCount=256, KVHeads=2, LinearKeys=16, E=8`) so Apple's offline Metal compiler unrolls loops and allocates registers with zero indirection.
  2. Dynamic variant: Emits unprefixed entry points parameterized by Metal function constants `0..5` (`D, F, X, K, J, A`), enabling `GPU::function` ([`Sources/iEXL3Core/Metal.mm`](../Sources/iEXL3Core/Metal.mm)) to specialize pipelines at `iexl3_open` time for any valid `ModelConfig` shape.
- **Optional Metal 4 TensorOps Prefill ([`Accelerators/Prompt.metal`](../Accelerators/Prompt.metal)):** On SDK 26+ (macOS 26+ / iOS 26+), `Tools/metal.sh` builds a separate `IEXL3Tensor.metallib` using `mpp::tensor_ops::matmul2d` (`32 × 32 × 32` cooperative tiles across `4` SIMD groups, `tensor_gemm4/5/6/8/16`). Keeping it in a sidecar metallib accelerates large prompt prefills while allowing the base `iEXL3.metallib` to load cleanly on Metal 3.1 (macOS 14+ / iOS 18+).

| Shader / Header | Core Kernels & Responsibilities |
|---|---|
| [`Shaders/Common.h`](../Shaders/Common.h), [`Trellis.h`](../Shaders/Trellis.h), [`Packing.h`](../Shaders/Packing.h), [`KVCache.h`](../Shaders/KVCache.h) | Zero-LDS 128-pt `fwht`, branchless `code`, tail-biting `laneWeights<Rate>`, `affine<Bits>` / `q8`, FP16 + KV8/KV4 row codecs |
| [`Shaders/Prepare.metal`](../Shaders/Prepare.metal) | Tiled EXL3 → resident dense conversion (`unpack_input`, `unpack_output`, `pack_resident`) and `iexl3 --self-test` checks |
| [`Shaders/Dense.metal`](../Shaders/Dense.metal) | Decode GEMV (`mv4..16`), batched GEMM (`mm4..16`), fused Hyper-Connection `hc_in_*` / `hc_out_*`, shortlist `sieve_dot` |
| [`Accelerators/Prompt.metal`](../Accelerators/Prompt.metal) | Optional Metal 4 `MPPTensorOpsMatMul2d` cooperative `32×32×32` dense prefill (`tensor_gemm4..16`) |
| [`Shaders/State.metal`](../Shaders/State.metal) | `stream_norm`, `mix_streams`, `ple_gate`, `ple_convolve`, `gdn_convolve`, `gdn_normalize`, `gdn_values`, `gdn_gate`, `gdn_verify` |
| [`Shaders/Attention.metal`](../Shaders/Attention.metal) | `qsa_qk` / `vision_qk` (1D & 3D mRoPE), `qsa_index` / `qsa_pool` / `qsa_select` / `qsa_rank_*` (top-512), `qsa_attention_*` (FP16/KV8/KV4), `qsa_prompt` (FP16) |
| [`Shaders/Experts.metal`](../Shaders/Experts.metal) | `route_top8`, `select_cached` (indirect grid builder), routed experts (`expert_input`, `gate*` / `down*`, `expert_activate`, `expert_finish`), native vocabulary head (`trellis_in` / `trellis_mv_*` / `trellis_out`), `forecast_routes`, `moe_combine`, `sieve_exl` |
| [`Shaders/Draft.metal`](../Shaders/Draft.metal), [`Sieve.metal`](../Shaders/Sieve.metal) | 1-layer MTP draft (`draft_norm`, `draft_embed`, `draft_routes`) and 1-bit sign shortlist (`sieve_pack*`, `sieve_input`, `sieve_score`, `sieve_pick`, `sieve_best`) |

---

## 4. Hiding NVMe Flash Latency

At an `80–85%` expert cache hit rate, each decode pass still misses `45–65` routed experts (`~45–65 MiB` of flash reads). [`Pager.mm`](../Sources/iEXL3Core/Pager.mm) and [`Experts.metal`](../Shaders/Experts.metal) overlap GPU compute, CPU eviction/scheduling, and NVMe DMA inside every layer.

```mermaid
sequenceDiagram
    participant GPU as Metal GPU Queue
    participant CPU as CPU Pager & SlotMap
    participant NVMe as 16-Slot Async NVMe Pool

    GPU->>GPU: Attention / GDN + hc_out + mix_streams + route_top8(layer i)
    GPU-->>CPU: Early route publication (top-8 IDs visible in shared RAM)
    par Concurrent GPU Hit Execution & Next-Layer Forecast
        GPU->>GPU: forecast_routes(layer i+1) with 64-entry KNN error correction
        GPU->>GPU: Shared dense expert (layer i)
        GPU->>GPU: select_cached (1 KiB slot table -> 5 indirect dispatch grids for hits)
        GPU->>GPU: Execute all cached EXL3 experts (gate*, down*)
    and Concurrent CPU Miss Resolution & Prefetching
        CPU->>CPU: Detach/pin all layer i hits in SlotMap
        CPU->>NVMe: Check 16-slot prefetch futures (O(1) physical slot swap on match!)
        CPU->>NVMe: Issue 4 KiB-aligned pread segments for remaining layer i misses
        CPU->>NVMe: Queue top-6 margin-ranked forecast reads for layer i+1
    end
    NVMe-->>CPU: Layer i demand reads complete (unused forecasts drain in background)
    CPU->>GPU: Encode demand-loaded EXL3 experts + rank-ordered moe_combine(layer i)
```

### Key Pager Mechanisms

1. **17-Bank Argument-Buffer Cache ([`BankCount.h`](../Sources/iEXL3Core/BankCount.h), [`Metal.mm`](../Sources/iEXL3Core/Metal.mm)):**
   - Splits the expert cache across up to `IEXL3_BANKS = 17` Metal buffers (each capped at `min(device.maxBufferLength, 1 GiB)` with whole-slot alignment so a `4 GiB` cache works even on `256 MiB`-per-buffer devices) bound through a single Metal argument buffer.
   - On the A20 Pro automatic profile, iEXL3 reads the first prompt with at most `4096 MiB` of cache. Before the first generated token's next pass it checks free memory again and adds whole Metal banks up to `4608 MiB`. A refused allocation or a cancellation keeps the smaller cache. The extra banks also depend on how much memory the whole phone has left. See [Memory](#memory-warnings-and-phone-wide-shortages).
2. **4 KiB APFS/NVMe Block Alignment ([`Checkpoint.mm`](../Sources/iEXL3Core/Checkpoint.mm), [`Pager.hpp`](../Sources/iEXL3Core/Pager.hpp)):**
   - Instead of padding file reads to `16 KiB` Darwin VM pages, `Checkpoint` aligns direct `F_NOCACHE` (`IEXL3_BYPASS_FILE_CACHE`) expert reads to **4 KiB APFS/NVMe physical blocks** (`IEXL3_PAGE_IO`). Each 32-bit GPU slot ticket packs `physicalSlot | ((prefixBytes / 4) << 16)`: the kernel offsets its pointer by the high 16-bit word displacement so leading block bytes never enter dot products, fitting `+19` extra experts in `1,536 MiB` (`+32` in `2,560 MiB`) and cutting read amplification.
3. **Early Route Publication & Single-SIMD `select_cached` Indirect Dispatch:**
   - As soon as `route_top8` finishes, the GPU commits a tiny buffer so the CPU sees the chosen expert IDs *before* the shared dense expert or next-layer forecast runs.
   - Simultaneously, `select_cached` inspects a `1 KiB` GPU snapshot of the current layer's `256` slot mappings in a single 32-lane SIMD group, deduplicates hits across the `1..4` batch rows, writes disjoint hit task descriptors (`Work::hitOffset`), and populates **5 indirect threadgroup grids** (`dispatchThreadgroups(indirectBuffer:...)`). All cached experts run on the GPU while NVMe reads are in flight.
   - On an A20 Pro the CPU polls a shared event for up to 4 ms to learn that a command has finished, instead of sleeping until Metal wakes it. The command that computes the missing experts and the next route is submitted before their reads finish and starts when the CPU signals a second event. Every pass still confirms the status of its last command before anything uses its scores. Over eight matched pairs this cut the median time of whole conversations by 3.0–3.2%. [Duo measurements](duo.md#keeping-the-gpu-awake-during-reads) include the variants that did not help.
4. **Power-Law Decayed Frequency × Router-Weight `SlotMap` ([`Pager.hpp`](../Sources/iEXL3Core/Pager.hpp), [`Pager.mm`](../Sources/iEXL3Core/Pager.mm)):**
   - Every hit is detached/pinned *before* any miss selects a victim.
   - Slots track exponentially decayed frequency (`Decay = 0.975` per step) incremented by `1 + 5.0 × routerWeight` (plus a `ProtectBonus = 4.0` when an expert is reused `>= 2` times inside a 4-row MTP block or multi-row tile), scored against `(age + 2.0)^1.2`.
   - When an expert is evicted, its `(freq, lastPos)` persists in a flat **ghost `History` table** (`10,240` entries): recurring conversation experts immediately regain protected priority upon re-admission, whereas one-off prompt-scan experts decay out without churning the working set.
   - On an A20 Pro iPhone and the original 35B geometry, a 16–191 row tile after a 1–4 row pass gives later layers priority until they run. The allocator can always choose any unpinned slot if necessary. If both input length and the first layer's routed set match the previous short tile, newly fetched weights also have lower priority than those present when the tile began. A false match only changes which bytes must be read again. It cannot change which experts run. This needs 1,344 bytes of bit sets per slot map, plus counters and flags. The original calculation applies to generation. [Duo measurements](duo.md#keeping-useful-experts-through-a-new-prompt) cover both repeats and changes of topic.
5. **KNN Error-Corrected Route Forecasting & 16-Slot Async Pool:**
   - Before layer `i` finishes, `forecast_routes` estimates layer `i+1` router logits from current streams using layer `i+1`'s mixer and router. Because skipping layer `i`'s MoE output introduces systematic bias, each layer maintains a **64-entry ring buffer** (`2.5 MiB` total across 40 layers) storing `(forecastLogits, actualPostAttentionLogits - forecastLogits)` in FP16. New forecasts compute a softmax-weighted KNN query (`dot / 8`) over the 64 entries and add `0.75 × weightedError`.
   - Across `1..4` MTP rows, candidate experts are ranked by **standardized margin above the 9th-place logit** (`(s - s_9) / sigma`) so confident picks from any speculative row take priority.
   - Up to `forecast_depth = 6` missing candidates dispatch into `MaxFutures = 16` **unmapped** physical pool slots, each tracked by its own `dispatch_group_t`. When layer `i+1`'s real router matches an in-flight future, the pager waits *only* on that future's `dispatch_group_t` and swaps its physical slot index into `SlotMap` in **O(1)**; unused forecasts drain asynchronously in the background without ever blocking a GPU fence.
6. **Multi-Tile Streamed Prefill & Layer Rebalancing ([`Prefill.hpp`](../Sources/iEXL3Core/Prefill.hpp)):**
   - Long prompts (`IEXL3_STREAM_PREFILL`) group up to `32` consecutive tiles (`1,024` tokens/tile, staging capped at `384 MiB` with `>= 448 MiB` headroom) at each layer before advancing to the next layer, pinning each loaded expert across all tiles in the window and overlapping tile `t+1` routing with tile `t` NVMe reads via double-buffered route descriptors (`~8.2 MiB`). At the end of prefill, protected cache slots are rebalanced evenly across all `40` layers (weighting whole-prompt frequency and the final `64` tokens equally) so layer `0` isn't starved when decode starts.

---

## 5. 4-Row Multi-Token Prediction, 1-Bit Sign Sieve & Lossless Rollback

Single-token decoding pays dense weight bandwidth and uncached NVMe latency on every emitted token. iEXL3 uses Qwen4's native 1-layer MTP sidecar ([`Draft.mm`](../Sources/iEXL3Core/Draft.mm), [`Draft.metal`](../Shaders/Draft.metal)) to draft up to `3` tokens (`[base, g1, g2, g3]`) and verify all `4` rows in a single target pass (`2.32 tok/pass` on physical iPhone Duo).

```mermaid
flowchart LR
    Base["Committed Token t0 + Target Streams"] --> Draft["1-Layer Clean-Mmap .iexl3-draft (~294 MiB)"]
    Draft --> Sieve["Sign scores and selected 128-token pages"]
    Sieve --> Gate{"Confidence and recent acceptance"}
    Gate -- "Skip the guess" --> T1["1-Row Target Pass [t0]"]
    Gate -- "1..3 Guesses" --> T4["Batched Target Pass [t0, g1, g2, g3] (Deduplicated EXL3 Reads)"]
    T1 --> Verify["Sequential Target Sampler (+ Optional IEXL3Constraint Mask)"]
    T4 --> Verify
    Verify --> Commit{"Accepted k of 4?"}
    Commit -- "All Match (k=4)" --> Full["Emit 4 Tokens (4th Pending); Advance State"]
    Commit -- "Mismatch / Stop at Row m < 3" --> Replay["Rewind to Post-Row-0 GDN Checkpoint + Replay m Updates via gdn_verify"]
```

The [one-layer draft](../Sources/iEXL3Core/Draft.mm) uses 256 prepared experts and shares the target vocabulary head. A file-backed session can map its prepared weights from `.iexl3-draft`. With prediction on, an A20 Pro iPhone can also request residency for the mapped main model, the draft and the expert cache. The request is made when `Session.prepareReply()` is called, at the start of a text prompt of 128 tokens or fewer, or three layers before the end of a longer one. It requires the 35B shape, a native head and at least 384 MiB of available process memory. The entire main mapping must fit within 1,536 MiB for 4-bit dense weights or 2,048 MiB for 6-bit dense weights. The draft mapping must fit within 384 MiB. The engine holds the memory until the reply ends or is cancelled, and releases it when the cache shrinks. See [Preparing Memory Before Send](#preparing-memory-before-send). The driver decides when to make the allocations resident.

The [sign sieve](../Shaders/Sieve.metal) stores one sign bit per head weight and one scale per row. Four activation bit planes turn the first draft search into population counts. The sieve ranks pages of 128 rows, then evaluates the selected rows with the original weights. Each page contributes its two highest logits to the confidence estimate. The target still scores the full 248,320-token vocabulary. Pair-only prediction omits the sign index.

For the 35B model on A20 Pro iPhones, the 4-bit and 6-bit dense paths can rank all 1,940 page scores in eight SIMD groups, keep the 32 best pages and rescore 4,096 tokens. The final projection and the two winners per page share a kernel. The compact path requires a compatible native four-bit head with two aligned slices and all three specialized pipelines. Other cases retain the bucket selector, which includes the first 96 pages and two winners per interleaved bucket.

During compact prediction the CPU reads a token’s sixteen lexical rows while the GPU scores its draft candidates. Verification reuses both the embedding and the lexical inputs already prepared for each proposed position. The last position is not known until drafting ends. Its token embedding loads first, and its lexical rows load on another thread while the first layer runs. The CPU waits for them before it lets the second layer start, because that layer is the first to use them. Lexical rows for replies are read on four threads. On the physical iPhone Duo this cut reply time after the first token by 1.8% at the median. See [the Duo measurements](duo.md#reading-the-last-token-during-the-first-layer). The optimization requires a streaming or lookahead session, enough existing workspace and no active image expansion. If the read fails or cancellation is detected, the engine waits for the submitted command to finish before releasing the workspace. The target model still verifies every emitted token.

If a draft shortlist contains an out-of-range token or a nonfinite score, the predictor declines that proposal. At the first position the engine runs one ordinary target step. At later positions it verifies the valid prefix of the proposed block. The invalid ID never reaches an embedding lookup or a sampling constraint. This recovery applies only to the optional shortlist. GPU failures and target sampling errors still propagate.

The confidence estimate is the winning softmax probability over the page finalists. The first score multiplies it by `sqrt(0.5 + 0.65 × recentAcceptance)`. The moving average starts at 0.75 and gives each new outcome a weight of 0.10. Additional guesses multiply this score by their own confidence.

| Draft decision | Bucket selector | Compact selector |
|---|---:|---:|
| Verify the first guess | 0.70 | 0.38 |
| Attempt a second guess | 0.83 | 0.88 |
| Keep the second guess | 0.80 | 0.65 |
| Attempt a third guess after keeping the second | Always | 0.80 |
| Keep the third guess | 0.80 | 0.65 |

Each threshold is inclusive. Stop tokens end drafting and the sequential target sampler decides whether to stop. Changing a proposal can change the number of passes. [The Duo checks](duo.md#checking-the-combined-decoder) compare committed target logits, sampled IDs and the random state with serial decoding.

- **Single-Checkpoint `gdn_verify` Replay Rollback (`-120 MiB` RAM):**
  - Saving full FP32 GDN states (`60 MiB`) after rows `0`, `1`, and `2` would cost `180 MiB`. Because row `0` (`t0`) is guaranteed to commit, iEXL3 snapshots **one** `60 MiB` GDN state immediately after row `0`, plus tiny normalized `QKV`, `decay`, and `beta` vectors for rows `1..3` (and small conv/PLE delay snapshots).
  - If row `0` rejects `g1`, iEXL3 restores the post-row-0 snapshot directly. If `2` or `3` tokens commit before a mismatch, `gdn_verify` ([`Shaders/State.metal`](../Shaders/State.metal)) replays `1` or `2` vector updates from that checkpoint in microseconds — zero re-execution of attention or MoE experts, saving **`120 MiB`** of dirty RAM.
- **Exact RNG & Constrained-Sampling Parity ([`Constraint.hpp`](../Sources/iEXL3Core/Constraint.hpp)):**
  - Verification visits target rows `0..width-1` sequentially. At row `r`, if a `IEXL3Constraint` (`TokenMask`) is active, `mask` fills the `248,320`-bit bitmap for the current grammar state, the sampler draws using the exact same RNG rule as serial decode, and `accept` advances the grammar immediately.
  - The first mismatch (or sampled stop token) halts the loop: unreached rows `r+1..` **never draw from the RNG and never touch the grammar**, speculative KV/indexer slots at `position + committed..` are overwritten on the next pass, and the mismatched target sample becomes the pending input token. Draft guesses themselves never enter the grammar, so no grammar snapshots or rollbacks are needed.

---

## 6. Memory Accounting, Long-Context KV8/KV4 & iOS Jetsam Safety

iOS terminates foreground apps based on **private dirty memory (`phys_footprint`)**, not virtual address space. It can also end an app when the whole phone runs out of pages, even if the app is within its own limit. iEXL3 coordinates eight mechanisms across [`Planning.hpp`](../Sources/iEXL3Core/Planning.hpp), [`Resident.mm`](../Sources/iEXL3Core/Resident.mm), [`KVLayout.h`](../Sources/iEXL3Core/KVLayout.h), and [`Prompt.mm`](../Sources/iEXL3Core/Prompt.mm):

1. **Zero-Footprint Read-Only Clean Mappings (`.iexl3-resident` & `.iexl3-draft`):**
   - When `preparedWeights` (`IEXL3_FILE_WEIGHTS` / `IEXL3_PREPARE=1`) is enabled on a writable model directory, converted dense matrices (`1,384 MiB` at Q4 to `2,222 MiB` at Q8 on Balanced) and draft experts (`~294 MiB`) stream atomically to disk with per-slice SHA-256 digests and shape signatures.
   - Subsequent opens (`0.52–0.66 s` on iPhone Duo) `mmap` those files `MAP_PRIVATE` (written pages stay copy-on-write and are never stored back to the file) and wrap page-aligned regions via `MTLDevice.newBufferWithBytesNoCopy`, so Darwin treats `1.7–2.5 GiB` of weights as clean, reclaimable file cache rather than Jetsam-counted dirty pages.
2. **Two-Phase Adaptive Memory Planner (`iexl3 --plan` / `MemoryPlan::choose`):**
   - Before opening files, `Planning.hpp` budgets dense weights, KV + indexer buffers, GDN state + rollback, prefill scratch, and MTP draft/sieve overhead against `os_proc_available_memory()` (`iexl3_available_memory`). On native-K4 checkpoints (`2.65`, `K2`, `3.17`), Automatic dense precision steps down from `Q8 → Q6` whenever `Q8` would squeeze the expert cache below `3 GiB` (freeing `419 MiB` for experts at `+0.00175` KL). After Metal allocates dense buffers, [`Load.mm`](../Sources/iEXL3Core/Load.mm) re-queries live OS headroom before sizing expert banks.
   - On the A20 Pro with the 35B shape, an immediate reopen can briefly see memory still charged to the previous session. For reused file-backed weights, final cache sizing takes the larger of the initial and post-load readings, deducts nonmapped Metal allocations, then caps that result by current available memory and the remaining recommended working set. The usual workspace reserve and cache ceiling still apply. See [the Duo cancellation and reopen checks](duo.md#closing-a-session-and-reopening-immediately).
   - The optional weight residency request keeps the mapped Metal buffers alive until both its background work and the engine's use have finished. The last owner ends residency. Cancellation, shrinking the cache and closing a session can drop the engine's reference without waiting on the worker.
3. **Hybrid Prefix + Recent Ring + Packed KV8 / KV4 Archive (`128 – 65,536` Context):**
   - Configured via [`KVLayout.h`](../Sources/iEXL3Core/KVLayout.h) and [`Shaders/KVCache.h`](../Shaders/KVCache.h) (`IEXL3_KV8` / `IEXL3_KV4` for `context >= 8,192`):
     - **First `128` sink tokens:** Stored permanently in full FP16 (`2,048 B/row/layer`).
     - **Rolling `512 + batch` recent ring:** Stored in circular FP16 so local attention and in-flight prompt tiles read exact half-precision keys/values.
     - **Append-only packed archive (`pos >= 128`):** Quantizes 32-channel groups after RoPE with per-group FP16 `(scale, offset)` (`1,152 B/row/layer` for KV8, `640 B/row/layer` for KV4).
   - For Qwen4-35B on an A20 Pro with 16 KiB pages and a context of at least 4,096 tokens, iEXL3 reserves address space for the full cache and initially exposes only 512 rows to Metal. It doubles that capacity through 8,192 rows, then adds 8,192 at a time up to the configured context. Each new view retains the backing pages. If Metal declines a view, iEXL3 copies the active buffer into ordinary shared storage. This preserves the chosen precision.
   - Before predicting, iEXL3 covers every possible row in the verification block. Growth checks the memory budget and can release expert banks. Reset releases expanded views and any incomplete allocation. The next evaluation recreates them on demand. See the [Duo boundary checks](duo.md#growing-attention-beyond-4096-positions).
   - Across all `10` QSA layers + indexer at `65,536` context, attention state drops from **`1,361 MiB` (FP16)** to **`815 MiB` (KV8)** or **`495 MiB` (KV4)** while scoring `3/3` exact 64K needle retrieval in all three modes.
4. **In-Memory Prompt Retry Checkpoints ([`Prompt.mm`](../Sources/iEXL3Core/Prompt.mm)):**
   - For prompts `>= 128` tokens (`cacheLastPrompt: true` / `iexl3_save_prompt`), iEXL3 snapshots mutable GDN/conv/PLE state, final logits, draft state, rotary state, and any overwritten recent-ring KV slice while leaving append-only KV history untouched — enabling instant regeneration (`iexl3_rewind_prompt`) when input token IDs match (disabled automatically for visual history or after cache shrinking).
5. **Post-Prefill Workspace Reclaim & Pre-Send Warming:**
   - Large multi-tile prefill staging and draft input buffers are freed as soon as generation starts. Optional pre-send warming (`SessionPreparation` / [`OpeningOrder.hpp`](../Sources/iEXL3Core/OpeningOrder.hpp) / `iexl3_stage_prefix`) preloads universal system-header experts in 16-read waves while the user types (capped at `<= 50%` of slots, `24`/layer, `1 GiB`), aborting immediately on Send, Low Power Mode, or `.serious` thermal state.
6. **Non-Blocking 12-Bank Gentle Cache Shrink (`iexl3_request_cache_reduction`):**
   - `Session.requestCacheReduction()` sets an atomic flag safe to call directly from a UIKit memory-warning handler. At the next layer fence (prefill) or block fence (decode), `Pager::shrink` drains in-flight reads, drops the retry checkpoint, releases banks gradually (targeting a gentle 12-bank step down toward `minimumBanks` rather than halving), and compacts surviving `SlotMap` tickets in place without reallocating Metal buffers or losing context/RNG state.

### Memory Warnings and Phone-Wide Shortages

7. **Conditional Extra Cache on A20 Pro (`MemoryPlan`, `Engine::returnExtraCache`):**
   - iOS sends a critical memory warning once an app uses 80% of its limit, about `4,915` of `6,144 MiB` on the iPhone Duo. A `4,608 MiB` expert cache reaches that during long replies even when the phone has memory to spare. Other processes can also pin pages. iOS ended the test app twice when the phone as a whole ran short.
   - The banks above `4,096 MiB` are therefore treated as a loan. iEXL3 counts free, file-backed and purgeable pages across the phone. It adds the extra banks only with at least `1,700 MiB` of such room, and otherwise checks again after `2 s`.
   - After a memory warning, iEXL3 keeps the whole cache if the phone still has `1,200 MiB` of room and the app has `768 MiB` left. Otherwise it releases only the extra banks and does not add them again in that session. A second warning uses the gradual reduction above.
   - Without a warning, falling below `900 MiB` of room also releases the extra banks. They can return after `30 s` if the room does. `Telemetry.returnedCaches` counts these releases. The [Duo memory tests](duo.md#memory-warnings-and-the-larger-cache) cover both responses.

### Preparing Memory Before Send

8. **Held Residency on A20 Pro (`Session.prepareReply`, `Engine::requestMemory`):**
   - About a second after a reply, Metal lets go of the model’s memory. iOS then compresses part of the idle expert cache, and more of it the longer the user reads. The next prompt has to wait until that memory is unpacked, which took up to `2.1 s` on the iPhone Duo.
   - Call `Session.prepareReply()` when the user starts typing and again as they type. It asks Metal to bring the weights and the expert cache back in the background and returns at once. Repeated calls only extend the time. `SessionPreparation` makes the first request itself once the session has loaded, and its own `prepareReply()` extends that while the user types the first message.
   - The memory stays resident until the reply ends. Without a Send it is released `10 s` after the last call. A memory warning or an image encode releases it right away.
   - Apps that never call it still get the request at the start of each prompt, which helps less. The [Duo tests](duo.md#preparing-memory-while-the-user-types) compare both.

---

## 7. Runtime Stack & Capabilities

Dependencies flow strictly bottom-up without circular layers or runtime bloat:

![iEXL3 engine and layer architecture: Metal GPU layer, iEXL3Core, iEXL3Kit, and consumers](assets/architecture.svg)

```mermaid
flowchart BT
    Shaders["Shaders/ (Metal 3.1: Static q35_* + Function Constants) & Accelerators/ (Metal 4 TensorOps)"]
    Core["Sources/iEXL3Core/ (C++20 / Obj-C++ Runtime behind C ABI include/iEXL3.h)"]
    Kit["Sources/iEXL3Kit/ (Swift 6 SDK: Engine, Tools, Structured, Models, Conversation, Benchmark)"]
    CLI["Sources/iEXL3CLI/ (iexl3 CLI & Network.framework OpenAI HTTP/SSE Server)"]
    App["Sibling RillApp (iOS / macOS UI)"]

    Shaders --> Core
    Core --> Kit
    Kit --> CLI
    Shaders --> App
    Kit --> App
```

- **`iEXL3Core` ([`Sources/iEXL3Core/include/iEXL3.h`](../Sources/iEXL3Core/include/iEXL3.h)):** Owns `ModelConfig`, `MemoryPlan`, `Checkpoint`, `Resident`, `Pager`, `Draft`, `VisionPlan`, `Constraint`, and `iexl3_self_test`. Thread-affine per `iEXL3*` handle except lock-free `iexl3_cancel` and `iexl3_request_cache_reduction`.
- **`iEXL3Kit` ([`Sources/iEXL3Kit/`](../Sources/iEXL3Kit)):**
  - `Engine/`: `Session` actor serializing generation and cancellation, BPE `Tokenizer` (`tiktoken.model` + pinned Qwen4 chat/tool/vision rendering where untrusted user/tool strings never mint control tokens), atomic-turn `ContextWindow`, `SessionPreparation`, and `VisionInput`. Native prefill and decode run synchronously on the caller's thread because `iEXL3*` handles are thread-affine, so actor messages such as `telemetry` and cache servicing queue behind an active reply by design.
  - `Tools/`: `ToolDefinition`, `ToolCall` and `ToolResult`. The incremental `ToolCallStream` state machine (`Visible` / `Hidden <think>` / `Call <tool_call>`), which handles arbitrary UTF-8 chunk splits, lives in `Conversation/AnswerBlocks.swift`.
  - `Structured/`: `JSONSchema` compiler (`type`, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, `minItems`/`maxItems`, scalar `enum`/`const`, `anyOf`, `$defs`, local `$ref`), byte-level `Grammar` pushdown automaton, and lazy `248,320`-bit `TokenMask` vocabulary index (`~0.001–0.06 ms` per step on Mac, engaging automatically after `</think>` when reasoning is enabled).
  - `Models/`, `Conversation/`, `Benchmark/`: SHA-256 catalog verifier, NG4 `SmallTable` packer, incremental Markdown/code `AnswerStream`, and device benchmark helpers shared with `RillApp`.
- **`iEXL3CLI` ([`Sources/iEXL3CLI/`](../Sources/iEXL3CLI)):** Single-binary CLI (`--self-test`, `--plan`, multi-turn chat, `--serve`).
- **`iEXL3Server` ([`Sources/iEXL3Server/`](../Sources/iEXL3Server)):** `Network.framework` local OpenAI server behind `iexl3 --serve`, supporting `/health`, `/v1/models`, and `/v1/chat/completions` (chunked SSE, `reasoning_content`, Unicode-exact visible `stop` holdback filter, `system` prompts, `tools`/`tool_calls`/`role: "tool"`, `response_format`, and a 1-active + 8-waiter FIFO queue with disconnect cancellation).
