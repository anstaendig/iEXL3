# iEXL3 Technical Reference

## 1. Model Profiles & CLI Environment Variables

All checkpoints and MTP sidecars are SHA-256 pinned in [`Sources/iEXL3Kit/Resources/Models.json`](../Sources/iEXL3Kit/Resources/Models.json) and [`Sources/iEXL3Kit/Resources/Imports.json`](../Sources/iEXL3Kit/Resources/Imports.json). Storage Saver (`Tools/prepare-phone.py --small` / `iexl3 --pack-ng4`) packs `ngram_embedding.safetensors` (`20.80 GB` NG8) into `ngram.ng4` (`10.56 GB` NG4, saving `10.24 GB`).

| Profile | ID | Source | Routed Bits | Bytes / Expert | Vocab Head | Size (NG8 + MTP) | Size (NG4 + MTP) |
|---|---|---|---:|---:|---|---:|---:|
| **Compact** | `2.17` | EXL3 (`turboderp`) | `2.0 bpw` | `801,804 B` | 3-bit *(dense)* | `32.27 GB` | `22.03 GB` |
| **Compact Plus** *(import)* | `K2` | EXLR8 (`kindlingai`) | `2.0 bpw` | `801,804 B` | **Native K4** | `31.79 GB` | `21.55 GB` |
| **Balanced** *(default)* | `2.65` | EXL3 (`turboderp`) | `2.5 bpw` | `998,412 B` | **Native K4** | `34.35 GB` | `24.11 GB` |
| **Detailed** | `3.17` | EXL3 (`turboderp`) | `3.0 bpw` | `1,195,020 B` | **Native K4** | `36.65 GB` | `26.41 GB` |
| **Precision** | `4.17` | EXL3 (`turboderp`) | `4.0 bpw` | `1,588,236 B` | 5-bit *(dense Q8)* | `41.02 GB` | `30.78 GB` |
| **EXL3 5.13** | `5.13` | EXL3 (`turboderp`) | `5.0 bpw` | `1,981,452 B` | 6-bit *(dense Q8)* | `45.21 GB` | `34.97 GB` |

| Environment Variable | Default | Description |
|---|---|---|
| `IEXL3_LIBRARY` | *(auto)* | Path to compiled Metal shader library (`IEXL3Tensor.metallib` loaded beside it if present). Unset, `.build/shaders/macosx/iEXL3.metallib` is resolved beside the `iexl3` executable first, then relative to the working directory. |
| `IEXL3_CONTEXT` | `4096` | Context capacity in tokens (`128` – `65536`). |
| `IEXL3_CACHE_MIB` | `0` *(auto)* | Expert cache ceiling in MiB (`0` auto-plans up to `4096 MiB` from live memory headroom, or up to `4608 MiB` after the first token for the 35B model with six-bit dense weights and `8192` context on A20 Pro). |
| `IEXL3_BITS` | `0` *(auto)* | Resident dense weight precision (`0` auto, `4`, `5`, `6`, `8`, `16`). |
| `IEXL3_KV_BITS` | `16` | Attention KV precision (`16`, or `8` / `4` when `IEXL3_CONTEXT >= 8192`). |
| `IEXL3_MTP` | `auto` | Multi-Token Prediction (`auto` enables 4-row MTP when memory allows and the catalog predictor file is present, in `--plan`, chat and `--serve`; `1` requires the 4-row MTP sidecar; `0` decodes serially). |
| `IEXL3_PREPARE` | `0` | `1` persists clean-mmap `.iexl3-resident` and `.iexl3-draft` caches in a writable model folder. |
| `IEXL3_TEMPERATURE` | *Qwen4 preset* | Sampling temperature override (`0` greedy – `2.0`). Defaults to `0.7` when reasoning is `off`, `1.0` when reasoning is enabled. |
| `IEXL3_TOP_P` | *Qwen4 preset* | Nucleus sampling `top_p` override (`(0, 1]`). Defaults to `0.8` when reasoning is `off`, `0.95` when reasoning is enabled. |
| `IEXL3_TOP_K` | `20` | Top-k sampling override (`1` – `256`). |
| `IEXL3_PRESENCE_PENALTY` | *Qwen4 preset* | Presence penalty override (`-2.0` – `2.0`). Defaults to `1.5` when reasoning is `off`, `0.0` when reasoning is enabled. It applies only to tokens of the current reply, including earlier parts of a reply resumed with `continueReply()`. Prompt and history tokens are never penalized (`iexl3_set_presence_penalty` takes that seen set explicitly). |
| `IEXL3_MAX` | `512` | Maximum completion tokens per reply (`1` – `IEXL3_CONTEXT`). |
| `IEXL3_REASONING` | `off` | Default Qwen4 reasoning effort (`off`, `low`, `high`, `xhigh`). |

## 2. Local OpenAI-Compatible Server (`iexl3 --serve`)

```sh
.build/release/iexl3 --serve MODEL_DIRECTORY [--host 127.0.0.1] [--port 8080]
```

Binds a numeric IPv4/IPv6 address via `Network.framework` with no authentication (keep on loopback; placeholder `api_key` values are ignored). One `Session` admits 1 active generation + up to 8 FIFO waiters (9th waiter receives HTTP `503`); concurrent connections are capped at 64, the `Host` header must be an IP literal or `localhost` (otherwise `403`, blocking browser DNS rebinding), and `POST /v1/chat/completions` requires `Content-Type: application/json` (otherwise `415`, blocking cross-origin simple requests). Client disconnect cancels queued or running work (the write side closing counts as a disconnect — keep the connection open until the response arrives), and `SIGINT`/`SIGTERM` drain gracefully. Request bodies require `Content-Length` (`<= 1 MiB`, headers `<= 16 KiB`; chunked framing returns `400`, oversized `413`).

### Endpoints

- **`GET /health`** — Bypasses queue; returns `{"status":"ok","model","context","cache_bytes","prediction_width","active","queued"}`.
- **`GET /v1/models`** — Bypasses queue; returns `{"object":"list","data":[{"id":"2.65","object":"model","created":0,"owned_by":"iexl3"}]}`.
- **`POST /v1/chat/completions`** — Continues the session in place when the request extends the conversation the session last completed, and otherwise reconstructs it via `Session.restore` (see **Continuation**; text-only: image turns are not reconstructed, so resend images in a fresh session):
  - **Core fields:** `model` (must match `/v1/models`), `messages`, `stream` (`true` for chunked `text/event-stream` SSE ending with `data: [DONE]`), `stream_options: {"include_usage": true}`, `temperature` (`0..2`), `top_p` (`(0, 1]`), `top_k` (`1..256`), `presence_penalty` (`-2..2`), `seed` (default `1234`), `max_completion_tokens` / `max_tokens`, `reasoning_effort` (`off|low|high|xhigh`, emitted in `message.reasoning_content` / `delta.reasoning_content`), and `stop` (1–4 non-empty strings matched against visible content only). Unspecified sampling fields inherit Qwen4's recommended preset for the effective `reasoning_effort` (`off`: `0.7 / 0.8 / 20 / 1.5`; `low|high|xhigh`: `1.0 / 0.95 / 20 / 0.0`) unless pinned by `IEXL3_*` server environment overrides.
  - **System & Tools:** Optional single leading `{"role":"system","content":"..."}` maps to `Settings.systemPrompt`. `tools` accepts OpenAI function definitions (`{"type":"function","function":{name,description,parameters}}`); `tool_choice` accepts `"auto"` or `"none"` (`"required"`, forced objects, and deprecated `functions`/`function_call` return `400`). Assistant tool calls emit `finish_reason: "tool_calls"` and `message.tool_calls` (`delta.tool_calls` in SSE); `function.arguments` keeps every number at the exact value the model produced, so integers beyond 64 bits and long decimals survive unchanged, while equal-valued spellings such as `1.2300`, `1e3` or `-0` may be normalized; arguments must be valid JSON with numbers of at most 256 bytes and at most 128 nested levels; a call whose numeric argument overflows to infinity (such as `1e400`) is not treated as a tool call. Follow-up requests must supply one `{"role":"tool","tool_call_id":...,"content":...}` message per call.
  - **Structured Outputs:** `response_format` supports `{"type":"text"}`, `{"type":"json_object"}`, and `{"type":"json_schema","json_schema":{"name":...,"strict":...,"schema":{...}}}`. Between JSON tokens the constraint allows one optional line break followed by at most 20 spaces or tabs, so a model cannot stall on whitespace. The schema is read from the request bytes, so numbers keep their exact spelling, and a schema that accepts no value is rejected with 400. That includes a required property that is forbidden or impossible, `minItems` above `maxItems`, a `type` that excludes every `const`/`enum` value, and a mandatory recursive cycle that no value of at most 128 nested levels can satisfy. Generation never reaches a prefix it cannot complete. Generated numbers are at most 256 bytes, and a branch that allows only integers produces plain digits without a fraction or exponent, unless one of its `enum`/`const` values is spelled that way. Unused `$defs` are not compiled, and a schema whose `anyOf` branches expand to more than 65,536 alternatives in total is rejected as too complex. Object keys must use the exact Unicode spelling declared in the schema. `stop` cannot be combined with `json_object` or `json_schema` and returns 400.
  - **Status codes:** `400` bad JSON/messages/schema/framing, duplicate tool names, invalid tool-call parameter names, messages over 1,000,000 UTF-16 code units, or exhausted context, `403` non-local `Host`, `404` unknown route or model ID, `405` wrong HTTP method, `413` payload too large, `415` wrong `Content-Type`, `500` engine error, `503` FIFO queue full.
  - **Continuation:** a request continues the existing session context without re-prefilling only when its `messages` extend the last cleanly finished conversation by that reply plus one user message, its settings differ at most in sampling and `max_tokens`, and `Session.completedContext` still names that conversation. The server passes that identifier to `Session.restoreOrContinue(_:settings:from:)`. Any intervening request, failure, cancellation, `length` or `tool_calls` finish invalidates it, and the request falls back to `Session.restore`. The two paths are not token-identical. A continued context keeps the generated tokens, including earlier `<think>` content and untrimmed answers. A reconstructed context re-tokenizes the transcript with replay formatting: an empty think block, and answers trimmed when tools or a system prompt are set. Outputs and the context budget can therefore differ slightly, as they do between an in-process `Session` chat and a restored one. `usage.prompt_tokens` always reports the full context length, whichever path ran.

## 3. Swift (`iEXL3Kit`) & C (`iEXL3Core`) Capability APIs

C ABI declarations live in [`Sources/iEXL3Core/include/iEXL3.h`](../Sources/iEXL3Core/include/iEXL3.h); Swift APIs live in [`Sources/iEXL3Kit/`](../Sources/iEXL3Kit).

### iOS App Integration, Shaders, Catalogs & Privacy Manifest

Downstream iOS apps can consume `iEXL3Kit` directly as a versioned SwiftPM dependency (`.package(url: "https://github.com/anstaendig/iEXL3.git", from: "0.1.2")`) paired with the prebuilt iOS shader archive published on each GitHub Release (`iEXL3-v<version>-ios-shaders.tar.gz`) — no sibling `iEXL3` source checkout or Metal toolchain is required.

- **Prebuilt iOS Shader Archive (`iEXL3-v<version>-ios-shaders.tar.gz`):**
  - `iphoneos/iEXL3.metallib` and `iphonesimulator/iEXL3.metallib`: Metal 3.1 libraries built with `-mios-version-min=18.0` / `-mios-simulator-version-min=18.0`, containing both dynamic function-constant kernels and static Qwen4-35B-A3B (`-DIEXL3_STATIC_35B`, `q35_*`) kernels.
  - `iphoneos/IEXL3Tensor.metallib` and `iphonesimulator/IEXL3Tensor.metallib`: Metal 4.0 cooperative TensorOps prefill libraries built with `-mios-version-min=26.0` / `-mios-simulator-version-min=26.0` for Apple A20 Pro / iOS 26+ hardware.
  - `SHA256SUMS.txt`: per-file SHA-256 checksums for all four `.metallib` artifacts (in addition to the release-level `SHA256SUMS.txt`).
  - Copy the slice matching `$(PLATFORM_NAME)` (`iphoneos` or `iphonesimulator`) into `$(TARGET_BUILD_DIR)/$(UNLOCALIZED_RESOURCES_FOLDER_PATH)/` in a build phase (or embed `iphoneos/*.metallib` directly for device-only builds). Because `iEXL3.metallib` is named separately from `default.metallib`, it never collides with an app's own `.metal` shaders.
- **Automatic Shader & `IEXL3Tensor.metallib` Lookup:**
  - Applies uniformly across `Session(directory:library:...)`, `SessionPreparation(library:...)`, `Session.testGPU(library:)`, `Session.checkedKernels(library:)`, `VisionInput.encode(imageData:directory:library:...)`, `BenchmarkBuild.current(library:)`, `DeviceBenchmark.run`, and `DeviceBenchmark.generate`.
  - When `library == nil` (default): `iEXL3Core` checks `Bundle.main` for `iEXL3.metallib` first, then falls back to `MTLDevice.makeDefaultLibrary()` (`default.metallib`, preserving compatibility with apps that compile `Shaders/` directly). On iOS 26+ / macOS 26+, it automatically loads `IEXL3Tensor.metallib` from the same directory as the resolved base library (falling back to `Bundle.main/IEXL3Tensor.metallib`). On iOS 18–25 or when `IEXL3Tensor.metallib` is omitted, prefill transparently uses the Metal 3.1 path with identical numerical output.
  - When an explicit `library: URL` is passed (for example from a custom bundle via `Session.bundledLibrary(in: myBundle)`): `iEXL3Core` loads that exact `.metallib` and looks for `IEXL3Tensor.metallib` only in the same directory.
- **Bundled Catalog & Benchmark Resources (`Models.json`, `Imports.json`, `Benchmark.json`):**
  - SwiftPM packages [`Sources/iEXL3Kit/Resources/`](../Sources/iEXL3Kit/Resources) into `iEXL3_iEXL3Kit.bundle` automatically.
  - Read SHA-256 pinned profiles via `try Model.catalog(includingImports:)` (`Models.json` + `Imports.json`), match local checkpoint directories via `try Model.identify(folder:)`, manage downloads/verification/NG4 Storage Saver (`SmallTable`) via `ModelLibrary`, and load the 400-token reference trace via `try Trace.standard()` (`Benchmark.json`).
- **Privacy Manifest (`PrivacyInfo.xcprivacy`) & Required-Reason APIs:**
  - `iEXL3Kit` bundles [`Sources/iEXL3Kit/Resources/PrivacyInfo.xcprivacy`](../Sources/iEXL3Kit/Resources/PrivacyInfo.xcprivacy) (`NSPrivacyTracking = false`, no tracking domains, no collected data) declaring the three Apple Required-Reason API categories used by `iEXL3Core` and `iEXL3Kit`:
    - `NSPrivacyAccessedAPICategoryFileTimestamp` (`C617.1`, `3B52.1`): `fstat`, `FileManager.attributesOfItem`, and `URL.resourceValues` for verifying checkpoint shards, resident caches, and user-imported folders.
    - `NSPrivacyAccessedAPICategorySystemBootTime` (`35F9.1`): `ProcessInfo.processInfo.systemUptime` for elapsed load/prefill/decode telemetry.
    - `NSPrivacyAccessedAPICategoryDiskSpace` (`E174.1`, `85F4.1`): `fstatfs` and `FileManager.attributesOfFileSystem` for checking free storage before writing `.iexl3-resident` caches or installing models.
  - Host apps using additional APIs (such as `UserDefaults`) declare those in their own app-level `PrivacyInfo.xcprivacy`.

### GPU diagnostics

`Session.checkedKernels(library:)` runs the same tests as `Session.testGPU(library:)` and returns the names of the checks that ran. A missing optional kernel leaves its name out of the result. A failed comparison throws. C callers can use `iexl3_check_kernels(library, &checks, &error)` to read `IEXL3KernelChecks`. Bit `n` of `panel_bits` marks a successful comparison at dense precision `n`. The output is cleared on failure.

`recurrentUpdates` in Swift and `recurrent_updates` in C mean both the update and consolidation kernels passed. The test compares intermediate outputs and the entire recurrent state with serial computation, including partial acceptance and rollback.

On the A20 Pro, prediction for Qwen4-35B can retain up to eight accepted recurrent updates per layer before writing a fresh state matrix. Each update records the decay, key and residual. Prompt checkpointing applies any outstanding updates before saving. Restore and reset discard pending updates. The original snapshot path remains available when the device, model or shader library lacks support.

### Prefill counters

The C function `iexl3_execution_stats(handle)` returns `IEXL3ExecutionStats` separately, preserving the existing `IEXL3Stats` layout. The dispatch and request counters accumulate over the engine lifetime, including resets. The KV size reports the current binding. Swift exposes them as optional `Telemetry` fields to support older measurements.

| Swift field | Meaning |
|---|---|
| `tensorPanelDispatches` | TensorOps launches using paired panels, included in `tensorDispatches` |
| `foldedExpertTiles` | Tiles using the grouped expert kernels, including tiles without short tails. Each tile covers both projections. |
| `residencyRequests` | Early requests issued for mapped main and draft weights together. The driver can defer residency. |
| `compactDrafts` | Draft proposals evaluated with the 32-page selector, included in `proposedTokens` |
| `boundAttentionBytes` | Bytes of the active key and value layout across all attention layers, including the draft layer if present |

`attentionBytes` reports the same layout for the full context. Both figures include the prefix and recent ring for compressed attention. Both exclude index buffers and page rounding. The current binding can fall to zero after reset. C exposes the configured size in `IEXL3Stats.kv_bytes` and the current size in `IEXL3ExecutionStats.bound_kv_bytes`.

`reusedWeights` is true when the engine reuses the complete main store and, if enabled, the complete draft store. Older exports checked the main store alone.

### System Prompts & Native Tool Calling

Qwen4 control markers: `<|endoftext|>` (`248044`), `<|im_start|>` / `<|im_end|>` (`248045`/`248046`), `<tool_call>` / `</tool_call>` (`248058`/`248059`), `<think>` / `</think>` (`248068`/`248069`). Untrusted text and tool outputs are tokenized as ordinary pieces so literal markers cannot forge role boundaries.

```swift
let tool = ToolDefinition(name: "lookup", description: "Lookup code",
                          parameters: ["type": "object", "properties": ["code": ["type": "string"]], "required": ["code"]])
let session = try Session(directory: modelURL, library: metallibURL,
                          settings: Settings(systemPrompt: "Use lookup.", tools: [tool]))
var reply = try await session.reply(to: "Find HKI", onToolCall: { _ in }, onText: { _ in })
if !reply.limited && !reply.toolCalls.isEmpty {
    let results = reply.toolCalls.map { ToolResult(toolCallID: $0.id, content: "Helsinki") }
    reply = try await session.reply(toolResults: results)
}
```

`ToolCallStream` parses `<tool_call>` blocks (`<function=...><parameter=...>`) across arbitrary UTF-8 chunks. `Session` separates reasoning by token ID first, so the parser passes literal `<think>` text through. `ContextWindow` evicts older user turns atomically with all attached `ToolRound` exchanges when `keepRecentTurns == true`.

### Vision Input, Built-In Metal ViT & 3D mRoPE

The [Metal image encoder](../Sources/iEXL3Core/VisionEncoder.mm) streams `model.visual.*` tensors from the active checkpoint. It releases the projection buffers when the call returns. Use `Session.encodeImage(_:maxPixels:progress:)`, `VisionInput.encode(imageData:directory:library:maxPixels:progress:)`, `iexl3_encode_image`, `iexl3_encode_image_file` or `iexl3 --image PATH MODEL_DIRECTORY PROMPT`.

A20 Pro iPhones can stage up to four projections. iEXL3 waits before refilling each slot and drains submitted work on success, cancellation and error. The pipeline starts with more than 384 MiB of process headroom and returns to a single stage below 192 MiB at a block boundary. A CPU-written projection or a packed weight larger than 8 MiB also returns it to a single stage. The [attention kernel](../Shaders/Vision.metal) for 72-channel heads shares each key and value tile across 16 queries. Other head sizes, grids below 16 patches and devices outside this path keep the general kernel. Both kernels process keys in their original order. See [Duo measurements](duo.md#image-encoding-on-december-19-2026).

External Qwen4 ViT post-merge projected rows (model hidden width — `2048` for Qwen4-35B-A3B — contiguous native-endian BF16 or IEEE FP16 words, `T -> merged H -> merged W -> channel`) remain supported via `VisionInput(gridT:gridH:gridW:embeddings:format:)` and `iexl3_prefill_vision`. `gridH` and `gridW` count pre-merge patches (positive even integers; `rows = gridT * (gridH / 2) * (gridW / 2)`), wrapped by `<|vision_start|>` (`248053`), `rows × <|image_pad|>` (`248056`), and `<|vision_end|>` (`248054`), shifting subsequent scalar positions by `max(gridT, gridH/2, gridW/2) - rows`. `Shaders/Attention.metal` applies interleaved `[11, 11, 10]` 3D mRoPE (`theta = 10,000,000`, 64 rotated channels) with `0 MiB` retained decode tensor overhead (28-byte inline rotary state) and full 4-row MTP compatibility.

```swift
let img = try await session.encodeImage(imageData)
let reply = try await session.reply(to: "Describe this image.", images: [img])
```

```c
iexl3_encode_image(handle, rgb, width, height, words, rows * 2048, progress, ctx, &err);
IEXL3VisionSpan span = { .data = words, .elements = rows * 2048, .offset = first_pad,
                        .grid_t = 1, .grid_h = height / 16, .grid_w = width / 16, .format = IEXL3_VISION_FP16 };
iexl3_prefill_vision(handle, tokens, count, &span, 1, progress, ctx, &err);
```

### Structured Outputs & JSON Schema

- **Supported JSON Schema Subset:** `type` (`object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, or array of types), `properties`, `required`, `additionalProperties` (bool or schema), `items`, `prefixItems`, `minItems`, `maxItems`, scalar `enum` / `const` (strings, booleans, `null`, and numbers up to 256 bytes), `anyOf`, `$defs` / `definitions`, local `$ref` (`#` or an exact `#/...` JSON Pointer), and boolean schemas (`true` / `false`). `$ref` and `anyOf` must be the only constraint in their schema object; annotations such as `title` and `description` are allowed beside them. A schema may nest at most 128 levels and contain at most 8,191 subschemas, and a `$ref`/`anyOf` cycle that never reaches a typed schema (such as `{"anyOf":[{"$ref":"#"},{"type":"null"}]}`) is rejected. `oneOf`, object or array `enum`/`const`, `pattern`, remote `$ref`, `$id`, and any other keyword throw on compile.
- **Swift:** Set `settings.responseFormat = .jsonObject` or `.jsonSchema(try JSONSchema(schemaUTF8))`. `TokenMask` builds a lazy `248,320`-bit vocabulary index (`3,880 × UInt64`). When `effort != .off`, `<think>...</think>` remains unconstrained and JSON masking activates immediately after `</think>`. Check `!reply.limited` (or call `session.continueReply()`) before parsing output.
- **C:** Pass `IEXL3Constraint { void *user; int (*mask)(void *user, uint64_t *bits, uint32_t vocab); void (*accept)(void *user, uint32_t token); }` to `iexl3_sample_constrained` and `iexl3_advance_constrained`. `accept` runs strictly on committed target tokens (never unaccepted MTP draft guesses), maintaining exact RNG and grammar parity with serial decode.

### Verifying target scores

The C entry point `iexl3_advance_scored` follows `iexl3_advance` and takes a non-null `IEXL3Target` observer plus a context pointer before the error argument. It calls the observer synchronously once for each target draw, in output order. Each call supplies the complete FP32 target row, vocabulary size, sampled ID and generator state after that draw. The row is borrowed and valid only during the call. Copy it before returning if you need to keep it. Avoid calling the same engine from an observer. A failed advance can have already reported intermediate draws, so discard that trace.

iEXL3Lab uses this entry point for untimed cache replay. It includes the first sample after prefill and accumulates SHA-256 over the FP32 row in vocabulary order, the UInt32 token ID and the UInt64 generator state for each sample. Values are little-endian. The resulting `targetTraceHash` covers the committed sequence, including a stop token if sampled. It excludes rejected draft candidates. The host checks both serial and predicted runs before accepting projections. Ordinary timed runs do no per-token hashing.

### Config-Driven MoE Dimensions

`ModelConfig` validates `config.json` (`model_type`: `qwen4_moe` or `qwen4_moe_text`, optional nested `text_config`) with EXL3 `mul1` tiles, 4 Hyper-Connection streams (`hc_lowrank = 256`), `head_dim = 256`, GDN `128×128` state heads, QSA top-512 4-key group indexer, PLE layer 2, and 3-gram/8-head n-gram embeddings:

| `config.json` Field | 35B Default | Accepted Domain |
|---|---:|---|
| `hidden_size` (`D`) | `2048` | `1024–4096`, multiple of `256` |
| `vocab_size` (`V`) | `248320` | `248320–524288`, multiple of `128` |
| `num_hidden_layers` (`L`) / `full_attention_interval` (`I`) | `40` / `4` | `L` in `2–128`; `I` in `1–L` (`full_attention` every `I`-th layer) |
| `num_experts` (`X`) / `num_experts_per_tok` (`A`) | `256` / `8` | `X` in `{128, 256}`; `A` in `1–8` |
| `moe_intermediate_size` (`F`) | `512` | Multiple of `128` up to `D/2` (`== shared_expert_intermediate_size`) |
| `num_key_value_heads` (`K`) / `num_attention_heads` (`Q`) | `2` / `16` | `K` in `1–4`; `Q == 8 * K` |
| `linear_num_key_heads` (`J`) / `linear_num_value_heads` (`U`) | `16` / `32` | `J` even in `4–32`; `U == 2 * J` |

Query active model dimensions after `iexl3_open` via `IEXL3ModelInfo m = iexl3_model_info(handle)` (`hidden_size`, `vocab_size`, `num_hidden_layers`, `num_experts`, `num_experts_per_tok`) before allocating `iexl3_eval` / `iexl3_score_prompt` buffers. `Tools/metal.sh` compiles shape-dependent shaders twice into `iEXL3.metallib`: static `-DIEXL3_STATIC_35B` (`q35_*` kernels for zero-overhead 35B execution) and dynamic Metal function constants `0..5` (`D, F, X, K, J, A`).

## 4. Deferred Backlog

- **Item 6 — 8 GB iPhone Hardware Coverage (iPhone 16 Pro / 17 Pro):** Benchmark Compact (`2.17`) and Compact Plus (`K2`) with Storage Saver (`ngram.ng4`, `10.56 GB`) and 4-bit dense weights across `768`, `1,024`, and `1,536 MiB` expert caches on physical 8 GB devices (verifying zero Jetsam terminations, 12-bank gentle cache shrink under iOS memory warnings, fixed-400 serial decode + BF16 KL, and 2-row/4-row MTP replies).
- **Sustained Thermal & Battery Profiling:** Continuous `15–30 min` generation without cooling rests on physical iPhone hardware tracking steady-state `tok/s`, thermal state transitions (`nominal → fair → serious`), and battery/wattage draw.
- **On-Device Long-Context (`>4K`) Profiling:** Physical A20 Pro prefill and decode latency across `8,192` – `65,536` context with `FP16`, `IEXL3_KV8`, and `IEXL3_KV4`.
