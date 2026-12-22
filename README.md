# iEXL3

**Flash-streamed Metal inference engine built for the Apple A20 Pro — running Qwen4-35B-A3B and Qwen4-family EXL3 MoE checkpoints natively on iPhone.**

iEXL3 is a zero-dependency Swift 6, C++20/Objective-C++, and Metal 3.1/4 runtime engineered around the Apple A20 Pro GPU (Apple GPU family 10) and iPhone NVMe flash. It runs 35B-parameter Mixture-of-Experts models (`3B` active per token, `40` layers, `256` routed experts/layer) directly on iPhone by streaming compressed EXL3 experts from flash with clean-mmap resident weights, Metal 4 cooperative TensorOps prefill, and exact numerical parity.

![How iEXL3 executes Qwen4-35B-A3B on Apple A20 Pro hardware: NVMe flash, unified memory and the 7-core GPU](docs/assets/a20-pro-execution.svg)

## Scope

**What iEXL3 is:**
- Native **Apple A20 Pro / iPhone** inference for **Qwen4-35B-A3B** and validated config-driven Qwen4-family EXL3 MoE checkpoints (`qwen4_moe` / `qwen4_moe_text`), with zero external runtime dependencies.
- 17-bank GPU expert pager with 4 KiB NVMe alignment, KNN-corrected route forecasting, Metal 4 TensorOps prefill (`IEXL3Tensor.metallib`), `128–65,536` context (FP16 / KV8 / KV4) with on-demand KV growth, and lossless 4-row Multi-Token Prediction (MTP) rollback that produces bit-identical tokens, logits, and RNG state vs. serial decode.
- Embeddable Swift 6 SDK (`iEXL3Kit`) and C ABI ([`iEXL3.h`](Sources/iEXL3Core/include/iEXL3.h)) supporting custom system prompts, native tool calling, JSON Schema structured outputs, built-in streaming Native Metal Qwen4 ViT image encoding (`model.visual.*`, 0 retained RAM), and external-ViT 3D mRoPE vision prefill.
- Companion physical-device benchmark harness (`iEXL3Lab`) and host CLI (`iexl3`) for Xcode development, shader compilation, NG4 packing, and parity verification.

**What iEXL3 is not:**
- **Not a macOS desktop inference engine** — macOS is used only as the Xcode build, test, and parity-verification host for iPhone targets.
- Not a general multi-family LLM runtime (no GGUF backend; non-Qwen4 architectures like Llama, Mistral, or DeepSeek are out of scope).
- No audio decoders, training, fine-tuning, or non-Apple GPU targets.

## Verified Apple A20 Pro Benchmarks (`iPhone19,4` · iOS 27.2.1)

All headline metrics are measured on physical **iPhone Duo (`iPhone19,4` · Apple A20 Pro GPU · iOS 27.2.1)** at `4,096` context on **Balanced Q4 (`2.65`, 4-bit dense, NG8)** with nominal starting thermals and `0` errors / `0` cache reductions across every session.

### 1. Same-Process Reference Baseline — No Extra-Memory Entitlement (`1,536–2,304 MiB` Cache)

Measured in-process alongside pinned [TensorFold](https://github.com/ThinkOffApp/TensorFold) Fast (+MTP NVFP4) as a reference baseline inside the same `iEXL3Lab` binary so both runtimes share identical thermal and memory conditions:

| Metric | iEXL3 Balanced Q4 (`2.65`) | TensorFold Fast (+MTP) | Notes |
|---|---:|---:|---|
| **Serial decode** (`1,536–2,304 MiB` cache) | **`20.06 – 24.69 tok/s`** | `18.33 – 21.97 tok/s` | `20.06` / `23.35` fixed-400; `20.13` / `23.54` / `24.69` 4-prompt replies |
| **4-row MTP decode** (`1,536–2,304 MiB` cache) | **`25.59 – 34.23 tok/s`** | `19.45 – 23.02 tok/s` | `25.59` (`1.5G`), `31.44` (`2.0G`), `34.23` (`2.25G`), `2.32 tok/pass` |
| **Mean full-vocab KL vs. BF16** (400 pos) | **`0.2253`** (`83.25%` top-1) | `0.7778` (`70.75%` top-1) | `3.45×` lower KL (`p95`: `0.7482` vs. `3.4850`) |
| **Warm reopen** (clean-mmap `.iexl3-resident`) | **`0.52 – 0.66 s`** | `3.31 – 3.32 s` | Read-only file-backed `mmap`, zero dirty weight RAM |

### 2. Standalone A20 Pro Release Suite — Increased Memory Limit (`5,120 MiB` Cache)

Measured across 3 rotating rounds with fresh session open, prefill, and 128-token generation included in end-to-end clocks:

| Workload | Mode | Median Decode | Median First Token | Median Total Reply | Raw Archive |
|---|---|---:|---:|---:|---|
| **4-Prompt English Replies** | Serial | `29.36 tok/s` | `2.99 s` | `7.29 s` | [`duo-a20-release-chat-5120.jsonl`](Benchmarks/results/duo-a20-release-chat-5120.jsonl) |
| **4-Prompt English Replies** | **4-Row MTP** | **`51.22 tok/s`** | **`2.79 s`** | **`5.21 s`** | [`duo-a20-release-chat-5120.jsonl`](Benchmarks/results/duo-a20-release-chat-5120.jsonl) |
| **6-Language Replies** *(ZH/JA/RU/ES/FI/AR)* | Serial | `29.82 tok/s` | `2.79 s` | `7.11 s` | [`duo-a20-release-languages-5120.jsonl`](Benchmarks/results/duo-a20-release-languages-5120.jsonl) |
| **6-Language Replies** *(ZH/JA/RU/ES/FI/AR)* | **4-Row MTP** | **`38.20 tok/s`** | **`2.63 s`** | **`5.91 s`** | [`duo-a20-release-languages-5120.jsonl`](Benchmarks/results/duo-a20-release-languages-5120.jsonl) |

## Architecture Map

![iEXL3 engine and layer architecture: Metal GPU layer, iEXL3Core, iEXL3Kit, and consumers](docs/assets/architecture.svg)

```text
Shaders/                         Metal 3.1 kernels (EXL3 trellis + Hadamard, dense Q4-Q8/FP16, GDN, QSA + 3D mRoPE, 17-bank MoE, 1-bit sieve, Vision ViT)
Accelerators/                    Metal 4 cooperative TensorOps prompt prefill (Prompt.metal -> IEXL3Tensor.metallib)
Sources/iEXL3Core/               C++20 / Obj-C++ runtime & C ABI (include/iEXL3.h, pager, forecasting, clean-mmap, 4-row MTP, constrained sampler)
Sources/iEXL3Kit/                Swift 6 SDK & SHA-256 model catalogs (Resources/{Models,Imports,Benchmark}.json)
  Engine/                        Session actor, Tokenizer, ContextWindow, SessionPreparation, VisionInput
  Tools/                         Qwen4 tool definitions, ToolCall/ToolResult types
  Structured/                    JSONSchema compiler, byte-level Grammar automaton, 248,320-bit TokenMask index
  Models/                        Catalog verification, ModelFile, NG4 SmallTable packing
  Conversation/                  Conversation transcripts, AnswerBlocks/AnswerStream Markdown, streaming <tool_call> parser, CodeStyle, TextAttachment
  Benchmark/                     DeviceBenchmark & Quality helpers consumed by RillApp
Sources/iEXL3Server/             Zero-dependency Network.framework OpenAI HTTP server library
Sources/iEXL3CLI/                Host CLI (`iexl3`) for planning, NG4 packing, parity checks, and local testing
Benchmarks/                      Physical iPhone `iEXL3Lab` (`Phone/`), A20 Pro runners (`duo_run.py`), and verified A20 Pro archives (`results/`)
Tools/                           iOS/host shader compiler, `iEXL3Lab` builder, comment gate, verify script, checkpoint downloader, NG4 & iPhone packagers
```

## Integrating `iEXL3Kit` in an iOS App

iEXL3 uses no unsafe build flags and zero third-party dependencies, so an iOS app can consume it directly via SwiftPM + the prebuilt iOS shader release artifact without cloning `iEXL3` side by side:

```swift
.package(url: "https://github.com/anstaendig/iEXL3.git", from: "0.0.2")
```

1. Add `.product(name: "iEXL3Kit", package: "iEXL3")` to your app target (this also bundles `Models.json`, `Imports.json`, `Benchmark.json`, and `PrivacyInfo.xcprivacy` in `iEXL3_iEXL3Kit.bundle`).
2. Download `iEXL3-v0.0.2-ios-shaders.tar.gz` from the [GitHub Release](https://github.com/anstaendig/iEXL3/releases/tag/v0.0.2), verify it against `SHA256SUMS.txt`, and copy `iphoneos/{iEXL3.metallib,IEXL3Tensor.metallib}` for device builds (`iphonesimulator/` for Simulator builds) into your app bundle resources (for example via a Copy/Run Script phase selecting `$(PLATFORM_NAME)/*.metallib`). Building `Shaders/` (`IEXL3_STATIC_35B=1`) and `Accelerators/` (`IEXL3Tensor.metallib`, Metal 4) directly from source also remains supported.
3. Open `Session` with `library: nil` — `iEXL3` automatically loads `Bundle.main/iEXL3.metallib` (falling back to `default.metallib`) and loads `IEXL3Tensor.metallib` beside it on iOS 26+ for Metal 4 cooperative TensorOps prefill:

```swift
import Foundation
import iEXL3Kit

var settings = Settings(systemPrompt: "Answer concisely.")
settings.preparedWeights = true
settings.prediction = true

let session = try Session(directory: modelURL, settings: settings, predictorAvailable: true)
let reply = try await session.reply(to: "What is the capital of Finland?") { chunk in
    print(chunk, terminator: "")
}
```

See [Technical Reference — iOS App Integration, Shaders, Catalogs & Privacy Manifest](docs/reference.md#ios-app-integration-shaders-catalogs--privacy-manifest) for exact shader lookup rules, `Session.bundledLibrary(in:)`, catalog APIs, and Apple Required-Reason API declarations. For C/C++ integration, include [`Sources/iEXL3Core/include/iEXL3.h`](Sources/iEXL3Core/include/iEXL3.h) (`iexl3_plan`, `iexl3_open`, `iexl3_model_info`, `iexl3_encode_image`, `iexl3_encode_image_file`, `iexl3_prefill`, `iexl3_prefill_vision`, `iexl3_sample`, `iexl3_advance`, and `iexl3_*_constrained`).

## Building for iPhone & Host Verification

Requires a Mac with Xcode (Swift 6 + Metal Toolchain), iOS 18+ SDK (iOS 26+ SDK for Metal 4 `IEXL3Tensor.metallib`), and Python 3.10+.

```sh
Tools/metal.sh iphoneos
Tools/build-lab.sh phone
Tools/verify.sh
```

To prepare a checkpoint for iPhone or estimate memory budgets for a target device allowance:

```sh
python3 Tools/checkpoints.py exl2.65 ./models/exl2.65 --prediction
.build/release/iexl3 --plan 6144
```

## Documentation & Links

- [How the Engine Works](docs/engine.md) — Forward-pass math, EXL3 trellis kernels, 17-bank NVMe paging, 4-row MTP rollback, and iOS Jetsam safety
- [A20 Pro Experiment Log](docs/duo-experiments.md) — Complete log of A20 Pro experiments: what shipped, what was rejected, why, and measured impact
- [A20 Pro Architecture Notes](docs/duo.md) — Deep-dive experiment writeups, physical A20 Pro memory limits, cache sweeps, TensorOps prefill, and iOS optimization findings
- [A20 Pro Benchmarks & `iEXL3Lab` Guide](docs/benchmarks.md) — Verified physical iPhone Duo results, offline archive verifiers, and `iEXL3Lab` reproduction steps
- [Technical Reference](docs/reference.md) — Profiles, `IEXL3_*` env vars, OpenAI server contract, tools/vision/structured/config APIs, and backlog
- [Agent Instructions](AGENTS.md) — Layer boundaries, `RillApp` release contract, strict invariants, and verification commands
- [Contributing Guide](CONTRIBUTING.md) — Git hook setup, zero-comments policy, and PR checklist
- [Changelog](CHANGELOG.md) — Release history and highlights
- [Security Policy](SECURITY.md) — `--serve` threat model, defences, and vulnerability reporting
- [RillApp](https://github.com/anstaendig/RillApp) — Companion iOS application built on `iEXL3Kit`

## Acknowledgments & Inspirations

iEXL3 stands on the shoulders of the open-source Apple Silicon and quantized-inference community. In particular, we are grateful to:

- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** for the EXL3 trellis quantization format and checkpoint ecosystem that powers iEXL3's weights.
- **[Anemll Forge](https://github.com/Anemll/anemll-forge)** for pioneering hybrid A20 Pro / Apple Silicon Qwen4-35B experimentation and inspiring several scheduling, cache-protection, and shared-workload investigations documented in [docs/duo.md](docs/duo.md).
- **[TensorFold](https://github.com/ThinkOffApp/TensorFold) & [LocalFrontier](https://localfrontier.app/)** for advancing on-device iPhone MoE inference and providing a reproducible in-process reference baseline for our physical A20 Pro benchmarks.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)). Model checkpoints are downloaded separately under their upstream licenses.
