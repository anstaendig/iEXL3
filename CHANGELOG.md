# Changelog

All notable changes to **iEXL3** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2027-01-02

### Changed
- **Short-prompt expert forecasting on Qwen4-35B-A3B:** Single-tile text prompts of 16–128 tokens now forecast the next layer’s routes on the GPU and prime up to 48 predicted experts instead of relying on static `PrefillOrder`. Across 9 matched same-cache four-reply conversations in both orders on the physical iPhone Duo on top of `0.1.1`, follow-up first-token time fell 3.0% (5.4% across 8 pairs in the preceding screen), whole conversations finished 2.4% sooner (5.3% on code, 4 of 4 pairs), and cache misses fell in all 9 pairs with identical tokens. In the `0.1.2` Duo startup check, automatic first-token latency fell from 2.45 to 2.17 s on code and 2.33 to 2.18 s on writing, and 2-second prepared first-token latency fell from 0.69 to 0.58 s on code and 0.56 to 0.49 s on writing.

## [0.1.1] - 2027-01-02

### Changed
- **Early expert preloading on Qwen4-35B-A3B:** `SessionPreparation` now preloads up to 3,800 experts (instead of 960) while the user types before the first message, following a ranked order learned across 20 prompts after the initial 960 `OpeningOrder` entries, and protects later layers’ staged experts during the first prompt. Across 12 matched two-reply conversations on the physical iPhone Duo with 6 s lead time, time to first word fell 31.9% (code 1.47 to 0.97 s, writing 1.40 to 0.79 s, 627-token prompt 3.80 to 3.32 s) and total conversation time fell 11.7% (11 of 12 pairs ahead), with 35.0% fewer cache misses and identical tokens. In the 2-second prepared startup check on the Duo, first-token latency fell from 1.41 to 0.69 s on code and from 1.33 to 0.56 s on writing with 3,440–3,616 preloaded experts. Preloading still stops within 16 experts if the user sends earlier.

## [0.1.0] - 2026-12-31

Faster replies on the iPhone Duo with the same tokens. The speeds below were measured on December 21 and 22, before the code cleanup in this release. On December 31 the engine from before the cleanup and this one ran alternately on the iPhone Duo and were equally fast.

### Changed
- **Expert cache on A20 Pro:** The automatic 35B profile with six-bit dense weights and `8192` context grows the expert cache from `4096` to as much as `4608 MiB` after the first token. Six matched four-reply conversations on the physical iPhone Duo finished 6.15% sooner with identical tokens.
- **GPU and CPU handoff on A20 Pro:** The CPU polls a shared event for finished commands, and the next layer is submitted before its expert reads finish. Eight matched conversations on the physical iPhone Duo all finished sooner, by about 3%, with identical tokens.
- **Memory warnings on A20 Pro:** The cache above `4096 MiB` now depends on free memory across the whole phone. iEXL3 keeps it at a memory warning while the phone has room and otherwise returns only that part. In ten matched conversations on the physical iPhone Duo this took 5.2% less time than a fixed `4096 MiB` cache, faster in all ten. `Telemetry.returnedCaches` counts each return.
- **Input reads during replies:** The lexical rows of the last token in each pass load while the first layer runs, on four threads. Four matched conversations on the physical iPhone Duo all finished sooner. Replies took 1.8% less time after the first token, with identical tokens.
- **Memory between messages on A20 Pro:** iEXL3 keeps the weights and expert cache resident until the reply ends and requests them again for each prompt. A cache growth held back by low memory is retried after 2 s instead of 30.
- **Stricter `--plan` and `tiktoken.model`:** `iexl3 --plan` reads its settings with the same code as chat and `--serve`, so it now rejects invalid `IEXL3_*` values it used to ignore. The vocabulary parser accepts only the standard form.
- **Chat completions:** `json_schema.name` and `json_schema.strict` are no longer type-checked, and a malformed `json_schema` is ignored unless the response format type is `json_schema`.
- **`ToolCallStream`:** Text inside `<think>...</think>` now passes through instead of being discarded. `Session` replies are unchanged.
- **iEXL3 Lab:** `Tools/build-lab.sh` generates `Benchmarks/iEXL3Lab.xcodeproj`, which is no longer committed. `Tools/install_phone.py` is now only the Lab signing and transfer helper. The verifiers print archived results under the `iEXL3` names.

### Added
- **`Session.prepareReply()`:** Brings the model’s memory back while the user types, so the next prompt does not wait for iOS to unpack it. In eight matched four-reply conversations on the physical iPhone Duo, all eight finished sooner with identical tokens. They took 3.0% less time with 20-second pauses and 9.4% less with 60-second pauses. This entry first said 8.6% and 24.9%. Those figures also counted requests that this version always makes by itself. The request ends by itself after 10 s without a Send. `SessionPreparation` makes the same request once the model has loaded.

### Removed
- **C ABI (breaking):** `IEXL3Options.read_parts` and the option flags `IEXL3_PIPELINE`, `IEXL3_PAGE_IO`, `IEXL3_STREAM_PREFILL` and `IEXL3_AUTO_HEAD`. `iexl3_defaults` always enabled them and they are now always on. The struct layout changed, so rebuild C callers and drop these names. The remaining flag values are unchanged.
- **`iEXL3Kit` (breaking):** `Session.updateSampling(temperature:maxReply:)` (use `updateSampling(_:maxReply:)`), `Session.restore(_: Conversation)` (use `restore(_:settings:)`), `Settings.bypassCache`, `VisionInput.positionDelta`, `ModelLibrary.transfers(in:for:)` (use `localModels(in:for:)`), the `hidesReasoning` argument of `ToolCallStream` and the public initializer of `PreparedImage`. Settings saved as JSON by earlier versions still load. Settings saved by this version do not load in `0.0.2` or earlier.
- **CLI:** `iexl3 --bench-driver`, the `--preload` option of `--bench-generate`, and `IEXL3_INSTALLER_PROGRESS` output from `--pack-ng4`. `Tools/pack-ng4.cpp` still reports progress.

### Fixed
- **Model downloads:** Installs report progress inside each 128 MiB segment, and a reply larger than the requested segment is stopped at once.
- **Answers:** A line such as ```` ```ls -la``` ```` no longer opens a code block that swallows the rest of the answer. Shell highlighting treats `#` as a comment only at the start of a word.
- **iEXL3 Lab:** Standalone phone runs no longer crash after collection, the verifiers accept exports from the current app, Compact Plus transfers work again, and the app compiles for the iOS Simulator.
- **Checks:** The core tests fail when a shader they need is missing. The parity gate tries further seeds when a run never exercises rollback. The comment check covers renamed files and shell heredocs.

## [0.0.2] - 2026-12-21

Turnkey iOS shader artifact distribution and App Store-ready `iEXL3Kit` packaging so downstream iOS apps can depend on `iEXL3` directly via SwiftPM + release artifacts without a sibling source checkout.

### Added
- **Prebuilt iOS Shader Release Artifact (`iEXL3-v0.0.2-ios-shaders.tar.gz`):**
  - Published alongside `iEXL3-v0.0.2-macos-arm64.tar.gz` from GitHub Actions `macos-26` (Xcode 26+ / Metal 4 SDK), shipping `iphoneos/` and `iphonesimulator/` slices of both `iEXL3.metallib` (Metal 3.1, dual dynamic function constants + static `-DIEXL3_STATIC_35B` `q35_*` symbols) and `IEXL3Tensor.metallib` (Metal 4.0 cooperative TensorOps prefill), plus internal and release-level `SHA256SUMS.txt`.
  - `iEXL3-v0.0.2-macos-arm64.tar.gz` now also ships macOS 26 Metal 4 `IEXL3Tensor.metallib`.
- **Automatic `iEXL3.metallib` Bundle Resolution & Helper:**
  - `iEXL3Core` (`Metal.mm`) now checks `Bundle.main` for `iEXL3.metallib` before falling back to `MTLDevice.makeDefaultLibrary()` (`default.metallib`) when `library == nil`, and automatically locates `IEXL3Tensor.metallib` beside the resolved library or in `Bundle.main` on iOS 26+ / macOS 26+.
  - Added `Session.bundledLibrary(in:)` in `iEXL3Kit` and aligned `BenchmarkBuild.current(library:)` with the same `iEXL3.metallib` -> `default.metallib` precedence.
- **Privacy Manifest (`PrivacyInfo.xcprivacy`):**
  - Bundled `Sources/iEXL3Kit/Resources/PrivacyInfo.xcprivacy` declaring `NSPrivacyAccessedAPICategoryFileTimestamp` (`C617.1`, `3B52.1`), `NSPrivacyAccessedAPICategorySystemBootTime` (`35F9.1`), and `NSPrivacyAccessedAPICategoryDiskSpace` (`E174.1`, `85F4.1`) with zero tracking or collected data.
- **Documentation:**
  - Documented turnkey `v0.0.2` SwiftPM + prebuilt iOS shader integration, `IEXL3Tensor.metallib` lookup rules, `Models.json`/`Imports.json`/`Benchmark.json` catalog access, and Required-Reason API declarations in `README.md` and `docs/reference.md`.

### Changed
- **Minimum OS Deployment Targets in `Tools/metal.sh`:**
  - Explicitly passes `-mmacosx-version-min=14.0`, `-mios-version-min=18.0`, and `-mios-simulator-version-min=18.0` when compiling Metal 3.1 `iEXL3.metallib` so libraries built on Xcode 26+ load cleanly on iOS 18+ and macOS 14+, while keeping `26.0` minimum deployment targets for Metal 4 `IEXL3Tensor.metallib`.
- **CI & Release Workflows:**
  - Upgraded `.github/workflows/ci.yml` and `.github/workflows/release.yml` to `macos-26` and added `iphoneos` / `iphonesimulator` Metal 3.1 + Metal 4 shader verification with `MTLB` magic checks.
- **Bundle Verifier (`Tools/verify-bundle.sh`):**
  - Accepts either `iEXL3.metallib` or `default.metallib` alongside `IEXL3Tensor.metallib` in app bundles and `DeviceShaders/`.
- **CLI Version:** Bumped `iexl3 --version` to `0.0.2`.

## [0.0.1] - 2026-12-21

Initial public open-source release of **iEXL3** — a zero-dependency Swift 6, C++20/Objective-C++, and Metal 3.1/4 local inference engine built for the Apple A20 Pro (iPhone), running Qwen4-35B-A3B and config-driven Qwen4-family EXL3 MoE checkpoints natively on-device.

### Highlights
- **Flash-Streamed EXL3 MoE Runtime (`iEXL3Core`):**
  - 17-bank GPU expert pager with 4 KiB NVMe alignment, KNN-corrected route forecasting, clean-mmap resident weights (`.iexl3-resident`, `.iexl3-draft`), and NG4 Storage Saver (`ngram.ng4`) support.
  - Exact lossless 4-row Multi-Token Prediction (MTP) rollback producing bit-identical output tokens, target logits, and RNG state vs. 1-row serial decode.
  - `128–65,536` token context with FP16, `KV8`, and `KV4` attention caches, dynamic on-demand KV buffer growth, and deferred recurrent state updates.
  - Native Apple Silicon & A20 Pro GPU optimizations: Metal 4 cooperative TensorOps prompt prefill (`IEXL3Tensor.metallib`), wider 6-bit/4-bit TensorOps panels, folded EXL3 tails, fused draft vocabulary page scoring, asynchronous weight release, and streaming Native Metal Qwen4 ViT image encoding (`model.visual.*`, zero retained RAM).
- **Embeddable Swift 6 SDK (`iEXL3Kit`) & C ABI (`iEXL3.h`):**
  - Actor-isolated `Session`, `Settings`, `Sampling`, `Conversation`, `AnswerStream`, `ToolDefinition`/`ToolCall`, strict `JSONSchema` constrained generation (`Grammar` + 248,320-bit `TokenMask`), `VisionInput` (3D mRoPE), and SHA-256 verified model catalogs.
- **CLI & OpenAI-Compatible Local Server (`iexl3`):**
  - One-shot and multi-turn chat, `--image` multimodal input, `--plan` memory estimator, `--self-test` Metal verifier, `--pack-ng4` table packer, `--version`, and zero-dependency `Network.framework` HTTP server (`iexl3 --serve`) with hardened Host validation, streaming SSE, tool calling, and structured outputs.
- **Verification & Benchmarks:**
  - Unified `Tools/verify.sh` gate (zero-comment check, Metal shader build, `CoreTests`, Swift 6 release tests, queue checks, and offline Duo/Mac benchmark verifiers).
  - Free public-repo `macos-15` GitHub Actions CI (`verify`), maintainer GPU status workflow (`Tools/verify-pr.sh`), and tag-driven GitHub Release pipeline (`v*`).
