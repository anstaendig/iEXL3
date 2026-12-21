# Changelog

All notable changes to **iEXL3** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
