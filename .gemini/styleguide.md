# iEXL3 Review Style Guide

Follow [`AGENTS.md`](../AGENTS.md) as the source of truth for all pull request reviews.

## Mandatory Repository Rules

1. **Zero code comments policy (strictly enforced by CI):**
   - NEVER suggest adding comments (`//`, `///`, `/* */`, `#`, or Python docstrings `"""..."""`) to any `.swift`, `.h`, `.hpp`, `.mm`, `.cpp`, `.c`, `.metal`, `.zig`, `.py`, `.sh`, `.yml`, or `.yaml` file.
   - Only line 1 `// swift-tools-version:` in `Package.swift` and line 1 `#!...` shebangs in executable scripts are permitted.
   - Prefer clear type, function, and variable names and small cohesive functions instead of comments.

2. **Lean architecture & zero external dependencies:**
   - Flag any third-party dependency additions, speculative abstractions, wrapper layers, or dead configuration knobs.
   - Respect strict bottom-up layer boundaries: `Shaders/` & `Accelerators/` -> `Sources/iEXL3Core/` -> `Sources/iEXL3Kit/` -> `Sources/iEXL3Server/` -> `Sources/iEXL3CLI/`.

3. **`RillApp` release contract:**
   - Flag any breaking changes to the release archive names or layout, the sources `RillApp` copies for its installer (see `AGENTS.md`), or public `iEXL3Kit` APIs (`Session`, `Settings`, `Sampling`, `Reply`, `ReplyProgress`, `Telemetry`, `MemoryEstimate`, `Turn`, `Reasoning`, `ToolDefinition`, `ToolCall`, `ToolResult`, `ToolRound`, `JSONValue`, `ResponseFormat`, `JSONSchema`, `Conversation`, `ChatHistory`, `TextAttachment`, `AnswerBlock`, `AnswerStream`, `CodeStyle`, `SessionPreparation`, `DeviceBenchmark`, `Measurement`, `Quality`, `Model`, `ModelLibrary`, `ModelFile`, `SmallTable`, `VisionInput`, `IEXL3Failure`).

4. **Exact numerical parity & memory safety:**
   - Check that paging, route forecasting, static/dynamic Metal specialization, constrained sampling, `presence_penalty`, and 4-row MTP rollback maintain bit-identical tokens, target logits, and RNG state vs. 1-row serial decode.
   - Never skip router-selected experts or silently degrade precision.
   - Flag any unbounded memory allocations, missing bounds checks, Swift 6 concurrency hazards, or machine-local paths/credentials/signing IDs.
