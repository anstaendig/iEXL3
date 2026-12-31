# AGENTS.md

Actionable engineering rules and repository contracts for coding agents working in `iEXL3`.

## Repository Layout & Layer Boundaries

Dependencies flow strictly bottom-up; never invert layer imports:

1. **`Shaders/` & `Accelerators/` (Metal 3.1 / Metal 4):**
   - `Shaders/*.metal` + headers (`Common.h`, `Trellis.h`, `Packing.h`, `KVCache.h`): base Metal 3.1 kernels (macOS 14+ / iOS 18+). Shape-dependent shaders compile twice: dynamic function constants and static Qwen4-35B (`-DIEXL3_STATIC_35B`, `q35_*` symbols).
   - `Accelerators/Prompt.metal`: optional Metal 4 cooperative TensorOps prefill (`IEXL3Tensor.metallib` on SDK 26+).
2. **`Sources/iEXL3Core/` (C++20 / Objective-C++):**
   - Public C ABI in [`Sources/iEXL3Core/include/iEXL3.h`](Sources/iEXL3Core/include/iEXL3.h). All `.mm` translation units stay directly in `Sources/iEXL3Core/*.mm` so `Tools/core-test.sh` and SwiftPM compile the exact same file glob.
   - Owns `ModelConfig`, `Planning`, safetensors/NG4 `Checkpoint`, clean-mmap `Resident` & `Draft`, 17-bank `Pager` + forecasting, streaming Metal ViT `VisionEncoder` (`Shaders/Vision.metal`, 0 retained RAM), 3D mRoPE `Vision`, `Constraint` masking, and `SelfTest`.
3. **`Sources/iEXL3Kit/` (Swift 6 SDK, depends only on `iEXL3Core` + Apple system frameworks):**
   - Feature folders: `Engine/`, `Tools/`, `Structured/`, `Models/`, `Conversation/`, `Benchmark/`, plus `Resources/{Models,Imports,Benchmark}.json`.
4. **`Sources/iEXL3Server/` (Swift 6 library, depends only on `iEXL3Kit` + Apple system frameworks):**
   - `Network.framework` OpenAI server behind `iexl3 --serve`.
5. **`Sources/iEXL3CLI/` (Swift 6 executable `iexl3`, depends on `iEXL3Server`, `iEXL3Kit` and `iEXL3Core`):**
   - CLI (`--self-test`, `--plan`, `--image`, `--serve`, one-shot/multi-turn chat) and the `--bench-generate` command used by `Benchmarks/parity.py`.
6. **`Benchmarks/`, `Tools/` & `Tests/`:**
   - `Benchmarks/`: physical iPhone A20 Pro comparison app (`Phone/`, `Lab.yml`, `duo_run.py`, `duo_report.py`, `verify_duo.py`, `verify_turns.py`, `verify_phone.py`), host parity gate (`parity.py`), and verified A20 Pro result archives (`results/`). Keep historical one-off codec probes out of the repo.
   - `Tools/`: `verify.sh`, `verify-pr.sh`, `release.py`, `release_notes.py`, `check-comments.py`, `metal.sh`, `core-test.sh`, `build-lab.sh`, `build-lab-libs.sh`, `prepare-lab.py`, `checkpoints.py`, `catalog.py`, `pack-ng4.cpp` (standalone fallback for `RillApp` installer; Mac CLI uses `iexl3 --pack-ng4`), `prepare-phone.py`, `install_phone.py` (signs and installs `iEXL3Lab`), `verify-bundle.sh`. `build-lab.sh` generates the untracked `Benchmarks/iEXL3Lab.xcodeproj` from `Lab.yml`.
   - `Tests/`: `CoreTests/main.mm`, `iEXL3KitTests/` (smoke suite + `Fixtures/tokenizer-vectors.json`), `iEXL3CLITests/ServerTests.swift`.

## `RillApp` Release Contract

[`RillApp`](https://github.com/anstaendig/RillApp) is standalone. It pins an exact `iEXL3` release through SwiftPM and downloads that release's prebuilt shaders, so changes here reach it only when it moves to a new release. Keep these contracts unbroken between releases, and call out any intended break in `CHANGELOG.md`:

- **`iEXL3Kit` public APIs:** Preserve public types and signatures used by `RillApp`: `Session`, `Settings`, `Sampling`, `Reply`, `ReplyProgress`, `Telemetry`, `MemoryEstimate`, `Turn`, `Reasoning`, `ToolDefinition`, `ToolCall`, `ToolResult`, `ToolRound`, `JSONValue`, `ResponseFormat`, `JSONSchema`, `Conversation`, `ChatHistory`, `TextAttachment`, `AnswerBlock`, `AnswerStream`, `CodeStyle`, `SessionPreparation`, `DeviceBenchmark`, `Measurement`, `Quality`, `Model`, `ModelLibrary`, `ModelFile`, `SmallTable`, `VisionInput`, `IEXL3Failure`.
- **Release archives:** Keep the names and layout produced by `.github/workflows/release.yml`: `iEXL3-<tag>-ios-shaders.tar.gz` (`iphoneos/` and `iphonesimulator/`, each with `iEXL3.metallib` and `IEXL3Tensor.metallib`, plus `LICENSE`, `NOTICE` and `SHA256SUMS.txt`) and `iEXL3-<tag>-macos-arm64.tar.gz`. `RillApp` checks both before use.
- **Installer sources:** `RillApp` copies `Package.swift`, `Tools/pack-ng4.cpp` and the `iEXL3Core` and `iEXL3Kit` targets from the SwiftPM checkout. Keep `iEXL3Kit` limited to those two targets with no package dependencies, and its resources limited to `.json` and `.xcprivacy` files.

## Hard Invariants

1. **Zero code comments policy (strictly enforced):**
   - **NEVER** write code comments (`//`, `///`, `/* */`, `#`, or Python docstrings `"""..."""`) anywhere in source, shader, benchmark, test, tool, hook, or CI workflow files (`.swift`, `.h`, `.hpp`, `.mm`, `.cpp`, `.c`, `.metal`, `.zig`, `.py`, `.sh`, `.command`, `.yml`, `.yaml`, `.githooks/*`).
   - **ONLY two exceptions exist:** line 1 `// swift-tools-version:` in [`Package.swift`](Package.swift) and line 1 `#!...` shebangs in executable scripts.
   - Express intent through clear type/function/variable names and small functions. Enforced lexically by `python3 Tools/check-comments.py`, `.githooks/pre-commit`, and CI.
2. **Lean architecture, minimal tests & zero external dependencies:**
   - Do not add third-party packages, speculative abstractions, wrapper layers, or dead configuration knobs. Keep diffs small and cohesive.
   - Keep tests fast and high-signal: extend the lean smoke suites (`Tests/CoreTests/main.mm`, `Tests/iEXL3KitTests/SmokeTests.swift`, `Tests/iEXL3CLITests/ServerTests.swift`) rather than adding sprawling test files.
   - Never commit machine-local user home paths, credentials, signing IDs, or model weights.
3. **Exact numerical parity:**
   - Caching, bank shrinking, 4 KiB page alignment, route forecasting, static/dynamic Metal specialization, constrained sampling, and 4-row MTP rollback must produce bit-identical output tokens, target logits, and RNG state compared against 1-row serial execution.
   - Never skip router-selected experts or silently degrade precision. Report only physical A20 Pro / iPhone hardware metrics for device performance; never extrapolate host or Simulator runs to phones.

## Experiments

Experiment work lives on the `experiments` branch, and `main` moves forward with each release.

Finish each experiment with one commit before starting the next. An experiment is finished when its planned trials are validated, or it is stopped early and logged as partial. The commit contains:

1. New rows in [`docs/duo-experiments.md`](docs/duo-experiments.md) with the next free IDs, for rejected and inconclusive results too. Existing rows stay as written. Update the keeps and family tables when a decision changes.
2. The method and measurements in [`docs/duo.md`](docs/duo.md) when the result needs more than a row.
3. The validated result file in `Benchmarks/results/`, checked for device identifiers, signing IDs and home paths.
4. The engine change, only if it was kept, after `Tools/verify.sh` passes.

Name the experiment IDs and the decision in the commit subject, such as `Experiments 2004-2006: keep cache growth after the first token`. Scratch probes and raw phone exports stay in the ignored `.research/` folder.

## Releases

Release every kept speedup as soon as its experiment is committed, before starting the next one. Kept means matched pairs in both orders on the physical iPhone Duo at nominal temperature, a gain larger than its error, and output identical to serial.

1. Build iEXL3 Lab from the commit to release and run its startup suite with 30 seconds of rest. Save the export as `Benchmarks/results/duo-a20-release.jsonl`, replacing the previous one. It compares serial, automatic and prepared replies.
2. If the change adds something that suite never calls, test it on the iPhone Duo in the form being released and log that in `docs/duo.md`.
3. Describe the change under `[Unreleased]` in `CHANGELOG.md` with its measured gain. Mark API breaks with `(breaking)`, which raises the minor version.
4. Commit, then run `Tools/release.py`. It is done when it prints the release link. After a failure, fix the cause and run it again: it continues with the same version.
5. Move `RillApp` to the new version and release it.

## Build & Verification

Enable the pre-commit comment gate once per clone:

```sh
git config core.hooksPath .githooks
```

Run the unified verification gate before finishing any change:

```sh
Tools/verify.sh
```

Individual fast checks during iteration:

```sh
python3 Tools/check-comments.py
Tools/metal.sh macosx
Tools/core-test.sh
swift test -c release
.build/release/iexl3 --self-test
```

See [`docs/engine.md`](docs/engine.md) for deep runtime internals, [`docs/benchmarks.md`](docs/benchmarks.md) for verified Duo results and benchmark reproduction commands, and [`docs/reference.md`](docs/reference.md) for model profiles, CLI environment variables, OpenAI server wire rules, and Swift/C API details.
