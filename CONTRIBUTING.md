# Contributing to iEXL3

Before making changes, read [`AGENTS.md`](AGENTS.md) for repository boundaries, the `RillApp` release contract, and core invariants.

## Setup

Requires an Apple Silicon Mac with Xcode (Swift 6 + Metal Toolchain), macOS 14+, and Python 3.10+. Configure the repository git hooks immediately after cloning:

```sh
git config core.hooksPath .githooks
```

## Engineering Rules

- **Strict zero-comments rule:** Do not add `//`, `///`, `/* */`, `#` comments, or Python docstrings to any code, shader, test, script, hook, or YAML file (only line-1 `// swift-tools-version:` in [`Package.swift`](Package.swift) and line-1 `#!...` shebangs are permitted). Use clear names and small functions instead.
- **Lean architecture & minimal tests:** Keep zero external runtime dependencies. Avoid speculative abstractions and sprawling test suites; add concise, high-signal assertions to the existing smoke tests.
- **Exact parity & honest measurements:** Paging, forecasting, specialization, and 4-row MTP changes must preserve bit-identical tokens, logits, and RNG state vs. serial decode. Report device benchmarks strictly from physical A20 Pro / iPhone hardware.
- **Clean repository hygiene:** Never commit machine-local user home paths, Apple signing/team identifiers, or model weight artifacts.

## Verification

Every pull request must pass two required checks before merge:

1. **`verify` (GitHub Actions `macos-26`):** Runs automatically on every PR — zero-comment check, macOS and iOS Metal shader compilation, C++ `-Werror` + CPU `CoreTests`, Swift release build and tests, and offline benchmark archive verification.
2. **`gpu-verify` (Apple Silicon Metal verification):** Run the full suite locally on Apple Silicon before opening your PR:

```sh
Tools/verify.sh
```

Changes touching `Sources/iEXL3Core/`, `Shaders/`, `Accelerators/`, `Sources/iEXL3Kit/Structured/`, `Sources/iEXL3Kit/Engine/Session.swift`, `Sources/iEXL3Kit/Engine/Tokenizer.swift`, `Tests/iEXL3KitTests/Fixtures/`, `Sources/iEXL3CLI/Bench.swift` or `Benchmarks/parity.py` must also pass the engine-level parity gate on a machine with a verified checkpoint. It runs serial, 4-row MTP and pair decoding after an 1100-token prompt, and requires bit-identical tokens, RNG state and final target logits, once at the default temperature and once at 2.0, where it also requires partially rejected speculative blocks so rollback is exercised. It also checks batched prefill against one-row prefill, both across two parts of one window and across separate windows:

```sh
python3 Benchmarks/parity.py --model .research/models/exl2.65 --bits 8 --cache 2560
```

After code review, a maintainer verifies the PR commit on Apple Silicon and posts the `gpu-verify` status with `Tools/verify-pr.sh`. When the PR touches parity-critical files, the script refuses to post unless `IEXL3_PARITY_MODEL` names a checkpoint folder, and then runs `Tools/verify.sh` with `IEXL3_TEST_MODEL` set to that folder, so the tokenizer vectors run instead of being skipped, followed by the parity gate. `IEXL3_PARITY_BITS` and `IEXL3_PARITY_CACHE` override its defaults of `8` and `2560`.

## Cutting a Release

Follow [Releases in `AGENTS.md`](AGENTS.md#releases). After the iPhone Duo run is committed on `experiments`, this checks it, sets the version, moves `main` forward, waits for CI, pushes the tag and waits for the release:

```sh
Tools/release.py --dry-run
Tools/release.py
```

A tag whose engine has no matching iPhone Duo run is not released.

`.github/workflows/release.yml` runs `Tools/verify.sh --ci`, builds macOS and iOS (`iphoneos` / `iphonesimulator`) Metal 3.1 and Metal 4 shaders, packages `iEXL3-<tag>-macos-arm64.tar.gz`, `iEXL3-<tag>-ios-shaders.tar.gz`, and `SHA256SUMS.txt`, and automatically compiles release notes from merged PRs (categorized via `.github/release.yml`), direct commits since the previous tag, any optional curated `CHANGELOG.md` highlights, and a Full Changelog comparison link.

## License

Contributions are licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
