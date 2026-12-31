# Apple A20 Pro Benchmarks & `iEXL3Lab` Reproduction

iEXL3 ships a physical-iPhone benchmarking app (`iEXL3Lab` in `Benchmarks/Phone/`, built via `Tools/build-lab.sh phone`) and archived, offline-verifiable measurement files under [`Benchmarks/results/`](../Benchmarks/results).

All published performance numbers come strictly from physical Apple A20 Pro hardware (`iPhone19,4`). Never extrapolate host or iOS Simulator measurements to physical iPhones.

See [the A20 Pro experiment log](duo-experiments.md) for the complete record of all experiments (what stayed, what was rejected, why, and measured impact) and [the A20 Pro architecture notes](duo.md) for the detailed per-experiment writeups.

---

## 1. Verified Results — Physical iPhone Duo (`iPhone19,4` · Apple A20 Pro)

### Same-Process Reference Baseline — No Extra-Memory Entitlement (`1,536–2,304 MiB` Cache)

- **Hardware & OS:** iPhone Duo (`iPhone19,4`), Apple A20 Pro GPU, **iOS 27.2.1 (Build `24B91034`)**, Release build of `iEXL3Lab`, personal-team signing (**no** `increased-memory-limit` entitlement), USB-connected, nominal starting thermals, Low Power Mode off.
- **Reference Baseline:** Pinned [TensorFold](https://github.com/ThinkOffApp/TensorFold) commit `dfc9e456ce80a58ead9449ee56116dc331431ce5` compiled into the same `iEXL3Lab` binary as iEXL3 so both engines run under identical thermal and cache conditions.
- **Model Tested:** **Balanced Q4 (`2.65`, 4-bit resident dense, NG8)** alongside **TensorFold Fast (+MTP NVFP4)** at `4,096` context. iEXL3 recorded **`0` errors** and **`0` cache reductions** across every session.

#### Fixed 400-Token Serial Decode & Full-Vocabulary BF16 KL (3 Timed Rounds)

| Cache Budget | Engine | Median Decode | Warm Load | Decode Hit Rate | Mean KL vs. BF16 | p95 KL | BF16 Top-1 | Raw Archive |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `1,536 MiB` *(pre-opt baseline)* | iEXL3 2.65 Q4 (original) | `18.97 tok/s` | `0.62 s` | `77.8%` | `0.22532` | `0.74818` | `83.25%` | [`duo.jsonl`](../Benchmarks/results/duo.jsonl) |
| **`1,536 MiB`** *(current)* | **iEXL3 2.65 Q4** | **`20.06 tok/s`** | **`0.66 s`** | **`78.8%`** | **`0.22532`** | **`0.74818`** | **`83.25%`** | [`duo-1536.jsonl`](../Benchmarks/results/duo-1536.jsonl) |
| `1,536 MiB` | TensorFold Fast *(ref)* | `19.12 tok/s` | `3.32 s` | — | `0.77780` | `3.48498` | `70.75%` | [`duo-1536.jsonl`](../Benchmarks/results/duo-1536.jsonl) |
| **`2,304 MiB`** *(current)* | **iEXL3 2.65 Q4** | **`23.35 tok/s`** | **`0.64 s`** | **`85.1%`** | **`0.22532`** | **`0.74818`** | **`83.25%`** | [`duo-2304.jsonl`](../Benchmarks/results/duo-2304.jsonl) |
| `2,304 MiB` | TensorFold Fast *(ref)* | `21.92 tok/s` | `3.31 s` | — | `0.77780` | `3.48498` | `70.75%` | [`duo-2304.jsonl`](../Benchmarks/results/duo-2304.jsonl) |

- iEXL3 achieved `0.22532` mean KL (`0.74818` p95 KL, `12/400` positions above 1 nat) with identical greedy output digests (`8d6a9d62...`) across all cache budgets and optimizations.

#### Live 4-Prompt Replies on iPhone Duo (Code, Writing, List, Proof · 128-Token Limit)

| Cache Budget | Mode | iEXL3 2.65 Q4 | TensorFold Fast *(ref)* | iEXL3 Open+Prefill | TF Open+Prefill | iEXL3 Tok/Pass | TF Tok/Pass | Raw Archive |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `1,536 MiB` *(3 full rounds)* | Serial | **`20.13 tok/s`** | `18.33 tok/s` | **`2.68 s`** | `6.58 s` | `1.00` | `1.00` | [`duo-replies-1536.jsonl`](../Benchmarks/results/duo-replies-1536.jsonl) |
| `1,536 MiB` *(3 full rounds)* | **MTP On** | **`25.59 tok/s`** | `19.45 tok/s` | **`2.49 s`** | `6.55 s` | **`2.32`** | `1.67` | [`duo-replies-1536.jsonl`](../Benchmarks/results/duo-replies-1536.jsonl) |
| `2,048 MiB`* *(2 full rounds)* | Serial | **`23.54 tok/s`** | `20.87 tok/s` | **`2.75 s`** | `6.59 s` | `1.00` | `1.00` | [`duo-replies-2048-incomplete.jsonl`](../Benchmarks/results/duo-replies-2048-incomplete.jsonl) |
| `2,048 MiB`* *(2 full rounds)* | **MTP On** | **`31.44 tok/s`** | `22.00 tok/s` | **`2.59 s`** | `6.55 s` | **`2.32`** | `1.67` | [`duo-replies-2048-incomplete.jsonl`](../Benchmarks/results/duo-replies-2048-incomplete.jsonl) |
| `2,304 MiB`* *(2 full rounds)* | Serial | **`24.69 tok/s`** | `21.97 tok/s` | **`2.74 s`** | `6.62 s` | `1.00` | `1.00` | [`duo-replies-2304-incomplete.jsonl`](../Benchmarks/results/duo-replies-2304-incomplete.jsonl) |
| `2,304 MiB`* *(2 full rounds)* | **MTP On** | **`34.23 tok/s`** | `23.02 tok/s` | **`2.57 s`** | `6.54 s` | **`2.32`** | `1.67` | [`duo-replies-2304-incomplete.jsonl`](../Benchmarks/results/duo-replies-2304-incomplete.jsonl) |

<sub>`*` At `2,048` and `2,304 MiB`, both sessions completed 48 of 52 trials (warm-ups + 2 full nominal rounds + 3/4 of round 3) before the reference baseline hit `-1 NoBuffer` under the tighter non-entitlement memory budget on trial 49. iEXL3 completed all assigned trials with `0` errors (`2,544–2,887 MiB` peak footprint).</sub>

### Standalone A20 Pro Release Suite — Increased Memory Limit (`5,120 MiB` Cache)

Measured on the same physical **iPhone Duo (`iPhone19,4` · Apple A20 Pro · iOS 27.2.1)** with `increased-memory-limit`, `5,120 MiB` expert cache, and Balanced Q4 (`2.65`) across 3 rotating rounds (128-token replies, full fresh-session setup included in first-token and total-reply clocks):

| Workload | Mode | Median Decode | Pooled Decode | Median First Token | Median Total Reply | Raw Archive |
|---|---|---:|---:|---:|---:|---|
| **4-Prompt English Replies** | Serial | `29.36 tok/s` | `29.32 tok/s` | `2.99 s` | `7.29 s` | [`duo-a20-release-chat-5120.jsonl`](../Benchmarks/results/duo-a20-release-chat-5120.jsonl) |
| **4-Prompt English Replies** | **4-Row MTP** | **`51.22 tok/s`** | **`51.29 tok/s`** | **`2.79 s`** | **`5.21 s`** | [`duo-a20-release-chat-5120.jsonl`](../Benchmarks/results/duo-a20-release-chat-5120.jsonl) |
| **6-Language Replies** *(ZH/JA/RU/ES/FI/AR)* | Serial | `29.82 tok/s` | `29.87 tok/s` | `2.79 s` | `7.11 s` | [`duo-a20-release-languages-5120.jsonl`](../Benchmarks/results/duo-a20-release-languages-5120.jsonl) |
| **6-Language Replies** *(ZH/JA/RU/ES/FI/AR)* | **4-Row MTP** | **`38.20 tok/s`** | **`38.25 tok/s`** | **`2.63 s`** | **`5.91 s`** | [`duo-a20-release-languages-5120.jsonl`](../Benchmarks/results/duo-a20-release-languages-5120.jsonl) |

---

## 2. Verifying Archived A20 Pro Results Offline

No physical iPhone or model download is required to verify archived A20 Pro measurements:

```sh
python3 -B Benchmarks/verify_duo.py Benchmarks/results/duo-1536.jsonl --manifest Benchmarks/results/duo-transfer.json
python3 -B Benchmarks/verify_duo.py Benchmarks/results/duo-2304.jsonl --manifest Benchmarks/results/duo-transfer.json
python3 -B Benchmarks/verify_duo.py Benchmarks/results/duo-replies-1536.jsonl --manifest Benchmarks/results/duo-transfer.json
for trial in Benchmarks/results/duo-a20-*.jsonl; do
    python3 -B Benchmarks/verify_turns.py "$trial" --iexl3-only --manifest Benchmarks/results/duo-a20-transfer.json
done
```

### Engine-Level Parity Gate (Host Verification)

To verify exact bit-identical tokens, RNG state, and final-position target logits across `serial`, `mtp` (width 4), and `pair` (width 2) decoding — including temperature `2.0` partial-block rollback and multi-window prefill — run on a development host holding a verified checkpoint:

```sh
python3 Benchmarks/parity.py --model .research/models/exl2.65 --bits 8 --cache 2560
```

`Tools/verify-pr.sh` enforces this parity gate automatically for parity-critical changes before posting `gpu-verify: success`.

---

## 3. Running `iEXL3Lab` on Physical iPhone (A20 Pro)

Requires a paired physical iPhone connected over USB, XcodeGen (`brew install xcodegen`), and Zig matching the pinned TensorFold `.zig-version` (for `libtfqwen4.a`):

1. **Build the pinned TensorFold static library and `iEXL3Lab.app`:**
   ```sh
   Tools/build-lab.sh phone
   ```
2. **Install the verified comparison.** Place checkpoint folders under `.research/models` and the pinned BF16 reference beside them. For the paired suite, include both engines and the reference.
   ```sh
   python3 Tools/prepare-lab.py .research/models .research --baseline fast --prediction --tf-prediction --reference .research/reference.bf16 --install
   ```
3. **Run a comparison with iEXL3 Lab closed.** Before another launch close the previous completed session. Keep the phone foregrounded with Low Power Mode off.
   ```sh
   python3 -B Benchmarks/duo_run.py .research/duo-run --launch paired --cache 1536 --rounds 3 --balanced-bits 4
   python3 -B Benchmarks/duo_run.py .research/duo-replies --launch replies --cache 1536 --rounds 3 --balanced-bits 4
   ```

The current `iEXL3Lab` target compiles the same static 35B shaders as RillApp. The result includes hashes of the Metal libraries. The iEXL3 counters record how many dense projections used the wide panel and how many routed tiles used the folded kernels. Earlier exports omit the counters. Preserve each build identity when comparing results.

### Short Foreground Windows

With a verified transfer, iEXL3 Lab saves an unfinished queue on the phone. Choose **Time available** in iEXL3 Lab or use `--minutes` from the host. The default is 10 minutes. A command-line window starts when the app begins checking the transfer. A window started in the app begins when you tap the test or resume button. Warmup, rest and cooling all consume that budget.

```sh
python3 -B Benchmarks/duo_run.py .research/duo --launch chat --cache 5120 --balanced-bits 4 --rest 15 --minutes 5
python3 -B Benchmarks/duo_run.py .research/duo --continue "$SESSION" --minutes 10
```

Use the session UUID printed at launch for `$SESSION`. The 5,120 MiB example requires enough process memory. To resume directly on the phone, tap the saved queue after the file check. The host Mac can be disconnected between windows. To resume from the host, close iEXL3 Lab first. Only the time budget can change. A different build, shader library, iOS version, prompt set, transfer or test configuration requires a fresh session. Finish the current queue before installing another build.

- **Pause after this trial** finishes the current measurement. **Pause now**, switching apps or reaching the deadline requests cancellation. Already submitted native work may still need to finish. iEXL3 Lab reserves the configured rest plus 15 seconds per trial before starting a unit. It checks foreground, power and thermal conditions and drops interrupted measurements. If a single trial finishes hot, iEXL3 Lab waits for nominal temperature, repeats the same warmup it would perform after resuming, then repeats the rest interval and trial within the original window. A pause request, Low Power Mode or a shared block prevents this retry.
- During a cooling wait, the app shows the thermal state reported by iOS. Each new row records automatic thermal retries for that trial and whole seconds spent waiting for nominal temperature in the current window so far. The retry count survives a pause. The clock excludes configured rests, time outside the window and work that never led to a saved row in that window. A hot attempt contributes no throughput measurement.
- If an initial transfer check stops before a queue exists, repeat the original launch. Between independent trials, iEXL3 Lab revalidates the transfer, hashes files whose stamps changed and requires the original manifest and file set. If a file stamp changes during an independent measurement, iEXL3 Lab discards the attempt, verifies the transfer again and repeats warm-up before retrying once (`transferRetried`).
- Independent trials save one at a time. In the reuse suite the four replies that share a live model session commit together. Interrupting one of these blocks repeats that block, since a new process cannot recover its in-memory expert cache.
- The private checkpoint and the export in Files are written atomically in that order. On resume, the app can restore a missing or lagging export from its checkpoint and rejects conflicting exported bytes.
- `--continue UUID` runs the next trials. `--resume-turns UUID` and `--resume UUID` collect standalone and paired exports, respectively.

### Standalone iEXL3 Measurements on iPhone Duo

`--launch kernels` runs the kernel checks on the installed Release build without opening a checkpoint. The report identifies the source, executable, shader libraries, GPU and OS. The `kernelChecks` list names only the paths that ran successfully.

Use `--balanced-bits 6` to test the six-bit prepared dense weights used by the automatic profile on this Duo. The fixed comparison still uses a 4,096-token context and the selected expert-cache budget.

iEXL3 Lab embeds `iEXL3Source.json` in each new build. Each trial records its source digest under `build.source.sha256`, alongside the existing executable and Metal library hashes.

The hardware command runs without opening the model. Along with usable process memory and the Metal working set, it records the device and OS, page size, threadgroup limits, counter support and available [Core ML compute devices](https://developer.apple.com/documentation/coreml/mlcomputedevice).

The smaller transfer uses Balanced EXL3, the full n-gram table and the MTP sidecar (~34.35 GB plus space for prepared weights). To request Apple's Increased Memory Limit, add `--extra-memory` to the installation command.

```sh
python3 -B Tools/prepare-lab.py .research/models .research --baseline none --prediction --install
python3 -B Benchmarks/duo_run.py .research/duo --launch hardware
python3 -B Benchmarks/duo_run.py .research/duo --launch kernels
python3 -B Benchmarks/duo_run.py .research/duo --launch prefill --cache 1536 --balanced-bits 4 --rest 15
python3 -B Benchmarks/duo_run.py .research/duo --launch prefill --cache 4096 --balanced-bits 6 --rest 60
python3 -B Benchmarks/duo_run.py .research/duo --launch chat --cache 1536 --balanced-bits 4 --rest 15
python3 -B Benchmarks/duo_run.py .research/duo --launch languages --cache 5120 --balanced-bits 4 --rest 30 --minutes 5
python3 -B Benchmarks/duo_run.py .research/duo --launch cache --cache 1536 --balanced-bits 4 --rest 15
python3 -B Benchmarks/duo_run.py .research/duo --launch reuse --cache 5120 --balanced-bits 4 --rest 15
python3 -B Benchmarks/duo_run.py .research/duo --launch reuse --cache 4096 --balanced-bits 6 --rest 30
python3 -B Benchmarks/duo_run.py .research/duo --launch startup --rest 30 --minutes 15
```

- **Startup** follows RillApp's `SessionPreparation` path, comparing opening at Send (serial vs. automatic prediction) against preparing a fresh session two seconds before Send with expert preloading enabled. The expert cache may grow in some trials and not in others, depending on free memory. The report counts the trials at each size.
- **Languages** runs one 128-token reply per language in Chinese, Japanese, Russian, Spanish, Finnish and Arabic, verifying prompt hashes and exact output across prediction modes and rounds.
- **Reuse** rotates four independent sessions against one session reset across four prompts, comparing reply hashes and separating first opens from matched fresh vs. reset trials.
- **Prefill** runs the 627- and 3,652-token prompts in a 4,096-token context with a 1,024-row batch and prediction off, hashing the final FP32 vocabulary vector after timing.
- **Chat** alternates serial and MTP when the draft file is present, reporting load, prefill, first token, first readable text, and decode separately.
- **Cache** collects one diagnostic round with a 128-row batch and replays prefill read-ahead and eviction decisions across candidate budgets.

Interactive Finder launchers [`Benchmarks/Compare on iPhone.command`](../Benchmarks/Compare%20on%20iPhone.command) and [`Benchmarks/Review iPhone results.command`](../Benchmarks/Review%20iPhone%20results.command) wrap the same workflow.
