# EXL3 on the 256 GB iPhone Duo

[Running Duo experiment log](duo-experiments.md) · Device results, replay estimates, failed trials and pending tests.

## What to optimize

Measure time to the first token, long-prompt throughput and generated tokens per second separately. A short prompt can touch most of the experts even when it needs very little matrix work. A long prompt amortizes those reads across more rows if the rows stay in one window. During generation, the next few rows depend on earlier samples and the useful working set changes every layer. The same change can help one phase and hurt another.

Community projects on the same chip — including [LocalFrontier](https://localfrontier.app/) / [TensorFold](https://github.com/ThinkOffApp/TensorFold) and [Anemll Forge](https://github.com/Anemll/anemll-forge) — have demonstrated how much headroom exists for on-device Qwen4-35B inference on the Apple A20 Pro. Because each project makes different choices in weight format, quantization precision, prompt templates, and timing boundaries, we treat their published work as architectural inspiration and use our own [same-process baseline protocol](benchmarks.md) when measuring changes inside iEXL3.

### Scheduling & workload ideas inspired by Anemll Forge

Exploring high-level scheduling ideas from [Anemll Forge](https://github.com/Anemll/anemll-forge) helped shape which EXL3 workloads and memory-management paths we prioritized testing on the Duo:

| Question | What we tested in iEXL3 | What the Duo showed |
|---|---|---|
| What happens after the first reply? | Test restarts, resets and follow-ups separately. | [Protecting later experts](#comparing-the-final-cache-candidate-with-the-original-policy) reduced misses by 25.47% across the automatic-profile follow-ups and resets. |
| Where does a 4K prompt spend its time? | Run a [shared 4K retrieval prompt](#iexl3-on-shared-4k-and-reply-prompts), measure overlapping GPU work, then optimize the most expensive EXL3 stages. | Wider expert groups, four-position attention and [reusing lexical buffers](#reusing-the-lexical-input-storage) each helped in separate comparisons. The gains depend on prompt length. |
| Why does a long reply slow down? | Compare GPU time, time waiting on reads and accepted tokens per pass before changing accelerators. | [Sustained generation](#sustained-generation-and-the-cost-of-each-pass) showed how acceptance changes affect throughput. The [first draft step](#separating-draft-work-from-target-verification) had a separate latency spike. |

The [decision table](duo-experiments.md#remaining-work-from-the-eighteen-families) tracks the follow-up families. A comparison can close with the current implementation when an alternative loses, changes output or fails to show a repeatable benefit. The numbered log counts individual measurements, repairs and checks.

## Physical limits and signing

The [Duo specification](https://www.apple.com/iphone-duo/specs/) lists six CPU cores, seven GPU cores with Neural Accelerators and a dual 16-core Neural Engine. A Release build on the 256 GB phone reported Apple GPU families 10 and 11, 12,132,057,088 bytes physical memory, an 8 GiB recommended Metal working set and a 6 GiB single-buffer limit. The recommendation includes mapped GPU resources. It is a different quantity from the remaining process budget.

The expanded iEXL3Lab snapshot found a unified-memory GPU, Metal 4, argument-buffer tier 2, 16 KiB VM pages, 32 KiB of threadgroup memory and support for [placement sparse resources](https://developer.apple.com/documentation/metal/mtldevice/supportsplacementsparse). The device reported four [concurrent compilation tasks](https://developer.apple.com/documentation/metal/mtldevice/maximumconcurrentcompilationtaskcount) as the maximum. Use the actual pipeline's limit when selecting threadgroup sizes. Core ML reported one logical Neural Engine with [32 cores](https://developer.apple.com/documentation/coreml/mlneuralenginecomputedevice/totalcorecount). Core count alone tells us neither operator placement nor speed.

The only available [GPU counter set](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers) was timestamps with stage-boundary sampling. A compute pass can contain many kernels. These samples cannot assign cycles, bandwidth or utilization to an individual kernel. A separate single-kernel test can measure its time but also changes scheduling and resource reuse.

On this one 256 GB unit, Foundation's [total volume capacity](https://developer.apple.com/documentation/foundation/urlresourcekey/volumetotalcapacitykey) differed between opens (247.28 and 252.35 GB), as did free space (70.04 and 66.76 GB). These readings describe the volume at the time of each check. They cannot identify a NAND layout, throughput or another phone's storage tier.

On this Personal Team an automatic Xcode signing refresh issued a profile with [Increased Memory Limit](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit). The signed iEXL3Lab executable also carried it. Standalone launches on iOS 27.2.1 reported 3,528,374,696 and 6,430,849,424 bytes of [available process memory](https://developer.apple.com/documentation/os/os_proc_available_memory), respectively without and with the capability. These are individual observations. Sign each bundle independently, measure again on launch, and leave the default path available if the profile or device does not grant the increase. The debugging capability is unnecessary here.

Use the [hardware and standalone run modes](benchmarks.md#standalone-iexl3-measurements-on-iphone-duo) first. Keep the model, draft, NG8, 4-bit dense weights, context, prompt tokens, sample limit, batch, and cooldown fixed. Change one scheduling or cache parameter at a time. Compare the final prompt logit digests and complete output tokens, verify the cache allocation and check for reductions. Record pressure, temperature and cold preparation separately. An app with a longer context, chat history and an image picker needs a separate qualification run.

## Results on December 16, 2026

These are physical, USB-connected iEXL3Lab runs on the 256 GB Duo. Both builds had the increased memory capability. We used the [same transfer](../Benchmarks/results/duo-a20-transfer.json) of Qwen4-35B-A3B Balanced EXL3 2.65, 4-bit dense weights, NG8, 4,096 context, greedy sampling, and batch limit 1,024. Timing runs used an unmeasured warmup, prepared weights, a fresh session per trial, 15 seconds of rest between trials, nominal thermal state at both ends, and Low Power Mode off. A round's rate divides its total tokens by its total time for that phase. Tables show the median of three rounds.

### Cache capacity and reply speed

We ran [5,120 MiB](../Benchmarks/results/duo-a20-chat-5120.jsonl) first and then [2,304 MiB](../Benchmarks/results/duo-a20-chat-2304.jsonl) on the same installed executable. Serial and multi-token prediction (MTP) alternated order within each block. Each of four prompts (52, 51, 64 and 53 tokens) produced 128 tokens. Generation timing covers the 127 steps after sampling the first token. The 48 trials had no cache reductions. All replies for each prompt matched token for token across modes, sizes and repeats. The MTP runs produced 508 steps in 219 target passes per round at both capacities.

| Reply mode | 2,304 MiB | 5,120 MiB | Change |
|---|---:|---:|---:|
| Serial, tokens/s | 25.29 | 29.10 | +15.1% |
| MTP, tokens/s | 34.84 | 45.29 | +30.0% |
| MTP expert misses per round | 37,337 | 23,141 | −38.0% |
| MTP logical expert reads per round, GiB | 38.54 | 23.76 | −38.3% |
| MTP open + prompt, seconds | 2.289 | 2.995 | +0.706 |
| MTP generation, seconds | 3.645 | 2.804 | −0.841 |
| MTP sum of timed phases, seconds | 5.934 | 5.799 | −2.3% |

Time per reply is the median of the three round means. Each row is aggregated separately. The sum excludes tokenization of the message, UI work and scheduling between phases. The three MTP round rates were 34.43, 34.84 and 34.99 at 2,304 MiB, versus 43.43, 45.29 and 45.90 at 5,120 MiB. The larger cache reached 44.23, 35.93, 59.84 and 49.69 tokens/s on code, writing, list and proof. Total time improved most on proof, while writing took slightly longer. These cooled blocks do not establish continuous throughput or control for run order.

At those average step costs, recovering the additional open and prompt time takes about 107 generation steps, with a range of roughly 79 to 150 across prompts. This linear estimate needs tests at more lengths. Prefer an explicit larger cache for long replies or sessions kept open. Keep Automatic conservative until full app tests cover history, images, longer contexts and memory warnings. Measure bank allocation and first use separately in [Pager.mm](../Sources/iEXL3Core/Pager.mm). See the [session and bank tests](#keeping-a-session-open-between-chats) for separate experiments on reuse and allocation. Account for the 5,120 MiB setting rounding down to 5,119.16 MiB of complete slots.

### Prompt processing

We compared the [original prefill path](../Benchmarks/results/duo-a20-prefill-control.jsonl) from `1b274b0` with [the revised path](../Benchmarks/results/duo-a20-prefill.jsonl) at 1,536 MiB with prediction off. Both used the same updated harness, identical Metal libraries and matching prompt telemetry. The control ran first. For each trial we hashed the complete final vocabulary vector of 248,320 floats after timing. Obtaining the vector is included in the timing. All six pairs matched in both logits digest and first sampled token.

| Input | Original tokens/s | Revised tokens/s | Original Metal MiB | Revised Metal MiB |
|---|---:|---:|---:|---:|
| 627 tokens | 155.26 | 159.54 | 3,419.61 | 3,321.28 |
| 3,652 tokens | 323.22 | 324.64 | 3,530.47 | 3,432.14 |
| Combined | 279.00 | 281.93 | | |

Metal allocation at the largest prompt window fell by 98.33 MiB on every pair. This is a sample of the device's allocated size, separate from peak physical footprint. The two prompts recorded 343 and 1,729 TensorOps dispatches respectively. Both builds processed each prompt in a single window, including 110.86 MiB of staging for the longer prompt. They also recorded identical expert misses and logical bytes. These runs show a small 1.05% median timing difference, with too few rounds to promise a repeatable speedup or isolate the impact of partial-tile staging. Summing overlapping GPU command durations can exceed wall time. Use elapsed prompt time to compare builds.

The reply tests used the same generation changes before the diagnostic replay fix and regeneration of the lab project to include the existing vision shader. Their binary hashes differ from the prompt builds. The reply comparison holds its binary fixed and varies only the requested cache size. It does not measure a code change against the previous engine.

### Cache replay and diminishing returns

The [eight diagnostic trials](../Benchmarks/results/duo-a20-cache-2304.jsonl) used 2,304 MiB and a 128-row prompt batch. Each tested prompt fits in that batch. The diagnostic records the actual target demand stream, recomputes prefill read-ahead for each capacity and replays the eviction policy on the phone after timing. We matched replies, tokens, accepted proposals and pass counts against the 1,024-row timing runs. The estimates reproduced all 24 observed miss counts at each of the two capacities, including the independent 5,120 MiB runs. No replay timings enter the speed tables.

| Expert cache MiB | Serial misses | MTP misses | Evidence |
|---:|---:|---:|---|
| 2,304 | 36,530 | 37,337 | Measured and replayed |
| 3,072 | 29,597 | 30,144 | Replay |
| 4,096 | 24,780 | 25,100 | Replay |
| 4,608 | 23,612 | 23,843 | Replay |
| 5,120 | 22,933 | 23,141 | Measured and replayed |
| 6,144 | 22,724 | 22,882 | Replay |
| 8,192 | 22,724 | 22,882 | Replay |

Across these four short replies another 1 GiB beyond 5,120 MiB predicts only 259 fewer MTP misses (1.12%). The 6 and 8 GiB rows are simulations of policy metadata. They do not establish that the phone can allocate those caches. Next measure 4,096 and 4,608 MiB with both fresh and reused sessions. A hardware query after the final trial reported fair thermal state and 70.04 GB free, so sustained use needs separate testing.

## Where memory goes

* **Prefill.** At 128 or more rows, the attention input projections and expert output share storage. Normalized streams share with keys and heads. Mixed streams share with values, the recurrent gate and attention partials. Each reuse requires a sufficiently large buffer and ordered encoders. Keep these lifetimes disjoint if introducing multiple queues. Last-token evaluation needs one vocabulary vector. Full scoring still uses a band of up to 16 and verification retains the whole small block.
* **Staging.** Price a partial last tile by its actual aligned streams, lexical inputs and optional draft inputs. Reserve at least 448 MiB of headroom and cap extra staging at 384 MiB. Keep one to four trailing rows on the small-block path. Under pressure, shrink only at safe fences, discard the retry checkpoint, limit future staging and wait for a reset with sufficient headroom before enabling it again.
* **Expert reads.** Retain route order for allocation, eviction and floating-point reduction. Group cached work before blocking reads. Multiple tiles with the same number of required reads can share one command buffer. Compare GPU time, time waiting for reads and elapsed time independently because they overlap.
* **Cache sizing.** Replay short replies on the phone using the recorded per-layer demands. Recompute read-ahead for each capacity because a different victim can change when prefetching stops. The first replay uses the real slot count and must match measured misses exactly. The other sizes only allocate policy metadata. Replay cannot establish process survival, storage bandwidth, draft speed or latency. Check it against a real cache using the same model, prompts, draft mode and batch before choosing a default.

## Storage and Mac portability

Start with **zero assumed speed gain** for the 512 GB, 1 TB and 2 TB models. Apple lists capacities without a per-tier random-read guarantee. Track working free space, cold and warm opens, requested bytes, misses and blocked time on each physical tier. Repeat with the same release, thermal conditions and workload. A larger drive can keep extra checkpoints and prepared weights around even if the read service time is unchanged.

For sensitivity analysis let `f` be the *non-overlapped* fraction of elapsed time attributable to storage, and `s` a hypothetical improvement in that part. With the same routing and overlap, the throughput multiplier is `1 / (1 - f + f / s)`. If 40% of elapsed time were exposed storage wait and that phase ran 50% faster, the result would be about 1.15×. Neither input has been measured across capacities. Logical bytes divided by pager wait is especially misleading when reads overlap GPU work.

Apple silicon Macs share Metal, CPU/GPU memory and many kernel paths. [M6 and M5 Ultra](https://www.apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute/) illustrate how far execution width, sustained cooling and unified-memory bandwidth can vary. iEXL3 currently starts Mac planning at half physical memory. iOS uses the live process allowance and checks the [Metal recommendation](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize). On a roomy Mac, prioritize retaining the entire expert set and minimizing dispatch overhead. On Duo, tune read overlap and the smallest useful active set first. Keep feature checks and a fallback for older GPU families. No Mac performance measurements are used here.

### Continuing and resetting a conversation

The public Session check calls iEXL3Kit from a signed test build. It starts with a 56-token answer, asks for up to 32 more tokens, sends a follow-up question with the prior chat history, resets to the other prompt for 64 tokens and resets again to repeat the first answer. A continuation supplies just one token as input. Each session keeps the engine and expert cache across the five steps.

At 4,096 MiB the two sequences covered 512 serial target draws. All 768 corresponding predictive draws matched the serial logit, token, text and random-state digests. The same opening message and seed after two resets yielded the identical answer. These diagnostic calls never contribute times.

The timing screen uses a 5,120 MiB cache, the same prompt sequences and the same EXL3 weights. It compares the previous predictor with the compact predictor and early weight request. Both use the production prompt kernels. Only the opening call includes loading. First text measures the first public callback, before the app renders the string.

| Step | Previous first text | New first text | Previous total | New total | Faster calls |
|---|---:|---:|---:|---:|---:|
| Open | 3.029 s | 2.684 s | 4.624 s | 4.128 s | 2/2 |
| Continue | 0.033 s | 0.036 s | 0.750 s | 0.707 s | 2/2 |
| Follow-up | 0.328 s | 0.333 s | 1.438 s | 1.386 s | 2/2 |
| Other prompt after reset | 0.885 s | 0.894 s | 2.493 s | 2.369 s | 2/2 |
| Original prompt after reset | 0.778 s | 0.799 s | 2.145 s | 2.071 s | 2/2 |
| All five calls | — | — | 11.450 s | 10.661 s | 2/2 |

These are means over 2 matched conversations. 2 pairs completed in the same foreground window without retries. The five-call change was -6.89%. Each step depends on the conversation and the cache left by earlier calls. Small differences in any one step need more repetitions.

### Which settings does the app select?

iEXL3Lab's fixed 4-bit tests deliberately isolate the effects of individual changes. A new app installation chooses automatic batch size, precision, cache and prediction. A user’s saved choices can differ. The app enables prepared weights, and on this phone it asks for an 8,192-token context when at least 4,500 MiB is available to the process. Automatic expert cache has a 4,096 MiB ceiling. The allocator checks again after weight loading.

The planner check exercised 31,230 configurations without inference. It used the real app's settings methods with the physical memory reported by the Duo. With the Balanced 2.65 checkpoint and the optional predictor present, every case from 5,187 to 7,160 MiB of available memory chose 6-bit resident matrices, a 1,024-token prompt batch and four-token verification. Changing just the cache ceiling between Automatic, 4,096 and 5,120 MiB did not change precision, attention storage, batch or verification width at any tested point.

At 6,096 MiB available, the planner estimated a 2,445 MiB cache before opening. This is an estimate based on dense weight and workspace reservations. Memory-mapped weights affect actual headroom after loading. The per-run cache counter is the basis for on-device comparisons.

#### Automatic settings measured on the Duo

In the automatic-settings experiment, the app's settings methods selected six-bit resident weights, the original four-bit EXL3 head, a 1,024-token prompt batch and an 8,192-token context. The first call to the public Session API generated a reply of up to 128 tokens. Each trial opened a new session over prepared weights. The previous selector and scheduling policy at the same precision form the control. The user’s own app and conversations were never part of these runs.

There were 46 physical trials. In eight diagnostic replies, all 128 target draws per reply matched across serial decoding and three prediction variants, including token, full-logit, text and final RNG digests. These covered greedy code and sampled writing. Independent timings excluded those diagnostics. The standard sampler used temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 and seed 1234. Each prompt appeared once per setting in each screen. iEXL3Lab rested 30 seconds between trials in the comparisons below.

| Sampler | Change from automatic | Pairs | Pooled decode, tok/s | Mean first text, s | Mean completion, s | Total change | Faster |
|---|---|---:|---:|---:|---:|---:|---:|
| Greedy | Compact selector and thresholds | 4 | 39.79 → 40.75 | 3.294 → 3.249 | 6.486 → 6.365 | -1.9% | 3/4 |
| Greedy | Selector, thresholds and earlier loading | 4 | 39.79 → 43.33 | 3.294 → 2.757 | 6.486 → 5.688 | -12.3% | 4/4 |
| Standard | Earlier loading | 4 | 39.27 → 41.49 | 3.124 → 2.575 | 6.358 → 5.636 | -11.4% | 4/4 |
| Standard | Selector, thresholds and earlier loading | 4 | 39.27 → 42.98 | 3.124 → 2.647 | 6.358 → 5.602 | -11.9% | 4/4 |
| Greedy | 5,120 MiB cache | 2 | 34.01 → 34.28 | 3.332 → 3.486 | 7.066 → 7.191 | +1.8% | 0/2 |
| Greedy | 5,120 MiB and all three changes | 2 | 34.01 → 38.52 | 3.332 → 3.414 | 7.066 → 6.711 | -5.0% | 2/2 |

Earlier loading accounts for much of the gain. At the standard sampler, adding the compact selector and thresholds on top of early loading changed mean completion by -0.6% across the four prompts. In a separate greedy repeat, the same addition changed completion by -3.1% (4/4 faster), with a 15-second rest between requests. The full change saved 11.9% against the previous automatic behavior. Small differences between variants need a repeat. These are separate comparisons from the fixed four-bit results.

Keep the existing 4,096 MiB automatic ceiling. On code and writing the extra GiB alone slowed both requests. Measured post-reply headroom fell from 1,569 MiB to 568–578 MiB. The larger cache and faster predictor together left about 540 MiB. The trial's temporary prepared-weight directory was removed after measurement.

#### Native engine on automatic settings

The native candidate enables the short-prompt residency request and the compact draft selector for six-bit dense weights. Tests used the same EXL3 checkpoint and four-bit vocabulary head. The lab kept prepared files in its own directory and removed them after the run. No app data was involved.

Across 14 initial requests, all 9 predictive runs requested residency once and used compact selection for all 938 proposals. In 6 predictive cases the earlier experiment used the same input and sampling. Those runs also matched the earlier output IDs, seed, guess counts and cache statistics. For the other inputs we compared the output with serial sampling.

| Standard sampling | Pooled decode tok/s | Mean first text, s | Mean full request, s |
|---|---:|---:|---:|
| Serial | 25.31 | 2.966 | 7.982 |
| Automatic | 36.41 | 2.579 | 6.068 |

The 5 serial pairs produced identical token IDs (640 total per mode), text hashes and final sampling seeds. The automatic run finished sooner in 5 pairs. This measures the whole predictive path against serial. The earlier comparison with the previous predictive implementation is the relevant one for the incremental improvement. The native run captured token IDs and final seeds. Per-step target logits were checked separately in the earlier instrumented build.

A second signed build compared the two expert cache policies with the six-bit profile in the public Session API. Its 8 sessions included 48 calls and 2,496 emitted token IDs across all arms. We used greedy generation for the initial reply, a continuation, a follow-up question, a change of topic, a return to the first prompt and a repeat of that prompt. Text, tokens, context lengths and final random state matched for the same operation across arms.

| Operation | Faster pairs | Mean old, s | Mean new, s | Time saved | Misses avoided |
|---|---:|---:|---:|---:|---:|
| First reply and continuation | 4 / 8 | 2.604 | 2.608 | -0.16% | 0.00% |
| Follow-up | 4 / 4 | 1.744 | 1.652 | 5.31% | 12.16% |
| Change of subject | 8 / 8 | 2.807 | 2.487 | 11.38% | 19.70% |
| Immediate repeat | 4 / 4 | 2.302 | 1.801 | 21.74% | 50.42% |
| All three reset requests | 12 / 12 | 2.638 | 2.259 | 14.39% | 28.00% |

The last row combines the two preceding rows. All requests after the initial reply reuse the open engine. First-reply and continuation miss counts had to agree. The follow-up appends a different prompt inside the same conversation. Each reset clears conversation state and retains the expert cache.

### Growing attention storage

The app can allow a long conversation while the actual prompt uses only a few thousand tokens. A lab build allocates attention keys, values and pooled index rows for the current span. It rounds up to powers of two through 8,192 rows, then to multiples of 8,192, capped at the requested context. Saved prompts and speculative rollback keep the largest span reached. The capacity check at open still uses the full context.

Calculated buffer lengths include ten attention layers and the prediction layer. They assume a 1,024-row prompt batch. At a 65,536-token limit with 2,048 rows initially available, the request falls from 1,496 to 46.75 MiB at 16 bits, from 914.2 to 61.7 MiB at 8 bits, and from 562.9 to 51.4 MiB at 4 bits. Both compressed layouts always retain the uncompressed prefix and recent rows. These deltas exclude the unchanged index rings and workspace. They say nothing about how many pages iOS had already charged to the process.

The first version copies one layer at a time as demand grows. The second keeps the same anonymous, page-aligned allocation for each layer and gives Metal an [increasing view of the same memory](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29). If the device refuses a view, that buffer switches to copying. Growth takes place between evaluations and covers the entire possible verification block before the first draft. The lab records each request, fallback and copied byte. Both versions use the current precision and original attention kernels. CPU fixtures cover offsets, lifetimes and fallback. Both need real Metal checks before any speed or memory claim.

#### Mapping attention memory in place

A third physical-device prototype is limited to KV16. The [placement sparse buffer API](https://developer.apple.com/documentation/metal/mtldevice/makebuffer(length:options:placementsparsepagesize:)) lets iEXL3Lab keep the same GPU address while growing its backing storage. Each full attention layer gets two virtual buffers, for keys and values together and for the pooled attention index. Other model state and the expert cache stay on their original paths.

The prototype sizes a placement heap for the additional pages only, appends [mapping operations](https://developer.apple.com/documentation/metal/mtl4commandqueue/updatemappings(buffer:heap:operations:)) to a Metal 4 queue and waits for one shared event before any kernel can use the new prefix. The original memory checks still reserve space for growth. Mapping trades a copy for driver work and alignment waste. At the smallest 128-row start with a draft layer, 16, 64 and 256 KiB pages add 0, 528 and 2,640 KiB over the 16 KiB layout.

The host checks used mock objects for resource ownership and queue ordering. Each sanitizer configuration checked 360 completed schedules, 40,952 mappings and 2,520 errors including a missed event deadline. The device probe writes successive pages in two buffers, then reads each mapped prefix back and compares every byte. Only physical measurements establish whether the driver made this cheaper than ordinary buffers.

#### Growing the buffer on the phone

The allocation study used one build on the 256 GB Duo. Each group holds capacity, requested precision and model settings constant. Every generation trial repeated the same request after rewind. The short trials also reset after cancellation and repeated the original request. Serial and predicted runs matched the digest of the complete target logits, sampled IDs and seeds for every draw. Equal cache requests and passes are required within each prediction mode. The comparison for compressed attention always uses a control of the same precision.

| Test | KV bits | Prediction | Initial rows | Rows in use | Modes checked |
|---|---:|:---:|---:|---:|---|
| Greedy · 8,192 | 16 | Yes | 128 | 171 | Full, Copy, New view, Sparse 16 KiB |
| Greedy · 8,192 | 16 | Yes | 128 | 171 | Full, Sparse 64 KiB, Sparse 256 KiB |
| Long · 8,192 | 8 | Yes | 2,048 | 3,675 | Full, Copy, New view |
| Long · 8,192 | 4 | Yes | 2,048 | 3,675 | Full, Copy, New view |
| Long · 8,192 | 16 | Yes | 2,048 | 3,675 | Full, New view, Sparse 16 KiB |

The timing rows include model open, prompt and generation when requested. Each is a screen. Memory is shown at three different points. The bound is the calculated size of the active range. Metal reports its own allocation before the expert cache opens. Process footprint is sampled after the request. Reserving less space in a buffer need not reduce actual memory in use by the same amount.

| Task | KV bits | Method | Initial MiB | Bound MiB | Copied MiB | Metal at open, MiB | Final footprint, MiB | Growth, ms | Request, s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Prompt · 65,536 | 16 | Full | 1,360.00 | 1,360.00 | 0.00 | 2,830.20 | 3,425.30 | 0.000 | 10.444 |
| Prompt · 65,536 | 16 | Copy | 42.50 | 85.00 | 42.50 | 1,512.70 | 2,150.66 | 4.075 | 9.751 |
| Prompt · 65,536 | 16 | New view | 42.50 | 85.00 | 0.00 | 1,512.95 | 2,092.39 | 0.068 | 10.595 |
| Prompt · 65,536 | 16 | Sparse 16 KiB | 42.50 | 85.00 | 0.00 | 1,512.95 | 2,148.88 | 0.121 | 10.047 |
| Prompt · 65,536 | 16 | Sparse 64 KiB | 42.50 | 85.00 | 0.00 | 1,512.95 | 2,152.77 | 0.066 | 9.945 |
| Prompt · 65,536 | 16 | Sparse 256 KiB | 42.50 | 85.00 | 0.00 | 1,512.95 | 2,152.83 | 0.041 | 10.495 |

Mapping time includes setup and updates. Only rows with a nonzero check size ran the extra byte comparison. Their setup costs are excluded from performance comparisons.

| Test | Page KiB | Heaps | Regions | Allocated MiB | Mapped MiB | Mapping, ms | Checked KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy · 8,192 | 16 | 3 | 44 | 5.84 | 5.84 | 0.328 | 192 |
| greedy · 8,192 | 64 | 3 | 33 | 6.19 | 6.19 | 0.335 | 768 |
| greedy · 8,192 | 256 | 3 | 33 | 8.25 | 8.25 | 0.266 | 3,072 |
| Prompt · 65,536 | 16 | 2 | 40 | 85.00 | 85.00 | 4.298 | 0 |
| Prompt · 65,536 | 64 | 2 | 40 | 85.00 | 85.00 | 0.156 | 0 |
| Prompt · 65,536 | 256 | 2 | 40 | 85.00 | 85.00 | 0.131 | 0 |
| long · 8,192 | 16 | 3 | 44 | 93.50 | 93.50 | 4.014 | 0 |

For the 3,652-token prompt and a 24-draw reply, half-precision attention bound 93.5 MiB instead of 187 MiB with prediction. Replacing the Metal views took 0.091 ms without copying. The 16 KiB sparse-heap alternative also bound 93.5 MiB, with 4.014 ms for setup and mapping. Both matched full allocation across the reply and rewind. The 65,536-token figure above is a capacity setting. That trial filled only 3,652 positions. The separate 128-token reply at that capacity changed prediction width and one run had to rebuild the prepared weights, so it contributes no timing comparison. The next step is to check growth at verification boundaries and after cancellation in the simpler view implementation.

## Experimental prompt workspace sizing

A separate prototype reuses short-lived buffers and places the attention query and mixer output in opposite halves of the routed expert scratch space. It also lets a 1,024-row tile reuse the same sparse score workspace as the context grows. The score step can split rows into consecutive groups. Each group uses the original selection kernel, the same positions and a separate output range. These offline allocation and lifetime checks count requested bytes for an EXL3 prompt with one final row of logits. They exclude the model, draft, KV, expert cache, extra prompt frames and allocator overhead.

| Context, 1,024-row batch | Current workspace | Reuse short-lived buffers | Also split the routed buffer | Also bound sparse scores |
|---:|---:|---:|---:|---:|
| 4,096 | 207.78 MiB | 194.03 MiB | 162.03 MiB | 162.03 MiB |
| 32,768 | 235.78 MiB | 194.03 MiB | 162.03 MiB | 162.03 MiB |
| 65,536 | 267.78 MiB | 258.03 MiB | 226.03 MiB | 162.03 MiB |

The host tests use the prototype allocation code and recording substitutes for Metal. They also check the score partition loop over 2,106,496 shapes. The prototype keeps the production cache limits and memory guard unchanged. Device checks still need to establish the peak memory impact, logits parity and cost of extra dispatches.

## Follow-up experiments on the physical Duo

These are separate lab builds from the same checkout. They use the Increased Memory Limit entitlement and the Balanced 2.65 EXL3 checkpoint with 4-bit resident weights. The app keeps its normal Metal path and cache policy. The tests below use the original 256 GB Duo. A larger drive needs its own measurements.

### Keeping a session open between chats

The [32-trial session study](../Benchmarks/results/duo-a20-reuse-5120.jsonl) used the public Session API. Four rounds rotated the prompt order. Each paired a block of four fresh sessions with an open and three resets. Block order alternated. The eight first opens are reported separately by the verifier. That leaves twelve pairs matched by round, prompt and index, three per prompt. All 32 replies matched text hashes for their prompt and started with zero context. None reused prompt tokens or reduced the cache. The test excluded idle preloading. The 15-second rests and any wait for nominal temperature are outside the timers.

| Median over the twelve matched cases | Reopen | Reset while keeping weights and experts |
|---|---:|---:|
| Open or reset, seconds | 0.705 | 0.020 |
| First token including open or reset, seconds | 2.988 | 1.136 |
| Complete 128-token reply, seconds | 5.633 | 3.843 |
| Expert misses | 5,777.5 | 3,399 |
| Logical bytes requested, GB | 6.37 | 3.77 |

Reset was faster on every pair. Median paired savings were 1.79 seconds to first token and 1.91 seconds for a complete reply. First-token savings ranged from 1.42 to 2.24 seconds. These paired medians differ from subtracting the two column medians. Across all twelve, logical reads fell from 71.28 to 42.85 GiB. Even after the model was open, the expert cache helped new prompts. The design measures these two effects together.

RillApp already retains a compatible session when switching saved chats. Restoring a blank conversation can reset the engine while keeping the pager. This measures the value of the existing behavior on independent prompts, excluding UI drawing, history replay and storage of a previous conversation. Preserve unloading for private conversations, backgrounding and memory pressure.

We discarded two incomplete attempts. In the first, consecutive replies with no planned rest reached serious thermal state on the sixteenth trial. In the second, a transfer stamp check stopped the run after 16 cooled trials. The model transfer passed checksum verification before the complete rerun. A stamp change alone cannot identify its cause.

### Reusing a prefix across different requests

Four chat prompts began with the same 16 tokens. The saved prefill routes selected the same eight experts for the first token at every layer. Across the six prompt pairs, the number of rows assigned to one of these experts crossed the eight-row matrix threshold 133 times. This changed which arithmetic the engine used for the same first token.

For 331 comparisons, the expert served that first token alone in both prompts, so the recorded sum is its individual routing weight. In 306 of those comparisons the weight differed at the bit level. The largest absolute difference was about 0.000042. This establishes that a shared token prefix can have different intermediate values under the current batching policy. It does not show that the final answers would differ.

The engine can safely use prior routes to suggest which weights to read. Reusing the computed state for a different request would need a stronger guarantee about arithmetic. The existing [retry path](../Sources/iEXL3Kit/Engine/Session.swift) checks the entire token sequence and excludes images.

### Growing the cache and overlapping draft reads

The [16-trial experiment](../Benchmarks/results/duo-growth-5120.jsonl) opened a new session for each 128-token reply, with the same 5,120 MiB cache target, predictor and prompts. Each prompt got one pass per variant. The four variants rotated through all four starting positions. Replies matched by text hash. Proposal counts, verified and accepted steps, cache misses and logical bytes matched for each prompt. All four variants completed 508 decode steps in 219 passes with 441 draft proposals. No trial reduced its cache.

| Variant | Embedding calls, summed ms | Decode seconds, summed | Decode tokens/s |
|---|---:|---:|---:|
| Current path | 331 | 11.36 | 44.71 |
| Allocate 3 banks first, 9 in parallel | 313 | 11.01 | 46.14 |
| Reuse draft embeddings | 312 | 11.26 | 45.13 |
| Reuse and gather lexical rows | 106 | 10.87 | 46.74 |

These are screening results. The control was first on the code prompt, where its open took 1.06 seconds. After a cooling pause, the embedding-only variant took 4.65 seconds to first token on the list prompt. Keeping all four prompts gives a 4.6% decode difference between the control and gather. Excluding the entire code prompt for every variant as a sensitivity check gives 46.47 versus 47.47 tokens/s, a 2.2% difference.

**Banks.** The variant exposed three complete banks at open and published the remaining nine through a new argument table before any unallocated slot could be used. The median time waiting for those buffers was 0.175 ms. First-token time changed by −516, +4, +1 and −56 ms for code, writing, list and proof. The paired median saving was 27 ms. Allocation still consumes the full budget. The weak timing signal does not justify a second allocation path under memory pressure.

**CPU.** The draft supplies up to three unmodified token rows per pass. The gather variant also fetches the 16 lexical rows on a dispatch queue while the GPU computes the draft. It keys those rows by the token and its two predecessors and joins before consuming them. Both variants reused 441 input rows. The gather test spent another 4.1 ms waiting for queued reads across four replies. The embedding column measures time in small-batch embedding calls, excluding work moved onto the queue. It measures latency exposed on that path. Total CPU use was not measured. Validate raw tokens, logits and sampling state during rejection, rollback, reset and image replay before release.

### Repeating the draft test with raw token checks

The [overlap run](../Benchmarks/results/duo-a20-gather-5120.jsonl) ran before the [control](../Benchmarks/results/duo-a20-gather-control-5120.jsonl). Both used the same executable and shaders, 5,120 MiB cache, 4,096 context, 1,024-row batch, 15-second rest and three rounds. Each round alternated serial and predicted generation over four prompts. The reported rate divides 508 steps by their summed decode time. It excludes open and prefill.

| Path | Control, tokens/s | Overlap, tokens/s | Median change |
|---|---:|---:|---:|
| Serial, no draft work | 28.87 | 29.11 | +0.8% |
| With MTP | 45.33 | 47.16 | +4.1% |

With prediction, control rounds delivered 45.84, 44.68 and 45.33 tokens/s. The overlap rounds delivered 45.41, 47.16 and 47.40. Overlap was faster on nine of twelve matched predicted replies. Each round reused 441 draft rows. The median summed time in decode embedding calls fell from 329 to 105 ms, plus 1.9 ms waiting for queued reads. Total speed also depends on draft, GPU and pager timings. The serial path never reused a row, and its rate varied despite the unchanged algorithm. The two configurations ran in blocks. Treat the size of the gain as provisional.

All 24 pairs matched all 128 generated token IDs, speculative counters, target passes, expert misses and logical bytes. All trials had prepared weights, nominal thermal endpoints and no cache reductions. This is the strongest candidate for a text change. Before enabling it, require serial agreement for complete logits and RNG state on sampled, rejected, cancelled, reset and image-conditioned sequences. No experimental draft code is enabled in the shipping path.

### Metal I/O

We compared the [Metal I/O variant](../Benchmarks/results/duo-a20-io-1536.jsonl) with the [existing parallel reader](../Benchmarks/results/duo-a20-prefill.jsonl). Both used the same shader digests, model transfer, cache, prompt schedule and 15-second rest protocol. The existing reader ran first, in a different build. A high-priority concurrent [Metal I/O command queue](https://developer.apple.com/documentation/metal/mtliocommandbuffer) copied aligned single-piece experts into the same shared banks. It waited once per eligible wave before submitting the consumers. Small waves and split experts stayed on the CPU.

| Input | Metal I/O waves | Bytes requested through Metal I/O | Existing tokens/s | Metal I/O tokens/s |
|---|---:|---:|---:|---:|
| 627 tokens | 306 | 7,980,888,064 | 159.54 | 142.04 |
| 3,652 tokens | 353 | 8,138,354,688 | 324.64 | 312.47 |
| Combined | | | 281.93 | 265.74 |

All six final logit vectors and first tokens matched. Total logical bytes and expert misses were unchanged. The median time recorded inside the pager rose from 3.10 to 3.29 seconds for the short prompt and 3.59 to 3.78 seconds for the long prompt. These durations overlap GPU work. The 5.7% combined regression argues against a synchronous queue replacement. To test asynchronous handoff, allow two waves in disjoint slots, signal readiness on the GPU queue and retire a slot only after its final reader completes. Trace the uncovered waits and duplicated reads. Keep split-file handling on the existing path.

### Tensor operations for routed experts

The [four-group test](../Benchmarks/results/duo-a20-tensor-sg4-1536.jsonl), [control](../Benchmarks/results/duo-a20-tensor-control-1536.jsonl) and [one-group test](../Benchmarks/results/duo-a20-tensor-sg1-1536.jsonl) ran in that order. Each used the same executable, Metal libraries, 1,536 MiB cache, 1,024-row prompt batch and three rounds with 15 seconds of rest. This control is separate from the earlier I/O control. Bitwise hashes of all 248,320 final logits and the first sampled tokens matched on all 12 variant trials. Cache requests, staging and expert misses also matched.

| Input | Routed rows in 32-row groups | Existing tokens/s | One SIMD group | Four SIMD groups |
|---|---:|---:|---:|---:|
| 627 tokens | 102,368 of 200,640 | 158.42 | 158.88 | 157.45 |
| 3,652 tokens | 780,704 of 1,168,640 | 324.62 | 319.91 | 320.14 |
| Combined | | 279.81 | 278.62 | 277.14 |

Both variants used [Metal tensor operations](https://developer.apple.com/videos/play/wwdc2026/330/) on the routed gate, up and down projections. Both unpacked 2.5-bit EXL3 trellis weights to FP16 and kept activations and accumulators in FP32. Smaller groups and decode remained on the current kernels. The one-group variant replaced the 32-row branch in place with a 32×16×16 tile. Its dispatch counter still reports only the dense kernels. The four-group variant partitioned each tile by group size and double-buffered the decoded weights for 32×32×32 multiplies. That added 302 and 2,014 tensor dispatches to the two prompts.

The differences in combined throughput are below 1% in three rounds. Neither layout earned a default change. The 32-row path touches 51.0% and 66.8% of routed rows, respectively. A better experiment would reuse decoded weights across multiple row groups of the same expert and directly measure time spent unpacking, waiting and multiplying. Preserve the existing fallback and full-logit test.

### The first vision MLP

The [Metal samples](../Benchmarks/results/duo-a20-vision-metal.json) and [Core ML samples](../Benchmarks/results/duo-a20-vision-coreml.json) use a shared digest of weights, biases, input and reference output. The phone expanded the actual Balanced block-zero EXL3 weights, then compared the normal streaming path with two pre-expanded matrices. Both used iEXL3's Metal 4 dense path, FP32 biases and the existing GELU kernel. The expanded and streamed results agreed byte for byte on the reference call. Keeping just those two FP16 matrices would cost 19.125 MiB. Streaming also uses smaller bands and more synchronizations, so the gap includes more than weight loading.

The test covers a feed-forward sublayer on 256 deterministic synthetic rows of width 1,152. Of 4,352 intermediate channels, 4,304 carry values. The Core ML graph uses two 1×1 convolutions, tanh-approximate GELU and layout transforms. It removes the zero padding and uses FP16 biases and I/O. Apple’s converter serialized this graph on the Mac without loading the model for prediction. All predictions and timings used the 256 GB Duo. [MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan) reported a preferred device for each of five operations. A plan describes placement preferences, with no hardware execution trace. Core ML can use the CPU with [CPU and Neural Engine](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine).

| Path | Median prediction, ms | Median including conversion, ms | Load, ms | Relative L2 error vs Metal |
|---|---:|---:|---:|---:|
| Streamed Metal | 3.00 | 3.00 | — | Reference |
| Resident Metal | 1.69 | 1.69 | — | 0 |
| CPU and Neural Engine | 0.66 | 0.85 | 458 | 0.163% |
| CPU and GPU | 1.96 | 2.13 | 52 | 0.021% |
| CPU only | 1.63 | 1.80 | 25 | 1.574% |
| All devices | 0.56 | 0.72 | 274 | 0.163% |

The medians use 24 hot calls per path. Metal alternated the order after one warm-up per path. Core ML ran in table order after three warm-ups for each configuration, with a single 33 ms compile. The last two columns separate load cost from output error. Both ANE-eligible configurations preferred the ANE throughout, and only 6 of 294,912 outputs matched the Metal reference bitwise. Treat this as a feasibility result. A full image encoder also needs attention, preprocessing, positional handling, vision-token projection and the handoff to the language model. The probe says nothing about text prefill speed or image understanding.

## December 19 controls

At commit `526a532`, the three-round chat control reached 29.16 tokens/s serial and 45.23 with prediction, using a 5,120 MiB expert cache. The prompt control reached 271.77 tokens/s across the same 627- and 3,652-token inputs at 1,536 MiB. Both use the same signed Release executable on the connected 256 GB Duo with iOS 27.2.1, the original EXL3 transfer, 4-bit dense weights, NG8, 4,096 context and 1,024 batch. These are medians of aggregate round rates, with model opening excluded. The app opened an engine per trial using previously prepared weights. All 30 rows passed the standalone verifier with nominal start and end states, Low Power Mode off and a 15-second rest setting. The two suites used three and two foreground windows, respectively.

### Repeatability and run order

A repeatability check reverified 150 existing phone trials in ten exports. It compares repetitions of the same configuration, prompt and mode within one build. The generated tokens, pass counts, selected capacity and reported read counts repeated. Times varied.

| December 19 control | Median gap for one prompt | Largest gap for a round |
|---|---:|---:|
| Serial generation, 5,120 MiB | 3.85% | 4.10% |
| Predicted generation, 5,120 MiB | 3.46% | 1.55% |
| Open through end of predicted reply | 2.12% | 2.57% |
| Prompt processing, 1,536 MiB | 6.36% | 5.98% |

Each gap is the absolute time difference divided by the average of the two measurements. A round sums the time for four chat prompts or two prefill prompts. The three pairs from three rounds reuse observations. They describe the spread seen here. They cannot establish a fixed threshold for detecting a gain.

For the repeated prefill comparison, wider panels plus tail folding reduced total prompt time by 13.36% across all six pairs. They won all six. Time fell by 12.17% with the original first and 14.23% with the candidate first. The short and long prompts saved 3.61% and 16.79%, respectively. The 15.3% throughput figure below uses median round rates.

In the early weight residency screen, all four paired replies finished sooner. Total measured time fell by 11.00% with the original first and 10.85% with the candidate first. Generation alone improved by 2.61% overall. The stronger evidence concerns startup. There were only two prompts in this screen.

## Router placement and early reads

Router measurements use the actual inputs, FP16 gate matrices and Metal routing results from layers 4, 20 and 36. Each Core ML probe uses a 1 × 1 convolution and two transposes. [MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n) reports preferred hardware. A compute plan alone cannot confirm execution on that device.

| Input rows | Compiled rows | Requested compute units | Preferred | Median warm call with copies | Same-input top-eight overlap |
|---|---:|---|---|---:|---:|
| 4, layer 20 only | 4 | CPU and Neural Engine | CPU | 32 µs | 31 / 32 |
| 52 | 64 | CPU and Neural Engine | CPU | 46 µs | 1,172 / 1,248 |
| 627 | 640 | CPU and Neural Engine | ANE | 449 µs | 14,982 / 15,048 |
| 627 | 640 | CPU and GPU | GPU | 867 µs | 14,981 / 15,048 |

Timings include conversion from FP32, padding, a synchronous prediction and conversion back to FP32. They exclude loading, compilation and selecting experts. Each layer uses the median of 11 predictions after warmup. The table reports the median across layers. The original Metal path also ran 32 repeated device-resident projections per command buffer to check the exact scores and selection IDs. Those GPU timestamp spans omit host work.

The approximate scores can change which experts execute even at the same layer. Using the **previous** layer input to start reads early gave only 8,915 / 15,048 matching row selections on the long input. Aggregating over rows gave a more useful signal. At a fixed budget of 144 guesses per layer it identified 425 needed experts across the three layers, versus 401 with the static order. At 13 guesses per layer on the short input it identified 39 versus 21. These offline budgets isolate predictor quality. The real pager also limits reads by available slots, existing residents, upload completion and prompt length. Only the original Metal top eight can decide which experts run.

### Read-ahead during real prompts

The December 19 experiments ran the full 627-token prompt at 1,536 MiB. The table shows one nominal sample per cell in the same signed executable. Each sample opened a fresh iEXL3 engine. All arms matched the original final logits byte for byte. Preparation of a forecast model counts against the prompt if it occurs during that prompt.

| Forecast | Original schedule, seconds | Useful / issued | 32 reads per layer, seconds | Useful / issued |
|---|---:|---:|---:|---:|
| Static order | 4.182 | 790 / 847 | 3.785 | 1,178 / 1,280 |
| Accelerate on CPU | 4.233 | 815 / 847 | 3.653 | 1,269 / 1,280 |
| Core ML with CPU and ANE allowed | 6.016 | 815 / 847 | 4.575 | 1,268 / 1,280 |
| GPU router | 3.978 | 817 / 848 | 3.725 | 1,269 / 1,280 |
| GPU mixer and router | 3.930 | 849 / 864 | 3.620 | 1,276 / 1,280 |

The original allocator stops when the next victim may still be in use. The right-hand schedule searches for other eligible slots, ranks up to eight victims together and uses 12 persistent readers within each wave. It changes three things together. Its interleaved original control took 4.107 seconds. The two sets used different rest settings. The data support testing the new schedule independently of the predictor.

Each forecast for layers 1 through 39 was ready in time. Running Core ML again with the same compiled models on the original schedule took 3.932 seconds, including 815 useful reads. The first call spent about 1.98 seconds on model preparation. GPU forecasting uses weights already available in the engine. We removed all temporary exported weights, converted models and uploaded experiment directories.

### Asynchronous Metal I/O

The streamed I/O experiment gave [Metal I/O](https://developer.apple.com/documentation/metal/resource-loading) its own concurrent queue. Each group of loads signals a shared event that the consuming GPU commands wait for. Before a slot can be overwritten, the next writer must wait for its prior readers and writers. This avoids blocking the CPU after each wave.

| Reader | 627 tokens | 3,652 tokens | Combined tokens/s |
|---|---:|---:|---:|
| Original parallel reads | 3.685 s | 11.037 s | 290.64 |
| Concurrent Metal I/O | 4.163 s | 11.496 s | 273.27 |
| 12 readers per wave | 3.564 s | 11.703 s | 280.27 |

These are single interleaved rounds. Metal handled all 18.70 GB of logical reads across 857 commands and matched both final logit hashes. CPU read-wait time fell from 5.93 to 0.14 seconds, while the combined wall time grew by 0.94 seconds. Device-side waits can disappear from a CPU timer without reducing elapsed time.

## Dense projections on the GPU

The wide-tile comparison used one signed Release build, the same checkpoint and a 1,536 MiB expert cache. The GPU computes four neighboring 32 × 32 matrix products together. This reuses each activation and weight tile twice. The reduction over the input width still proceeds in 32-element steps in the original order.

| Round | 627 tokens, original / wide | 3,652 tokens, original / wide | Combined tokens/s, original / wide |
|---|---:|---:|---:|
| 1 | 3.946 / 3.830 s | 11.221 / 9.954 s | 282.12 / 310.44 |
| 2 | 3.983 / 3.850 s | 11.260 / 9.977 s | 280.71 / 309.46 |
| 3 | 4.391 / 5.239 s | 11.434 / 9.984 s | 270.39 / 281.09 |

The median combined rate improved **10.2%**. Each round uses 4,279 prompt tokens divided by the sum of its two prefill times. All 12 trials started and ended at nominal temperature. The two foreground windows were separated by a pause after trial five. The app alternated which variant ran first. All output and final-logit hashes matched, and logical expert read bytes and miss counts were unchanged.

The improvement was consistent on the long prompt. The short prompt had a slow third round. Its wide variant spent 1.666 seconds on the GPU versus 1.843 for control. Its reported read wait was only 0.023 seconds higher. Those counters overlap and do not account for the 0.847-second wall-time loss. A prefill result cannot be added to a decode rate or presented as a time to first visible text.

A separate projection probe rotated the kernels on real inputs from the short prompt. The four-product implementation matched all 11 reference shapes byte for byte and won all 11. Counting each shape once, median dispatch times summed to 13.05 ms versus 21.38 ms. The probe changes queue overlap and does not weight shapes by their frequency. Switching an existing SIMD projection to a TensorOps projection also changed some output bits. This limits the optimization to projections already using TensorOps.

The follow-up swept 13 ways to combine 32 × 32 results in the same probe. Two banks of 8 KiB can alternate between successive K slices. While some threads are finishing a slice, others can write the next one without overwriting the first. The barrier before each multiply makes the new inputs visible to all four SIMD groups and allows the older bank to be reused. There is one barrier per slice instead of two. Each output still sees 32-wide products in the same order.

| Output tile and storage | 11 shapes at 627 rows | 22 shapes at 1,024 and 580 rows |
|---|---:|---:|
| Original 32 × 32 | 21.14 ms | 54.41 ms |
| First wide 64 × 64 | 12.93 ms | 33.60 ms |
| 64 × 64, one bank | 12.74 ms | 33.16 ms |
| 64 × 128, one bank | 12.94 ms | 32.98 ms |
| 64 × 64, two banks | 11.54 ms | 29.77 ms |
| 64 × 64, two banks, K = 64 | 27.69 ms | 71.71 ms |

The 64 × 64 double-buffered version at K = 32 won 30 of 33 shapes. All 429 output comparisons matched the reference bytes. These sums weight each distinct shape once using the median of three rotated passes. The end-to-end trials use the actual number of launches at each shape.

## Routed EXL3 groups

The first routed probe sampled 14 actual tiles from each prompt. Eight experimental paths matched the original output on all 224 comparisons. A version that constructed matrix fragments in registers and folded leftover rows into the preceding group won 19 of the 28 tiles. The [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) leaves the mapping of elements to SIMD lanes unspecified. Relying on that mapping would make the model sensitive to GPU and compiler changes.

The second probe kept the original matrix loads. A SIMD group decodes a weight tile once for a matrix product of 8, 16 or 32 rows and also uses it for up to seven remaining rows of that expert. The extra rows keep the original scalar dot products and addition order. Where a tile boundary would separate the rows, they stay separate. Four independent SIMD groups can issue these products for four adjacent output tiles in one threadgroup.

| Sum of median tile times | 627-token activations | 1,024-row activations |
|---|---:|---:|
| Original | 43.35 ms | 42.00 ms |
| Only vectorize small groups | 40.04 ms | 40.39 ms |
| Fold and vectorize small groups | 38.88 ms | 38.90 ms |
| Also alternate weight buffers | 39.18 ms | 39.28 ms |
| Alternate and preload | 38.49 ms | 38.99 ms |
| Alternate with four groups | 38.85 ms | 38.44 ms |
| Unspecified layout with folding | 37.35 ms | 37.82 ms |

Each selected tile counts once. The measurement includes input preparation, the two expert products, activation and the final transform. It changes GPU overlap, so the whole-prompt screen disabled probe timing and used a separate fresh session for every arm.

| One round at 1,536 MiB | 627 tokens | 3,652 tokens | Combined tokens/s |
|---|---:|---:|---:|
| Original | 3.956 s | 11.337 s | 279.79 |
| Dense panels | 3.782 s | 10.033 s | 309.74 |
| Dense panels plus folding with four groups | 3.777 s | 9.561 s | 320.83 |

The final arm skipped 4,851 short groups on the first prompt and 19,586 on the second. All six final-logit hashes, generated tokens and cache read counts matched the corresponding reference. One round cannot resolve the six-millisecond difference on the short prompt. The 3,652-token prompt saved 472 ms over dense panels alone.

### Repeated whole-prompt comparison

The confirmation run paired two changes. Dense projections keep two alternating weight tiles in threadgroup memory. Routed EXL3 projections reuse each decoded matrix tile for up to seven leftover rows of the same expert, with four independent SIMD groups per workgroup. Those leftover rows retain their existing scalar dot products. The input and result buffers stay in the original order.

| Round | 627 tokens, original / combined | 3,652 tokens, original / combined | 4,279 prompt tokens/s, original / combined |
|---|---:|---:|---:|
| 1 | 3.988 / 3.760 s | 11.282 / 9.356 s | 280.23 / 326.25 |
| 2 | 3.943 / 3.925 s | 11.277 / 9.350 s | 281.15 / 322.35 |
| 3 | 3.942 / 3.760 s | 11.261 / 9.436 s | 281.47 / 324.26 |

The median combined rate rose **15.3%** from 281.15 to 324.26 prompt tokens/s. Each rate divides 4,279 by the total prompt seconds for that round, excluding load and reply time. Median wall time fell by 0.18 s on the short prompt and 1.92 s on the long one. Median summed GPU time fell from 12.56 to 9.82 s. The corresponding read waits stayed near 6.7 s and can overlap GPU execution.

One signed Release binary ran all 12 trials with a 1,536 MiB expert cache, rotating order and 30 s rests. The second foreground window continued after trial ten. All trials started and ended at nominal thermal state with no cache reductions. Input, first token, final prefill logits digest, cache hits, misses, forecast counts and bytes requested matched the original for each prompt. The model still requests 18.70 GB per pair. These trials measure the joint effect. The separate screen above uses an earlier dense kernel.

A separate release check used the integrated iEXL3Core and iEXL3Kit sources and the static 35B shaders compiled by the iPhone app. The on-device self-test compares the two dense panels and all combinations of routed group size and scalar tail, including unmodified storage after the last row. Both prompt hashes and the expert read counts matched the reference. The short run discarded an attempt that reached fair thermal state and reran after cooling. The long prompt took 9.483 s in this check. Use the paired rounds above for speed comparisons.

A follow-up probe tried wider matrix groups and preloading the next packed weight tile. All eight choices matched at all 28 real tiles. Adding 24 and 48 rows plus preloading took 36.45 ms on the 14 short-prompt tiles and 37.25 ms on the 14 long-prompt tiles. Four groups without those changes took 37.55 and 39.42 ms. The two sets of inputs have different lengths and routing distributions. Each sum weights each selected tile once.

### Larger and more uniform expert groups

The shape comparison tested 12 tiles from the 627-token prompt and 14 from the 3,652-token prompt. All eight alternatives matched every output word. Each entry below compares the sum of each shape’s median GPU time with the same sum for the combined kernel. A positive value means the variant took longer. The tiles are samples and their sum is not a full prefill time.

| Assignment | Short prompt | Long prompt |
|---|---:|---:|
| Sort group records by shape, same projection | +0.66% | +0.53% |
| Separate one to seven rows | +0.74% | +0.50% |
| Separate matrix groups without scalar tails | +2.28% | +2.63% |
| Specialize groups of exactly 32 | +4.65% | +5.36% |
| Scalar, exact matrix and mixed | +3.29% | +4.48% |
| As scalarmatrix, separately specialize 8, 16 and 32 | +3.66% | +4.29% |
| Seven functions split by width and tail | +5.42% | +5.78% |
| Seven functions with packed weights loaded a step ahead | +3.40% | +3.61% |

A separate comparison let one group handle more tokens for the same expert, retaining up to seven tail rows. The control already folds tails into 8, 16 and 32 rows. Preloading reads the packed weights for the next projection tile while calculating the current one. All four use the same wide TensorOps panels for dense weights. Each row here is one 3,652-token prompt in execution order.

| Group widths | Groups using added widths | Prompt s | GPU s |
|---|---:|---:|---:|
| Current | 0 | 9.587 | 8.324 |
| Add 24 and 48 with preload | 6,901 | 9.290 | 8.256 |
| Add 24 and 48 | 6,901 | 9.369 | 8.345 |
| All multiples of eight through 64 with preload | 16,674 | 9.251 | 8.222 |

The fastest single result ran last. A further comparison paired the current and widest paths with each going first equally often for each input. Times below are means of the paired trials. All runs used the physical Duo, a 1,536 MiB expert cache, nominal temperature and 30 seconds between trials. First-token logits, token IDs, cache hits and misses, logical bytes and forecasts agreed.

| Input | Pairs | Current prompt s | Wider prompt s | Change | GPU time change | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| 627 tokens | 4 | 3.839 | 3.750 | -2.33% | -2.19% | 3 |
| 3,652 tokens | 4 | 9.438 | 9.305 | -1.41% | -2.96% | 4 |
| All | 8 | 6.639 | 6.528 | -1.67% | -2.85% | 7 |

Two binaries contributed equally. The second also contained the tile probe, disabled for all timed pairs. Each comparison kept the build, inputs and cache budget fixed.

| Paired run | Wall change | GPU change | First token including open | Wider opened first | Wider opened second |
|---|---:|---:|---:|---:|---:|
| Initial | -2.32% | -3.10% | -2.16% | -1.99% | -2.65% |
| Repeat | -1.02% | -2.60% | -0.95% | -1.37% | -0.68% |
| All | -1.67% | -2.85% | -1.56% | -1.68% | -1.67% |

The wider version reduced GPU time in all eight pairs. The four long prompts finished earlier. Two short pairs differed by less than one millisecond, one in each direction. The initial short pair accounts for nearly all the short-prompt wall improvement. The more reliable finding is the 1.41% lower mean time for the long input.

Replaying individual expert tiles separated the effects of adding widths and preloading packed weights. All six versions received the same inputs, cache slots and task order. Each went first once in six timed rotations. The table sums the median GPU times over the sampled shapes, without weighting by frequency. These times exclude the rest of the model.

| Widths | Short prompt | Long prompt | Faster tiles | Exact tiles |
|---|---:|---:|---:|---:|
| Current widths | 26.360 ms | 35.505 ms | – | 28/28 |
| Add 24 and 48 | -1.44% | -3.53% | 16 | 28/28 |
| Add 24 and 48 with preload | -3.00% | -4.87% | 25 | 28/28 |
| Through 64 with preload | -3.52% | -5.54% | 21 | 28/28 |
| Current with preload | -1.51% | -1.47% | 27 | 28/28 |
| Through 64 | -2.11% | -4.48% | 13 | 28/28 |

The widest groups with preloading saved the most GPU time on both sets. Preloading alone helped the most individual tiles. The larger gains on more expensive tiles explain the difference.

#### Native wider groups

The first native implementation passed a kernel self-test and reproduced both full prompt logit hashes. Predicted and serial replies returned the same 128 tokens. An older shader library still produced the right result without the optional folded kernels. The short diagnostic prompt ran more slowly and spent roughly 0.32 s longer waiting for reads. We kept diagnostics outside the timed comparison.

Inlining the shared unpack function restored the original compiler output for all 366 unrelated shader entry points checked across static and dynamic builds. The final paired test used a single signed executable. One library contained the previous 8, 16 and 32-row kernels. The other added groups through 64 with early weight loads. A separate self-test ran first.

Each input used a 1,536 MiB expert cache on the 256 GB Duo. Within each pair, the logit hash, output token, expert misses and requested bytes matched. Times are arithmetic means. Percentages compare sums within each row. Negative changes mean less time. GPU and read intervals can overlap.

| Tokens | Pairs | New first | Original s | New s | Prompt | With open | GPU | Read wait | Prompt wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 627 | 2 | 1 | 3.744 | 3.750 | +0.17% | +0.18% | -1.40% | +0.01% | 1 |
| 3,652 | 2 | 1 | 9.414 | 9.235 | -1.91% | -1.87% | -2.86% | -0.08% | 2 |
| All | 4 | 2 | 6.579 | 6.493 | -1.32% | -1.27% | -2.64% | -0.04% | 3 |

The new library saved 1.91% on the long prompt in both orders combined, with lower GPU time in both pairs. At 627 tokens the difference was 6 ms in favor of the original despite lower GPU time. We kept the wider groups for eligible prompts because the earlier eight pairs and these four pairs all showed lower mean GPU and overall prompt times. The short-prompt effect varied between builds.

## Dense operations during replies

The dense probe captured 54 input shapes in a code reply. It compared each candidate with the original on the same captured bytes. Each timed rotation changed which implementation ran first. Warm dispatches used the same allocations. Cycled dispatches used copies of the input and weights to reduce cache reuse. The copies cannot force a cold device cache. These are unweighted sums of six-round median GPU times over the observed shapes of each family. A negative change means the measured GPU time decreased.

| Change | Matching shapes | Warm time change | Cycled time change |
|---|---:|---:|---:|
| Shared gate and up projection share input loads, run the scalar gate first | 4 / 4 | −22.9% | −18.3% |
| Pair rows of the mixer input | 8 / 8 | −14.5% | −8.0% |
| Batch four attention projection columns | 4 / 4 | −10.4% | −6.8% |
| Batch four recurrent projection columns | 4 / 4 | −3.7% | −2.1% |
| Batch four resident projection columns | 18 / 18 | −2.6% | −1.9% |
| Unroll the paired FP16 projections | 12 / 12 | −2.0% | −1.4% |
| Restructure the mixer output, three alternatives | 0 / 12 | Rejected | Rejected |

All three output mixer variants changed the same number of output words for each batch width. The largest count was 2,790 out of 8,192 at four rows. A full decode speed comparison must exclude these paths, disable the probe and rotate complete replies. A shape with a fast kernel may account for very little time in a reply.

The two-prompt repeat covers code and writing at 4,096 context. It retained the original code captures and added 54 from writing. All 24 mismatches among 360 comparisons came from the three mixer output variants. With both prompts, sharing the gate and up input reduced warm and cycled times by 22.9% and 18.6%. Pairing mixer inputs reduced them by 14.7% and 9.9%. Four resident columns with variant 3 increased cycled time by 3.3%, so the reply test uses unrolled variant 4. A separate 2,048-context probe prepared different weights and is excluded from all timing comparisons.

The mixer follow-up preserved the original dot reduction and isolated changes to the stream accumulation. Eight variants matched at every width. Interleaving two adjacent columns with 64 threads saved 2.4% warm and 1.1% cycled. Explicitly fusing the multiply and add changed all four results. Three earlier failures reproduced.

The probe-free reply screen used a 5,120 MiB cache, 15 s rests and one 128-token reply per prompt and variant. Each arm generated 254 tokens after the two initial tokens. All matched on token IDs, accepted and verified widths, 144 target passes, 11,586 misses, 3,388 forecasts and 12.773 GB requested including prompt reads. Each short prompt was below the dense TensorOps threshold. The folded expert path was active. iEXL3Lab waited for nominal temperature before the final writing control.

| Reply configuration | Code, tok/s | Writing, tok/s | Combined, tok/s |
|---|---:|---:|---:|
| Original decode | 44.07 | 36.57 | 39.97 |
| Shared input reuse | 45.06 | 36.24 | 40.17 |
| Add mixer inputs and attention | 38.72 | 36.10 | 37.36 |
| Add recurrence, resident and FP16 projections | 42.98 | 36.08 | 39.23 |

Combined speed divides all generated tokens after the first by total decode time. The 0.5% increase from shared input reuse was smaller than the variation between prompts. These two prompts do not substitute for the four-prompt suite. Keep the existing default.

### Native vocabulary projection

The native 4-bit EXL3 head probe used prefixes of the first real four-row validation input for code and writing. Each of eight alternatives matched every projected output word across 56 launches before the final output rotation. Each 4-bit state decode matched across all 65,536 inputs. For code, two adjacent tiles shared activations and reduced four-row projection from 4.091 to 3.598 ms, but took 2.912 ms at one row versus 2.649 ms for control. Writing showed the same split. The second kernel experiment kept the original direct loads but reused the activation across four adjacent 16-column tiles. This cut four-row time from 4.211 to 3.384 ms on code and 4.183 to 3.354 ms on writing. All checks matched.

The whole-reply check used control first on code and last on writing. The four-tile path lost both, reaching 39.09 versus 39.89 combined tokens/s. The four runs had identical cache activity between matched arms, no thermal retry and 268 seconds of initial cooling. Wall time includes work that the isolated projection probe omits. Keep the existing head.

The greedy selector checks compared two CPU reductions and two CPU/GPU splits against the original sampler on every real target output. All 512 token decisions and RNG states matched. Each path avoided copying 38.74 MB of committed logits. In the regular whole-reply control the reference selector took just 29.18 µs and the copies took 6.34 µs per sample. Even eliminating both costs saves about 9 ms across two replies that spent 6.37 seconds decoding.

#### Reading four vocabulary tiles together

The third projection comparison tested four- and eight-tile variants on code and writing inputs. The fastest overall, four tiles per SIMD group with no loop unrolling, saved 7.92%, 11.88%, 18.61% and 19.57% of isolated projection time at one through four rows. All 56 output checks passed for this variant.

In the complete replies, each comparison used one Release build, the same prompt and identical token, prediction, expert read and cache counts. Each input produced 128 tokens. The narrower and wider caches have different read workloads. Compare the two projections within each row.

| Cache | Control first on | Control tok/s | Four tiles tok/s | Faster decode | Faster request | Total time saved |
|---|---|---:|---:|---:|---:|---:|
| 4,096 MiB | code, list | 42.17 | 42.31 | 2 / 4 | 3 / 4 | 0.41% |
| 5,120 MiB | writing, proof | 45.50 | 45.53 | 3 / 4 | 3 / 4 | 0.20% |

Keep the original output projection. Both full-request differences are smaller than the variation between matched trials. The four-tile alternative would add another shader path without a reliable benefit.

### iEXL3Lab recovery check

A separate single-trial test injected a stale-stamp error after the first measurement. iEXL3Lab discarded it, rechecked the unchanged transfer, warmed the profile, and completed a second attempt in the same window. The only exported row retained sequence zero and had `transferRetried` set. Its 128 IDs matched serial generation. Unchanged stamps allowed the verifier to reuse earlier hashes. The injection left every model file untouched. Recovery tests contribute no performance observations.

For 33 short reply observations, the median time between starts in a window was 21.5 s with 15 s rests and 38 s with 30 s rests. The former had two cooling stops totaling 558 s within 14 intervals. The latter had none within 13 intervals. Before the first saved trial in each window, accumulated cooling was 268 and 583 s, respectively. These are separate workloads with different starting conditions. They illustrate why both the window history and the per-reply timing matter.

## Draft decisions and target verification

The Duo draft capture used four 128-token replies with a 5,120 MiB cache. The first token comes from prefill. At the 126 subsequent positions eligible to propose a token, the diagnostic recorded up to three linked guesses and then advanced by a single target token. The first two candidates, confidence, and actual target token at each step let us replay different stopping decisions. All 512 emitted sample IDs matched the independent target controls. The extra draft calls make this capture unsuitable for timing a reply.

| Prompt | First guess correct out of 126 | Alternative correct when first missed | Second guess correct after a correct first | Third guess correct after two correct | Target passes in control | Minimum with future knowledge |
|---|---:|---:|---:|---:|---:|---:|
| Code | 104 | 13 | 77 / 103 | 51 / 77 | 56 | 45 |
| Writing | 75 | 16 | 33 / 75 | 16 / 33 | 88 | 66 |
| List | 126 | 0 | 125 / 125 | 121 / 124 | 32 | 32 |
| Proof | 112 | 10 | 101 / 111 | 87 / 100 | 43 | 39 |

The denominator falls at the end of each reply because the remaining budget can be smaller than a full chain. The lower bound chooses the longest useful block with knowledge of future outcomes, allowing widths one to four and the same linear drafts. The regular policy reproduced all four control pass counts, all widths, all filtered and accepted counts, and the total of 441 proposals. Always proposing the maximum length would reduce target passes from 219 to 187 and raise extra target rows from 318 to 550.

The policy replay also evaluates a branch that checks the runner-up alongside the first guess. At a 0.22 gate it recovered 13 alternatives in 25 forks. This estimate excludes the extra state repair cost of a branch. Training thresholds on three prompts and holding the fourth out reduced the estimated linear cost by 0.13% to 5.09%, depending on the assumed per-row, pass, draft and rollback costs.

A second capture ranked 64 vocabulary pages globally instead of retaining the usual 328 pages by prefix and bucket. Each page contains 128 rows of the original EXL3 head. The shorter list changed one of 504 first guesses and three of 1,500 proposals across all depths. Confidence and the runner-up changed more often. First-guess hits and replayed control pass counts stayed the same on each prompt. The draft screen can affect the work the target must do. It never replaces target sampling.

The on-device selection check compared the global 64-page selection to CPU sorting on 480 proposals. Three reductions that each combined projection, the output transform and candidate selection preserved both scores and IDs for the best two choices in each of 23,040 pages. The comparison work disqualifies these timings for throughput estimates.

The first shortlist comparison used one 128-token code and one writing reply per variant. Each total uses both prompts. The full vocabulary projection for the target was unchanged. Each saved reply matched its serial control.

| Pages rescored per draft | Target passes | Draft proposals | Accepted | Mean time per proposal | Decode |
|---|---:|---:|---:|---:|---:|
| 328, current | 144 | 238 | 110 | 4.159 ms | 36.29 tok/s |
| 64 | 144 | 238 | 110 | 2.767 ms | 39.52 tok/s |
| 32 | 144 | 235 | 110 | 2.587 ms | 39.52 tok/s |
| 16 | 142 | 234 | 112 | 2.752 ms | 41.14 tok/s |

This screen includes the first proposal and its driver costs. With 16 pages, drafting saved 0.346 s and other decode work saved 0.480 s across both replies. The latter includes two fewer target passes, a different expert read pattern and run-to-run variation. This limits what the screen can attribute to page count alone.

Four more diagnostic writing replies covered 508 proposals across a regional selection of one or two winners per group, a fixed prefix, and eight globally selected pages. All 15,280 page choices and pairs of rescored candidates passed both checks. The separate timing run requested early weight residency for all five variants on the writing prompt. The 32-page versions each made 115 proposals, with the same 88 target passes, 39 accepted tokens and 5,475 expert misses. The original 328-page screen took 3.562 ms per proposal, the separate 32-page calculation 2.155 ms, and the fused one-, two- and four-tile calculations 1.983, 1.975 and 2.315 ms. A 294-second cooling break separated the one- and two-tile runs. Their small difference is inconclusive.

### How many vocabulary pages does a draft need?

A full vocabulary diagnostic used every eligible prefix of four greedy replies. The phone scored all 248,320 draft tokens and saved the two highest scores per page of 128. We replayed the smaller shortlists using the same page estimates. A hit means that the first suggestion matches the next actual target token. The top-two count asks whether the target occurs in either of the first two guesses.

| Pages per draft | Same winner as full draft | Hits | Top-two hits | Wrong guesses at confidence ≥0.70 |
|---|---:|---:|---:|---:|
| All 1,940 | 504 | 417 | 457 | 27 |
| Original 328 | 504 | 417 | 456 | 27 |
| Best 64 | 502 | 416 | 456 | 27 |
| Best 32 | 498 | 417 | 455 | 26 |
| Best 16 | 492 | 416 | 454 | 26 |
| Best 8 | 486 | 414 | 449 | 34 |
| Best 1 | 414 | 387 | 394 | 107 |

Selecting 32 pages reduces the full-weight part of each proposal from 41,984 to 4,096 rows. Six suggestions changed. Two earlier hits became misses and two misses became hits in the writing reply. The draft still uses a full approximate search. Every proposal has to pass full target verification. The diagnostic makes no end-to-end speed measurement.

### Reducing the number of draft pages scored

Picking 32 pages still requires scoring 1,940 pages of binary signs for every proposal. A replay of the captured scores compared 74 choices on the same 504 first guesses. The projection of the selected pages always used the original EXL3 head. The reference made 417 correct guesses.

| Pages scored before projecting | Share of sign pages scored | Same first guess | Correct |
|---|---:|---:|---:|
| All 1,940 | 100% | 504 | 417 |
| Direct projection of the first 12 and 12 recent distinct pages | 0% | 384 | 332 |
| First 512 after 30 of 32 inputs fall there | 44.5% | 503 | 416 |
| Same condition, also include 32 recent distinct pages | 44.5% | 504 | 417 |
| Double from 128 until the last 32 inputs fit | 48.2% | 501 | 415 |

The conditional schemes search the full range during the first 31 inputs. The 512-page scheme with recent pages would issue roughly 28 MB of logical sign reads per first proposal on these four prompts, against 63.6 MB for complete scoring. A reduced search can miss a good draft or change confidence. The target still samples over the full vocabulary.

Results depend on the response. Of 128 generated IDs per prompt, 128 for the list and 25 for Arabic fell in the first 512 pages. Across the eleven independent replies, the conditional scheme excluded the next target's page at 14 of 1,386 candidate positions. It kept the full range at every position in Chinese, Japanese, Russian and Arabic. These counts use only previous IDs to choose the range and do not determine the rank or speed of future guesses. Full scoring remains the reference until a separate phone comparison.

### Core ML as a draft page scorer

The caption tests changed the visual representation seen by the target. A page scorer has a narrower role. It can suggest where to look for draft tokens. The original EXL3 head still scores the chosen pages, and the full target checks every accepted token. A poor suggestion adds work or lowers acceptance.

[Apple’s lookup-table format](https://apple.github.io/coremltools/docs-guides/source/opt-palettization-overview.html) can represent both signs of a row scale. The compiler checks used synthetic inputs and weights. Storing one index bit per weight plus palettes for 248,320 rows used 64,565,312 bytes, against 1,017,118,720 bytes as FP16. All 508,559,360 original sign bits survived compilation. Computing four mean vectors per page instead used 31,786,048 bytes and drops the individual row scores.

Storage size does not establish neural engine placement, runtime memory, or speed. The critical comparison includes the time to make the activation available after the preceding Metal dispatch, copy inputs and outputs, and rank the pages. A separate serial replay can measure changes to the first two guesses at each position. The whole reply still needs a timed control.

### First-pass costs

A six-reply trace on code and writing measured the draft and the following target separately. The table excludes the first target pass in each reply. A draft cost a median 2.04 ms per proposal. The wider blocks occur more often on easier continuations, so the timings also depend on which rows were selected.

| Target rows | Passes | Median target time |
|---:|---:|---:|
| 1 | 87 | 30.36 ms |
| 2 | 196 | 36.72 ms |
| 3 | 42 | 44.70 ms |
| 4 | 68 | 52.52 ms |

The two startup profiles used one 128-token code reply per model open. The opening proposals took 265 and 122 ms. The GPU executed them in 5.45 and 5.35 ms. Function lookup and pipeline creation cost 3.35 and 1.90 ms. Metal reported driver intervals of 255 and 114 ms, covering most of the delay. The process recorded 17,965 and 21 page-ins around the respective proposal. These intervals can overlap. A comparison that includes only the time after the first token can favor a variant that moved work into loading or prefill.

An independent replay used these per-width costs. All 40 combinations of five policies, four prompts and two recorded vocabulary screens reproduced their pass and proposal counts from the original replay. For each prompt, monotone fits to the other three estimated the chances of accepting one, two or three successive candidates. The best of 27 such rules came within 0.1% of the fixed thresholds on the 328-page trace and cost about 0.4% more on the 64-page trace. This calculation omits the opening pass and any change to I/O. It gives little reason to add the calibration tables.

### Preparing weights before first use

The driver delay suggested making the existing EXL3 buffers available to the GPU earlier. A [Metal residency request](https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency%28%29) can begin after committing the allocations in a set. Metal may defer work under contention. Ending the request [lets Metal reclaim the resources](https://developer.apple.com/documentation/metal/mtlresidencyset/endresidency%28%29). The original buffer bindings and normal synchronization are still necessary.

The pipeline creation intervals include 91 or 92 first lookups and creations in each of ten opens and prefills. Their median sum was 8.13 ms, or 0.28% of the corresponding duration. Nine sums were below 10 ms. The outlier was 64.65 ms when another Metal queue touched weight pages. Even eliminating the entire measured cost would leave most startup time unchanged. Keep per-engine caching for now. This check covers prepared sessions and cannot predict cold compilation after an OS or shader change.

Two additional instrumented code runs used four fresh opens each with a 5,120 MiB cache. The first run compared draft-only preparation at layer 30 of 40. An explicit request on a worker cut the opening proposal from 224 to 6.1 ms. Attaching the set to the queue as well took 7.2 ms. A second queue reading each 16 KiB page took 6.2 ms but required an extra shader.

The second run covered 1,383 MiB of main projection buffers and 294 MiB of draft weights. The main request started during open, after the projections were loaded. The draft request started at layer 30 of prefill. The times below include instrumentation. Each row represents one 128-token reply with identical target samples and 6,090 expert misses.

| Sets requested | Open | Prompt | First proposal | First verification |
|---|---:|---:|---:|---:|
| None | 490 ms | 2,420 ms | 263.4 ms | 189.0 ms |
| Main | 607 ms | 1,879 ms | 109.4 ms | 70.7 ms |
| Main and draft | 620 ms | 1,880 ms | 6.8 ms | 68.0 ms |
| Both, also attached to the queue | 677 ms | 1,958 ms | 7.0 ms | 82.1 ms |

The run without profiling paired two code and two writing replies in alternating order. Times are the average of four 128-token replies per arm. Full time sums model opening, prefill and generation. It excludes closing the model. Decode rate is 508 post-prompt tokens divided by their aggregate generation time.

| Early requests | Open | Prompt | Through first token | Decode | Full time | Mean final footprint |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.769 s | 2.397 s | 3.166 s | 39.24 tok/s | 6.402 s | 5,504 MiB |
| Both | 0.687 s | 1.864 s | 2.551 s | 40.29 tok/s | 5.703 s | 5,513 MiB |

All four pairs finished earlier with preparation. Time through the first token fell by 19.4% and full time by 10.9%. Every saved reply matched the serial target tokens. Pass counts and expert read counts matched within pairs. All eight saved trials were nominal with no cache reductions. One additional attempt failed the post-trial transfer check because the tokenizer file stamp changed. The replacement passed after re-verification and warm-up in a second window. Excluding that entire pair leaves a mean saving of 0.642 s. This test reopens the model for each request. It cannot measure savings between replies on an already-open session.

A lifetime screen on code compared seven timings for the requests. Each path generated the same 128 tokens in 56 verification passes. The control took 6.106 s. Starting main residency at open and draft residency late in prefill took 5.428 s if both requests ended after the first short target block, and 5.443 s if they lasted until close. Starting both before evaluating the prompt led this screen at 5.352 s. A 264-second cooling break separated trials five and six. This single round gives no clear ranking between close variants.

With prediction disabled and a 1,536 MiB cache, starting the main request at the beginning of prefill added 74 ms on 627 tokens and 78 ms on 3,652 tokens. Combined prompt throughput declined from 325.96 to 322.31 tok/s. The request overlapped with the same expert reads and returned the same final logits. The first-proposal delay that dominated chat startup is absent here.

In a second screen the two requests ended before decoding. A worker using one set finished a writing reply in 6.018 s and two parallel sets took 6.126 s. With inline calls the times were 6.584 s and 6.275 s respectively. The 6.423 s control came last. The worker trials and inline trials ran in separate windows after a foreground interruption and a failed draft availability check. These numbers justify another test of the single set but give no reliable ranking.

Five cleanup checks used one combined set on a short text prompt and a 2,304 MiB cache. We cancelled at 10% and 85%, requested one real cache reduction, and separately simulated low memory and a missing Metal set. In each case the set was gone on return, reset left it unused, and the next evaluation matched all 248,320 logits with a fresh engine. Each fresh reply also matched all 128 target IDs. A prior 4,096 MiB diagnostic failed its cache requirement on immediate reopen, when only 3,182 MiB was allocated.

#### What changes when tools are enabled

The app starts session preparation when the user types. If the first input has at most 128 tokens, the engine can also request residency for the prepared weights at the start of that input. Counting just the question misses the system header in this decision.

The pinned 2.65 EXL3 tokenizer measured the following lengths using RillApp’s tool definitions, no custom system prompt and reasoning off. This check covers the template only. It uses public benchmark inputs and does not invoke any tools.

| Enabled tools | Header tokens | Code prompt | Writing prompt | Short corpus | Long corpus |
|---|---:|---:|---:|---:|---:|
| None | 11 | 52 | 51 | 627 | 3,652 |
| Calculator and time | 286 | 327 | 326 | 902 | 3,927 |
| Also document search | 420 | 461 | 460 | 1,036 | 4,061 |

With either tool set the header alone exceeds the threshold. For the twelve public prompts at each of the four effort levels and all three tool settings, removing the system header left the exact token sequence produced for a subsequent message. That makes the header a possible source of work while the user types. It does not establish that splitting a GPU batch there preserves the model’s logits.

### Rest between short experiments

The foreground interval audit covers 224 chat trials in 35 windows on this Duo. It includes trials with diagnostic instrumentation through the ten-prompt Release check. The date field is rounded to seconds. We compare successive timestamps only within the same window and separate any wait charged to the first trial.

| Scheduled rest | Intervals | Median interval | Mean interval | Extra cooling between trials |
|---|---:|---:|---:|---:|
| 15 s | 48 | 22 s | 47.48 s | 1,197 s across 4 intervals |
| 30 s | 141 | 37 s | 40.00 s | 329 s across 1 interval |

The shorter interval suited a few quick checks. Four long cooling periods outweighed the shorter rests on average. For a sustained sequence of 128-token trials, use 30 seconds as a starting point and keep the thermal guard. The two sets differ in workload and previous activity. This comparison describes time spent in the lab queue. It cannot establish the ideal interval, predict continuous generation speed or quantify battery use.

### Complete replies with the integrated predictor

The signed Release export covers 60 measured replies on the 256 GB Duo. Every request opened a fresh iEXL3Kit engine, loaded the tokenizer and reused prepared EXL3 weights. iEXL3Lab used 4-bit resident weights, the 5,120 MiB expert cache, a 4,096-token context and 1,024-token batches. The same 35B checkpoint generated each prompt's 128 tokens in both modes. All 3,840 predicted-mode output IDs matched the serial replies. The execution counters confirm that each prediction session requested early residency and used the compact selector on every proposal.

The unmodified iEXL3Lab exports contain [24 short-prompt trials](../Benchmarks/results/duo-a20-release-chat-5120.jsonl) and [36 multilingual trials](../Benchmarks/results/duo-a20-release-languages-5120.jsonl). To reproduce the primary numbers from the engine directory, run the following commands. The verifier checks the transfer manifest, build, window order, outputs, prediction counters and timing fields. Read `pooled_tokens_s` and `mean_total_s` under each mode in `summary`. The round median is available separately.

```sh
for suite in chat languages; do
    python3 -B Benchmarks/verify_turns.py "Benchmarks/results/duo-a20-release-$suite-5120.jsonl" --iexl3-only --manifest Benchmarks/results/duo-a20-transfer.json
done
```

The comparison here is prediction enabled versus serial in the same release. The [controlled tuning comparison](#checking-the-combined-decoder) and [reverse-order checks](#reversing-the-trial-order) measure the additional benefit over the earlier predictor.

| Suite | Mode | Requests | Pooled decode, tok/s | Mean first token | Median first text | Mean total |
|---|---|---:|---:|---:|---:|---:|
| Four short prompts | Serial | 12 | 29.32 | 2.964 s | 2.987 s | 7.294 s |
| Four short prompts | Prediction | 12 | 51.29 | 2.780 s | 2.786 s | 5.256 s |
| Six languages | Serial | 18 | 29.87 | 2.813 s | 2.791 s | 7.065 s |
| Six languages | Prediction | 18 | 38.25 | 2.657 s | 2.630 s | 5.978 s |

Pooled decode divides 127 post-prompt steps per reply by their total generation time. The first target token is sampled from prompt logits. First text ends when the decoder emits a nonempty string, before the app renders it. Total time runs through completion. These clocks include setup. They exclude app launch, weight preparation on first installation and any time spent between trials.

| Prompt | Serial tok/s | Predicted tok/s | Median paired change in first text | Total time change | Faster complete replies |
|---|---:|---:|---:|---:|---:|
| code | 28.77 | 49.81 | -0.339 s | -29.27% | 3/3 |
| list | 30.23 | 67.19 | -0.086 s | -33.70% | 3/3 |
| proof | 28.20 | 56.10 | -0.062 s | -31.82% | 3/3 |
| writing | 30.21 | 39.67 | -0.191 s | -16.48% | 3/3 |
| arabic | 31.29 | 38.86 | -0.166 s | -13.80% | 3/3 |
| chinese | 30.26 | 36.70 | -0.255 s | -13.46% | 3/3 |
| finnish | 29.51 | 36.56 | -0.116 s | -13.63% | 3/3 |
| japanese | 30.89 | 36.48 | -0.011 s | -10.67% | 3/3 |
| russian | 29.03 | 40.12 | -0.152 s | -19.34% | 3/3 |
| spanish | 28.43 | 41.30 | -0.167 s | -21.15% | 3/3 |

Time changes use prediction relative to serial. A negative change means a shorter wait. Pairs use the same prompt and round. The last column removes all three pairs for one prompt at a time.

| Suite | Faster total | All pairs | Prediction first | Prediction second | Same window, no retries | Omit one prompt |
|---|---:|---:|---:|---:|---:|---:|
| Four short prompts | 12/12 | -27.94% | -25.67% | -30.22% | -27.73% (11) | -31.58% to -26.02% |
| Six languages | 18/18 | -15.39% | -15.64% | -15.14% | -15.66% (17) | -16.30% to -14.21% |

Each saved result started and ended at nominal thermal state. The accepted trials include any successful re-runs. The window split records the number saved in each foreground session.

| Suite | Windows | Saved per window | Thermal retries | Transfer retries |
|---|---:|---|---:|---:|
| Four short prompts | 2 | 23/1 | 0 | 0 |
| Six languages | 2 | 23/13 | 0 | 0 |

### Checking the combined decoder

Serial comparisons used the same target checkpoint for every run. The candidate selected 32 pages of draft vocabulary, used the revised continuation thresholds and requested weight residency for eligible short text inputs. On the Duo, greedy, sampled, grammar-constrained and synthetic image cases matched 48 serial draws each. The 3,652-token prompt matched 24 draws. The digest includes the full target logit vector, token ID and post-draw random state at every committed position. Every case matched on prompt rewind. The short cases also matched after cancellation and reset.

A resumed grammar trial matched the reference but recorded zero residency requests. Its draft used 308,352,000 bytes. A separate grammar repeat recorded one request and 308,358,144 draft bytes and reproduced the same digest. The first run remains in the output checks. Only the repeat validates residency on this input. The image and long-prompt cases deliberately skip early weight loading.

The controlled reply comparison alternated the combined decoder with the existing prediction mode in the same signed Release binary. The four short prompts ran twice each, reversing the order in round two. Every trial used the 5,120 MiB expert cache, the same 4,096-token context and a fresh engine with prepared weights. The app waited 30 seconds between trials. All 16 trials finished in one window at nominal temperature, with no transfer or thermal retries. All 1,024 candidate token IDs matched the serial references.

| Measurement | Existing prediction | Combined |
|---|---:|---:|
| Decode throughput, 1,016 steps per mode | 45.19 tok/s | 51.30 tok/s |
| Mean open and prompt through first token | 3.286 s | 2.941 s |
| Mean open through 128 tokens | 6.096 s | 5.416 s |
| Target verification passes | 438 | 398 |
| Accepted proposals | 578 | 618 |
| Expert misses | 46,282 | 46,700 |

All eight pairs finished earlier with the candidate. First token improved in seven, with a 48 ms regression in the other. The 11.15% total time reduction measured 10.54% when the control ran first and 11.76% in the opposite order. Omitting each prompt in turn gave 9.80% to 12.55%. Decode rates pool all steps over measured decode seconds. A faster reply can still read more data. The four prompts were used in tuning.

A separate 20-trial comparison changed one part at a time on the same four prompts. Each prompt appeared once in each condition. All 20 trials used a 5,120 MiB cache, reported matching draft allocation sizes and completed in one nominal window without cooling or retries.

| Condition | Pooled decode | Mean first token | Mean total | Verification passes | Time per proposal |
|---|---:|---:|---:|---:|---:|
| Original | 46.19 tok/s | 3.124 s | 5.873 s | 219 | 3.073 ms |
| Request early weight residency | 48.48 tok/s | 2.860 s | 5.480 s | 219 | 2.377 ms |
| Residency and 32 draft pages | 49.33 tok/s | 2.719 s | 5.293 s | 219 | 1.902 ms |
| Residency and new thresholds | 50.30 tok/s | 2.846 s | 5.371 s | 200 | 2.467 ms |
| All three | 51.11 tok/s | 2.746 s | 5.231 s | 199 | 1.963 ms |

Early residency alone saved 6.7% across all four replies but lost 3.6% on writing. Narrowing the shortlist reduced work per proposal. Changing the thresholds reduced the number of target evaluations. All three together saved 10.94% relative to the original and 1.17% relative to residency plus the shorter list on this screen. These measurements include load variation, and the 27 ms difference in first token between the last two shortlist variants precedes any drafting.

With the 2,304 MiB cache, four matched pairs measured 35.00 to 36.46 tok/s and 5.872 to 5.618 s per reply. Three finished sooner. Code took 24 ms longer. The first token improved on all four, from a mean 2.243 s to 2.135 s. The same change from 219 to 199 target passes now added 1,015 misses, compared with 209 at 5,120 MiB. The smaller cache exposes more of the extra expert work to storage latency. This screen used 15 seconds of rest. It cannot isolate the effect of cache size relative to the 30-second studies.

#### Prompts kept out of tuning

Five new prompts used 69, 124, 150, 109 and 898 input tokens. A signed Release build ran serial, existing prediction and the combined decoder on each. All 640 candidate token IDs matched the five serial controls. Existing prediction averaged 40.92 tok/s, compared with 45.46 tok/s for the candidate over the same 635 decode steps. The candidate saved 31 of 333 target passes. First-token time went from 3.586 s to 3.547 s and total time from 33.448 s to 31.703 s summed across all five replies.

| New prompt | Change in full reply time | Passes |
|---|---:|---:|
| Code review | −6.87% | 70 → 63 |
| Finnish story | −7.75% | 102 → 93 |
| JSON extraction | +1.00% | 32 → 32 |
| Irrigation arithmetic | −10.43% | 64 → 57 |
| Workshop log | −1.34% | 65 → 57 |

The first run put the existing predictor first on four of five prompts. Excluding one prompt at a time left a 3.96–6.49% reduction in total time. The two inputs over 128 tokens skipped the early residency request and together saved only 0.31% in total time. The different tasks and lengths confound that split.

The six existing language prompts were also kept out of tuning. Each returned 128 IDs matching its own serial control. Together the candidate measured 38.14 tok/s versus 34.89 tok/s for the existing predictor. Mean first-token time fell from 3.001 to 2.513 s. The pass count decreased from 530 to 484. These are one response per language and configuration.

| Language | Change in full reply time | Passes |
|---|---:|---:|
| Arabic | -13.02% | 94 → 80 |
| Chinese | -7.65% | 94 → 89 |
| Finnish | -10.88% | 91 → 84 |
| Japanese | -10.85% | 97 → 90 |
| Russian | -19.93% | 84 → 75 |
| Spanish | -8.69% | 70 → 66 |

Pooling the eleven prompts gives 37.39 to 41.16 tok/s. All 1,408 candidate IDs matched serial and ten replies finished sooner. Total time fell from 73.295 s to 66.758 s, including load. Removing any one prompt left a reduction of 7.69–9.75%. These tasks check output preservation against serial generation. Factual accuracy is unmeasured.

#### Reversing the trial order

The second run reverses both the input order and the three conditions for each input. A complete group contains a serial reference, the existing predictor and the candidate. At the end of the first four groups the app went to the background. The fifth group resumed after a new warm-up. No group was split between windows.

For the five additional prompts, all 1,280 candidate IDs matched the serial references across both orders. At a 5,120 MiB cache, decoding rose from 41.40 to 45.95 tok/s. The ten replies took 9.13% less time including load. That time fell 5.92% when the existing predictor ran earlier and 12.22% when the candidate ran earlier. Excluding the groups immediately before and after the interruption left eight pairs, 10.64% faster decoding and 5.72% less total time. The difference in startup makes the total more sensitive to order than the decode rate.

The six language prompts also ran twice in opposite order. Their twelve pairs changed from 34.96 to 38.71 tok/s. Total time changed by −13.29%. Combining them with the five prompts above gives 22 pairs, each with a separate serial reference in the same window. All 2,816 candidate tokens matched their serial controls and the pass, proposal and expert access counts reproduced in reverse order.

| Across 22 matched replies | Previous predictor | Combined predictor | Change |
|---|---:|---:|---:|
| Pooled decode rate | 37.62 tok/s | 41.70 tok/s | +10.84% |
| Mean load plus prefill | 3.420 s | 2.975 s | −13.02% |
| Mean load, prefill and decode | 6.796 s | 6.020 s | −11.41% |
| Target passes | 1,726 | 1,572 | −8.92% |
| Expert misses | 132,218 | 133,742 | +1.15% |

The candidate finished 21 of 22 replies faster, including loading. Time changed by −10.89% with the previous predictor first and −11.93% in the opposite order. Leaving out one input at a time gives −12.29% to −10.59%. Excluding groups on either side of the interruption yields −10.33% on 20 pairs. These checks show sensitivity to run order and prompt choice. They are descriptive and share inputs.

| Input, both orders | Decode rate change | Full reply time change |
|---|---:|---:|
| JSON extraction | −0.44% | −0.99% |
| Irrigation arithmetic | +13.58% | −10.95% |
| Code review | +21.39% | −9.71% |
| Train journey | +11.28% | −18.61% |
| Workshop log | +6.30% | −3.17% |
| Arabic | +14.80% | −13.83% |
| Chinese | +4.58% | −8.20% |
| Finnish | +14.55% | −18.32% |
| Japanese | +7.51% | −11.23% |
| Russian | +14.58% | −14.85% |
| Spanish | +8.91% | −12.38% |

#### Requesting residency after workspace allocation

The revised schedule waits until the prompt workspace has grown before asking Metal to bring the prepared weights into memory. A cache reduction during that allocation can drop the weight set before it starts a request. The older order could wait for a request it had just issued.

All four short paired replies gave the same tokens, proposal counts, passes, expert hits and logical reads as their corresponding conditions in the earlier two rounds. Decode rose from 45.14 to 51.13 tok/s within the new binary and mean total time fell from 6.446 to 5.480 seconds. The first control took an unusually long 4.565 seconds to open and prefill. Dropping that entire pair left gains on the other three replies, from 46.98 to 51.86 tok/s with 10.01% less total time. The earlier order also improved all remaining pairs when excluding the first pair. The comparison supports keeping the safer ordering. It does not isolate a speed gain from moving the request.

The post-allocation checks compare digests over all target logits, sampled IDs and the random-number state after each sample. Every new reply matched its serial control. All five checks rewound the prompt and repeated the reply. The four short checks then cancelled, reset and ran a fresh reply too. Pass counts cover the first reply. Request and ranking counts cover all repetitions within that check. The long pair waited 235 seconds for nominal thermal state between trials. No measured trial was retried.

| Check | Tokens | Serial passes | Combined passes | Weight requests | Proposals ranked across checks |
|---|---:|---:|---:|---:|---:|
| Greedy | 48 | 47 | 18 | 1 | 111 |
| Sampled | 48 | 47 | 21 | 1 | 108 |
| JSON grammar | 48 | 47 | 16 | 1 | 102 |
| Synthetic image input | 48 | 47 | 17 | 0 | 114 |
| 3,652-token text | 24 | 23 | 11 | 0 | 36 |

#### Current engine and older shader libraries

The engine now uses the combined predictor on the A20 Pro iPhone path for 35B and 4-bit native head weights when the required kernels are available. The [selection rules](engine.md) affect only proposed tokens. The full EXL3 target model still evaluates and samples every committed token. The weight request has its own eligibility check. It requires reusable prepared weights, prediction enabled, a text input of at most 128 tokens on the first evaluation and at least 384 MiB of available process memory after workspace growth.

The signed compatibility checks compiled the actual engine and shader files without the runtime switches used to compare variants. A diagnostic iEXL3Lab wrapper requested self-tests and exported the counters. The two prompt checks matched the reference logits. All 343 and 1,729 eligible tensor launches used panels, and 329 and 1,421 expert tiles used folded kernels. The two 128-token replies with prediction enabled matched serial output. The new selector handled all 203 proposals and each eligible predicted session issued one early request.

A separate build held the runtime fixed and used the shaders from revision `526a532`. On the 627-token prompt there were zero panel and folding launches, with identical logits. The code reply used the older selector for 120 proposals, still issued the early weight request and matched serial output. These trials check library compatibility on the same Duo. They provide no timing or compatibility result for an older phone.

#### Earlier draft preparation

Restricting the comparisons to matching draft sizes left all eight combined pairs. One older early-loading pair and the code prompt in the initial shortlist screen used different draft sizes. After excluding each affected group the early-loading estimate was 10.27% less total time and 18.28% less time through first token across three remaining pairs. Only the writing prompt remained in the initial shortlist comparison, too little to rank those choices. A size difference is a warning in the older exports, which recorded reuse for the main model alone.

A separate prepared-weight check on the phone opened the original main and draft stores, rebuilt only the draft in a unique temporary directory and then opened the original stores again. The same 1,758,855,168 mapped bytes and 1,759,051,776 prepared bytes appeared in all three trials. Only the rebuild reported 308,352,000 draft bytes instead of 308,358,144. The new reuse flag read true, false and true. Residency requests followed the same pattern and all 128 generated IDs matched each time. This reproduces the earlier measurements without establishing the cause of every historical difference.

### Preloading experts while typing

RillApp starts a model session while the user is composing a message. The current policy can then read 24 likely system-prompt experts per layer, up to 1 GiB or half the available slots. Send cancels the next wave. A useful read can still go to waste if the cache evicts that expert before the prompt reaches its layer.

A replay of four recorded replies used the same routes, forecast scores, slot map and 128 generated IDs. With preload off it reproduced every recorded residency check, prompt and reply miss count, and forecast count at 2,304 and 5,120 MiB. The proposed order gives a warmed entry no durable popularity bonus until a token actually selects it. On smaller caches it starts with the first eight layers, then the next eight, taking up to 32 entries per layer. The layer count is the number of usable slots divided by 96 and rounded down to a multiple of four. It uses the original all-layer traversal when all 40 fit. Both byte and slot caps remain.

| Cache | Policy | Preloaded per reply | Reads saved after Send, four replies | Extra reads including preload, four replies |
|---:|---|---:|---:|---:|
| 2,304 MiB | Current | 960 | 1,601 | 2,239 |
| 2,304 MiB | Remove prior bonus | 960 | 1,942 | 1,898 |
| 2,304 MiB | First 24 layers and remove bonus | 768 | 2,820 | 252 |
| 5,120 MiB | Current | 960 | 3,783 | 57 |
| 5,120 MiB | Remove prior bonus | 960 | 3,809 | 31 |
| 5,120 MiB | All 40 layers and remove bonus | 1,069 | 4,220 | 56 |

At 2,304 MiB, the original preload picked 3,795 experts that appeared in the four prompts. Of those, 1,855 had been evicted by the time they were needed. All 3,795 survived at 5,120 MiB. Limiting the number of layers helped most on the smaller cache. At both budgets the forecasts change after an expert is staged, so the two read columns include the effects on all subsequent prompt and reply requests.

The same four prompts selected the divisor and rank count across 12 simulated budgets. These are counts of logical expert requests. A speed or energy claim needs real replies, including an early Send, a restored conversation and a case that never uses the prepared session.

#### Choosing the first experts to read

A second replay tested 1,900 combinations of cache size, read order and cache policy on the same four reply traces. The current policy increases an expert’s eviction priority score as soon as the engine preloads it. The alternatives wait until the prompt actually needs that expert. After the first 32 candidates, the engine fills each layer from its existing prefill list, skipping duplicates.

The two right columns count logical expert reads over all four replies against a cold session without preparation. Each row assumes enough typing time to complete preparation.

| Cache | Choice | Prepared per reply | Reads saved after Send | Extra reads including preparation |
|---|---|---:|---:|---:|
| 2,304 MiB | Current | 960 | 1,601 | 2,239 |
| 2,304 MiB | 40 each in the first 24 layers | 960 | 3,631 | 209 |
| 4,096 MiB | Current | 960 | 3,525 | 315 |
| 4,096 MiB | 24 each without the score increase | 960 | 3,690 | 150 |
| 4,096 MiB | 32 each | 1,280 | 4,772 | 348 |
| 4,096 MiB | 40 each | 1,600 | 6,015 | 385 |
| 4,096 MiB | 48 each | 1,920 | 6,817 | 863 |

With the small cache, limiting preparation to the first 24 layers cut evictions before use from 1,855 to 106. At 4 GiB, the 40-per-layer policy saved another 535 to 601 prompt reads per reply against the current policy. An abandoned message could cost 640 extra reads. These are projections from recorded routes. The phone needs to measure handoff time, first-token latency, and the cost of sending early.

### Previewing the prompt before Send

A cache replay compared an exact preview with one from an unrelated prompt. The model starts the actual request from scratch in both cases. The only thing it keeps from the preview is the expert cache. The rows below show average logical expert reads per request, including advice reads. The last column also counts the preview and the 128-token reply.

| Cache | Preview | Reads before Send | Fewer prompt reads after Send | Extra reads overall |
|---:|---|---:|---:|---:|
| 2,304 MiB | Same prompt | 4,243.2 | 876.8 | 3,387.8 |
| 2,304 MiB | Different prompt | 4,243.2 | 698.6 | 3,619.3 |
| 4,096 MiB | Same prompt | 4,340.2 | 3,858.2 | 497.0 |
| 4,096 MiB | Different prompt | 4,340.2 | 2,339.8 | 2,053.8 |
| 5,120 MiB | Same prompt | 4,342.8 | 4,342.8 | 3.5 |
| 5,120 MiB | Different prompt | 4,342.8 | 3,184.8 | 1,006.3 |

The replay uses four short four-bit traces from the Duo. The 4 GiB cache is a projection between measured budgets. A preview at that size could move much of the prompt read work earlier. Editing the message can add substantial traffic, and an exact match still repeats the computation. A separate six-bit experiment uses synthetic messages to test the handoff and whether a fully matching prompt can reuse the computed state. The app does not read unfinished messages for these experiments.

## Reading token and n-gram inputs

Replaying input indices isolates repeated lookups. Each input row needs one token embedding, eight two-token heads and eight three-token heads. The replay derives the indices from the pinned tokenizer and the EXL3 table metadata. The same token can reuse its base embedding while the surrounding text still requires different lexical rows.

| Prompt | Original requests | Reuse inside each 1,024-row tile | Reuse across the full prompt |
|---|---:|---:|---:|
| 627-token benchmark | 10,659 | 10,032 | 10,032 |
| 3,652-token benchmark | 62,084 | 38,720 | 10,064 |
| 627 tokens from the engine manual | 10,659 | 9,383 | 9,383 |
| 3,652 tokens from the engine manual | 62,084 | 50,167 | 44,964 |

The long benchmark repeats a passage. The second source uses the engine manual from revision 526a532 with the same first-turn formatting and token counts. Full reuse would eliminate 84% of input calls on the first long prompt and 28% on the second. These counts exclude routed expert reads. Operating-system caching and CPU/GPU overlap affect how much of the time could be saved.

## Recurrent state

A separate probe saved real input and state at the first recurrent layer at positions 0, 1,024, 2,048 and 3,072. Each alternative started from the same bytes. Five timed rotations followed one warmup, with comparison of every output and state byte on the first and last rotations. All matched. Including normalization, the four recurrence medians summed to 13.18 ms on the existing path. Reading ahead took 13.35 ms, folding normalization into each consumer took 14.51 ms and doubling the state width per SIMD group took 15.31 ms. Combining them took 15.63 ms.

Parallelizing the input convolution across time saved 0.33 ms over the four tiles of the first layer. The corresponding change in the lexical convolution saved 0.21 ms for the full prompt. These are isolated GPU timings. Changes of this size require whole-model confirmation before adding another kernel.

## Expert reads during replies

The replacement bound uses the four physical Duo replies with a fresh cache at the start of each prompt. The replay allows perfect knowledge of the rest of each reply and the most favorable possible subset of prompt and prefix reads. It counts cache misses before any new reads predicted during generation.

| Cache | Current misses | Optimistic minimum | Room for better replacement |
|---|---:|---:|---:|
| 2,304 MiB | 20,978 | 9,289 | 11,689 |
| 5,120 MiB | 6,782 | 6,523 | 259 |

At 5,120 MiB, 2,686 of the 8,541 layer calls with a predictor still needed demand reads. A single missed expert accounted for 1,903 of those calls. Predicting the right expert earlier is a better target here than making eviction more expensive. The first layer has no preceding layer to issue forecasts and adds 202 misses.

The retention replay allowed an unmatched read to occupy a cache slot. The feedback replay also updated per-layer accuracy after each decision. Both assume the read completed before the swap, all requested reads could be issued, and the actual expert route sequence stayed fixed. The compact fit uses the other three prompts to predict the fourth at each cache size. The threshold was selected after exploring these prompts. Independent workloads are still needed.

| 5,120 MiB strategy | Total read requests | Uncovered requests | Layer calls with uncovered reads |
|---|---:|---:|---:|
| Recorded control | 8,078 | 3,983 | 2,783 |
| Retain unmatched reads | 7,545 | 3,787 | 2,682 |
| Compact scoring and retention | 7,490 | 3,643 | 2,584 |
| Same with cutoff lowered by 0.6 | 8,046 | 3,049 | 2,230 |

The second table counts **all layers**, including the first. Total requests include incorrect forecasts. A lower cutoff can hide more reads at the cost of more traffic. At 2,304 MiB the last strategy raised total requests from 24,306 to 25,664. A read that finishes early still consumes storage and memory bandwidth. Neither replay models the device's scheduling or predicts tokens per second.

### When does the second expert pass have work?

The current GPU path starts cached experts while the CPU fetches any missing ones. It encodes five more indirect dispatches for the remaining experts on every layer. When the second grid has zero rows, those dispatches do no useful expert math. A replay of the eight 128-token traces checked the original cache and prediction decisions at each layer. It includes the first layer, which has no forecast.

| Cache | All experts in cache | All missing experts predicted | One additional read | Several additional reads |
|---|---:|---:|---:|---:|
| 2,304 MiB | 2,076 | 1,427 | 2,356 | 2,901 |
| 5,120 MiB | 4,871 | 1,106 | 1,948 | 835 |

Each row totals 8,760 layer calls across 219 target passes. A predicted read might still be running. At 5,120 MiB, a single pass covering every expert could eliminate 52,560 dispatch encodings, including the cached selection pass. It would also defer 43,365 groups of already-resident experts in layers with outstanding demand reads. A second approach keeps the overlap and skips an empty pass after the CPU learns the exact counts. The replay cannot determine which schedule is faster.

### Deciding which predicted reads to interrupt

Forge’s scheduler tracks a moving average of missed experts per layer. When that average exceeds 2.6 it starts looking for opportunities to interrupt reads. It stops again below 2.1.

The iEXL3 replay applies the average over the preceding layers of each reply. A potential conflict is a wrong forecast on a layer that still needs a demand read. The forecast might have finished before the actual route became available, so these counts are upper bounds. The four recorded replies reproduced all forecast decisions at 2,304 and 5,120 MiB. The 4,096 MiB case models the same requests with a different cache capacity.

| Cache | All potential conflicts | Covered by Forge’s trigger | Layers where it was active out of 8,760 |
|---|---:|---:|---:|
| 2,304 MiB | 2,559 | 1,861 | 4,148 |
| 4,096 MiB | 944 | 68 | 251 |
| 5,120 MiB | 651 | 25 | 87 |

At 4 GiB, checking the forecast score before splitting a read was more selective. A score below 1.3 covered 643 of the 944 potential conflicts while splitting 2,526 of the 5,236 predictions. Requiring at least two eligible candidates reduced that to 429 conflicts and 1,413 splits. An interrupted read can save bandwidth, but a good prediction pays extra system calls when split. Only an on-device test can resolve the trade.

### Which expert reads can be combined?

The EXL3 shard headers and request replay show that the 256 experts in each layer occupy one contiguous run. Each payload is 998,412 bytes. The engine requests 999,424 or 1,003,520 bytes after alignment. Replaying all eight original prompt and reply streams reproduced the logged read counts and byte totals exactly.

Sorting nearby misses by file location lets one system call fill several separate cache slots. These projections use four short prompts per cache size. They keep separate layer, prefetch and demand groups and stop at each gap in the file.

| Operation | Cache | Single reads | Up to two payloads | Up to four | Up to eight |
|---|---:|---:|---:|---:|---:|
| Prompt demand | 2,304 MiB | 15,617 | 11,299 | 9,935 | 9,728 |
| Prompt demand | 5,120 MiB | 15,211 | 11,114 | 9,831 | 9,655 |
| Reply demand | 2,304 MiB | 11,455 | 11,359 | 11,358 | 11,358 |
| Reply demand | 5,120 MiB | 3,983 | 3,967 | 3,967 | 3,967 |

A four-payload limit cuts the number of prompt demand calls by about 36% but the requested bytes by less than 0.15%. It also makes the largest read about 3.82 MiB. A longer read can delay the first group of experts. Only 16 of 3,983 demand calls during generation at 5,120 MiB can be removed this way. The prototype targets prompt demand only. It passed synthetic scatter and error-injection tests. These are counts of logical requests and do not establish device throughput or physical flash traffic.

### How much would a file cache have to keep?

The page replay walks four saved Duo prompts and their 128-token replies using the real EXL3 shard offsets. It starts each prompt empty. The hypothetical file cache keeps the most recently touched units and brings them in only when the model asks for them. The explicit pager preloads some experts and issues forecasts. Its figures include unused guesses. Both count logical bytes.

| Policy | Capacity, MiB | Prompt, MiB | Reply, MiB | Reply layers with missing data, of 8,760 |
| --- | ---: | ---: | ---: | ---: |
| Explicit pager | 2,304 | 16,227 | 23,238 | 5,257 |
| 16 KiB units | 2,304 | 15,727 | 22,778 | 6,764 |
| 16 KiB units | 4,096 | 15,727 | 8,423 | 4,546 |
| 16 KiB units | 4,608 | 15,727 | 7,214 | 4,153 |
| Explicit pager | 5,120 | 16,608 | 7,723 | 2,783 |
| 16 KiB units | 5,120 | 15,727 | 6,617 | 3,908 |
| 16 KiB units | 6,144 | 15,727 | 6,464 | 3,853 |

At 5,120 MiB the model saves 14% of reply bytes but encounters a missing unit in 1,125 more layers. A missing unit counts once per layer regardless of how much work overlaps it. The explicit pager counts a layer when it has to issue at least one demand read after prediction. Neither count measures elapsed waiting time.

At 4,096 MiB, fetching 64 or 128 KiB at a time raises modeled reply traffic to 8,876 or 9,683 MiB. The budget represents effective retained file data. The replay cannot determine how iOS will charge Metal mappings, evict clean pages or handle the first GPU access. Those need separate phone measurements.

### File advice before a layer needs its experts

Apple documents [advisory reads](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/fcntl.2.html) that request file data without copying it to an application buffer. The installed iPhone SDK also exposes a vector version with at most 64 file ranges per call. This approach avoids reserving expert slots for a future layer. The standard reads into those slots still have to complete before the GPU uses them.

The range study covers the 39 layers after the first. Grouping up to eight adjacent experts gives 1,248 ranges in 39 requests for the full set. Hinting only the first 64 ranked experts per layer also uses 39 requests, covering 2.50 GB instead of 9.97 GB. These are potential work for the file system, not observed flash reads. iEXL3 normally requests uncached expert reads. Measure both cache policies and report any advisory errors separately before drawing a conclusion.

### Finding the next cache victim

When RAM is full the current policy scans every eligible slot to find the expert to replace. Several requests in the same pass can repeat most of that work. A CPU algorithm study kept the minimum score within groups of 8 to 512 slots. A group is rescanned when its minimum is pinned. Releasing a slot can update that minimum directly. A change of token position, a reset, a resize or an operation-counter rollover invalidates the minima. The score, tie break, slot ownership and release policy stay the same.

| Cache | Work over four replies | Linear search | Groups of 64 |
|---:|---|---:|---:|
| 2,304 MiB | During prefill | 18.13 million | 0.78 million |
| 2,304 MiB | During generation | 50.24 million | 2.78 million |
| 5,120 MiB | During prefill | 0 | 0 |
| 5,120 MiB | During generation | 14.97 million | 1.08 million |

The table counts slot visits, comparisons of block minima and individual release comparisons in a replay with no preload. It excludes maintenance, memory traffic and instruction cost. All 885,542 reservation comparisons across both preload settings and both budgets produced the original slot ID. Separate randomized tests included all slots pinned, tied scores, decay beyond the scoring table, operation-counter rollover and cache shrink. Groups of 64 add 456 bytes of table storage at 2,304 MiB and 1,008 at 5,120 MiB. Whether this changes wall time depends on how much CPU work overlaps I/O and GPU work.

## Image encoding on December 19, 2026

Image measurements use a signed Release build on a physical 256 GB Duo with an open Balanced EXL3 session, 4-bit dense weights, prediction enabled, a 4,096-token context and a 4,096 MiB expert cache. One executable links the original encoder at `526a532` alongside the candidate. A call includes image preprocessing, streaming the 27 transformer blocks and producing the merged FP16 embeddings. It excludes model opening, text prefill and generation. Each series starts a fresh session. The table includes the first call and uses only series that stayed nominal at every recorded boundary.

| Input | Calls per path | Original median | Staged median | Latency saved |
|---|---:|---:|---:|---:|
| Photo at 256 × 256 | 4 | 295 ms | 205 ms | 30.5% |
| Photo at 512 × 512 | 3 | 1,429 ms | 663 ms | 53.6% |
| Icon at 768 × 768 | 1 | 5,749 ms | 2,040 ms | 64.5% |

Treat the 768-pixel result as a single pair. A longer series reached fair thermal state and is excluded from that row. Its four calls still matched exactly. The inputs were the [NASA astronaut photograph](https://scikit-image.org/docs/stable/api/skimage.data#skimage.data.astronaut) and the iEXL3 app icon. Seven additional crops covered 32 × 32 through 384 × 480, including 224 × 32 and 32 × 384. Canceling at the first progress callback past 10% and 90% on the 384 × 480 crop, then retrying in the same session, produced the original bytes. All 38 completed encodes across 12 series matched their control's SHA-256 over all FP16 words. The 256-pixel photo also produced the same greedy caption. This tests those inputs and the sampled hardware. It does not establish semantic image accuracy or performance on Macs.

The repeat with explicit first-key initialization removes reliance on fast math evaluating the exponential of negative infinity as zero. All 34 completed encodes across 11 series matched their original hashes, including both cancellation retries and the caption check. At 256 and 512 pixels the original / revised medians were 301 / 203 ms and 1,427 / 672 ms. One 768-pixel pair took 5,767 / 2,095 ms. This repeat used the same image inputs and excluded the earlier series that ended at fair temperature.

The [staging ring](../Sources/iEXL3Core/VisionEncoder.mm) overlaps host reads with previously submitted GPU work. The [specialized attention kernel](../Shaders/Vision.metal) packs four independent queries in each SIMD group. Four groups share two alternating key and value tiles, with 72 FP32 channels per head. The existing EXL3 checkpoint and projection math stay in place.

### Larger image projection panels

The first comparison applied the text engine’s 64 × 64 TensorOps panels to the native EXL3 image encoder. Each threadgroup reuses a weight tile across two sets of 32 patches. This changes neither the image size nor the arithmetic order within a dot product. The control already uses pipelined EXL3 preparation and the 72-channel attention kernel.

The combined engine check adds counts for every TensorOps launch and every wide panel. Both columns in each pair measure the complete image encoder in an open session. Lower is better. The first two comparisons start with different arms. The last comparison uses the latest engine and separate controls. Each cell gives the median number of milliseconds from nominal runs.

| Input | First control | Wider | Reverse control | Wider | Combined control | Wider |
|---|---:|---:|---:|---:|---:|---:|
| 256 px | 201 | 195 | 203 | 185 | 208 | 194 |
| 512 px | 673 | 560 | 661 | 560 | 662 | 564 |
| 768 px | 2,139 | 2,088 | 2,321 | 2,062 | 2,141 | 2,080 |

All 48 initial encodes and 34 encodes in the combined engine matched the original image hash for their input. The combined check includes six rectangular crops, 2 retries after cancellation and 2 identical captions of the astronaut photo. Of the candidate encodes, 15 used panels and 3 used the original smaller tiles. The checkpoint has 649 possible panel launches before the image merger and 13 within it. Counts matched the expected totals for each shape. The 768-pixel input has few samples, so use the 512-pixel results for the more repeatable comparison.

Panel dispatch needs an eligible physical iOS GPU, the 35B layout, a compatible Metal 4 library, more than 32 input rows and an output band divisible by 64. Smaller shapes still use the existing 32 × 32 kernel or the regular Metal fallback. The model stays in EXL3 and the encoder does not need a second weight file.

The automatic six-bit image test used RillApp’s default settings with an 8,192-token context and a 4 GiB expert cache. In separate four-encode sequences the median changed from 672 to 568 ms at 512 pixels and 2,251 to 1,997 ms at 768 pixels. All 28 encodes reproduced the four-bit test’s image embeddings. The 18 six-bit captions agreed within each image, including all 32 photo tokens, 23 icon tokens and the final sampling seeds. The runs used the same initial seed, a maximum of 36 tokens and separate sessions for each pair. The app’s prepared weight cache was simulated in a private iEXL3Lab directory, removed after testing.

For the first image request in each freshly opened session, the next table separates image encoding from the reply’s own reported time to the first token. The latter excludes image encoding and session creation. Each row uses only the first member of each pair. Series that reached fair temperature or rebuilt the prepared weights count for parity alone. There are too few first requests for a stable speed estimate.

| Image | Nominal first requests | Original ms | Wider ms | Original reply s | Wider reply s |
|---|---|---:|---:|---:|---:|
| 512 px photo | 1 control, 2 wider | 684 | 628 | 3.453 | 3.350 |
| 768 px icon | 1 control, 1 wider | 2,104 | 1,887 | 4.077 | 3.996 |

### Neural Engine and GPU ML passes

The accelerator study used temporary FP16 projections derived from the same EXL3 checkpoint. It passed 256 real patch activations through three groups of nine blocks. Embedding checks reentered iEXL3 through its original merger. The warm times cover just those 27 blocks and input/output transfers. The streaming measurements above also include image preparation, patch embedding, projection reads and the merger.

* [Core ML](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n) preferred the ANE for all 573 operations reported by the plans. In two separate Instruments recordings, all 120 prediction intervals overlapped ANE hardware activity. Active intervals occupied about 90% of warm prediction time. With Instruments detached, a warm pass on the photo took 22.3 ms at fair thermal state. One load with a stable compiled-model path took 18.87 s. A fresh process reopened those artifacts in 0.106 s. The three exported packages contained about 785 MiB of weights.
* [Metal 4 machine learning passes](https://developer.apple.com/documentation/metal/running-a-machine-learning-model-on-the-gpu-timeline) with the explicit matrix-product attention graph took 42.3 ms warm on the same photo at nominal thermal state. Different temperatures preclude a controlled throughput comparison. A second graph using scaled dot-product attention had relative L2 error above 2 on block zero alone. That variant failed the accuracy check.

| Final embedding error relative to native Metal | Photo | Icon |
|---|---:|---:|
| Core ML with CPU and ANE allowed | 1.475% | 12.842% |
| Metal 4 machine learning pass | 0.508% | 0.495% |

The error is the L2 norm of the difference divided by the control's L2 norm. Both accelerator paths changed both greedy captions. The captions included factual errors even on the reference path. These small diagnostics rule out using either converted graph as a transparent replacement. They cannot rank general image quality.

For example, the original path incorrectly described the iEXL3 icon as the OpenAI logo. The Metal ML version kept that label and described a stylized letter. The ANE version called it the OpenSea logo and mentioned NFTs. The archived six generated answers use the same image bytes per example, text model, prompt and deterministic decoding. The image encoder changed the numeric inputs supplied to the text model enough to change some words and, in this case, the named organization.

## Engineering priorities

1. **Session latency.** Measure Send to visible text in the app, with idle preparation both enabled and disabled. Measure blank conversations and restored history separately. Log whether iEXL3 actually reopened the model. Preserve the existing privacy and memory lifecycle.
2. **Draft inputs.** Check lexical overlap under rejected proposals, constrained sampling, conversation reset and image replay. Compare final logits and RNG state against serial execution. Check cancellation while reads are pending. Keep the CPU change isolated from any bank layout changes.
3. **Storage and GPU time.** Profile a bounded asynchronous handoff between reads and compute with Metal System Trace. Compare it against the current parallel reader. Measure the cost of EXL3 unpack and the extra dispatches before reshaping another tensor kernel.
4. **Separate Neural Engine work.** GPU Neural Accelerators and the ANE are distinct. The complete image encoder changed descriptions. Test scoring draft vocabulary pages where the exact target can reject any suggestion. Use [Core AI](https://developer.apple.com/videos/play/wwdc2026/324/) where available or [Core ML compute-unit selection](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine) with [MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan) and Instruments to verify placement. Include model compilation, tensor conversions, synchronization, double residency and sustained energy. Keep the exact EXL3 verifier on Metal. Moving a small projection across a CPU/GPU/ANE boundary dozens of times per token needs evidence that the transfers pay for themselves.
5. **Endurance.** Measure streaming UI updates, image-picker pressure, retry checkpoints and ten minutes of consecutive turns. Keep uninterrupted endurance results separate from cooled speed trials. Test a denser expert format such as K2 as a separate model with its own quality gate.

## Engineering constraints on the A20 Pro

* **Only move independent work off the critical path.** A predicted expert read can overlap target computation. A complete image encoder can run while Metal prepares prompt weights. An independent draft can use a separate compute unit if the verifier can catch up and reject stale branches cheaply. iEXL3's current MTP sidecar consumes target state. Timing one isolated ANE projection misses the dependency on that state. Track time to first token, verified tokens per target pass, verifier idle time and total bytes resident at once.
* **Preserve routed precision.** The [routed expert kernel](../Shaders/Experts.metal) now handles [groups through 64 rows](#larger-and-more-uniform-expert-groups) where supported and retains a separate path for small groups. It loads float activations and reconstructs half weights. [The dense TensorOps kernel](../Accelerators/Prompt.metal) converts activations to half. Copying that conversion into routed experts could change logits. Try an equivalent precision and reduction order on one projection first. Check a full vocabulary digest, route IDs, accepted and rejected drafts, and seeded sampling before enabling it. For register unpack, test a transposed product with weights on the left if the natural operand layout is unsupported. Include any output transpose in the timing.
* **Protect slot lifetimes.** A reader may overwrite a physical slot only after its last consumer has finished. For an I/O queue, track one completion per read wave, fence the consumer against incomplete writes, and drain both queues on cancellation or eviction. A failed read must leave the slot invalid. Keep the existing CPU fallback for split experts. Compare command submission time and idle gaps separately from total read duration.
* **Move to a new command API only with evidence of a CPU bottleneck.** Today [Metal.mm](../Sources/iEXL3Core/Metal.mm) creates a conventional queue and shared buffers. [Metal 4 command queues](https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api) offer reusable argument tables and command allocators, but require [explicit synchronization](https://developer.apple.com/documentation/metal/resource-synchronization). Start with an isolated dense block and a residency set for stable resources. Require fences for all scratch reuse and a completed submission before recycling an allocator. Never assume a residency set raises the app's memory budget.

## Shared workloads & ideas inspired by Anemll Forge

[Anemll Forge](https://github.com/Anemll/anemll-forge) explores a hybrid GGUF + CoreML/ANE architecture on the same Apple A20 Pro chip, placing recurrent layers on the Neural Engine and routed experts on Metal. While iEXL3 stays purely Metal + EXL3 (different weight format, precision choices, and memory model), three architectural ideas from that work inspired independent EXL3 experiments here:

1. Monitoring projection latency by verification width alongside read waits, acceptance, and thermal state.
2. Prioritizing demand reads and skipping weak forecast candidates when I/O is contended.
3. Testing whether overlapping CPU lexical projections or alternate tile lengths improves EXL3 prefill and verification without changing target logits.

### Testing tile lengths and layer overlap in EXL3

Evaluating larger prompt tile splits and layer-to-layer overlap raised two independent EXL3 questions: whether wider tile lengths improve weight reuse on pure Metal, and whether reading ahead into the next layer helps when EXL3 experts live across multiple tensors. All experiments below were implemented and measured independently on iEXL3's own EXL3 checkpoints.

### iEXL3 on shared 4K and reply prompts

To give iEXL3 a consistent long-prompt and short-reply benchmark suite alongside our standard 4-prompt workload, we measured Balanced 2.65 EXL3 (4-bit resident weights, 4-row MTP, 4,096 MiB expert cache, greedy decoding) on the 256 GB Duo (iOS 27.2.1) across a 4,067-token passkey retrieval prompt plus C11 code and technical prose prompts.

On the 4,067-token retrieval prompt, all timed and diagnostic runs returned the exact passkey, **600 tok/s**, and **section 11**, with a median prefill rate of **392.72 tok/s** and identical 48-token outputs across serial and predictive modes (verifying the remaining 47 tokens in 16 MTP passes):

| Run | Tokens/s through first token | Elapsed, s | GPU command time, s | Read wait, s | Expert misses |
|---|---:|---:|---:|---:|---:|
| 1 | 392.72 | 10.356 | 9.714 | 3.448 | 9,044 |
| 2 | 389.61 | 10.439 | 9.797 | 3.416 | 9,044 |
| 3 | 397.07 | 10.242 | 9.493 | 3.450 | 9,044 |

GPU time sums the execution spans reported by command buffers. It can overlap both other buffers and expert I/O. Subtracting these spans from wall time does not measure isolated disk cost. One extended cooling break preceded the third run. The accepted trials were nominal at both ends.

For the C11 code and technical prose replies (16,384 context, 128-token limit), iEXL3 paired each fresh request with an immediate reset-and-repeat in the same session to measure expert cache reuse across consecutive turns:

| Prompt | Request | iEXL3, tok/s | iEXL3 misses per reply | iEXL3 verification passes |
|---|---|---:|---:|---:|
| C11 code | First | 45.50 | 2,919.0 | 51.0 |
| C11 code | Repeat | 48.51 | 2,797.0 | 51.0 |
| Technical prose | First | 41.64 | 2,428.0 | 65.0 |
| Technical prose | Repeat | 44.11 | 2,253.0 | 65.0 |

The text and token hashes matched within iEXL3 for every repeat.

#### Expert capacity during repeated requests

A 5,120 MiB request at 16K context yielded only 5,063.65 MiB on the code task and 5,068.44 on prose. Those trials failed the budget check and contributed no rates. A separate 4,608 MiB request fit in every trial. The order of prompt names was reversed between rounds, but the two cache budgets ran in separate batches. Opening, weight preparation and tokenization are excluded.

| Prompt | Request | Cache, MiB | Prompt misses | Decode misses | Decode, tok/s | Mean seconds |
|---|---|---:|---:|---:|---:|---:|
| C11 | First | 4,096 | 4,235 | 2,919 | 45.50 | 4.685 |
| C11 | First | 4,608 | 4,235 | 2,399 | 47.83 | 4.576 |
| C11 | Repeat | 4,096 | 2,530 | 2,797 | 48.51 | 3.733 |
| C11 | Repeat | 4,608 | 2,025 | 2,218 | 51.24 | 3.397 |
| Prose | First | 4,096 | 4,951 | 2,428 | 41.64 | 5.124 |
| Prose | First | 4,608 | 4,951 | 1,817 | 43.06 | 5.101 |
| Prose | Repeat | 4,096 | 2,953 | 2,253 | 44.11 | 4.184 |
| Prose | Repeat | 4,608 | 2,378 | 1,677 | 46.63 | 3.806 |

Less time went into the repeat after increasing the expert cache, particularly into rereading the prompt. The model executed the same number of verification passes for each prompt at both capacities. These settings use 4-bit prepared weights. The app’s automatic six-bit path has a different memory budget. Its default remains unchanged.

#### CPU projection check

Forge’s Duo defaults allow the CPU to start projecting the lexical input as the preceding layer runs. Verification and prefill both have this path. We captured the lexical inputs and existing Metal outputs into separate buffers at first use of each size. After the reply, [Accelerate SGEMM](https://developer.apple.com/documentation/accelerate/compressing-an-image-using-linear-algebra) computed each projection with a temporary 16 MiB FP32 view of the same prepared weights. No CPU result entered target computation.

| Input | Matrices | Exact | Different FP32 values | Relative L2 range |
|---|---:|---:|---:|---:|
| FP32 as loaded | 14 | 0 | 2,440,093 / 2,443,264 | 1.49e-07 to 1.87e-04 |
| Rounded to half | 14 | 2 | 2,060,828 / 2,443,264 | 0.00e+00 to 2.10e-04 |
| Low 13 mantissa bits cleared | 14 | 0 | 2,443,168 / 2,443,264 | 3.86e-04 to 4.81e-04 |
| Rounded, 32 columns at a time | 14 | 2 | 2,060,829 / 2,443,264 | 0.00e+00 to 2.10e-04 |
| Rounded, 8 columns at a time | 14 | 2 | 2,060,829 / 2,443,264 | 0.00e+00 to 2.10e-04 |

The checks use exact FP32 output bits. A different reduction order can be harmless on a single answer and still fail that contract. A CPU result could instead advise speculative scheduling without replacing target logits.

### Repeating the 4K request with the new kernels

The combined comparison alternated the original 32-row expert kernels and attention with 64-row groups and the KV16 prompt loop. These are two iEXL3 configurations on the same Duo. We used one executable, the same 4,096 MiB cache, 8,192-token context, greedy prediction and a fresh engine for each request. The first run of each pair alternates. All 8 trials matched every one of the 48 token IDs from all five earlier tests. Every reply used 16 verification passes.

| Pair | Order | Prompt, s | Prompt tok/s | Reply, s | Open + prompt + reply, s | Misses |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Original | 10.422 | 390.22 | 1.131 | 12.165 | 10,375 |
| 1 | New | 10.224 | 397.77 | 1.215 | 11.934 | 10,375 |
| 2 | New | 9.851 | 412.84 | 1.262 | 11.620 | 10,375 |
| 2 | Original | 10.281 | 395.60 | 1.121 | 11.850 | 10,375 |
| 3 | New | 9.854 | 412.75 | 1.133 | 11.601 | 10,375 |
| 3 | Original | 10.412 | 390.61 | 1.254 | 12.130 | 10,375 |
| 4 | Original | 10.459 | 388.86 | 1.165 | 12.082 | 10,375 |
| 4 | New | 9.922 | 409.91 | 1.163 | 11.568 | 10,375 |

Using total input tokens divided by total prompt time, original throughput was **391.31 tok/s** and new throughput was **408.22 tok/s**. The change in prompt time was -4.14% and the change in the sum of the three measured phases was -3.12%. Prompt time improved in 4/4 pairs, and the sum of all three phases in 4/4 pairs. There were 0 thermal retries.

Tokenization and setup between phases are excluded from this sum. The iEXL3Lab prompt timer ends before first-token sampling. Reply time includes first-token sampling and text streaming. The earlier diagnostic timer above ends after sampling. Compare the two sets of libraries within this paired run. Forge uses another quantization and runtime. The first two pairs gave 113 ms slower replies on average. In the two reversed pairs the replies were 62 ms faster on average. Across all four pairs the change was +25 ms, with two wins and two losses. No consistent reply regression appeared. Retain the two prompt kernels for the repeated prompt and overall savings.

## Keeping useful experts through a new prompt

Forge’s per-layer queues organize experts into eight frequency classes. Its decode path protects the current batch, raises the priority of distinct experts and sorts misses by file location. iEXL3 already pins all demand hits. The useful difference is what happens at a new prompt. In that part of Forge, prompts under 192 tokens fill empty slots and leave other cached experts alone. Longer prompts stream misses without admission. We tested the short-input rule with fixed iEXL3 demand and a constant number of slots. The actual Forge implementation can change the number of slots per layer.

The cache study covers the four earlier English replies and new C11 and prose traces. Each recorded order includes all jointly verified predictions. A model change could alter those orders. We checked the replay against every matching control. On four first replies the iEXL3 policy won at all four capacities. Even with the same global pool, Forge’s frequency classes missed 8,865 times during generation at 4,096 MiB, versus 8,741 with the existing algorithm. Equal per-layer pools missed 10,340 times.

### Changing the eviction preference only

On the second prompt, our variant keeps iEXL3’s existing global cache and frequency history. When it needs space it first considers entries admitted during this prompt. It needs no separate stream buffer. It updates the same history on release, so a newly requested expert can be important again during decoding. Existing pins, expert identities, quantization and compute order are unchanged.

The table counts simulated demand misses summed across repeated C11 and prose, including the second prefill and its reply. The original prompt and reply stream are held constant in each replay. No row estimates elapsed time or physical flash traffic.

| Expert MiB | Existing policy | Eight classes by layer | Eight classes pooled | iEXL3 with changed preference |
|---:|---:|---:|---:|---:|
| 2,304 | 20,992 | 17,509 | 16,952 | 18,833 |
| 4,096 | 10,533 | 6,789 | 6,240 | 7,054 |
| 4,608 | 8,298 | 4,496 | 3,803 | 4,410 |
| 5,120 | 6,425 | 2,902 | 1,758 | 2,918 |

To distinguish repeated text from general reuse, we joined each of six measured prompt and reply traces to all six, preserving each sequence. That gives six exact repeats and 30 changes of topic. Four traces came from an earlier prediction policy. The same candidate cache code ran on all combinations, including the initial layer prefetch. A preliminary replay marked cache entries slightly earlier. The two versions differed in 286 of 576 schedules, so only the exact candidate counts appear below. The optimized and sanitized builds agreed.

| MiB | Repeats, base | Repeats, changed | Different, base | Different, changed | Different pairs with fewer misses | Largest increase |
|---:|---:|---:|---:|---:|---:|---:|
| 2,304 | 54,996 | 48,632 | 287,062 | 274,857 | 30 / 30 | 0.00% |
| 4,096 | 27,746 | 17,321 | 158,001 | 144,369 | 29 / 30 | 2.82% |
| 4,608 | 21,492 | 10,899 | 132,990 | 120,271 | 29 / 30 | 1.98% |
| 5,120 | 15,137 | 6,814 | 108,685 | 98,111 | 29 / 30 | 0.55% |

Shortening the cache clock to one step helped the repeats a little. It raised total misses on the 30 changed inputs at every capacity relative to preserving the clock. We therefore kept the normal clock for the device screen.


### Protecting layers that still need their weights

On the phone, changing topics revealed the cost of protecting all the old experts. Moving from C11 to prose and from prose to C11 cut prompt misses from 6,209 to 4,299 but increased reply misses from 5,279 to 5,833. The next design protects each future layer only until it has run. It chooses the lowest existing eviction score among the layers already processed, including the current layer. It can still evict unpinned future weights if it has no other choice.

Exact repeats have a different opportunity. For 16 to 191 input tokens, the trial also remembers the input length and the set of routed experts in layer zero. If both match after a reset, it favors previously cached experts for the remaining prompt layers. The hint cannot supply any output or change routing. Even two different prompts that happen to match read the correct weights. The session keeps no prompt text in this cache marker.

The initial replay compared 14 policies using four cache sizes. A second replay with memory and undefined-behavior checks used the five compiled phone variants, including the rule above. Each row below totals the second requests in 36 pairs. Six pairs repeat the prompt and 30 change it. All foreground decoding stays on the original eviction algorithm.

| MiB | Repeat misses, original | Repeat, new | New topic, original | New topic, new | Pairs with fewer misses |
|---:|---:|---:|---:|---:|---:|
| 2,304 | 54,996 | 48,519 | 287,062 | 262,501 | 36 / 36 |
| 4,096 | 27,746 | 17,132 | 158,001 | 129,487 | 36 / 36 |
| 4,608 | 21,492 | 10,747 | 132,990 | 106,033 | 36 / 36 |
| 5,120 | 15,137 | 6,744 | 108,685 | 84,693 | 36 / 36 |

At 4,096 MiB the new-topic projection includes 59,147 prompt and 70,340 decode misses, compared with 87,801 and 70,200 before. Keeping the clock and the original eviction scores after each layer avoids most of the first prototype’s extra decode traffic. These simulations include the actual layer prefetch order, with demand misses counted even when an early read completed in time.


### Testing the changed preference in iEXL3Lab

The test opens a fresh session and runs two requests with a reset between them. The diagnostic checks the prefill logits and output. Elapsed times below come from separate trials with those checks turned off. Total time is the second request from prefill to last token. The control and experimental variants alternate which one goes first.

| Second request | MiB | Pairs | Faster | Baseline, s | Candidate, s | Time saved | Decode change | Miss change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior cache, repeat, c11, prose | 4,096 | 4 | 4 | 3.951 | 3.392 | 14.15% | +7.06% | -33.03% |
| Future layers with repeat hint, changed, c11, prose | 4,096 | 2 | 2 | 4.298 | 3.852 | 10.37% | +2.49% | -17.50% |
| Future layers with repeat hint, repeat, c11, prose | 4,096 | 2 | 2 | 3.995 | 3.367 | 15.72% | +8.91% | -33.56% |
| Future layers with repeat hint, changed, code, writing | 4,096 | 2 | 2 | 4.245 | 3.931 | 7.40% | +1.15% | -14.94% |


### Comparing the final cache candidate with the original policy

We measured both orders, rotating which policy went first between prompts. These timings use the same signed iEXL3Lab build with diagnostics disabled and prepared 4-bit weights at 4,096 MiB. The timer for the next request starts after the session is open and the token stream has been reset. Each reply contains 128 output tokens. Rates count the 127 tokens generated after the first token. The control in each pair has the same output IDs and verification-pass count.

| Requests | Faster pairs | Mean original, s | Mean new, s | Time saved | Time to first token saved | Generation rate change |
|---|---:|---:|---:|---:|---:|---:|
| All second requests | 6 / 6 | 4.179 | 3.717 | 11.07% | 27.53% | +3.96% |
| Repeated prompt | 2 / 2 | 3.995 | 3.367 | 15.72% | 32.83% | +8.91% |
| Changed prompt | 4 / 4 | 4.272 | 3.892 | 8.90% | 25.06% | +1.80% |
| Original first | 3 / 3 | 4.136 | 3.667 | 11.34% | 29.37% | +2.95% |
| New policy first | 3 / 3 | 4.222 | 3.766 | 10.80% | 25.57% | +4.94% |
| iEXL3 prompts | 2 / 2 | 4.245 | 3.931 | 7.40% | 22.62% | +1.15% |
| Forge prompts | 4 / 4 | 4.146 | 3.610 | 12.95% | 29.87% | +5.52% |
| Initial requests | 4 / 6 | 4.923 | 4.870 | 1.07% | 2.03% | +0.44% |

The rows overlap. The original and new policies made identical read requests before the first reset, so the small timing difference on those initial requests is not evidence of faster loading. Excluding one pair at a time leaves 9.65% to 12.12% less time on second requests. These examples do not measure a fresh app launch, uninterrupted next-token decoding or a prompt restored from a saved snapshot.

The production candidate was also checked in a separate build using the public Session API. Across 4 sessions and 24 calls, all 1,248 generated IDs, final sampling seeds and response hashes matched the serial references. The calls cover an opening request, continuation, follow-up, reset onto a new subject, return to the original prompt, then another immediate repeat. The six-call check did not collect per-step logits. The direct two-prompt tests above checked the full final prompt logits on the instrumented build.

## Measuring prompt stages on the Duo

The stage measurements use a separate instrumented build. Splitting a compute encoder can affect scheduling. We accept its results only when the prompt produces the same first-token logits as the original run. The GPU measurements describe where work was scheduled. The timing runs in the Forge comparison have these counters turned off.

We read a [Metal timestamp pair](https://developer.apple.com/documentation/metal/mtldevice/sampletimestamps%28%29) before and after each measurement. On the first 4,067-token sample, the Metal GPU clock advanced 10,445,481,416 units and its CPU clock advanced 10,445,481,416 units. The steady clock measured 10.445482 seconds. Converting 250,691,563 Mach ticks separately gave 10.445482 seconds. The paired CPU value was already in nanoseconds. We compute seconds per GPU unit from the observed elapsed seconds and reject clock disagreements. This replaces an initial discarded vocabulary probe that applied the Mach scale to the CPU pair a second time. No production timer uses that conversion.

The first sample covered 4 prompt tiles, 9,564 valid samples out of 9,564, and 44 positional stages including draft history. Its stage spans sum to 11.786 s within 10.445 elapsed seconds. Simultaneous stages count multiple times in that sum. Routed expert gate and up projections accounted for 2.840 s, followed by 1.454 s in the down projection. The first lexical projection opportunity is bounded by the entire 47.9 ms lexical stage. The magnitude of those intervals gives the routed kernels higher priority for long prompts.

### Overlap across GPU stages

A separate run retained both endpoints of 9,564 spans. Merging their intervals yields 9.444 s of measured GPU stages in a 10.358 s sample. At least two of these spans overlap for 2.400 s. A gap does not prove that the GPU was idle, since sampling excludes commands outside the marked regions.

| Work | At least one stage active, ms | Only this family active, ms |
|---|---:|---:|
| Routed experts | 4,903.2 | 3,605.2 |
| Recurrent layers | 2,135.6 | 1,501.7 |
| Mixing, lexical, routing and final output | 2,009.6 | 1,155.0 |
| Sparse attention and draft history | 1,670.6 | 1,479.0 |
| Shared experts | 425.4 | 2.7 |

Only values in the last column are disjoint. They do not predict the savings from removing a kernel because dependent work could move.

The individual encoder intervals distinguish time spent alone from durations that overlap other work. The five largest spans with no other measured encoder running were the routed gate and up projection (2,245.0 ms), attention with its final merge (1,162.5 ms), recurrent input projections (794.6 ms), the mixer before routing (688.4 ms) and the routed down projection (529.2 ms). This is a stricter test than measuring whole families. For example, two routed stages can overlap each other.

The engine processes all four tiles at each layer in increasing position order. There are ten attention layers and one additional step to save draft keys. Each column sums the corresponding stage timings for that tile. The score and selection steps run once the input contains more than 512 complete groups of four keys. This schedule limits later attention work, though the indexing cost continues to grow.

| Token positions | Rows | Attention and merge ms | Per token µs | Positions and index ms |
|---|---:|---:|---:|---:|
| 1–1,024 | 1,024 | 100.3 | 98.0 | 9.4 |
| 1,025–2,048 | 1,024 | 282.9 | 276.2 | 14.0 |
| 2,049–3,072 | 1,024 | 391.2 | 382.0 | 29.8 |
| 3,073–4,067 | 995 | 388.1 | 390.0 | 38.3 |

### Changing tile lengths

Larger tiles can reuse decoded expert weights across more tokens. They can also change the order of arithmetic at the end of a prompt. We require bitwise agreement on the final logits before considering timing.

| Requested rows | Same logits | Peak recorded MiB | Misses |
|---:|:---:|---:|---:|
| 1024 | Yes | 3,078.6 | 9,096 |
| 2048 | No | 3,274.5 | 9,138 |
| 1360 | No | 3,171.8 | 9,125 |
| 1536 | No | 3,171.5 | 9,138 |

### Long-context attention on the Duo

The attention study compared variants with copies of the same active attention inputs. It checked the intermediate and merged outputs separately, word for word. The table compares sums of six-run median GPU durations by shape. Each row uses its own KV precision and current attention kernel as the reference. These are isolated attention measurements. Each test keeps its original precision.

328 of 328 comparisons matched both stages. A changed output disqualifies that variant at that precision. The checks include the reference and the alternative head counts. The probe adds work, so we exclude its prompt and generation times.

| Prompt tokens | KV bits | Active layout | Phase | Samples | Unrolled | Skip unit rescaling | Parallel exponentials | KV reordered | Reordered and parallel |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 3,652 | 16 | Original | Prompt | 3 | +0.3% | -10.1% | -1.8% | -3.3% | -12.5% |
| 3,652 | 16 | Original | Reply | 2 | -0.6% | -6.4% | +6.0% | -6.0% | -6.2% |
| 3,652 | 8 | Original | Prompt | 3 | +12.4% | +4.1% | -1.9% | — | — |
| 3,652 | 8 | Original | Reply | 2 | +19.9% | +15.7% | +5.3% | — | — |
| 3,652 | 4 | Original | Prompt | 3 | +12.8% | +2.7% | -0.5% | — | — |
| 3,652 | 4 | Original | Reply | 2 | +20.1% | +15.7% | +4.4% | — | — |
| 3,652 | 16 | Reordered | Prompt | 3 | +0.8% | -10.0% | -2.7% | -4.2% | -13.0% |
| 3,652 | 16 | Reordered | Reply | 2 | -0.8% | -6.0% | +5.9% | -6.3% | -6.3% |
| 3,652 | 16 | Original | Prompt | 6 | -1.1% | -11.5% | -3.4% | -6.2% | -15.0% |

The head-count comparison assigns one, two or four query heads to a SIMD group. The final two columns select the quickest exact schedule across all combinations that cover the entire row. Ties can occur when the default already uses the specified head count.

| Tokens | KV bits | Layout | Phase | One head | Two heads | Four heads | Fastest exact | Difference |
|---:|---:|---|---|---:|---:|---:|---|---:|
| 3,652 | 16 | Original | Prompt | +74.3% | +20.5% | +0.0% | Packed | -12.5% |
| 3,652 | 16 | Original | Reply | +34.1% | +0.0% | -5.7% | Lanes × 4 | -13.7% |
| 3,652 | 8 | Original | Prompt | +70.1% | +21.1% | +0.0% | Lanes | -1.9% |
| 3,652 | 8 | Original | Reply | +35.4% | +0.0% | -11.4% | Lanes × 4 | -18.1% |
| 3,652 | 4 | Original | Prompt | +75.7% | +23.1% | +0.0% | Lanes | -0.5% |
| 3,652 | 4 | Original | Reply | +38.5% | +0.0% | -12.7% | Lanes × 4 | -18.4% |
| 3,652 | 16 | Reordered | Prompt | +75.8% | +23.7% | +0.0% | Packed | -13.0% |
| 3,652 | 16 | Reordered | Reply | +33.7% | +0.0% | -5.2% | Lanes × 4 | -12.8% |
| 3,652 | 16 | Original | Prompt | — | — | +0.0% | Skip + four, reordered | -24.1% |

For sparse attention, the alternate score kernel combines adjacent stores. The selection step stays unchanged. Times are sums of the shape medians in microseconds.

| Tokens | KV bits | Layout | Phase | Original score µs | Combined µs | Change | Select µs |
|---:|---:|---|---|---:|---:|---:|---:|
| 3,652 | 16 | Original | Prompt | 1496.4 | 1288.7 | -13.88% | 392.5 |
| 3,652 | 16 | Original | Reply | 6.5 | 13.4 | +105.25% | 12.3 |
| 3,652 | 8 | Original | Prompt | 1496.1 | 1288.2 | -13.90% | 392.6 |
| 3,652 | 8 | Original | Reply | 6.5 | 13.2 | +100.81% | 12.1 |
| 3,652 | 4 | Original | Prompt | 1497.6 | 1288.0 | -14.00% | 393.2 |
| 3,652 | 4 | Original | Reply | 6.6 | 13.1 | +99.35% | 11.7 |
| 3,652 | 16 | Reordered | Prompt | 1497.5 | 1289.0 | -13.92% | 397.8 |
| 3,652 | 16 | Reordered | Reply | 6.5 | 13.1 | +102.43% | 12.0 |
| 3,652 | 16 | Original | Prompt | 3065.9 | 2633.0 | -14.12% | 799.1 |

The two KV16 sessions with replies returned the same 20 tokens in ten verification passes, with identical expert reads. Parallel weights with a reordered cache saved 12.5% and 13.0% on sampled prompt attention. The simpler rescaling change on the existing layout saved 10.1% and 10.0%. Both compressed precisions behaved differently. Reading four heads together and calculating weights in parallel saved 13.7–18.4% on the sampled reply attention, or about 90–172 µs if one layer represents all ten. That estimate excludes the rest of each pass.

#### Four positions per selected group

The last prompt probe sampled two layers at three shapes each. One selected group describes four consecutive positions, with a final incomplete group when the length is not divisible by four. This lets a thread look up the first position once and process each of the four in the original order. When none of the four heads reaches a new score maximum, their previous sums carry over with a scale of exactly one. The second row takes this branch before computing the scale. The third uses one exponential of the negative absolute score difference to obtain both factors.

| Normalization | One position | Four positions | One, reordered cache | Four, reordered cache |
|---|---:|---:|---:|---:|
| Test the computed scale | -13.0% | -17.5% | -17.4% | -20.7% |
| Test the score first | -16.5% | -21.3% | -22.1% | -24.1% |
| Single exponential | -14.4% | -17.5% | -18.5% | -21.0% |

In a separate screen, the original and the three alternatives each processed the full 3,652-token prompt once on the same build. All four had the same final logits, output token, expert misses and requested bytes. The alternatives also used adjacent score writes during prompt processing. The GPU and read intervals can overlap.

| KV16 path | Prompt s | Open + prompt s | GPU s | Read wait s | Prompt rate |
|---|---:|---:|---:|---:|---:|
| Original | 9.621 | 9.932 | 8.464 | 3.569 | 379.6 tok/s |
| Score first, four positions | 9.279 | 9.591 | 8.268 | 3.559 | 393.6 tok/s |
| Same, reordered cache | 9.263 | 9.575 | 8.254 | 3.555 | 394.2 tok/s |
| Parallel weights, reordered cache | 9.372 | 9.684 | 8.390 | 3.560 | 389.7 tok/s |

Reordering took only 16 ms off the 9.279 s candidate here. The standalone candidate keeps the existing KV layout, score writes, key selection and precision. This also keeps draft history, rollback and old shader libraries compatible.

#### Native prompt attention

The native comparison uses the same signed executable for both shader libraries. Both keep the same expert projections and score kernel. Only the new library contains the four-head, four-position prompt kernel. Explicit expansion removed four local arrays from the compiler output while leaving the other 58 attention entry points unchanged across the static and dynamic builds.

The kernel self-test checks both the start of the sequence and a 128-row tile spanning the transition to sparse selection. It compares all 1,056,768 output words, including the sum and maximum. Ignoring the selected group IDs in a separate synthetic test triggered the expected error. The tested implementation uses a single split and only applies to full-precision KV with at least 128 query rows.

Each input used a 1,536 MiB expert cache on the 256 GB Duo. Within each pair, the logit hash, output token, expert misses and requested bytes matched. Times are arithmetic means. Percentages compare sums within each row. Negative changes mean less time. GPU and read intervals can overlap.

| Tokens | Pairs | New first | Original s | New s | Prompt | With open | GPU | Read wait | Prompt wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 627 | 2 | 1 | 3.946 | 3.754 | -4.86% | -4.61% | -0.71% | -0.07% | 2 |
| 3,652 | 2 | 1 | 9.264 | 9.067 | -2.13% | -2.05% | -2.58% | -1.75% | 2 |
| All | 4 | 2 | 6.605 | 6.410 | -2.94% | -2.84% | -2.29% | -0.97% | 4 |

Keep the new kernel for eligible KV16 prompts and retain the original layout. At 3,652 tokens the two prompt savings were 248 and 147 ms, with 210 ms less GPU time on average. At 627 tokens one pair accounted for 373 of 383 ms saved. The second pair differed by 11 ms and the mean GPU change was only 0.71%, so the short-input wall result is a poor estimate of the effect of this kernel. All trials were nominal without a temperature retry.

## CPU and GPU lexical projections

The Duo matrix probe reuses the actual inputs to the first lexical projection from C11, prose and the passkey prompt. We also try shorter prefixes from each captured input. The CPU gets a pre-expanded FP32 matrix and rounds activations through FP16 before [Accelerate SGEMM](https://developer.apple.com/documentation/accelerate/blas). Its times include the activation conversion. The GPU column measures the Metal command on the device. Both paths benefit from warm inputs. The first repetition is excluded from timings. Each shape gets three subsequent repetitions below 256 rows and one above that threshold including 256. This is a kernel check. The full prompt would only do this pair of matrix products once per tile.

| Matrix and GPU path | Byte matches | Faster on CPU with a match | Median CPU time ÷ GPU time |
|---|---:|---:|---:|
| Value · SIMD | 32 / 32 | 0 | 1.80× |
| Key · SIMD | 26 / 26 | 0 | 2.04× |
| Value · TensorOps | 0 / 3 | 0 | 3.04× |
| Key · TensorOps | 0 / 9 | 0 | 3.29× |

| Input | Rows | Matrix | Byte match | CPU ms | GPU ms | GPU wall ms | Initial weight expansion ms |
|---|---:|---|:---:|---:|---:|---:|---:|
| C11 | 62 | Value | Yes | 0.646 | 0.460 | 0.996 | 4.713 |
| C11 | 62 | Key | Yes | 2.301 | 1.019 | 1.698 | 7.163 |
| Prose | 80 | Value | Yes | 0.819 | 0.705 | 1.246 | 4.558 |
| Prose | 80 | Key | Yes | 2.481 | 1.293 | 1.966 | 7.810 |
| Passkey | 1,024 | Value | No | 5.393 | 1.568 | 2.436 | 1.329 |
| Passkey | 1,024 | Key | No | 18.864 | 8.360 | 9.015 | 6.073 |

A bitwise match here covers one activation sample on this hardware. No shape with a different result may replace the current path. The probe's FP32 copies would add 64 MiB for the key matrix and 16 MiB for the value matrix if both stayed live. The comparison does not account for that lost cache capacity, reading lookups on competing CPU cores or the cost of switching between the two processors.

## Time spent cooling between trials

The cooling records cover 375 accepted trials in 74 iEXL3Lab windows on the 256 GB Duo through the first native attention comparisons. iEXL3Lab records cumulative seconds spent waiting for nominal temperature in each window. Counting each increment once gives 5,495 seconds across 19 windows, with a median wait of 289 seconds. This includes waits before the first trial. It excludes scheduled rest and idle periods between windows.

We also checked adjacent trials with recorded service and GPU times. After requests lasting six to nine seconds, starts averaged 53.9 seconds apart with 15 seconds of scheduled rest and 41.0 seconds apart with 30 seconds. The groups contain 31 and 121 intervals with three and one additional cooling waits respectively. Workloads, time of day and starting temperature history varied. These observations informed the choice of a 30-second rest for the next comparisons. They cannot establish an optimal rest interval or predict time remaining from the number of open experiments.

The next 85 nominal trials included longer retrieval prompts and repeated measurements of draft latency. They added 4,750 seconds of cooling in 17 of 33 windows. Twenty waits had a median length of 244 seconds. Across both disjoint samples, 460 trials incurred 10,245 seconds of cooling through the first draft residency probe. No accepted trial in these windows needed a thermal retry. Scheduled rest and cooling before a trial remain separate from engine latency.

## Sustained generation and the cost of each pass

The long replies use the C11 prompt, a 4,096 MiB cache, four-bit prepared weights and predictive generation. We recorded one sample for each group of four passes, stopping when iOS left nominal temperature, the request ended or 65 seconds elapsed. These are diagnostic runs. Only complete four-pass samples at nominal temperature enter the table. The first interval is inside seconds 2–12. The second covers the final part of the trace after second 18. Elapsed times exclude loading and prompt processing.

| Trace | Interval, s | Output tok/s | Tokens per pass | ms per pass | Misses per pass | Read wait ms per pass | GPU ms per pass | Head ms per pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Progress | 2.0–11.9 | 51.59 | 2.971 | 57.59 | 56.67 | 18.32 | 43.11 | — |
| Progress | 18.2–26.0 | 44.76 | 2.806 | 62.70 | 75.34 | 22.40 | 46.15 | — |
| GPU timestamps | 2.2–11.9 | 51.66 | 2.988 | 57.84 | 56.95 | 18.39 | 43.48 | 3.85 |
| GPU timestamps | 18.0–23.6 | 45.48 | 2.772 | 60.95 | 69.54 | 20.48 | 46.04 | 4.25 |

Output rate equals tokens per pass divided by seconds per pass. The two components change independently. Wait time can overlap GPU execution, so these columns do not add up to elapsed time. The number of experts requested and the acceptance rate can change with the text. A slower reply alone cannot establish that the GPU has throttled.

In the progress-only trace the later output rate changed by -13.2%. Tokens per pass changed by -5.5% and elapsed time per pass changed by +8.9%. In the GPU timestamp trace the later output rate changed by -12.0%. Tokens per pass changed by -7.2% and elapsed time per pass changed by +5.4%.

For a closer look we replayed Forge’s threshold calculation against iEXL3’s vocabulary projection times. It checks the mean time per pass over consecutive four-pass windows. Once the counter reaches 16, two such windows at or above 7.5 ms would request a switch to the Neural Engine. A missing measurement breaks the streak. iEXL3's projection and the work included in its counter differ from Forge's, so the 7.5 ms value need not transfer. The relative test uses a separate reference for each verification width to account for different numbers of rows.

In 94 eligible four-pass windows, 0 met the absolute threshold. The highest mean was 5.15 ms. The absolute test never fired. The last complete nominal window ended at 23.6 s.

| Relative threshold | First pair of slow windows |
|---:|---:|
| 1.25× | None |
| 1.50× | None |
| 2.00× | None |

The relative detector starts after 12 s and uses the median of four ratios, each relative to the median for its width during the reference interval. These are screens on one phone. There was no alternate execution path in these runs, so they cannot measure the benefit of switching processors. The earlier uncalibrated timestamp attempt is excluded.

## Scheduling expert work across prompt tiles

### Prompt batch size with wider expert groups

The batch sweep holds the 3,652 input tokens, 1,536 MiB expert cache, KV16 and prepared weights fixed. The reference is the original output at 1,024 rows. Each row shows mean time and the recorded Metal allocation at the largest prompt window, which excludes memory outside Metal.

| Rows | Staged | Trials | Prompt, s | GPU intervals, s | Metal, MiB | Misses | Matching first ID | Matching final logits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | No | 1 | 10.767 | 8.998 | 3339.5 | 9,635 | 1 | 0 |
| 768 | No | 1 | 9.938 | 8.572 | 3383.3 | 9,646 | 1 | 0 |
| 1,024 | No | 1 | 8.997 | 7.889 | 3432.1 | 9,657 | 1 | 1 |
| 1,024 | Yes | 1 | 8.437 | 8.148 | 3448.5 | 9,657 | 1 | 1 |
| 1,280 | No | 1 | 8.541 | 7.825 | 3476.0 | 9,665 | 1 | 0 |
| 1,536 | No | 1 | 8.468 | 8.027 | 3519.7 | 9,673 | 1 | 0 |
| 2,048 | No | 1 | 8.083 | 7.874 | 3617.3 | 9,665 | 1 | 0 |

Only the 1,024-row schedules preserved the logits. The first attempt to run all sizes as one queue stopped when the 512-row result failed iEXL3Lab’s output check. Each size then ran in its own session. Both 1,024-row schedules used the same session and had the same misses. The 2,048-row run took 354 ms less than the staged 1,024-row run, but changed the logits and used another 169 MiB of Metal memory. Keep the 1,024-row default.

### Varying the length of the prompt

The native context sweep resizes the 3,652-token sample by cycling its interior, keeping the first and last 32 IDs. These are synthetic inputs for checking execution at greater lengths. Each test opens a new 4-bit prepared session with a 1,536 MiB expert cache on the same Duo. The earlier library already has the wider expert groups. The new one adds the four-position prompt kernel. Both use the same memory layout and 1,024-token batches.

| Tokens | Context | KV bits | Reply IDs | Variant | Trials | Staging, MiB | Prompt, s | Prompt tok/s | Generation, s |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 7,296 | 8,192 | 16 | 1 | Earlier attention | 1 | 253.2 | 18.414 | 396.2 | — |
| 7,296 | 8,192 | 16 | 1 | Current attention | 2 | 253.2 | 18.060 | 404.0 | — |
| 7,296 | 8,192 | 16 | 1 | Stage all routes | 2 | 302.4 | 17.712 | 411.9 | — |
| 7,296 | 8,192 | 16 | 32 | Serial | 1 | 253.2 | 18.134 | 402.3 | 1.704 |
| 7,296 | 8,192 | 16 | 32 | Prediction with staging | 1 | 351.4 | 17.829 | 409.2 | 1.629 |
| 7,296 | 8,192 | 16 | 32 | Prediction | 1 | 302.2 | 18.412 | 396.3 | 1.561 |
| 2,176 | 4,096 | 16 | 1 | Stage all routes | 1 | 61.4 | 5.753 | 378.2 | — |
| 2,176 | 4,096 | 16 | 1 | Current attention | 1 | 53.2 | 5.717 | 380.6 | — |
| 3,072 | 4,096 | 16 | 1 | Current attention | 2 | 88.2 | 7.596 | 404.4 | — |
| 3,072 | 4,096 | 16 | 1 | Stage all routes | 2 | 96.4 | 7.177 | 428.0 | — |
| 3,200 | 4,096 | 16 | 1 | Stage all routes | 1 | 109.6 | 7.592 | 421.5 | — |
| 3,200 | 4,096 | 16 | 1 | Current attention | 1 | 93.2 | 8.070 | 396.5 | — |
| 14,600 | 16,384 | 16 | 1 | Current attention | 1 | 368.2 | 37.576 | 388.5 | — |
| 14,600 | 16,384 | 16 | 1 | Earlier attention | 1 | 368.2 | 38.691 | 377.3 | — |

Staging at 2,176 was slightly slower. Both orders at 3,072 and 7,296 improved, as did a 128-row fourth tile. At 7,296 with prediction enabled the sum of open, prompt and reply time improved by 2.49%. All 32 reply IDs matched serial generation. The 14,600-token pair isolates the attention kernel. It saved 1.12 seconds, or 2.88%, across multiple prompt windows.

### Joining expert work across prompt tiles

The joint routing study combined expert work across parts of a 3,652-token prompt. Each layer still evaluated the four original dense tiles in order. Additional staging buffers held routes, inputs and outputs until the combined expert work finished.

| Schedule | Expert groups | Staging, MiB | GPU, s | Prompt, s | Open + prompt, s |
|---|---:|---:|---:|---:|---:|
| Separate tiles | 41,238 | 110.9 | 8.014 | 9.251 | 9.564 |
| Last three together | 40,287 | 324.8 | 8.104 | 8.325 | 8.638 |
| Two pairs | 40,015 | 388.8 | 11.662 | 8.253 | 8.564 |
| All four together | 39,466 | 388.8 | 8.026 | 8.388 | 8.703 |

The first filter was exact equality of the final prompt logits. None of the four schedules changed those bits. The last three grouped together preserved every measured cache counter. Pairing tiles and joining all four added 16 and 22 misses respectively, with the same number of bytes read. GPU intervals may overlap. The sum of their durations can exceed wall time.

#### Separating launch timing from expert reuse

The two repeat pairs reverse the order. The smaller alternatives give each tile separate routing and task buffers and run the later routers together. They preserve the original expert groups and reuse the large output buffer. One submits the later expert work with the next layer. The other submits each tile once ready.

Each row compares a candidate with its own control. The original and candidate columns show mean prompt seconds. The final column adds load and any generation after the first token. The 3,652-token tests stop at one output token. All comparisons require identical token IDs and expert read counts.

| Comparison | Faster pairs | Added staging, MiB | Original, s | Candidate, s | Prompt time | Time including open and reply |
|---|---:|---:|---:|---:|---:|---:|
| Join last three | 2/2 | 213.9 | 9.103 | 8.281 | -9.03% | -8.73% |
| Stage routes | 1/1 | 16.4 | 9.184 | 8.445 | -8.04% | -8.45% |
| Submit individually | 1/1 | 16.4 | 9.184 | 8.412 | -8.40% | -8.84% |
| Stage repeats | 2/2 | 16.4 | 9.147 | 8.591 | -6.07% | -5.84% |

Staging the routes separately costs much less memory than joining three tiles of expert work. Submitting each tile separately was competitive in the screen. We followed up on batching the later tiles together because it also reduces the number of GPU submissions. The next comparison recycles storage the engine already has.

### Reusing the lexical input storage

The first two layers alternate between two sets of routing buffers. Once the second layer is done with its lexical inputs, every later tile can put its expert activations in its own retired input buffer. It still needs its own route choices, task arrays and injection values. This costs 208 KiB per extra tile instead of 8.20 MiB. The synthetic and corpus prompts compare final prompt logits. The Forge lookups compare generated tokens. All matched on cache hits, misses, bytes requested and target passes.

The reference alternates between two sets of buffers throughout. Dedicated allocates a separate activation buffer per extra tile starting in the first layer. Reuse starts staging in the third layer. The request subtotal includes open, prompt and generation. Time excludes tokenization and wrapping in the host app. A single pair is a screen.

| Tokens | Output IDs | Method | Additional MiB | Faster prompts | Earlier prompt, s | New prompt, s | Time change | Prompt tok/s | Faster requests | Subtotal change |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,072 | 1 | Reuse | 0.20 | 1/1 | 7.584 | 7.140 | -5.85% | 430.2 | 1/1 | -5.63% |
| 3,200 | 1 | Reuse | 0.41 | 1/1 | 8.013 | 7.602 | -5.14% | 421.0 | 1/1 | -4.94% |
| 3,652 | 1 | Dedicated | 16.41 | 2/2 | 9.123 | 8.451 | -7.37% | 432.1 | 2/2 | -7.68% |
| 3,652 | 1 | Reuse | 0.41 | 2/2 | 9.123 | 8.390 | -8.04% | 435.3 | 2/2 | -8.35% |
| 4,067 | 48 | Dedicated | 16.41 | 1/2 | 9.979 | 9.737 | -2.42% | 417.7 | 1/2 | -3.00% |
| 4,067 | 48 | Reuse | 0.41 | 2/2 | 9.979 | 9.869 | -1.11% | 412.1 | 2/2 | -1.14% |
| 8,034 | 52 | Reuse | 1.22 | 2/2 | 20.222 | 20.039 | -0.90% | 400.9 | 2/2 | -1.29% |

Reuse shortened all eight measured prompts and the corresponding subtotals. The effect was largest on the 3,652-token corpus and much smaller on both retrieval prompts. Opening and drafting times varied, including one longer generation in each schedule across the two retrieval lengths. We kept those observations. The small pair counts limit precision.

#### Retrieval accuracy

The prompt embeds a made-up benchmark key, a rate and the section in which they appear. We compared each answer against those three fields and checked additional layer numbers separately. Rates quoted in the model's answers are part of the task. Measured prompt rates come from the clock.

| Prompt | Requested fields | Additional detail | Sequence comparison |
|---|---|---|---|
| 4,067 tokens | Correct key, rate and Section 11 | Correctly identified Layer 11 | All six runs matched the earlier 48 IDs |
| 8,034 tokens | Correct key, rate and Section 14 | Incorrectly added Layer 34. The document says Layer 14 | All four runs matched the 52 serial IDs |

Serial generation used the original scheduler without drafting and made 51 target passes. Both schedules with drafting needed 15. The incorrect additional detail was present in the serial answer.

#### Recovery after interrupted routing

We kept the reuse schedule for eligible 3,072–8,192-token windows of 1,024-row batches. The last tile needs at least 128 rows. The four cancellation checks used the same native implementation as the engine, with extra callbacks in the lab harness. Progress is reported in whole tiles at least one percent apart. The verifier accounts for the callback at zero.

| Requested cut | Last completed work | Interrupted expert assignments |
|---:|---|---:|
| 1% | Half of layer 1 | 16,384 |
| 5% | End of layer 2, before reuse | 58,432 |
| 6% | Half of layer 3, after reuse begins | 74,816 |
| 7% | End of layer 3 | 87,648 |

Each reset cleared the context. Replaying all 3,652 tokens in that session reproduced the fresh prompt logits and answer hash without shrinking the expert cache.

#### Separating draft work from target verification

The draft timing probe reads the cumulative counters immediately after sampling the first token and after every verification pass. It adds timestamps to the draft model and measures Metal commands after completion. These runs are for diagnosis only. They are excluded from all uninstrumented timing pairs.

Prior uses the original expert and attention kernels. Current uses wider groups and the four-position attention kernel. Reuse adds per-tile routes after the lexical layer. Each arm uses the same fixed 32-page shortlist and the same weights. The comparisons require identical sequences of accepted, proposed and verified tokens per pass, cache misses and bytes for each matched prompt and cache size.

All durations are in milliseconds. Decode starts after the first token. Draft includes proposals and saving state for accepted tokens. The encode column includes CPU setup and selection. Wait includes GPU execution, so the GPU column overlaps it.

| Prompt | Kernels | Round | Decode | Draft | Token read | State copy | Encode | Commit | Wait | GPU | Slowest draft step |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| key4096 | Current | 1 | 1146.01 | 96.50 | 5.62 | 0.01 | 1.82 | 0.13 | 88.92 | 50.80 | 33.63 on pass 1 |
| key4096 | Prior | 1 | 1217.76 | 152.82 | 5.66 | 0.02 | 2.14 | 0.15 | 144.85 | 50.94 | 88.59 on pass 1 |
| key4096 | Prior | 2 | 1222.36 | 147.15 | 5.65 | 0.01 | 1.01 | 0.10 | 140.38 | 49.93 | 84.74 on pass 1 |
| key4096 | Current | 2 | 1269.00 | 191.36 | 6.82 | 0.02 | 1.20 | 0.11 | 183.21 | 50.46 | 127.34 on pass 1 |
| key4096 | Current | 1 | 1166.34 | 138.27 | 5.71 | 0.01 | 1.77 | 0.10 | 130.67 | 49.66 | 75.98 on pass 1 |
| key4096 | Reuse | 1 | 1122.13 | 98.36 | 6.90 | 0.01 | 1.09 | 0.10 | 90.26 | 50.01 | 35.42 on pass 1 |
| key4096 | Reuse | 2 | 1227.15 | 135.14 | 5.65 | 0.01 | 1.11 | 0.10 | 128.27 | 49.95 | 72.41 on pass 1 |
| key4096 | Current | 2 | 1151.78 | 100.93 | 5.67 | 0.01 | 2.15 | 0.11 | 92.98 | 49.88 | 38.74 on pass 1 |

On the 4,067-token prompt the first draft step varied by 93.7 ms. The total for all later draft work ranged from 62.2 to 64.2 ms across the eight trials. Every trial produced the same 48 tokens with 16 target passes. A long first-step wait occurred with both Metal libraries and with both prompt schedules.

#### Requesting draft weights during long prefill

The residency probe asks Metal to keep just the prepared draft weights resident. Lead time is in transformer layers before the end of the last prompt window. Zero leaves the request off. Step intervals are in milliseconds. Prompt and reply are in seconds. GPU execution and time spent waiting for a command overlap. The gap column subtracts GPU time from the corresponding CPU wait interval. It does not identify a specific cause.

| Prompt | Lead layers | Runs | First draft step | GPU | Wait gap | Later steps combined | Prompt, s | Reply, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| key4096 | 0 | 1 | 29.901 | 1.987 | 26.543 | 62.312 | 9.908 | 1.144 |
| key4096 | 1 | 1 | 5.560 | 1.719 | 2.191 | 61.968 | 9.636 | 1.105 |
| key4096 | 3 | 1 | 5.411 | 1.706 | 2.203 | 62.812 | 9.855 | 1.095 |
| key4096 | 40 | 1 | 29.718 | 2.037 | 25.836 | 62.336 | 9.771 | 1.121 |

#### Fresh sessions without step timing

The fresh timing runs use a separate executable without step counters. Values are means. The last column is opening plus prompt plus generation. Draft cost here and in the confirmation table is the cumulative session counter, including prompt state preparation, so it differs from the step timings above.

| Prompt | Lead layers | Runs | Draft cost, ms | Open, s | Prompt, s | Reply, s | Total, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| key4096 | 0 | 2 | 215.553 | 0.551 | 9.834 | 1.159 | 11.544 |
| key4096 | 1 | 2 | 170.581 | 0.566 | 9.947 | 1.131 | 11.645 |
| key4096 | 3 | 2 | 161.084 | 0.603 | 9.771 | 1.100 | 11.474 |

#### Testing a second set for draft weights

The confirmation runs preserve the joint residency set for short prompts. For long prompts, they create a subset referencing the same draft buffers and issue one request with three layers remaining. The off arm skips the extra set. Means cover opening, prompt and generation. They exclude tokenization and other setup.

| Prompt | Lead layers | Runs | Draft cost, ms | Open, s | Prompt, s | Reply, s | Total, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| key4096 | 0 | 2 | 205.095 | 0.540 | 9.735 | 1.137 | 11.411 |
| key4096 | 3 | 2 | 163.857 | 0.483 | 9.691 | 1.104 | 11.279 |
| key8192 | 0 | 1 | 291.648 | 0.622 | 19.753 | 1.158 | 21.533 |
| key8192 | 3 | 1 | 264.173 | 0.609 | 20.419 | 1.150 | 22.178 |

On the 4,067-token prompt, requesting with three layers left reduced reply time in all four uninstrumented pairs. Two of those four pairs also finished sooner overall. In the 8,034-token comparison the control ran after 280 seconds of cooling. The request saved 27 ms on the cumulative draft counter and 8 ms during generation, while prompt time increased by 666 ms and reported GPU time rose by 683 ms. One pair with that difference in cooling cannot isolate an effect on prefill. Both 8,034-token runs reproduced the 52 serial tokens, including the incorrect extra layer reference.

#### Request timing through the six-bit chat API

The Swift session runs use the phone’s 8 K context policy, the 4 GiB automatic cache and six-bit prepared dense weights. Sampling is greedy with seed 42. Every trial starts a fresh session. Times in seconds include opening and tokenization. After first is the time from the first token to the completed reply. Draft time includes preparation during prefill.

| Prompt | Input tokens | Output tokens | Schedule | Runs | Open | First token | After first | Total | Draft |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| corpus-6 | 3,652 | 128 | Current | 2 | 0.803 | 11.627 | 3.629 | 15.256 | 0.345 |
| corpus-6 | 3,652 | 128 | Serial | 1 | 0.690 | 11.285 | 5.707 | 16.992 | 0.000 |
| corpus-6 | 3,652 | 128 | Three-layer lead | 2 | 0.741 | 11.722 | 3.597 | 15.319 | 0.296 |
| key4096 | 4,067 | 47 | Current | 2 | 0.897 | 13.183 | 1.269 | 14.452 | 0.298 |
| key4096 | 4,067 | 47 | Serial | 1 | 0.742 | 12.689 | 2.058 | 14.747 | 0.000 |
| key4096 | 4,067 | 47 | Three-layer lead | 2 | 0.861 | 13.160 | 1.159 | 14.319 | 0.183 |

The next table shows the change in milliseconds relative to the predicted control. Negative values mean the request finished sooner. Cooling covers any additional wait between the trials of a pair and is excluded from latency.

| Prompt | Pair | First token | After first | Total | Draft | Cooling, s |
|---|---:|---:|---:|---:|---:|---:|
| corpus-6 | 1 | +206.7 | -34.5 | +172.2 | -67.5 | 215 |
| corpus-6 | 2 | -16.6 | -29.6 | -46.2 | -30.5 | 0 |
| key4096 | 1 | -341.7 | -191.4 | -533.1 | -200.8 | 0 |
| key4096 | 2 | +296.2 | -28.2 | +268.0 | -29.7 | 259 |

Across four six-bit and five four-bit pairs, generation after the first token finished sooner in all nine. Total request time improved in only four pairs. Both six-bit answers matched their serial controls exactly, including the final seed. The temporary prepared weights were removed. Keep the existing short-prompt behavior and leave the late request out.

### Prompt embedding reads

The input study compared independent token and lexical reads with grouping identical keys inside a tile or across the full prompt. Reading ahead starts the next tile after materializing the current one. The manual excerpt and the regular corpus each contain 3,652 tokens. Each pair or triple lookup uses eight component reads. The manual went from original to combined. We repeated the manual with the original reader, then ran the corpus in reverse order. The table shows each control first. The manual touches 44,322 distinct 16 KiB file regions by offset, the corpus 10,077. These counts include the token table and lexical table, with straddling reads counted on both regions. They do not measure physical storage traffic.

| Text | Schedule | Read calls | Input setup and wait, ms | Prompt, s | Open + prompt, s |
|---|---|---:|---:|---:|---:|
| Manual | Original reads | 62,084 | 785.8 | 9.933 | 10.249 |
| Manual | Deduplicate within tiles | 50,167 | 48.6 | 9.301 | 9.614 |
| Manual | Deduplicate across tiles | 44,964 | 47.6 | 9.362 | 9.659 |
| Manual | Read ahead | 62,084 | 64.0 | 9.369 | 9.682 |
| Manual | Deduplicate and read ahead | 44,964 | 17.9 | 9.255 | 9.566 |
| Manual repeat | Original reads | 62,084 | 85.4 | 9.334 | 9.644 |
| Corpus | Original reads | 62,084 | 81.7 | 9.418 | 9.733 |
| Corpus | Deduplicate and read ahead | 10,064 | 14.6 | 9.360 | 9.674 |
| Corpus | Read ahead | 62,084 | 53.9 | 9.462 | 9.783 |
| Corpus | Deduplicate across tiles | 10,064 | 14.5 | 9.378 | 9.693 |
| Corpus | Deduplicate within tiles | 38,720 | 41.3 | 9.472 | 9.784 |

The unchanged manual reader needed 785.8 ms on the first run and 85.4 ms on the repeat. This makes first use an unreliable control for later reads. Relative to the repeat, grouping with read-ahead saved 79 ms of prompt time on the manual and 58 ms on the corpus. Opening plus prompt improved by 0.81% and 0.60%. Grouping alone was slower than the warm control on the manual. All output and logit hashes matched within each text. An earlier corpus sequence rebuilt weights after transfer revalidation. We excluded all five trials and reran the sequence. These are one-pair screens.

### First access to token and lexical data

The physical input test reads the actual EXL3 token and eight-bit lexical tables, 128 rows per trial. Each trial uses a fresh synthetic token sequence and repeats that sequence twice, the last time with the original code. This gives many more distinct lookups than typical prose. Every candidate must match all 1,310,720 output floats byte for byte. The test rotates the six schedules through every position. It does not force file eviction or measure physical storage traffic.

The first three timings are medians in milliseconds. The mean and change columns use the first pass only. Peak concurrency counts active calls or four-row batches, including blocked reads. Hints are successful vector advisory calls divided by attempts on first passes. Each call suggests 64 lexical ranges before normal reads.

| Method | Trials | First | Repeat | Original recheck | First mean | Change | Peak | Hints |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 12 | 34.83 | 2.53 | 2.48 | 34.94 | +0.00% | 6 | — |
| 12 workers | 12 | 25.52 | 1.98 | 2.55 | 25.52 | -26.95% | 12 | — |
| 32 workers | 12 | 21.64 | 1.74 | 2.52 | 21.63 | -38.10% | 32 | — |
| Hint 4 rows | 12 | 21.79 | 3.82 | 2.57 | 22.02 | -36.97% | 6 | 384/384 |
| Hint all rows | 12 | 22.56 | 3.32 | 2.50 | 22.33 | -36.10% | 6 | 384/384 |
| 24-row lead | 12 | 22.14 | 3.70 | 2.56 | 21.93 | -37.22% | 6 | 384/384 |

The 32-worker version reduced first-read time in both runs. It also improved repeat reads, where the three vector-hint schedules all lost time. All 72 groups matched the original implementation on both passes. Advance bounded concurrency to ordinary prompts. These trials cannot establish a full-request speedup.

### Checking overlap of input reads and draft work

Interruption and replay results cover a separate reader and a read on the submitting thread while the GPU computes draft scores. Each scenario compares serial generation, ordinary prediction and forced extension. The digest includes the target logits, sampled IDs and final seed after each draw. Reused rows and rejected pairs include replays. Token counts are per reply.

| Where inputs are read | Scenario | Tokens | Reused rows | Rejected pairs | Forced interruption |
|---|---|---:|---:|---:|---|
| Worker | Greedy | 48 | 270 | 30 | Cancel and read failure |
| Worker | Sampled | 48 | 270 | 39 | Cancel and read failure |
| Worker | JSON grammar | 48 | 246 | 18 | Cancel and read failure |
| Worker | Synthetic image | 48 | 270 | 36 | Cancel and read failure |
| Worker | 3,652-token prompt | 24 | 90 | 12 | Rewind only |
| Inline | Greedy | 48 | 270 | 30 | Cancel and read failure |
| Inline | Sampled | 48 | 270 | 39 | Cancel and read failure |
| Inline | JSON grammar | 48 | 246 | 18 | Cancel and read failure |
| Inline | Synthetic image | 48 | 270 | 36 | Cancel and read failure |
| Inline | 3,652-token prompt | 24 | 90 | 12 | Rewind only |

The worker was held while cancelling. Inline cancellation ran after command submission. Both readers also received an injected lexical read error on the forced-extension path. The short checks required a fresh reply after a reset as well as a matching rewind. The long checks used a 2,304 MiB expert cache and the short checks used 4,096 MiB. No recovery trial contributes to timing.

### Scheduling reads during a draft

These matched screens use one signed build per comparison. Each row gives the mean per trial in seconds. Total covers opening, prompt and reply, and excludes tokenization and scheduled rest. The faster count compares each run against its own control. A single pair is provisional.

Trials for mixedinputs

| Schedule | Runs | Open, s | Prompt, s | Reply, s | Total, s | Change in total | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 2 | 0.733 | 2.421 | 3.284 | 6.439 | +0.00% | 0 |
| stage | 2 | 0.828 | 2.297 | 3.129 | 6.254 | -2.86% | 1 |
| inline | 2 | 0.770 | 2.293 | 3.095 | 6.158 | -4.35% | 2 |

The stage row reads lexical inputs on a worker and joins before consuming them. The inline row issues the reads on the submitting thread while the GPU computes its proposal. The first control was unusually slow in drafting. All 238 proposed input rows were reused in both alternatives, with the same samples, passes and logical expert reads. This is the earlier predictor. The integrated version needs its own comparison.

### Inline input reads with the integrated predictor

These matched screens use one signed build per comparison. Each row gives the mean per trial in seconds. Total covers opening, prompt and reply, and excludes tokenization and scheduled rest. The faster count compares each run against its own control. A single pair is provisional.

Trials for actualReads

| Schedule | Runs | Open, s | Prompt, s | Reply, s | Total, s | Change in total | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| inline | 8 | 0.722 | 1.985 | 2.426 | 5.132 | -2.50% | 5 |
| base | 8 | 0.747 | 2.025 | 2.492 | 5.264 | +0.00% | 0 |

Both arms used early residency and the 32-page selector. We reversed the order for each of the four prompts on the second pass. Inline reads reused 796 rows while the GPU computed scores. Both modes drew the same token IDs with matching passes, expert misses and logical bytes. All eight generation times improved by 26 to 114 ms, with a median reduction of 68 ms. Pooled decode rose from 50.96 to 52.35 tok/s. Draft time moved by less than 3 ms in every case. The median change in opening plus prompt plus reply was a reduction of 45 ms. Five requests improved and the three losses were 1, 4 and 19 ms. The method starts only after the first token, so differences before that point are noise.

### Token reads during prediction

The GPU scores draft vocabulary pages while the same CPU thread reads the sixteen lexical rows for that token. Verification reuses both the embedding and those rows. This works only with the compact draft selector. Other devices, serial generation and larger prompt batches keep their original input paths.

Ten recovery trials checked greedy decoding, seeded sampling, grammar constraints, an image and a long text. Serial and predicted runs matched the earlier target logits, selected IDs, updated seeds and pass counts for each mode. Rewinding and reopening agreed. In short cases we interrupted a submitted prediction or injected a read failure. The five predicted trials reused 471 input rows across all attempts, including replays. The timing runs had no digest collection.

Automatic settings on the Duo used the public Swift session, six-bit prepared dense weights, a 4 GiB expert cache and an 8,192-token context. Time includes opening, tokenization and generation. The second round reversed the order within each pair. A positive saving indicates less elapsed time with inline reads.

| Round | Prompt | After first token, original, s | After first token, inline, s | Saving, ms | Whole request saving, ms |
|---|---|---:|---:|---:|---:|
| inputSix | code | 3.095 | 3.042 | +53 | +722 |
| inputSix | writing | 3.807 | 3.581 | +226 | -15 |
| inputSix | list | 2.100 | 2.087 | +13 | +445 |
| inputSix | proof | 2.645 | 2.611 | +34 | +128 |
| inputSixFlip | code | 3.083 | 2.970 | +112 | +105 |
| inputSixFlip | writing | 3.899 | 3.703 | +197 | +73 |
| inputSixFlip | list | 2.139 | 2.096 | +43 | +30 |
| inputSixFlip | proof | 2.837 | 2.764 | +73 | +166 |

All eight pairs finished generation sooner after the first token. The median saving was 63 ms, ranging from 13 to 226 ms. Mean time after the first token fell from 2.951 to 2.857 s (3.18%). The predicted replies reused all 812 eligible rows. Whole requests improved in seven pairs and took 15 ms longer in one. Opening and prompt timings varied before this optimization could run. The first round resumed with a fresh warm-up after a transfer recheck and a failed profile or output guard, retaining the first two pairs. The uninterrupted reverse round saved 3.55% after the first token and 1.67% overall. The two additional serial comparisons reproduced all 256 sampled IDs and final seeds. Code took 5.46 s versus 8.31 s serial, and writing took 6.38 s versus 7.90 s serial. These last two comparisons include the whole predictor. All twenty trials also matched the earlier output and seed records. iEXL3Lab removed its isolated six-bit prepared weights.

### Reading new text with up to 32 workers

Passages and timings cover eight 1,536-token prompts from the project source and documentation. Both readers used the same executable, files, prompt scheduler and 1,536 MiB expert cache. The existing dispatch loop processes independent rows. The new loop lets up to 32 workers fetch another row as soon as they finish one. Both avoid concurrent writes to the same row.

Each reader ran first on four passages. The order was fixed before measuring to balance the number of new 16 KiB regions addressed by each set. Regions count logical offsets. iOS controls file caching, so neither the number of physical page reads nor the cache temperature is known. The first and second rows for a given reader use different passages. The pooled result compares both readers on the same passages.

| Run order | Reader | New regions in first reads | Input, ms | Prompt, s | Open + prompt, s |
|---|---|---:|---:|---:|---:|
| First | Existing | 49,160 | 228.02 | 4.645 | 4.935 |
| First | Up to 32 | 51,460 | 149.67 | 4.707 | 4.980 |
| Repeat | Existing | 0 | 34.83 | 4.416 | 4.691 |
| Repeat | Up to 32 | 0 | 35.21 | 4.434 | 4.711 |
| All | Existing | 49,160 | 131.42 | 4.531 | 4.813 |
| All | Up to 32 | 51,460 | 92.44 | 4.571 | 4.845 |

| Passage | First reader | First input, ms | Repeat input, ms | Change in prompt, ms | Change in open + prompt, ms |
|---|---|---:|---:|---:|---:|
| math1 | Existing | 237.71 | 31.96 | -212.22 | -276.55 |
| math0 | Up to 32 | 114.79 | 33.19 | +437.41 | +430.87 |
| compare1 | Up to 32 | 198.14 | 32.83 | +204.16 | +201.93 |
| compare0 | Existing | 219.21 | 35.42 | -197.30 | -191.93 |
| how0 | Up to 32 | 146.07 | 35.25 | +141.30 | +146.39 |
| how1 | Existing | 210.77 | 40.11 | -184.19 | -179.92 |
| api1 | Existing | 244.39 | 33.35 | -252.09 | -249.90 |
| api0 | Up to 32 | 139.67 | 38.04 | +381.55 | +375.54 |

Changes compare the new reader with the existing one. Negative means less time. Prompt time includes the input step. Opening and prompt together exclude tokenization and scheduled rest. All eight pairs agreed on logits, sample IDs, cache counters and logical reads. Thermal retries numbered 0, transfer retries 0 and unplanned cooling took 0 seconds.

On first use the new workers saved 78 ms in the input step across separate passages, while open plus prompt took 45 ms longer. Repeated reads had similar input costs. The pooled comparison across all eight passages saved 39 ms on input and lost 32 ms on the full request. Read wait rose 58 ms on average, which can overlap GPU work. Every passage finished sooner on the second reading, whichever method ran second. Keep the existing scheduler.

### Using earlier text to suggest tokens

Could the CPU avoid a GPU draft by copying the continuation of an earlier matching phrase? The history replay used 2,714 recorded token IDs from 13 Duo replies. Each lookup searched only the existing prompt and the reply so far. We tested 512 and 8,192 tokens of history, eight minimum match lengths, and two ways to break ties. One takes the most recent match. The other stops as soon as the longest matches disagree.

These examples use the second rule with 8,192 tokens of history. An opportunity can suggest one to three tokens. The last three columns use the original verification boundaries of the C11, prose and key retrieval replies, where we recorded those boundaries. A correct token advances the block. The first wrong guess ends the block.

| Minimum match | Opportunities across replies | Wrong first guesses | Passes affected | Previously committed rows | With copy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 729 | 258 | 151 | 502 | 369 |
| 3 | 510 | 162 | 112 | 380 | 284 |
| 4 | 359 | 97 | 92 | 313 | 240 |
| 6 | 204 | 39 | 47 | 171 | 134 |
| 8 | 130 | 27 | 34 | 125 | 103 |
| 12 | 64 | 10 | 17 | 62 | 50 |
| 16 | 32 | 5 | 8 | 30 | 26 |

All 32 policies would have advanced fewer rows at the affected recorded boundaries. We retained the learned predictor. Matches overlap and different block lengths change later boundaries, so these counts do not measure throughput. No text was shared across requests.

### Six-bit TensorOps panels on the automatic profile

The Duo measurements and score digests use the same EXL3 checkpoint, 8,192-token context, about 4 GiB of expert cache allocated automatically and six-bit dense weights. The automatic planner kept the four-bit native vocabulary head and the same routed experts. The control multiplies one 32 × 32 output tile per group. The two candidates reuse inputs and weights for four tiles, covering 64 × 64 outputs. The adjacent variant loads two neighbouring weight vectors in each thread.

The 14 correctness trials hashed all output scores. All variants agreed with serial sampling at the same prompt and length, including every recorded seed. The two panels ran their embedded byte check on the 3,652-token prompt.

| Prompt tokens | Draws checked per trial | Correctness trials | Six-bit panel dispatches when active |
| ---: | ---: | ---: | ---: |
| 627 | 24 | 4 | 345 |
| 3,652 | 24 | 3 | 1,619 |
| 4,067 | 24 | 5 | 1,619 |
| 4,067 | 48 | 2 | 1,619 |

The two longer retrieval checks reproduced all 47 emitted tokens, the text and the final seed from the earlier serial test. The new serial and predicted runs also matched on all 48 scored draws including stop. The earlier test did not record those scores.

The separate timing runs used 48 trials without score hashing. Each row compares the same prompt and reply limit in the same round. Negative time changes are faster. Percentages compare means except for the median of the individual first-token changes. Open plus prompt ends at the first token. The whole request includes all generated tokens, including time after the first token. Some trials appear in multiple comparisons.

| Comparison | Prompt | Reply limit | Pairs | Control first | Prompt time | Open plus prompt, ms | Mean | Median pair | Wins | Whole request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generic loading | 3,652 | 12 | 4 | 2 | -14.73% | 11,953 → 10,304 | -13.80% | -14.88% | 4 | -13.08% |
| Adjacent loading | 627 | 12 | 4 | 2 | -2.78% | 4,997 → 4,873 | -2.47% | -2.98% | 3 | -1.52% |
| Adjacent loading | 3,652 | 12 | 4 | 2 | -18.26% | 11,953 → 9,945 | -16.80% | -17.33% | 4 | -16.37% |
| Adjacent loading | 4,067 | 12 | 4 | 2 | -17.90% | 13,250 → 10,959 | -17.29% | -15.78% | 4 | -16.60% |
| Adjacent versus generic | 3,652 | 12 | 4 | 2 | -4.14% | 10,304 → 9,945 | -3.48% | -2.96% | 4 | -3.78% |
| Reuse, adjacent panels | 3,652 | 12 | 4 | 2 | -1.32% | 10,170 → 9,967 | -2.00% | -2.06% | 3 | -1.92% |
| Reuse, adjacent panels | 4,067 | 12 | 4 | 2 | -1.73% | 11,151 → 10,959 | -1.72% | -0.86% | 3 | -2.64% |
| Prediction, adjacent panels | 3,652 | 12 | 4 | 2 | -2.62% | 10,306 → 9,967 | -3.29% | +1.27% | 1 | -2.18% |
| Prediction, adjacent panels | 4,067 | 12 | 4 | 2 | +2.88% | 10,746 → 10,959 | +1.98% | +2.00% | 1 | +0.96% |

iEXL3Lab accepted trials only at nominal temperature at both ends. The timing records include 3,741 s of cooling and 0 accepted trials after a thermal retry. Scheduled rest and cooling are excluded from request latency. The isolated six-bit preparation files were removed after the study.

Keep the adjacent loads on A20 Pro. They improved time to first token in 11 of 12 pairs, including all eight long pairs. The 627-token case saved 11.56% of measured GPU time and 2.47% to first token. Most of its latency was outside the GPU. Keep lexical buffer reuse as well. Prediction took longer to reach the first token in six of eight long pairs. For 3,652 tokens a single 10.94-second serial prefill lifted the serial mean. The median paired cost of predicting was 123 ms there and 213 ms on retrieval. These are short, 12-token replies.

### Checking the choice of dense projection kernel

iEXL3Lab tested 156 isolated projections and 24 five-bit cases on the same Duo build. Synthetic inputs covered repeated sizes, different magnitudes and partially filled tiles. Each case compared output bytes and a guard row against the 32 × 32 TensorOps control. iEXL3Lab timed only matching kernels, rotating the order over six measurements. The table sums per-case medians for the subset of at least 128 input rows, before weighting by actual use.

| Dense weights | Cases | At least 128 rows | Fastest tested layout | GPU time vs 32 × 32 |
| --- | ---: | ---: | --- | ---: |
| 4-bit | 24 | 13 | 64 × 64 default | -50.58% |
| 5-bit | 24 | 13 | 64 × 64 default | -45.45% |
| 6-bit | 64 | 48 | 64 × 64 paired | -51.49% |
| 8-bit | 36 | 24 | 32 × 64 | -47.47% |
| FP16 | 32 | 21 | 64 × 64 default | -53.06% |

All 16 tensor layouts matched the reference in every recorded case. The regular SIMD kernel differed in every case. This comparison checks bit equality only. It gives no reason to switch the smaller inputs that currently use SIMD to TensorOps.

The five-bit result illustrates why each width needs its own test. The default 64 × 64 panel took 23.34 ms across the 13 larger shapes, compared with 42.78 ms for the 32 × 32 control. It also beat the paired loader in all 13 cases. The shallower 32 × 64 panel took 23.69 ms. The two leaders are close enough to warrant testing both in full requests.

The first six-bit implementation test had a confound. Its generated paired loader forced loop unrolling and reorganized the tile loads. On the first 16 cases the generic panel took 29.45% less GPU time than that implementation. The repeated test used the exact paired template from the request study. It placed first on summed medians in all four sets. Only the repeated build contributes to the table above.

#### Weighting the timings by the work in an actual prompt

The derived launch counts reproduce the counters from all 62 six-bit trials. The 35 six-bit, ten eight-bit and nine FP16 dimensions cover the three prompt lengths with prediction. Multiplying the medians by launch counts gives an estimate for isolated projections. These times exclude routing, synchronization and I/O. They cannot be added to wall time.

| Prompt | Weights | Calls | Current, ms | Best uniform layout | Best, ms | Further saving with perfect per-size choice, ms |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 627 | 6-bit | 345 | 325.07 | 64 × 64 paired | 325.07 | 2.56 |
| 627 | 8-bit | 2 | 8.49 | 64 × 64 default | 4.32 | 0.16 |
| 627 | FP16 | 2 | 4.66 | 64 × 64 default | 4.66 | 0.14 |
| 3,652 | 6-bit | 1,619 | 2,048.57 | 64 × 64 paired | 2,048.57 | 5.04 |
| 3,652 | 8-bit | 8 | 50.79 | 32 × 64 | 26.18 | 0.00 |
| 3,652 | FP16 | 128 | 57.02 | 32 × 64 | 55.56 | 0.82 |
| 4,067 | 6-bit | 1,619 | 2,173.99 | 64 × 64 paired | 2,173.99 | 6.33 |
| 4,067 | 8-bit | 8 | 54.69 | 32 × 64 | 29.20 | 0.00 |
| 4,067 | FP16 | 128 | 59.27 | 32 × 64 | 58.58 | 1.56 |

For six-bit weights, choosing a different kernel for each size saved at most 6.34 ms using the same measurements for selection and scoring. When the first three repetitions selected a kernel and the last three scored it, the 3,652-token estimate saved 6.73 ms. Reversing those halves lost 12.45 ms. Keep the paired six-bit layout and the current four-bit and FP16 choices. Whole requests at the optional five- and eight-bit settings need separate checks. No change to those settings follows from these projections.

### Replaying accepted recurrent updates

On the 35B model, 30 layers each maintain 32 recurrent matrices of 128 × 128 FP32 values. Saving a full set costs 60 MiB of writes. During speculative verification the current engine writes the state after the first token and again at the end. On a partial acceptance it sometimes also needs another GPU pass to reconstruct the committed state.

Two research kernels record the key, decay and residual from the existing update. This takes 6,176 floats per row in each layer. The next invocation applies the accepted rows in their original order before working on new inputs. Each layer alternates between two update buffers so the next set of writes cannot overlap the data other SIMD groups are still reading. Saving a prompt first applies any outstanding changes. A successful rewind or reset discards the pending rows.

| Approach | Full states retained | Change in allocated rollback bytes | Estimated reduction in writes |
| --- | ---: | ---: | ---: |
| Existing verification | 2 | — | — |
| Swap on full acceptance, replay only on rejection | 2 | +1.88 MiB | 31.54% |
| Carry accepted updates after every verification | 1 | −58.12 MiB | 49.46% |

The write model uses 662 verification blocks, including 231 rejections, from 14 previously measured six-bit replies. It counts only the storage instructions for recurrent state and the new update buffers. Both alternatives are charged for writing proposed rows even if they are rejected. The estimate charges the original path for no extra replay and both candidates for the maximum number of full stores consistent with the counters. The allocation calculation assumes four-row verification and excludes driver rounding. Neither percentage measures DRAM traffic or predicts elapsed time.

A host fixture ran the shader update formulas with explicit 32-lane reductions. All 540 two-block cases matched, including every possible acceptance length for widths two through four, followed by one through four rows. Corrupting a saved key, decay or residual changed the comparison in all 135 injected cases. The unsigned iOS test bundle includes a separate GPU check of every state after each commit and of the following outputs. The compiler on the phone can still round the arithmetic differently. Both alternatives stay outside the engine pending those comparisons, serial target-logit checks and timed trials.

### Keeping several blocks of updates

The extended replay model separates two kinds of evidence. On the same 14 six-bit replies, 59 of the 231 rejections accepted at least one draft token before the mismatch. Each required an additional full state write in the original implementation. That adds 3,540 MiB across the replies to the conservative baseline above. The aggregate counters do not reveal the order of the blocks.

Four older four-bit Duo replies did have enough information to reconstruct the order. The recovered schedules matched the original proposal, filtering, comparison and acceptance counts. All 8,760 layer widths matched an independent trace of expert requests. The following counts cover 219 passes, including 68 ordinary one-row steps.

| Recurrent state strategy | Full state writes | Rows replayed from the log | Reduction in bytes written for states and logs |
| --- | ---: | ---: | ---: |
| Current implementation | 380 | 0 | — |
| Swap the candidate on full acceptance | 237 | 40 | 36.65% |
| Carry only the previous block | 182 | 435 | 50.65% |
| Extend up to four rows | 167 | 459 | 54.60% |
| Extend up to eight rows | 108 | 671 | 70.13% |
| Extend up to twelve rows | 93 | 878 | 74.07% |

The engine can keep an earlier state and append updates if the entire proposed block fits. It replays every retained row when the next block starts. Moving from eight to twelve slots saves 15 full writes but adds 207 row replays. The eight-row variant is the first longer log worth checking on the Duo. The verification width stays at four. A checkpoint forces consolidation, and restoring an earlier prompt discards outstanding updates.

The synthetic checks matched after 1,323 steps, including 45 resets and 63 explicit consolidations. The collector also checked feasible acceptance counts against exhaustive enumeration of 2,001 small histories. These write counts exclude reads and other intermediate buffers. They cannot establish a speedup.

On the Duo, the candidate swap, single-block log and eight-row log matched serial sampling on all 280 target vectors, tokens and post-draw seeds across code, writing and the 3,652-token prompt. Logs of four and twelve rows also matched all 256 draws for code and writing. Each predicted path saw the same expert misses and verification outcomes as the current predictor.

The first 32 timed runs used the automatic six-bit profile, 4 GiB cache and 128 generated tokens. Each variant occupied each position in a four-run round once per prompt. All runs began and ended at nominal thermal status. These are medians of the eight within-round percentage changes, with negative numbers indicating less time.

| How state is retained | Code after first token | Writing after first token | Faster replies after first token | Entire request, both prompts |
| --- | ---: | ---: | ---: | ---: |
| Full candidate on acceptance | −1.40% | −0.92% | 8/8 | −2.20% |
| Previous block only | −1.32% | −1.61% | 8/8 | −2.93% |
| Up to eight rows | −2.64% | −1.56% | 7/8 | −0.64% |

One unusually slow code control took 3,662 ms after the first token. The other three took about 3,000 ms. Including all four, the eight-row version reduced the sum of those times by 7.65%. The median change better represents the individual pairs. The timings do not establish which size to use for other prompts.

Two more rounds on each prompt compared log lengths directly. All three passed the full-logit, seed and token checks. These are changes in summed wall time across four matched pairs per length. Each request includes opening the session and returning the first token.

| Retained updates | Code after first | Writing after first | Faster after first | Combined after first | Whole request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | −0.71% | −5.01% | 3/4 | −3.11% | −0.16% |
| 8 | −0.79% | −4.49% | 4/4 | −2.85% | +0.36% |
| 12 | −1.57% | −2.85% | 4/4 | −2.29% | +1.12% |

The longer logs save more full matrix writes but also repeat more arithmetic. Variation during session setup is large enough to reverse the ranking for a whole request. Every log-only variant already replaces the full rollback matrix and projection buffers with two short logs and a four-byte placeholder per recurrent layer. At reply end the median paired footprint differences were −44.94, −43.99 and −29.16 MiB, respectively. These samples cover the whole process. They can differ from the change in requested buffer sizes. A separate build removes the placeholders and combines the recording, replay and append kernels.

The complete on-device record contains 39 checks and 68 timed requests. The 39 checks recorded 944 serial decisions and 3,320 decisions with prediction. All 3,320 matched their corresponding serial logits, token and seed. Timed runs kept the same sampled IDs and final seed. The list accepted all 95 draft tokens. The reasoning prompt rejected a proposal in 10 of 45 speculative blocks. Those cases give different costs for retaining and replaying state.

The direct comparison below uses two timed rounds of each of code, writing, list and reasoning. Each cell compares the sum of the variant’s times to the sum of its paired control times. The control was shared across variants. Memory is the median paired difference in process footprint after the reply.

| Retained updates | List after first | Reasoning after first | Faster after first, all four prompts | All after first | Whole request | Footprint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | −0.91% | +0.65% | 5/8 | −1.83% | −0.09% | −59.0 MiB |
| 8 | −0.92% | −0.78% | 8/8 | −2.02% | −0.53% | −52.1 MiB |
| 12 | +0.34% | +1.27% | 5/8 | −0.98% | +4.36% | −47.4 MiB |

Across both series eight updates improved 15 of 16 generation intervals, with a median reduction of 1.92%. It improved only seven of the 16 whole requests. Ten of the 16 trials ran before their control. The more reliable reason to test this in the combined engine is the memory saving. A second implementation uses a single verification kernel for an empty or partially filled log and has to pass its own tests.

#### Verification and rollback under forced rejections

The forced-state diagnostic saved a 52-token prompt, then ran a known serial continuation. It supplied that same prefix to each verification block and deliberately substituted a wrong token at each possible rejection point. The nine cases cover every committed length at widths two, three and four. Six end in rejection.

The current verifier and all five alternatives matched the serial sequence of full logits, sampled IDs and seeds for all 20 decisions. The diagnostic compared the 30 recurrent matrices, convolution histories, final logits and previous draft input after saving a checkpoint. It then forced another rejection, restored the checkpoint, advanced again and checked the state. Four rewinds, cancellation with pending work, reset and the subsequent 24-token reply all passed for every path. These checks cover one short greedy prompt. Their wall times include hashing and forced work.

#### Combining recurrent kernels

The isolated GPU tests use three synthetic input sets on the physical phone. Each set covers four input shapes and 14 output shapes, including single-token decode with a pending log and verification with a log near its limit. All 162 comparisons matched the original buffers and guard bytes. Time changes below compare sums of per-shape GPU medians.

| Change | Faster cases | GPU time change |
| --- | ---: | ---: |
| Convolution and normalization, one value per thread | 10/12 | −7.44% |
| Convolution and normalization, four channels per thread | 11/12 | −8.60% |
| Convolution and normalization, 128 threads sharing a head | 12/12 | −11.15% |
| Place adjacent state rows for each head together | 17/42 | +4.22% |
| Group four SIMD groups together | 16/42 | +5.16% |
| Compute the output gate in the state kernel | 13/42 | +11.51% |

The best change saved an average of 1.31 microseconds per layer. At 30 layers, summing those savings gives about 39 microseconds per pass, before any effects on scheduling. The three output changes all increased GPU time.

### Predicting whether an entire expert layer is ready

The forecast replay asks whether reading one more expert in advance could eliminate the last outstanding read for a layer. For each of four prompts we fit the scores on the other three, holding out the same prompt at both cache sizes. The first score estimates the probability of needing each proposed expert. A second estimates whether every missing expert appears somewhere in the proposed list. The selector considers each prefix in descending score order and gives an extra benefit to covering a whole layer. The thresholds target the original number of forecasts on the training traces.

| Cache | Selector | Forecast reads | Demand reads left | Layers with demand | Total requests |
| --- | --- | ---: | ---: | ---: | ---: |
| 5,120 MiB | Current | 4,095 | 3,781 | 2,686 | 7,876 |
| 5,120 MiB | Rank alone | 4,104 | 3,650 | 2,613 | 7,754 |
| 5,120 MiB | Rank and layer coverage | 4,124 | 3,668 | 2,528 | 7,792 |
| 2,304 MiB | Current | 12,851 | 10,766 | 5,072 | 23,617 |
| 2,304 MiB | Rank alone | 12,830 | 10,565 | 5,042 | 23,395 |
| 2,304 MiB | Rank and layer coverage | 12,758 | 10,692 | 4,758 | 23,450 |

Each cache size covers 8,541 layer calls on earlier four-bit runs. Coverage here values avoiding a demand call as highly as avoiding one read. It leaves about 6% fewer layers with demand than the current policy. Ranking alone uses fewer total reads. The replay holds cache contents fixed and cannot estimate queue contention, work overlap or execution time. The lab implementation needs only the supplied routes and layer index. Its coefficients were fitted again on all eight traces. Independent C++ replay matched each original control mask. Rounding changed aggregate issue counts by up to three per cache size and variant.

### Cache and speculation ideas screened by replay

| Experiment | Outcome on historical Duo traces | Decision |
| --- | --- | --- |
| 36 cache replacement variants | At a projected 4 GiB, the best aggregate result saved 23 of 10,413 reads from cold or 40 of 10,578 with preload. Choosing on three prompts increased calls requiring demand reads on the held-out prompts with preload. | Keep the current policy. |
| 96 ways to copy history into spare draft slots | Neither historical shortlist required fewer target passes under any rule. Only two of 14 additional tokens matched in the most aggressive case. | Skip the extra lookup during generation. |
| 60 ways to branch on the second draft token | The held-out checks added three branches and accepted none. Partial rollback rose from 14 to 17 for each shortlist. | Skip this branch. Choosing an alternate first token is a separate test. |
| 360 rules for a second choice at the first draft position | After fitting on the other three replies, the first capture saved three passes and 0.63% of modeled work at zero branching overhead. The second saved three passes but used 0.02% more work. | Test the most selective branch on the phone. Lower pass counts can still mean more work per pass. |

These screens reuse four replies. The eviction replay counts requests, and the speculation replays estimate work from saved choices. None measures elapsed time or generalizes to untested conversations.

The first-position study used the current shortlisting thresholds with two earlier 4-bit captures at 5,120 MiB. It tried adding a second candidate after the first proposal passed, using both candidates when the first failed, and using their relative confidence or total probability to choose. The model charged 30.36, 36.72, 44.70 or 52.52 ms by target width, plus 1.90 ms per proposed token. Adding 1 ms per branch left a 0.53% saving in one capture and a 0.19% cost in the other. The extra rows and state repairs need a physical check before changing the automatic profile.

### Invalid draft candidates

A single unusable draft score used to end a reply. The engine now declines a proposal if any of its shortlist entries has a nonfinite score or an out-of-range token ID. The first position falls back to a normal target step. At later positions, the target can still verify the preceding guesses. Errors from the target and GPU submission still propagate.

The 12 physical Duo checks used a 510-token prefix, 8,192-token context, 16-bit KV and a 2,304 MiB cache. iEXL3Lab injected a fault into the last shortlist entry after GPU completion. To reach a selected later row it forced the earlier proposals to qualify. The controls used the same target without those faults.

| Sampling | Verified draws per run | Serial passes | Bad first proposal | Bad second | Bad third |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy, nonfinite score | 20 | 19 | 19 | 13 | 10 |
| Random, invalid ID | 24 | 23 | 23 | 15 | 13 |
| Grammar, nonfinite first score or invalid third ID | 48 | 47 | 47 | — | 29 |

Each run matched the digest of all target score vectors, drawn token IDs and seeds. Restoring the prompt and starting over after cancellation and reset gave identical results. A separate greedy prediction control took 11 passes. These are recovery checks. Forced qualification makes pass counts unsuitable for comparing speed.

### Closing a session and reopening immediately

The first prompt can ask Metal to make the file-backed weights resident. Closing the engine used to wait for that request to return, even after cancellation. The engine now shares the request and its buffer references with the background task. The last owner ends residency. Each mapped buffer keeps its own file mapping alive.

iEXL3Lab held the request open through engine destruction during early cancellation, late cancellation and a cache reduction. Each request ended exactly once after release. Three additional checks covered a reduction and two ways to skip residency. All six matched every one of the 248,320 prompt scores against a new session and all 128 generated token IDs against serial generation. These checks simulated a stalled request. They did not suspend iOS.

A separate fixed-cache run stopped three times because the next session sometimes had less room. A diagnostic build recorded the actual allocations and still required output equality. The table shows the second cache in whole MiB for a 4,096 MiB request, after resetting and replaying the prompt on the first session. A full allocation rounds down to 4,095 MiB in whole expert slots.

| First session | Immediate | Wait for the residency request | Sample memory for about a second first |
| --- | ---: | ---: | ---: |
| Cancel near 10% | 3,168 | 3,172 | 4,095 |
| Cancel near 85% | 3,114 | 4,095 | 4,095 |

No weight request remained at close in any of these six trials. Metal reported about 1 MiB allocated, down from 6,062 MiB. In the delayed late-cancellation trial the app's available memory rose from 2,429 MiB at close to 5,912 MiB 36 ms later. The original planner still applied its first reading after it had loaded the weights. This explains the shortfall even when waiting for residency. The separate reduction and two refusal paths each reopened with 4,095 MiB. These are four-bit, 4,096-token-context diagnostics. They do not measure throughput or predict how often an app user will see the problem.

The next 16 trials used one signed binary. With reused file-backed weights, the revision refreshes the initial estimate if available memory has risen. It deducts all Metal bytes without file backing and still obeys both current process headroom and the device's recommended working set. The workspace reserve and requested maximum stay the same. No sleep was added.

| Test | Original cache, MiB | Revised cache, MiB |
| --- | ---: | ---: |
| Immediate reopen after early cancellation, two rounds | 3,177 both times | 4,095 both times |
| Immediate reopen after late cancellation, two rounds | 3,811 and 4,095 | 4,095 both times |
| Initial reading artificially capped at 3,456 MiB for cache sizing | 2,744 | 4,095 |
| Pressure and two ways to refuse residency | — | 4,095 in all three |
| Request held through engine destruction, two cancellations and one trim | — | 4,095 in all three |

All 16 compared every prompt score against the reset session and matched the 128 serial token IDs. None needed to trim the second cache. The held cases included synchronizing the test harness with the worker before measuring close, so their durations do not measure cancellation latency. The refreshed budget is enabled for reused weights on the A20 Pro with the 35B model dimensions. It acts after choosing precision and batch size.

### Does an immediate reopen also lower precision?

The next-profile diagnostic measured what the automatic 8,192-token planner would choose after a 24-token code or writing reply. The previous session used either serial or predicted generation. Within a prompt all four trials matched every target score, token ID and final seed. The diagnostic recreated initialization through the decision point, then stopped before loading a second set of weights.

| First session | Available immediately, MiB | At native selection, MiB | Tokenizer and window, ms | At selection with tokenizer, MiB |
|---|---:|---:|---:|---:|
| Code, serial | 2,340 | 5,799 | 134 | 6,055 |
| Code, predicted | 2,931 | 5,324 | 140 | 6,055 |
| Writing, serial | 2,377 | 4,759 | 149 | 6,055 |
| Writing, predicted | 2,250 | 5,327 | 137 | 6,056 |

The first two columns of readings come from the direct path. The last two columns come from separate trials with the real tokenizer and context window. Choosing immediately on the direct path would have produced one four-bit plan and three refusals. The actual choice occurs after opening the checkpoint and shader libraries. All eight selected six-bit resident weights and 1,024 rows. Keep this order without adding a timer. The post-cancellation measurements above used a different, fixed profile.

In the fixed four-bit cancellation study, preparing 34 pipelines before selecting the tier took 1.54–4.18 ms. Four of six readings changed by under 1.5 MiB. The other two rose by 66 and 342 MiB. The metadata records which cancellation point ran. Both of the first two queues used early cancellation, including the queue named `compileLate`. The third used late cancellation. All nine comparisons passed and received 4,095 MiB after loading. The timing of this work is too variable to rely on for memory recovery.

### Smaller increases in expert capacity

The capacity replay runs the production replacement policy on saved routes. It covers six different first requests followed by every combination of those same requests. Both end points match the earlier trials of the rule that protects later layers. For this comparison the expert budget is fixed throughout each conversation.

| Expert budget, MiB | Misses on six first requests | Misses on six repeats | Misses on 30 changes of topic | Layers with a miss on changes of topic |
|---:|---:|---:|---:|---:|
| 4,096 | 39,633 | 17,132 | 129,487 | 37,691 |
| 4,352 | 38,282 | 13,692 | 117,321 | 35,655 |
| 4,608 | 37,245 | 10,747 | 106,033 | 33,857 |

Even the first 256 MiB increment reduced misses on every follow-up. At 4,608 MiB the biggest relative change was on exact repeats, down 37.27%. Each miss counts one requested expert that was absent before the layer's early reads. Unused forecasts are excluded. Application speed also depends on overlap, memory pressure and the cost of the first load. The replay alone cannot establish that a larger automatic cache is safe or faster.

### Recovering after attention growth

The test uses the same EXL3 checkpoint and changes the length of the key and value buffers visible to Metal. The model still gets its full configured context. FP16, 8-bit and 4-bit each have their own serial reference. The 8-bit and 4-bit layouts retain a full precision prefix and a circular buffer of recent entries even when the prompt is short.

For each layer the engine reserves an anonymous virtual memory region large enough for the final buffer. It binds a page-aligned span using [Metal's no-copy buffer initializer](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29). The existing GPU work completes before the next evaluation or prediction can extend this span. The allocation remains alive until the engine and all Metal buffers referring to it have released it. If mapping or binding fails, the layer uses a conventional shared buffer and copies the existing prefix. A layer that has switched to copying stays on that path until reset.

Each study trial checks the first response, a retry from the saved prompt, and another response after clearing the session. Short cases also cancel a generation and require recovery after reset. In selected cases a second interruption occurs partway through resizing the layers. A partially resized session must reject sampling until reset. The comparison covers every target logit, sampled token and resulting random seed. It excludes speculative guesses.

Key and value sizes below exclude the pooled index and page rounding. The reported process footprint can lag Metal's release of an allocation. For example, the 510-token case released 23.375 MiB from Metal on reset, including its index, with no change in the immediate footprint sample.

The Duo recovery runs covered 25 trials. Each prediction variant matched its serial control for the complete target logits, sampled token and seed at every step. The table shows the growing variant that releases its buffers on reset. Each row includes a serial control with a full cache. All sizes use the same 8,192-token context and 2,304 MiB expert budget with four-bit dense weights.

| Prompt tokens | KV | Reply | Variants | Draws per reply | Position at end | Full, MiB | At open, MiB | After prompt, MiB | After reply, MiB | After reset, MiB |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 510 | FP16 | Greedy | 6 | 20 | 529 | 176 | 11 | 11 | 22 | 0 |
| 510 | FP16 | Cancel on growth | 3 | 20 | 529 | 176 | 11 | 11 | 22 | 0 |
| 511 | KV8 | Sampled | 3 | 32 | 542 | 133.2 | 40.39 | 40.39 | 46.58 | 0 |
| 512 | KV4 | Greedy | 5 | 14 | 525 | 89.89 | 38.33 | 38.33 | 41.77 | 0 |
| 2046 | FP16 | Greedy stop | 4 | 1 | 2046 | 176 | 11 | 44 | 44 | 0 |
| 2046 | FP16 | Constrained | 2 | 48 | 2093 | 176 | 11 | 44 | 88 | 0 |
| 3652 | FP16 | Greedy | 2 | 24 | 3675 | 176 | 11 | 88 | 88 | 0 |

A stop token ended the first 2,046-token case before the next decode step. A separate constrained reply crossed 2,048 and grew from 44 to 88 MiB. Across all rows, 139 distinct serial reference steps accounted for 1,924 checked steps after including variants and repeats. Four trials forced the copy fallback. Five interrupted growth, including 3 during generation. All 12 trials configured to release on reset dropped the reported KV binding to zero without shrinking the expert cache.

The 8K automatic profile and request times need their own measurements. These recovery cases use a smaller expert budget to make it possible to repeat the cancellation and fallback paths.

### Reopening the EXL3 vocabulary

The Duo vocabulary comparison starts after closing a six-bit session. The first read includes the conversation window. The two prompts use opposite orders. After recording the next memory plan, a separate loop rotates the order of the three readers, with timing limited to constructing the tokenizer. Each construction checks all 248,044 token byte strings and ranks against a separate reference outside the timer.

| Reader | First read after code, ms | First read after writing, ms | Median repeat, ms | Faster repeats vs original |
|---|---:|---:|---:|---:|
| Original Swift string splits | 138.07 | 140.60 | 97.59 | — |
| UTF-8 lines and decimal ranks, Foundation Base64 | 52.55 | 46.47 | 22.22 | 18 of 18 |
| Same scanner with a compact Base64 decoder | 26.96 | 26.85 | 14.93 | 18 of 18 |

The scanner alone saved a median 75.31 ms per paired repeat. Both compact reads finished early enough that the phone still reported only 4,637–4,642 MiB available as native initialization began, compared with about 6,054 MiB for the original reader. All six trials still selected six bits and a batch of 1,024 at every recorded stage. The probe stops before allocating a second set of weights. The effect on a complete open and first text needs a separate test.

### Expert views over the original EXL3 files

Layer bindings covered 31 trials and 7,763,651,712 verified bytes across two GPU passes per trial. Each pass copied every selected payload in full and was checked byte for byte against independent file reads. The offsets include a common prefix for the layer or a separate prefix for each selected expert. Every view is page aligned and remains alive until Metal releases it. Read-only shared views leave the original EXL3 files unchanged. Private views use copy-on-write mappings.

First use includes reading or binding, CPU preparation, command submission and waiting for the first GPU copy. Reuse starts from the same buffers immediately afterward. Footprint and Metal allocation changes are sampled from before binding through the first use. Neither the system file cache nor flash traffic is controlled. Values are medians, with different layers across trials. These checks isolate the storage method from model inference.

| Experts | Method | Trials | First use, ms | Reuse, ms | Footprint change, MiB | Metal allocation change, MiB |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Existing parallel reader | 2 | 6.20 | 1.01 | 11.96 | 7.66 |
| 8 | Read-only mapping per expert | 2 | 8.47 | 0.99 | 4.27 | 7.73 |
| 8 | Private mapping per expert | 2 | 18.66 | 0.94 | 4.27 | 7.73 |
| 8 | Read-only layer mapping | 2 | 140.61 | 0.93 | 4.27 | 243.77 |
| 8 | Private layer mapping | 2 | 203.59 | 0.91 | 4.27 | 243.77 |
| 32 | Existing parallel reader | 1 | 18.63 | 3.03 | 34.95 | 30.62 |
| 32 | Write-combined destination | 1 | 18.19 | 2.98 | 34.95 | 30.62 |
| 32 | Read-only layer mapping | 1 | 139.11 | 2.55 | 4.27 | 243.77 |
| 32 | Layer, all pages advised | 1 | 139.68 | 2.50 | 4.41 | 243.78 |
| 32 | Layer, random advice | 1 | 142.98 | 2.85 | 4.27 | 243.77 |
| 32 | Layer, selected pages advised | 1 | 147.36 | 2.68 | 4.41 | 243.77 |
| 32 | Private layer mapping | 1 | 202.98 | 2.94 | 4.27 | 243.77 |
| 256 | Existing parallel reader | 2 | 106.15 | 9.37 | 249.41 | 245.00 |
| 256 | One contiguous read | 2 | 104.99 | 9.27 | 248.14 | 243.77 |
| 256 | Write-combined destination | 2 | 106.98 | 9.46 | 249.40 | 245.00 |
| 256 | Read-only layer mapping | 2 | 147.82 | 10.14 | 4.27 | 243.78 |
| 256 | Layer, random advice | 2 | 148.22 | 9.88 | 4.25 | 243.77 |
| 256 | Layer, all pages advised | 2 | 156.61 | 9.15 | 4.38 | 243.77 |
| 256 | Private layer mapping | 2 | 196.63 | 9.68 | 4.25 | 243.77 |

Whole-layer mapping made the first eight experts cost almost as much time as a full layer. Advising all pages at 32 experts moved most of that time into setup (135.15 ms), leaving a 4.53 ms first copy. The best current use of this result is a limit on the design. Whole-layer Metal buffers cannot serve as a cheap sparse lookup even though the file pages add little to the measured process footprint. The 40 layers would also account for about 9.5 GiB in Metal allocations before other weights and runtime buffers, exceeding the phone’s 8 GiB recommended working set.

Reading a complete layer in one call won the first order by 3.92 ms and lost the reverse by 1.60 ms. The existing reads let the GPU begin earlier, in waves. Keep that path and compare per-expert views separately for sparse demand.

### Preparing eight direct expert views

Preparation trials covered 38 trials and 607,034,496 verified bytes across two GPU passes per trial. Each pass copied every selected payload in full and was checked byte for byte against independent file reads. All eight mappings are read-only and shared. The existing parallel reader and its write-combined variant allocate normal cache slots. Two passes reversed the ten methods and changed the layers. Six more groups covered all permutations of the reference, direct views and direct views with a vector request.

First use includes reading or binding, CPU preparation, command submission and waiting for the first GPU copy. Reuse starts from the same buffers immediately afterward. Footprint and Metal allocation changes are sampled from before binding through the first use. Neither the system file cache nor flash traffic is controlled. Values are medians, with different layers across trials. These checks isolate the storage method from model inference.

| Experts | Method | Trials | First use, ms | Reuse, ms | Footprint change, MiB | Metal allocation change, MiB |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Existing parallel reader | 8 | 6.63 | 1.00 | 11.96 | 7.66 |
| 8 | Write-combined destination | 2 | 5.69 | 0.98 | 11.95 | 7.66 |
| 8 | Request eight file ranges | 8 | 5.76 | 0.99 | 4.27 | 7.73 |
| 8 | Touch each page | 2 | 7.09 | 1.01 | 4.32 | 7.74 |
| 8 | Touch each page across four workers per expert | 2 | 8.44 | 0.95 | 4.30 | 7.73 |
| 8 | Request Metal residency | 2 | 8.70 | 1.00 | 4.27 | 7.73 |
| 8 | Read-only mapping per expert | 8 | 9.38 | 1.00 | 4.27 | 7.75 |
| 8 | Touch first page of each expert | 2 | 9.74 | 0.96 | 4.28 | 7.73 |
| 8 | Advise individual views | 2 | 10.15 | 0.97 | 4.27 | 7.73 |
| 8 | File cache allowed | 2 | 10.17 | 0.97 | 4.27 | 7.74 |

The vector method allows system caching, issues one `F_RDADVISEV` for the eight page-aligned spans and creates one Metal view per expert. It beat unprepared shared views in all eight groups. It beat the parallel reader in six of eight, saving 11.70% over the combined first uses and 11.46% at the median of paired changes. The two methods with just two trials cannot be ranked against the eight-trial methods by their pooled medians. These timings include fresh cache-slot allocations for the ordinary reader. A working engine has already allocated its slots.

### Preallocated cache slots and small reads

The small-read test covers 1,024 measurements. For each number of missing experts, every method ran once in each of 32 layers and equally often in all eight positions. The 3,840 selected layer and expert pairs are disjoint. Both GPU copies of every selection matched independent reads from the EXL3 files. No system cache flush was attempted.

The cache slots and the argument table for the ordinary reader are ready before timing. A new mapped expert still needs its own view and binding. Times include loading, submission and the first full GPU copy. Each table cell gives the median milliseconds and, after the slash, the percentage change in total time against the parallel reader. Negative is faster. A model request also includes computation and overlap with earlier reads.

| Method | One expert | Two experts | Four experts | Eight experts |
|---|---:|---:|---:|---:|
| Current parallel reads | 1.065 | 1.475 | 2.316 | 4.048 |
| Allow file caching | 1.031 / -7.0% | 1.469 / -10.1% | 2.307 / -4.2% | 4.035 / -3.7% |
| Split each read in two | 1.050 / -5.9% | 1.440 / -11.2% | 2.263 / -5.4% | 3.977 / -4.2% |
| Split each read in four | 1.042 / -6.3% | 1.523 / -8.3% | 2.263 / -4.4% | 3.977 / -3.2% |
| Eight jobs in total | 1.135 / -1.2% | 1.490 / -9.1% | 2.254 / -5.2% | 4.103 / -2.1% |
| Vector advice and reads | 1.068 / -5.7% | 1.444 / -11.6% | 2.246 / -6.5% | 3.939 / -5.3% |
| Read-only views | 1.133 / +0.2% | 1.830 / +11.5% | 3.083 / +29.2% | 5.543 / +34.9% |
| Vector advice and views | 0.986 / -4.5% | 1.450 / -7.8% | 2.255 / +0.6% | 3.951 / +0.3% |

Of the 16 first requests after opening a trial, eight used the current reader and eight used vector advice with views. The table above includes them all. For a second comparison, remove the first layer from each trial for **all** eight methods. This leaves 28 pairs per size and no longer balances every position. Each cell below shows the median paired time change and the number of faster reads out of 28. This is a sensitivity check on the same samples.

| Method | One expert | Two experts | Four experts | Eight experts |
|---|---:|---:|---:|---:|
| Allow file caching | -2.7% / 19 | +1.3% / 10 | +1.3% / 11 | -1.9% / 16 |
| Split each read in two | -0.8% / 15 | +0.0% / 13 | +0.4% / 14 | -0.8% / 16 |
| Split each read in four | -0.2% / 14 | +3.4% / 11 | +2.3% / 12 | -1.4% / 18 |
| Eight jobs in total | +6.0% / 4 | +1.2% / 12 | +0.2% / 13 | +1.8% / 11 |
| Vector advice and reads | -0.2% / 15 | -0.2% / 14 | -0.5% / 16 | -3.0% / 21 |
| Read-only views | +10.7% / 8 | +24.2% / 0 | +37.0% / 0 | +37.5% / 0 |
| Vector advice and views | -5.0% / 22 | -1.4% / 20 | +1.1% / 11 | -0.9% / 14 |

The first-layer cost accounts for much of the apparent gain from splitting or caching. For eight experts the fixed eight-job method performs the same number of reads as the control, yet its total looks 2.1% faster. It lost 17 of 28 pairs after excluding the first layer. Keep the existing split policy. A plain view lost every remaining pair at two, four and eight experts. With advance notice a view saved about 5% for one expert. At that size the control takes about 1 ms, and the test excludes changes to expert bindings in a real forward pass. Requesting the ranges in advance and reading into the regular slots won 21 of 28 eight-expert pairs. That warrants a full-session check before changing file policy.

### Opening a new session

The direct session test starts after model inspection and policy selection, with both six-bit resident stores already prepared. Each trial opens its own session on the Duo. The two prompts use the 8,192-token context, 1,024-row batch, 4 GiB expert cache and 24 generated tokens. No typing-time preparation runs. The OS may retain file pages between trials.

The 14 checks covered 48 serial draws. Every predicted arm matched the corresponding serial scores, token IDs and final seed. The 32 separate timings used the same outputs, passes, cache misses and bytes read within each round. Each method took every position once per prompt.

| Reader | Reader work | Native open | Full open | First token | First text | Full reply |
|---|---:|---:|---:|---:|---:|---:|
| Existing reader | 153 | 682 | 836 | 2859 | 2859 | 3522 |
| Byte and decimal scanner | 54 | 677 | 731 | 2792 | 2792 | 3464 |
| Scanner and direct Base64 decode | 41 | 696 | 737 | 2689 | 2689 | 3349 |
| Direct decode during engine open | 41 | 670 | 670 | 2666 | 2666 | 3328 |

Times are means in milliseconds. Concurrent work can overlap. First-token and reply times include opening. Positive savings in the second table indicate an improvement over the existing reader.

| Reader | Median open saving | Faster opens | Median first-token saving | Earlier first token | Median reply saving | Earlier finish |
|---|---:|---:|---:|---:|---:|---:|
| Byte and decimal scanner | +111.8 ms | 7/8 | +121.5 ms | 6/8 | +120.3 ms | 7/8 |
| Scanner and direct Base64 decode | +112.6 ms | 7/8 | +115.3 ms | 7/8 | +128.8 ms | 7/8 |
| Direct decode during engine open | +134.2 ms | 8/8 | +173.1 ms | 7/8 | +177.8 ms | 7/8 |

I kept the compact reader on the existing path. It read the vocabulary faster than the byte scanner with Foundation in all eight comparisons, by a median 14.7 ms. Starting the same compact reader during native initialization beat it in only four of eight opens, with a median difference of 5.5 ms. Keeping initialization sequential still catches an invalid vocabulary before loading the model. The production variant sends uncommon encodings to Foundation and retains the original UTF-8 validation and newline handling. These figures apply when the request opens the session. A session prepared during typing can hide that cost.

### When to grow the expert cache

Capacity replay by expansion point takes the same 36 pairs of four-bit Duo traces, starts each at 4,096 MiB and adds empty slots once. The figures are the total reduction in required expert reads relative to staying at 4,096 MiB. The first turn counts each of the six prompts once. The next turn counts all 36 combinations of first and second prompts. The estimate includes expert priming and leaves out wasted predictions. It cannot predict flash traffic, elapsed time, memory pressure or the cost of changing banks on the device.

| Expand at | Pairs reaching expansion | First turn, 4,352 MiB | Next turn, 4,352 MiB | First turn, 4,608 MiB | Next turn, 4,608 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before the first prompt | 36 | 1,321 | 15,442 | 2,330 | 29,549 |
| Before the first reply | 36 | 1,309 | 15,442 | 2,269 | 29,549 |
| After 8 reply inputs | 36 | 1,219 | 15,442 | 2,107 | 29,549 |
| After 16 reply inputs | 36 | 1,128 | 15,442 | 1,934 | 29,549 |
| After 32 reply inputs | 36 | 954 | 15,442 | 1,613 | 29,549 |
| After 64 reply inputs | 36 | 640 | 15,442 | 966 | 29,408 |
| After 96 reply inputs | 36 | 303 | 15,227 | 366 | 26,529 |
| After 128 reply inputs | 30 | 54 | 8,993 | 54 | 13,209 |
| Before the next prompt | 36 | 0 | 6,769 | 0 | 12,242 |
| Before the next reply | 36 | 0 | 9,467 | 0 | 16,262 |

At 4,608 MiB, expanding at the first reply retains 97.4% of the first-turn read savings and all of the next-turn savings. Waiting until after 16 inputs retains 83.0% and 100% respectively. At 128 inputs, one of the first replies ends too soon to expand. Waiting for the follow-up loses the opportunity to retain experts from the first turn. This makes the first reply a candidate for a fresh memory check on the automatic six-bit profile.

### Sampling the draft head

The serial-prefix study recorded three conditional shortlists wherever the remaining length allowed them on the six-bit automatic profile. The target sampled 96 tokens at temperature 0.7, top-p 0.8, top-k 20 and presence penalty 1.5. We used the first 94 eligible prefixes per reply. At each position the predictor scores 32 vocabulary pages and returns two candidates per page. For the later guesses in the same block the capture uses the correct preceding IDs. After the first wrong guess, the capture bounds the remaining work because the actual predictor would then see a different input.

The left half counts where the next sampled token falls among those 94 prefixes, including whether the repeat penalty moves it to the top. The right half counts full target passes. The last three columns assume perfect knowledge of when to stop each block. They allow only the highest score, also a sibling at the first guess, or free selection from the entire shortlist. These are optimistic lower bounds. They omit the compute cost of choosing the right guess.

| Prompt | Seed | Page | Shortlist | Top two | First | First with penalty | Actual passes | First only | With sibling | Any of 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 1234 | 94 | 94 | 85 | 79 | 81 | 41 | 32 | 32 | 25 |
| writing | 1234 | 86 | 83 | 64 | 50 | 52 | 56 | 53 | 49 | 32 |
| list | 1234 | 94 | 94 | 94 | 94 | 94 | 24 | 24 | 24 | 24 |
| proof | 1234 | 94 | 93 | 88 | 82 | 83 | 34 | 32 | 29 | 25 |
| finnish | 314159 | 79 | 77 | 67 | 50 | 50 | 58 | 51 | 48 | 34 |
| chinese | 777 | 90 | 90 | 63 | 51 | 49 | 61 | 50 | 47 | 28 |
| arabic | 3864 | 72 | 71 | 60 | 42 | 45 | 63 | 58 | 52 | 41 |
| Total | | 609 | 602 | 521 | 448 | 454 | 337 | 300 | 281 | 209 |

In hindsight, ranking the candidates has more scope than finding another vocabulary page. Only 49 of 658 next tokens came from pages that the predictor missed. A further seven missed the top two on their page. Of those already shortlisted, 154 were present but ranked below first. Penalizing earlier reply tokens moved ten into first place and four out.

The threshold sweep compared 900 combinations of four thresholds and five ways to choose a draft. In each of seven folds it chose a rule using six prompts and scored the remaining prompt. These choices cost 13 extra target passes in aggregate. Charging one unit per guess or additional verification row and four, six, or eight per target pass gave conservative savings of 34, 8, or −18 units. That sensitivity and the small sample favor leaving the current thresholds in place.

| Draft rule | Passes | Prompts improved | Prompts worse | Extra verification rows at most | Extra proposals at most |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 337 | 0 | 0 | 0 | 0 |
| Greedy with penalty | 335 | 3 | 1 | 23 | 7 |
| Copy draw only | 333 | 4 | 0 | 16 | 3 |
| Copy draw and apply penalty | 334 | 4 | 1 | 24 | 9 |
| Cooler draw | 334 | 4 | 2 | 24 | 9 |
| Scale by chosen score | 336 | 4 | 2 | 17 | 9 |
| Raise confidence by 10% | 325 | 5 | 1 | 94 | 68 |
| Keep raw confidence | 336 | 2 | 2 | 19 | 4 |
| Cooler and score-scaled | 335 | 4 | 2 | 19 | 8 |
| Half temperature | 334 | 4 | 1 | 24 | 8 |
| Half penalty, greedy | 334 | 3 | 0 | 19 | 7 |
| Half penalty with copied draw | 333 | 3 | 0 | 18 | 6 |
| Penalize, preserve confidence | 337 | 2 | 1 | 16 | 2 |
| Square root of peak probability | 322 | 5 | 1 | 114 | 46 |
| Cooler, preserve confidence | 336 | 1 | 2 | 18 | 2 |
| Only top two ranks | 335 | 4 | 1 | 20 | 8 |

The phone comparison retested two rules. Copying a random draw without the penalty was the only rule to pass a conservative screen on these traces. It saved passes on at least half the prompts, never lost more than two on one prompt, improved prefix hits and saved more work than the upper bound on extra rows and guesses at six units per pass. The square-root rule saved the most passes but failed the work screen. We also timed it to check the cost of the extra guesses.

Only uninstrumented requests contribute to the table. The timing prompts were code, writing and Finnish. They also contributed to the screen, so this is an exploratory test. The changes are the ratio of summed times minus one. Negative is faster.

| Rule | Passes | Drafts | Expert misses | After first token | After-first wins | Whole request | Whole-request wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 310 | 462 | 36,374 | — | — | — | — |
| Copy draw only | 306 | 466 | 36,342 | +0.22% | 4/6 | +2.92% | 3/6 |
| Square root | 296 | 494 | 37,280 | +0.72% | 4/6 | -0.30% | 4/6 |

Both variants reproduced the target logits, token IDs and final seed on code, writing and Finnish. Their pass counts also matched the serial-prefix replay. Each timing used a fresh session and 96 generated tokens with the logit checks disabled. The square-root rule reduced generation time by 1.0% on code and 4.0% on Finnish, but increased it by 6.9% on writing. In total it saved 14 passes, made 32 more guesses and missed on 906 more experts. The copied-draw rule went first in five of its six pairs, and its first-token times include one slow open. Neither rule cut the aggregate time after the first token. Keep the existing selector.

### Six-bit projections during generation

The projection probe compared the production six-bit Metal kernel with seven alternatives on the Duo. It used synthetic packed weights and float inputs at four matrix shapes, with one to four rows per dispatch. Each command cycled through at least 40 MiB of weights. After a warm-up, each alternative occupied every timing position once. The probe checked the output bytes and a 256-byte guard after each command.

Changes compare the sums of median GPU times per projection for matching cases. A negative change means faster execution. Equal weighting of the four row counts differs from the mix in a reply. This test excludes reading experts and repacking weights.

| Six-bit projection | Exact | Faster | 1 row | 2 rows | 3 rows | 4 rows | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode eight weights together from the original layout | 12/48 | 12/12 | Different output | Different output | Different output | Different output | Different output |
| Share high bits and scale with nearby lanes | 12/48 | 3/12 | Different output | Different output | Different output | Different output | Different output |
| Assign two output columns per SIMD group | 12/48 | 6/12 | Different output | Different output | Different output | Different output | Different output |
| Assign four output columns per SIMD group | 12/48 | 12/12 | Different output | Different output | Different output | Different output | Different output |
| Group low bits, high bits and scales every 256 weights | 12/48 | 3/12 | Different output | Different output | Different output | Different output | Different output |
| Separate low bits, high bits and scales across a row | 12/48 | 3/12 | Different output | Different output | Different output | Different output | Different output |
| Use 16-bit high parts per eight weights in each group of 256 | 48/48 | 2/48 | +2.3% | +4.8% | +4.4% | +3.5% | +3.8% |

The arithmetic check retained the original six-bit storage layout. It used the same four matrix sizes, widths 1–4, three seeds and eight rounds. The control was the actual EXL3 engine kernel. Each result had to match byte for byte every time. The differing float count covers the initial comparison only, out of 9,584,640 floats per variant. Each of the four reduction lengths contributes 12 comparisons.

| Arithmetic change | Exact | Exact by input length, 256 / 512 / 2,048 / 4,096 | Differing floats | Largest absolute difference | Combined GPU time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 48/48 | 12 / 12 / 12 / 12 | 0 | 0 | Reference |
| Paired reads with loop unrolling disabled | 12/48 | 12 / 0 / 0 / 0 | 1,671,107 | 0.01562 | Different output |
| Original accessor in a second kernel | 48/48 | 12 / 12 / 12 / 12 | 0 | 0 | -0.4% |
| High bits unpacked as a four-lane vector | 12/48 | 12 / 0 / 0 / 0 | 1,671,107 | 0.01562 | Different output |
| Shift high and low bits separately | 48/48 | 12 / 12 / 12 / 12 | 0 | 0 | -0.8% |
| Four columns and vector unpack | 12/48 | 12 / 0 / 0 / 0 | 1,671,107 | 0.01562 | Different output |
| Second half added before the first | 12/48 | 12 / 0 / 0 / 0 | 2,155,864 | 0.01562 | Different output |
| Add halves to the running sum separately | 12/48 | 12 / 0 / 0 / 0 | 1,671,107 | 0.01562 | Different output |

For paired reads, both vector variants and explicit separate additions to the running sum, the number of differing words, largest absolute error and largest ordered bit distance agreed on every shape and seed. All discrepancies were in reductions with more than one step. This suggests a change in floating-point grouping. The summary statistics alone cannot establish that the outputs were the same. The fastest exact variant saved 0.79% in the isolated kernel, close to the 0.42% from recompiling the original accessor. Leave the production kernel unchanged.

### CPU token selection

The NEON comparison reused each actual target row in a serial reply and a predicted reply on code, writing and Finnish. Every selection started from a copy of the real random state. All eight methods produced the same token and updated seed on all 576 draws. The three pairs also agree on target logits. Only the ordinary sampler advanced the real seed.

Each number is microseconds per selection over the 248,320 logits. The first method to read a row rotated by three positions on each draw. Each method went first 72 times. The next seven methods could benefit from cached data, and the first call need not start with a cold cache. The last column counts replies for which the method ran faster overall than the production method. These are isolated CPU times inside instrumented requests.

| Group size and refinement | All | First | Later | First in serial | First with prediction | Wins out of six |
|---|---:|---:|---:|---:|---:|---:|
| 16, production | 39.2 | 47.4 | 38.0 | 56.2 | 38.6 | — |
| 32 | 41.2 | 50.1 | 40.0 | 60.1 | 40.1 | 1 |
| 64 | 37.9 | 46.1 | 36.8 | 53.7 | 38.5 | 5 |
| 128 | 39.3 | 48.2 | 38.1 | 54.7 | 41.7 | 4 |
| 32, then 16 | 44.4 | 53.8 | 43.0 | 60.5 | 47.2 | 0 |
| 64, then 16 | 38.1 | 44.4 | 37.2 | 52.8 | 36.1 | 5 |
| 64, then 4 | 37.1 | 44.4 | 36.0 | 48.0 | 40.7 | 6 |
| 64, then 16 with a bit shift | 38.3 | 47.1 | 37.1 | 55.9 | 38.2 | 5 |

The 64-then-4 scan won all six comparisons across repeated reads. It saved 2.13 µs per target token on average, or about 0.2 ms across a 96-token reply. It took 40.7 µs versus 38.6 µs when reading first on the predicted path. There is no demonstrated gain in request latency. Keep the existing 16-wide loop.

### Exploring low-register two-row expert groups

Inspired by low-register two-row expert designs used on older Apple GPU families, we checked whether two rows per weight decode could outperform four rows on A20 Pro EXL3 verification, despite loading some weights twice, and whether a small codebook lookup table could accelerate EXL3 trellis decoding. A 16-bit EXL3 state indexes 65,536 possible inputs (128 KiB as FP16), while a smaller table over the 1,021 possible byte sums would replace only the half-precision conversion and FMA while leaving the integer decode intact. We kept the Duo memory and compute decisions tied to the physical A20 Pro and documented Apple interfaces.

### Buffering expert reads

On the Duo the expert reader normally requests uncached file access. We tested allowing the file cache through an entire request, during the prompt or from the first lookahead. The file constructor already requests disabled automatic read-ahead. Three variants apply the same request again after setting the cache policy and check the return value. These repeated calls cannot establish the effect of enabling read-ahead. Separate tests used vector advice on expert ranges. The extra ranges were candidates below the normal lookahead limit. The demand hints covered missing experts just before dispatch. The table counts hints separately from pager requests. Neither count measures physical storage traffic.

The Duo tests include 22 check trials with full target score hashes. Each table row below sums the check results for one predicted method. Each method agreed with the serial control on the score hashes, replies and final random state.

| Method | Hints | Ranges | Advised MiB | Call time, ms | Failures |
|---|---:|---:|---:|---:|---:|
| Current reader | 0 | 0 | 0.0 | 0.00 | 0 |
| Allow caching | 0 | 0 | 0.0 | 0.00 | 0 |
| Allow from first forecast | 0 | 0 | 0.0 | 0.00 | 0 |
| Allow until first forecast | 0 | 0 | 0.0 | 0.00 | 0 |
| Advise one extra | 977 | 977 | 934.1 | 17.77 | 0 |
| Advise three extra | 977 | 1329 | 1270.6 | 23.29 | 0 |
| Advise demand | 1072 | 1620 | 1548.8 | 38.74 | 0 |
| Allow on reply, repeat disable | 0 | 0 | 0.0 | 0.00 | 0 |
| Bypass, repeat disable | 0 | 0 | 0.0 | 0.00 | 0 |
| Allow from open, repeat disable | 0 | 0 | 0.0 | 0.00 | 0 |

Separate timing trials included 4 controls. Changes are relative to matched control times, summed over pairs. Negative values are faster. Generation starts at the first token. Read wait can overlap GPU work. The accepted timing rows recorded 0 retries for heat or transfer checks.

| Method | Pairs | Candidate first | Read wait | First token | Generation | Generation wins | Full request | Full wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Allow caching | 4 | 2 | +4.26% | +6.44% | -0.26% | 2 | +3.91% | 0 |
| Allow from first forecast | 4 | 2 | +0.20% | +7.68% | +1.05% | 1 | +5.17% | 0 |
| Advise demand | 4 | 2 | -0.07% | +0.10% | +1.34% | 1 | +0.57% | 2 |
| Bypass, repeat disable | 4 | 2 | -0.69% | +6.85% | -1.09% | 3 | +3.84% | 0 |
| Allow from open, repeat disable | 4 | 2 | +3.79% | +4.04% | +0.63% | 2 | +2.75% | 1 |

Keep the uncached reader. Allowing caching through the whole request or from the first forecast lost all four full comparisons each. A repeated request for the current uncached settings also took 3.84% longer overall. With caching allowed, repeating the read-ahead setting took 1.11% less time. These controls show how much opening time can vary in a short study. Against the matching policy of allowing caching from the first forecast, advising the demand reads was 0.28% slower during generation. The 4.38% saving on the full request came from before the first token, when the new reply hints could not yet help.

### Computing or reading an EXL3 code

The EXL3 conversion uses the sum of four bytes after a fixed integer multiply. The sum ranges from 0 to 1,020. That lets us compare a 2,042-byte table indexed by the sum with a 128 KiB table indexed directly by the 16-bit state. The multiply-add can also take the integer sum as its input by changing the bias. All 1,021 possible sums have the same reference rounding with this change.

The Duo measurement checks the 65,536 states and the resulting projections separately. It uses three seeds and one to four rows, cycling at least 40 MiB of weights in each command. Every case has a warm-up and eight timed orders. An exact case requires matching state values, results and guard bytes. The first two matrices have the sizes of the 2.5-bit expert projections but use a dense reduction without expert routing. The last two use four-bit vocabulary weights. Each percentage compares sums of median GPU times per projection for all twelve cases in that column. Negative is faster. A dash means some cases differed.

| Conversion | Different states | Exact cases | Faster | 2,048 × 1,024 | 512 × 2,048 | 2,048 × 4,096 | 2,048 × 248,320 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing conversion | 0 | 48/48 | – | +0.00% | +0.00% | +0.00% | +0.00% |
| Short integer adds | 0 | 48/48 | 18 | +0.48% | +0.71% | +0.08% | -0.04% |
| Half dot product | 0 | 48/48 | 0 | +34.41% | +35.72% | +37.26% | +37.89% |
| Half pair sums | 0 | 48/48 | 0 | +34.26% | +35.65% | +36.57% | +38.22% |
| Table of 1,021 sums | 0 | 48/48 | 0 | +18.49% | +26.85% | +27.49% | +29.80% |
| Table of all states | 0 | 48/48 | 0 | +83.23% | +109.56% | +123.86% | +139.71% |
| Recentered multiply-add | 0 | 48/48 | 5 | +5.11% | +3.27% | +0.71% | +0.86% |
| Four codes at once | 0 | 48/48 | 32 | -0.22% | -0.25% | -1.11% | -0.62% |

Keep the existing conversion. Every alternative reproduced all state values, yet neither table ever won a projection. Computing four codes at once cut full-vocabulary GPU time by 0.62% across widths. Its best consistent result was for two rows, where the three seeds saved 2.40–2.96%, about 0.08 ms on a pass of roughly 60 ms. For one row it lost on all three seeds. This provides no evidence for a new routed kernel or a faster end-to-end reply.

### Forecasting on the automatic profile

We applied the earlier layer model with the six-bit resident profile and a 4 GiB cache. The decode counts exclude prompt priming. During prefill the pager can read up to one expert for every four prompt tokens at each of 40 layers. The checks reconcile the issued totals against this limit, match the number used against the serial run and cover 39 forecast layers per pass. A demand layer is a forecast frame where the issued reads fail to cover every missing expert. The missing expert count includes only jobs outside the forecast. Reads issued includes both forecast reads and remaining demand within those frames. Each issued expert read that does not match is counted as waste. The underlying expert cache population, number of verification passes and output are held fixed.

The Duo tests include 16 check trials with full target score hashes. Each table row below sums the check results for one predicted method. Each method agreed with the serial control on the score hashes, replies and final random state.

| Method | Demand layers | Missing experts | Reads issued | Wasted | Changed decisions |
|---|---:|---:|---:|---:|---:|
| Current policy | 1,850 | 2,676 | 6,290 | 1,051 | 0 |
| Expected hits | 1,792 | 2,577 | 6,242 | 1,003 | 534 |
| Layer penalty | 1,756 | 2,630 | 6,178 | 939 | 655 |
| Layer penalty, match waste | 1,730 | 2,569 | 6,254 | 1,015 | 712 |
| Triple penalty | 1,719 | 2,893 | 6,201 | 962 | 1,042 |
| Expected hits, match waste | 1,764 | 2,524 | 6,333 | 1,094 | 608 |
| Half penalty | 1,773 | 2,597 | 6,187 | 948 | 561 |

Separate timing trials included 4 controls. Changes are relative to matched control times, summed over pairs. Negative values are faster. Generation starts at the first token. Read wait can overlap GPU work. The accepted timing rows recorded 0 retries for heat or transfer checks.

| Method | Pairs | Candidate first | Read wait | First token | Generation | Generation wins | Full request | Full wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Expected hits | 4 | 2 | -0.05% | +5.69% | +0.07% | 2 | +2.56% | 0 |
| Layer penalty | 4 | 2 | -1.10% | +3.41% | +0.02% | 1 | +1.52% | 0 |
| Layer penalty, match waste | 4 | 2 | -1.56% | +2.06% | -0.27% | 3 | +0.76% | 1 |
| Triple penalty | 4 | 2 | -0.20% | +1.53% | +1.36% | 1 | +1.44% | 0 |
| Expected hits, match waste | 4 | 2 | -0.61% | +2.38% | +0.33% | 1 | +1.24% | 1 |
| Half penalty | 4 | 2 | -0.71% | +2.94% | +1.04% | 0 | +1.88% | 0 |

Keep the current policy. The closest option valued complete layers and aimed for the existing waste rate. It avoided 120 of 1,850 demand layers, but saved only 35 ms over 13.23 seconds of generation across four pairs. It took 0.76% longer for the complete requests and improved the total in only one pair. Giving extra weight to complete layers lowered their count by another eleven but left 324 more experts outside the forecast. The prompt had no change in routing or read policy across arms, so the first-token variation is a measure of noise in this comparison. The writing run reversed the whole order of the code run.

### Earlier use of completed forecasts

The current cached GPU pass uses the resident map. We exposed completed forecasts to that pass, retaining the same CPU slot exchanges. The wait variants share one deadline for all outstanding forecasts and use it only during the producer command. Counting observes the same opportunity without publishing any early slots.

The Duo tests include 14 check trials with full target score hashes. Each table row below sums the check results for one predicted method. Each method agreed with the serial control on the score hashes, replies and final random state.

| Method | Checked | Immediately ready | Published | Matched early | Single grid |
|---|---:|---:|---:|---:|---:|
| Current schedule | 0 | 0 | 0 | 0 | 0 |
| Count ready only | 3,614 | 0 | 0 | 0 | 0 |
| Publish ready | 3,614 | 0 | 0 | 0 | 0 |
| Wait up to 80 µs | 3,614 | 0 | 0 | 0 | 0 |
| Wait up to 180 µs | 3,614 | 0 | 0 | 0 | 0 |
| Wait up to 350 µs | 3,614 | 3 | 258 | 199 | 59 |

Separate timing trials included 8 controls. Changes are relative to matched control times, summed over pairs. Negative values are faster. Generation starts at the first token. Read wait can overlap GPU work. The accepted timing rows recorded 0 retries for heat or transfer checks.

| Method | Pairs | Candidate first | Read wait | First token | Generation | Generation wins | Full request | Full wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Publish ready | 4 | 2 | +0.78% | +6.47% | +0.58% | 2 | +3.18% | 1 |
| Wait up to 80 µs | 4 | 2 | +0.74% | +9.99% | +1.13% | 2 | +5.05% | 0 |
| Wait up to 350 µs | 4 | 2 | +0.89% | +0.18% | +1.12% | 1 | +0.70% | 1 |

Keep the current order. At 350 µs, 199 reads moved to the first expert launch and 59 layers no longer needed work on the second. Generation still took 1.12% longer, and only one of four full requests finished sooner. Prompt preparation precedes this scheduling change, so the first-token differences are a measure of run-to-run noise. The next comparison gives the reader a head start by forecasting several layers earlier.

### Reusing forecast reads at intermediate cache sizes

An expert brought in by a wrong prediction may be useful at the next token. The engine normally discards it. A replay of four recorded replies tested 2,016 combinations of cache size, prompt, preparation, timing and admission rule. The original prediction sets, resident keys and read counts were reproduced for the two recorded capacities without initial preloading. The traces come from 219 four-bit target passes. The projections use those same expert requests even where the six-bit model might choose different ones.

The table covers replies without an initial preload. It assumes every unused read has finished in time to exchange its slot with a free or evictable cache entry. A demand layer needs at least one request outside the forecast. Negative changes mean less work.

| Cache, MiB | Existing requests | Retained | Used later | Request change | Uncovered change | Demand layer change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,304 | 24,306 | 3,245 | 452 | -97 | +16 | -24 |
| 4,096 | 10,413 | 1,564 | 380 | -283 | -70 | -33 |
| 4,352 | 9,588 | 1,442 | 395 | -351 | -105 | -41 |
| 4,608 | 8,917 | 1,312 | 416 | -403 | -141 | -59 |
| 4,864 | 8,453 | 1,222 | 448 | -471 | -163 | -78 |
| 5,120 | 8,078 | 1,145 | 466 | -533 | -196 | -101 |

With free slots alone the 4,096 MiB case saved only nine requests. At 4,608 MiB it saved 116. Allowing replacement cut demand layers on all four prompts at 4,096, 4,352 and 4,608 MiB. This held with 960 or 1,600 prepared experts. At 2,304 MiB, uncovered requests increased despite a smaller total. Across capacities the main question is how often the read actually completes before its temporary slot is needed again.

### Explicit file read-ahead

This follow-up explicitly asks iOS to turn automatic read-ahead off or on after setting each shard’s cache policy. The tests check both system call return values. The phone can still choose how much to read. The decision uses the paired comparisons within each cache policy.

The Duo tests include 10 check trials with full target score hashes. Each table row below sums the check results for one predicted method. Each method agreed with the serial control on the score hashes, replies and final random state.

| Method | Caching | Read-ahead | Draws | Requested GiB | Forecasts |
|---|---:|---:|---:|---:|---:|
| Current reader | Off | Off | 128 | 11.62 | 3,337 |
| Allow caching | On | Off | 128 | 11.62 | 3,337 |
| Enable read-ahead with bypass | Off | On | 128 | 11.62 | 3,337 |
| Enable both from open | On | On | 128 | 11.62 | 3,337 |

Separate timing trials included 4 controls. Changes are relative to matched control times, summed over pairs. Negative values are faster. Generation starts at the first token. Read wait can overlap GPU work. The accepted timing rows recorded 0 retries for heat or transfer checks.

| Method | Pairs | Candidate first | Read wait | First token | Generation | Generation wins | Full request | Full wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Allow caching | 4 | 2 | +4.55% | -0.61% | +1.44% | 0 | +0.17% | 2 |
| Enable read-ahead with bypass | 4 | 2 | -0.26% | +4.00% | +0.11% | 2 | +2.52% | 2 |
| Enable both from open | 4 | 2 | +5.36% | -1.10% | +1.31% | 0 | -0.18% | 1 |

With file caching allowed, turning read-ahead on reduced generation time by 0.13% and full request time by 0.35%. Only two of four full requests improved. With caching bypassed, read-ahead added 4.00% to the first token. Keep the existing file settings. The byte counts describe requests by the engine and exclude any extra blocks read internally by iOS.

### Scoring every target sample in the Release app

This untimed replay used the six-bit setting, a 4,096 MiB expert cache and 128-row prompt batches. iEXL3Lab ran on the 256 GB Duo with the same Release binary for both paths. It recorded one SHA-256 per reply covering every target score in vocabulary order followed by the sampled ID and the new generator state, starting with the first token. The check runs while the row is still valid. Unused speculative rows are omitted.

| Reply | Draws | Serial passes | Predicted passes | Accepted | Proposed for verification | SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 128 | 127 | 50 | 77 | 95 | e7b00e5c94f8 |
| writing | 128 | 127 | 79 | 48 | 80 | cb94ed4aed05 |
| list | 128 | 127 | 32 | 95 | 95 | 80f3c2f87d2f |
| proof | 128 | 127 | 45 | 82 | 92 | 936753318968 |

The serial and predicted runs matched at all 512 sample positions, including those after a rejected prediction. The digest covered 254,279,680 FP32 values across 1,024 draws. The code and writing hashes also matched the earlier six-bit tests with a separate recorder. The replay accepted 302 of 362 predictions and reduced target passes from 508 to 206. These are counts. Scoring and hashing can change run time. The ordinary timed path never enables the observer.

The source digest starts with `460c7aa091cb`. There were 0 recorded thermal or transfer retries and 2 opens without full weight reuse. This build precedes the remaining memory and scheduling studies.

### Recurrent state with a shared update kernel

The combined study shares one kernel between the first verification block and later pending updates. It compares four and eight saved updates and checks whether combining convolution with normalization helps. The control keeps the full rollback snapshot. All runs used the 4,096 MiB cache and six-bit resident weights.

The Duo ran 14 checks across 3 prompt and length combinations. The prefill scores, all 1,584 sampled score vectors, output tokens and final sampling state agreed with the respective serial run. The 24 timed requests omitted score capture. They repeated the same tokens and final sampling state. The number of thermal or transfer retries was 1.

Forced recovery checks on 9 trials included 63 state cases, 42 forced rejections, 28 rewinds, 7 cancellations and 140 comparisons of the next-token scores. The four-, eight- and twelve-update variants ran on code. The existing path and the eight-update variant also ran after a 3,652-token prefill. All 216 subsequent draws across the trials matched the corresponding serial replies.

| Variant | Pairs | First | GPU | First token | Generation | Generation wins | Total | Total wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four updates | 6 | 3 | -2.38% | +2.23% | -3.42% | 6/6 | -0.96% | 3/6 |
| Eight updates | 6 | 3 | -2.92% | +0.24% | -2.88% | 6/6 | -1.52% | 3/6 |
| Eight and joined input | 6 | 3 | -2.55% | +1.22% | -3.58% | 6/6 | -1.48% | 5/6 |

First counts the pairs in which the candidate ran before the control. Times compare sums across the pairs. Negative values are faster. Generation starts at the first token. The control and candidates made the same expert requests.

Keep eight updates for the A20 Pro. They freed a median 51.7 MiB of process memory and shortened generation in all six pairs. Excluding the pair with a transfer recheck, generation took 2.94% less time and the full request took 1.98% less. The improvement in time to first token was inconsistent. Four updates used less memory and were slightly faster during this generation test, but lost three generation comparisons in the earlier eight-pair test. Eight was the only size to improve all eight of those pairs. Joining the input operations added work to the first token without a clear whole-request gain over the simpler version. The engine keeps its original rollback buffers when either new kernel is unavailable.

### Attention allocation and the automatic expert budget

The memory study compares allocating the whole 8,192-token attention buffer at open with starting at 512 rows and growing in powers of two. Both retain FP16 keys and values. The update log stores up to eight accepted recurrent updates without copying the entire recurrent state on each pass. The automatic budget reserves workspace, staging, the remaining attention allocation plus a temporary layer during growth, and 448 MiB of headroom. It can choose 4,096, 4,352 or 4,608 MiB. Fixed budgets are controls.

The Duo ran 31 checks across 3 prompt and length combinations. The prefill scores, all 3,272 sampled score vectors, output tokens and final sampling state agreed with the respective serial run. The 24 timed requests omitted score capture. They repeated the same tokens and final sampling state. The number of thermal or transfer retries was 0.

The memory ranges cover both score checks and ordinary requests. Available memory is sampled after open and after the reply. The lower sample can miss a shorter pressure spike. Metal allocations, charged footprint and available memory measure different things.

| Configuration | Trials | Final cache budget, MiB | Attention at open, MiB | Attention at end, MiB | Metal at open, MiB | Footprint at end, MiB | Min available, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial, full, 4096 | 4 | 4096 | 160.0 | 160.0 | 6180.9–6181.2 | 4442.3–4479.9 | 1664.1 |
| predicted, full, 4096 | 9 | 4096 | 176.0 | 176.0 | 6581.1–6581.4 | 4573.1–4579.8 | 1564.2 |
| predicted, growing, 4096 | 10 | 4096 | 11.0 | 11.0–88.0 | 6405.8–6406.1 | 4387.3–4390.3 | 1753.7 |
| predicted, self-test, growing, 4096 | 1 | 4096 | 11.0 | 11.0 | 6407.1 | 4391.1 | 1752.9 |
| predicted, 4 updates, growing, 4096 | 1 | 4096 | 11.0 | 11.0 | 6348.6 | 4331.4 | 1812.6 |
| predicted, 8 updates, growing, 4096 | 10 | 4096 | 11.0 | 11.0–88.0 | 6354.3–6354.5 | 4305.5–4339.3 | 1804.7 |
| serial, growing, 4096 | 2 | 4096 | 10.0 | 10.0 | 6021.8 | 4310.8–4310.9 | 1833.1 |
| serial, full, automatic | 1 | 4608 | 160.0 | 160.0 | 6693.1 | 4990.5 | 1153.5 |
| serial, growing, automatic | 1 | 4608 | 10.0 | 10.0 | 6533.8 | 4819.1 | 1324.9 |
| predicted, growing, 4352 | 1 | 4352 | 11.0 | 11.0 | 6662.5 | 4644.0 | 1500.0 |
| predicted, growing, 4608 | 1 | 4608 | 11.0 | 11.0 | 6918.0 | 4902.1 | 1241.9 |
| predicted, 8 updates, growing, 4608 | 1 | 4608 | 11.0 | 11.0 | 6866.5 | 4848.1 | 1295.9 |
| predicted, full, automatic | 1 | 4608 | 176.0 | 176.0 | 7093.4 | 5089.1 | 1054.9 |
| predicted, growing, automatic | 1 | 4352 | 11.0 | 11.0 | 6662.5 | 4641.9 | 1502.1 |
| predicted, 8 updates, full, automatic | 1 | 4608 | 176.0 | 176.0 | 7041.8 | 5035.9 | 1108.1 |
| predicted, 8 updates, growing, automatic | 9 | 4608 | 11.0 | 11.0–88.0 | 6866.2–6866.5 | 4817.8–4852.4 | 1291.6 |
| serial original, full, 4096 | 1 | 4096 | 160.0 | 160.0 | 6180.9 | 4464.1 | 1679.9 |

Changes compare sums of matched times or counts against predicted, full, 4096. Generation starts after the first token. Negative deltas favor the candidate. First in pair counts how often the candidate ran before the reference.

| Configuration | First in pair | Misses | Time to first token | Generation | Generation wins | Total | Total wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| predicted, growing, 4096 | 3/6 | +0.00% | -0.26% | +0.17% | 2/6 | -0.01% | 4/6 |
| predicted, 8 updates, growing, 4096 | 3/6 | +0.00% | +1.48% | -3.42% | 6/6 | -1.30% | 4/6 |
| predicted, 8 updates, growing, automatic | 3/6 | -5.82% | +5.83% | -5.65% | 6/6 | -0.68% | 3/6 |

Each step below changes one setting relative to the preceding configuration in the sequence. Times are the average change for a 128-token request. Each task contributes three pairs. A negative value means less time.

| Change | First token, ms | Generation, ms | Whole request, ms | Generation wins | Total wins | Total at code | Total at writing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Defer KV allocation | -6.5 | +5.8 | -0.7 | 2/6 | 4/6 | +0.27% | -0.27% |
| Defer eight state updates | +44.1 | -119.7 | -75.6 | 6/6 | 6/6 | -1.69% | -0.93% |
| Raise the cache limit | +110.4 | -74.0 | +36.3 | 6/6 | 3/6 | +0.19% | +1.02% |

Defer KV allocation. Holding the expert budget and recurrent path fixed, the median footprint at the end of the short requests fell from 4,575.9 to 4,388.5 MiB. Total time changed by less than 1 ms. The eight-update path then saved another 51.3 MiB and improved all six whole requests. The automatic tier selected 4,608 MiB on all six timed calls. Against the same eight-update path at 4,096 MiB this cut misses 5.82% and improved generation 2.30%, but the first token arrived 110 ms later on average. Whole requests took 0.63% longer. Keep 4,096 MiB as the reference for the delayed growth and repeated-session tests.

### Expanding the expert cache after the first token

The growth study starts at 4,096 MiB and makes one attempt to add banks either just before decoding or on the first verification boundary after 16 continuation tokens. The fixed larger control allocates those banks at open. The refusal throws after allocating temporary buffers, before publishing them. A refused attempt must leave every earlier slot usable. All timed variants keep eight deferred recurrent updates and grow the attention buffers on demand.

The Duo ran 18 checks across 2 prompt and length combinations. The prefill scores, all 1,728 sampled score vectors, output tokens and final sampling state agreed with the respective serial run. The 24 timed requests omitted score capture. They repeated the same tokens and final sampling state. The number of thermal or transfer retries was 0.

The memory ranges cover both score checks and ordinary requests. Available memory is sampled after open and after the reply. The lower sample can miss a shorter pressure spike. Metal allocations, charged footprint and available memory measure different things.

| Configuration | Trials | Final cache budget, MiB | Attention at open, MiB | Attention at end, MiB | Metal at open, MiB | Footprint at end, MiB | Min available, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial, growing, 4096 | 2 | 4096 | 10.0 | 10.0 | 6021.5 | 4308.2–4310.2 | 1833.8 |
| predicted, growing, 4096 | 2 | 4096 | 11.0 | 11.0 | 6405.8 | 4389.1–4390.6 | 1753.4 |
| predicted, growing, 4352 | 1 | 4352 | 11.0 | 11.0 | 6662.2 | 4645.6 | 1498.4 |
| predicted, growing, 4608 | 1 | 4608 | 11.0 | 11.0 | 6917.8 | 4900.4 | 1243.6 |
| predicted, growing, 4096 → 4352 | 1 | 4352 | 11.0 | 11.0 | 6410.6 | 4645.4 | 1498.6 |
| predicted, growing, 4096 → 4608 | 1 | 4608 | 11.0 | 11.0 | 6410.6 | 4902.4 | 1241.6 |
| predicted, growing, 4096 → 4608 at 16 | 1 | 4608 | 11.0 | 11.0 | 6410.6 | 4900.1 | 1243.9 |
| predicted, growing, 4096 → 4096 refused | 1 | 4096 | 11.0 | 11.0 | 6410.6 | 4392.6 | 1751.4 |
| predicted, 8 updates, growing, 4096 | 8 | 4096 | 11.0 | 11.0 | 6354.3–6354.5 | 4333.7–4338.7 | 1805.3 |
| predicted, 8 updates, growing, 4608 | 8 | 4608 | 11.0 | 11.0 | 6866.2–6866.5 | 4848.4–4852.3 | 1291.7 |
| predicted, 8 updates, growing, 4096 → 4608 | 8 | 4608 | 11.0 | 11.0 | 6359.1–6359.3 | 4848.6–4851.1 | 1292.9 |
| predicted, 8 updates, growing, 4096 → 4608 at 16 | 8 | 4608 | 11.0 | 11.0 | 6359.1–6359.3 | 4847.9–4852.0 | 1292.0 |

The growth row is measured from the end of the prompt. Growth time includes preparing banks and updating the slot map. Headroom is sampled immediately before the attempt.

| Configuration | Trials | Expanded | Skipped | Refused | Pending | Growth row | Time, ms | Headroom, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| predicted, growing, 4096 → 4352 | 1 | 1 | 0 | 0 | 0 | 0.0 | 0.2 | 1769.4 |
| predicted, growing, 4096 → 4608 | 1 | 1 | 0 | 0 | 0 | 0.0 | 0.2 | 1767.1 |
| predicted, growing, 4096 → 4608 at 16 | 1 | 1 | 0 | 0 | 0 | 18.0 | 0.3 | 1749.4 |
| predicted, growing, 4096 → 4096 refused | 1 | 0 | 0 | 1 | 0 | 0.0 | 8.0 | 1768.5 |
| predicted, 8 updates, growing, 4096 → 4608 | 8 | 8 | 0 | 0 | 0 | 0.0 | 0.1–0.4 | 1827.0–1829.6 |
| predicted, 8 updates, growing, 4096 → 4608 at 16 | 8 | 8 | 0 | 0 | 0 | 17.0–18.0 | 0.1–0.5 | 1798.7–1803.7 |

Changes compare sums of matched times or counts against predicted, 8 updates, growing, 4096. Generation starts after the first token. Negative deltas favor the candidate. First in pair counts how often the candidate ran before the reference.

| Configuration | First in pair | Misses | Time to first token | Generation | Generation wins | Total | Total wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| predicted, 8 updates, growing, 4608 | 3/6 | -4.65% | +6.06% | -3.33% | 6/6 | +1.49% | 3/6 |
| predicted, 8 updates, growing, 4096 → 4608 | 3/6 | -4.61% | +3.34% | -1.80% | 5/6 | +0.84% | 2/6 |
| predicted, 8 updates, growing, 4096 → 4608 at 16 | 3/6 | -3.56% | +1.27% | -1.71% | 5/6 | -0.18% | 3/6 |

The 4,608 MiB opening cache won generation in all six short pairs but made the average full request 76 ms slower. Delaying the extra 512 MiB until 16 positions into the reply changed mean total time by just 9 ms in our favor, with three wins out of six. Keep 4,096 MiB as the baseline for short replies.

### Does more generation repay the cost of a larger cache?

The longer replies use 288 tokens for code, 224 tokens for writing. All eight scored checks matched the serial trajectory, including 2,048 score vectors across the four configurations on both prompts. The twelve timed requests have no score capture and 0 thermal or transfer retries. Each arm ran twice on each subject.

The tables show changes against the fixed 4,096 MiB control with eight deferred updates. A positive value means more time. Open is part of the interval to the first token. The other columns use matched differences, averaged across requests except for the median column. All growth attempts came after the first token. Time differences before that point can include opening variation and the slightly different allocation for the final bank. They cannot be attributed to the later growth operation.

The 96-token comparisons had three rounds per prompt.

| Policy | First in pair | Open, ms | Open to first token, ms | Generation, ms | Total, ms | Median total, ms | Generation wins | Total wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,608 | 3/6 | -47.3 | +158.3 | -82.4 | +76.0 | +31.7 | 6/6 | 3/6 |
| Grow at first token | 3/6 | +47.2 | +87.4 | -44.6 | +42.8 | +24.6 | 5/6 | 2/6 |
| Grow after 16 positions | 3/6 | -4.0 | +33.3 | -42.2 | -9.0 | -27.6 | 5/6 | 3/6 |

The longer runs used the same executable.

| Policy | First in pair | Open, ms | Open to first token, ms | Generation, ms | Total, ms | Median total, ms | Generation wins | Total wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,608 | 2/4 | +107.7 | +298.9 | -201.1 | +97.7 | +46.0 | 4/4 | 2/4 |
| Grow at first token | 2/4 | +48.5 | -13.4 | -163.1 | -176.5 | -125.5 | 4/4 | 4/4 |

Growing after the first token saved 163 ms of generation and 177 ms end to end on average. It won all four longer pairs and both orders, with a larger effect on code (3.14%) than writing (0.91%). The larger opening cache also sped up generation in four pairs, but gave back the saving before first token. Test follow-ups before deciding whether keeping an extra 512 MiB is worthwhile.

### Attention growth with deferred recurrent updates

The physical Duo checks compare the serial target with a fully allocated attention cache against prediction with eight deferred updates per recurrent layer and a growing attention cache. All runs used six-bit resident weights, the same native EXL3 head, a 1,024-token prompt batch and a 2,304 MiB expert cache. The digest includes the FP32 vocabulary scores, chosen token and RNG state at every draw. Each row compares paths at the same KV precision.

The context limit was 16,384 tokens. For each trial, the harness compared the first reply with a rewind, a fresh reply after cancellation and reset, and a final reply after another reset. The growth checks imposed 3 mid-allocation interruptions. They checked that an invalid state refused a new draw and that reset allowed another matching reply. These are correctness checks only.

Across 13 trials the harness checked 52 reply sequences and 1,844 score vectors, including repeated replies. It used the fallback in 4 trials. Binding sizes exclude index buffers and page rounding. The last column includes them and shows the largest cumulative copy count for one trial.

| KV bits | Input tokens | Draws per reply | Trials | Sequences checked | Bound at prompt (MiB) | Bound after reply (MiB) | Fallback copy (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 510 | 26 | 4 | 16 | 11.00 | 22.00 | 24.44 |
| 16 | 2,046 | 48 | 3 | 12 | 44.00 | 88.00 | 105.19 |
| 8 | 511 | 23 | 3 | 12 | 40.39 | 46.58 | 85.89 |
| 4 | 1,021 | 48 | 3 | 12 | 41.77 | 48.64 | 125.30 |

The 16-, 8- and 4-bit attention paths all matched serial at the same precision, including a grammar-constrained reply across the 2,048-token indexing boundary. Advancing after a partial resize required a reset and recovered the original trajectory each time. Check larger capacities and the integrated Release separately.

### Growing attention beyond 4,096 positions

The physical Duo checks compare the serial target with a fully allocated attention cache against prediction with eight deferred updates per recurrent layer and a growing attention cache. All runs used six-bit resident weights, the same native EXL3 head, a 1,024-token prompt batch and a 2,304 MiB expert cache. The digest includes the FP32 vocabulary scores, chosen token and RNG state at every draw. Each row compares paths at the same KV precision.

The test repeated the 3,652-token corpus sequence to reach each input length. It fed up to 2,048 tokens at a time with at least 30 seconds between segments. Each segment had to begin at a nominal thermal state. Each grammar-constrained reply crossed an allocation boundary within a configured 32,768-token window. Runs checked both the original and rewound replies, then checked the release of KV storage on reset. The copy path denied every later no-copy view. All intermediate binding sizes, total copied bytes and counts of accepted views were checked. This establishes correctness at the stated lengths. The repeated prompt and pauses are unsuitable for timing or judging answer quality.

The 33 pauses between segments ranged from 30 to 268 seconds. The phone required 0 thermal retries. iEXL3Lab rechecked the model files and repeated 1 of the trials after a file stamp changed.

Across 9 trials the harness checked 18 reply sequences and 144 score vectors, including repeated replies. It used the fallback in 3 trials. Binding sizes exclude index buffers and page rounding. The last column includes them and shows the largest cumulative copy count for one trial.

| KV bits | Input tokens | Draws per reply | Trials | Sequences checked | Bound at prompt (MiB) | Bound after reply (MiB) | Fallback copy (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 4,094 | 8 | 3 | 6 | 88.00 | 176.00 | 151.94 |
| 8 | 8,190 | 8 | 3 | 6 | 133.20 | 232.20 | 336.19 |
| 4 | 16,382 | 8 | 3 | 6 | 144.89 | 199.89 | 426.08 |

All three allocation boundaries matched the corresponding serial replies, including rewind, forced copy and reset. The last trial crossed 16,384 positions and exposed room for 24,576 rows. This checks growth past the doubling range. It does not test the entire 32,768-token window.

The engine now grows the attention buffers for the A20 Pro and Qwen4-35B with contexts of at least 4,096 tokens on 16 KiB pages. It keeps the configured precision and reserves the full address range. The [smaller session comparison](#attention-allocation-and-the-automatic-expert-budget) found 187.4 MiB less median footprint at the end of short requests at the same expert capacity. Average request duration changed by less than 1 ms. This decision rests on memory savings, output checks and recovery.

### Expert capacity through a conversation

The six-call sessions compare the fixed 4,096 MiB cache and the guarded automatic choice on the same six-bit engine. Each session begins with code or writing, continues the incomplete answer, and asks for three reasons. It then resets before each of three requests, switching to the other subject, returning to the first, then repeating it immediately. Only the first call includes opening the engine. All calls include any reset time.

The Duo ran 108 calls. Its 10 scored sessions matched serial at every draw, including 3,120 full score vectors across all checked paths. The ordinary comparison used 4 pairs in both orders. Of the timed automatic sessions, the planner chose 4 at 4,608 MiB. Times below are means of the matched calls and sums for each combined period. Negative changes favor the automatic policy. Requested bytes include predicted reads and do not measure storage traffic.

| Call | Fixed, s | Automatic, s | Total change | Faster | First text | Fewer misses | Fewer MiB requested |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 3.918 | 4.259 | +8.72% | 0/4 | +15.63% | 164.0 | 186.4 |
| Continue | 0.776 | 0.756 | -2.63% | 4/4 | -3.32% | 98.0 | 115.2 |
| Follow-up | 1.593 | 1.450 | -9.01% | 4/4 | -17.31% | 460.5 | 489.5 |
| Change subject | 2.539 | 2.384 | -6.13% | 4/4 | -11.76% | 441.5 | 473.7 |
| Return | 2.288 | 2.107 | -7.92% | 4/4 | -17.84% | 565.5 | 562.1 |
| Repeat | 1.766 | 1.544 | -12.57% | 4/4 | -25.99% | 786.0 | 806.0 |
| All later calls | 8.962 | 8.240 | -8.06% | 4/4 | -17.17% | 2351.5 | 2446.5 |
| Full session | 12.880 | 12.499 | -2.96% | 4/4 | -1.78% | 2515.5 | 2632.9 |

Full-session time changed -1.88% with the fixed budget first and -4.03% in reverse order. Code changed -3.02%, writing -2.90%. The 4 pairs without a thermal or transfer retry changed -2.96%.

The 4,608 MiB budget improved all 20 later calls and all four sessions. Opening a conversation took an extra 341 ms on average, including the first reply. Keep the 4,096 MiB control for the next test and delay use of the additional slots until generation.

### Saving expert slots for generation

The six-call sessions compare the fixed 4,096 MiB cache and the same starting allowance followed by all eligible slots for generation on the same six-bit engine. Each session begins with code or writing, continues the incomplete answer, and asks for three reasons. It then resets before each of three requests, switching to the other subject, returning to the first, then repeating it immediately. Only the first call includes opening the engine. All calls include any reset time.

The Duo ran 108 calls. Its 10 scored sessions matched serial at every draw, including 3,120 full score vectors across all checked paths. The ordinary comparison used 4 pairs in both orders. The deferred policy ran 4 trials at 4,608 MiB. Its first prompt could fill only 4,096 MiB. The limit was temporary and every trial checked it had lifted by the end of the first reply. Times below are means of the matched calls and sums for each combined period. Negative changes favor the temporary limit. Requested bytes include predicted reads and do not measure storage traffic.

| Call | Fixed, s | Deferred, s | Total change | Faster | First text | Fewer misses | Fewer MiB requested |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 4.363 | 4.180 | -4.21% | 3/4 | -5.57% | 161.5 | 182.1 |
| Continue | 0.771 | 0.753 | -2.34% | 3/4 | -0.93% | 98.0 | 115.2 |
| Follow-up | 1.601 | 1.450 | -9.45% | 4/4 | -17.32% | 460.5 | 489.5 |
| Change subject | 2.528 | 2.400 | -5.06% | 4/4 | -10.18% | 441.5 | 473.7 |
| Return | 2.278 | 2.119 | -6.96% | 4/4 | -16.57% | 565.5 | 562.1 |
| Repeat | 1.747 | 1.566 | -10.36% | 4/4 | -24.36% | 786.0 | 806.0 |
| All later calls | 8.926 | 8.289 | -7.14% | 4/4 | -15.91% | 2351.5 | 2446.5 |
| Full session | 13.289 | 12.469 | -6.18% | 4/4 | -10.59% | 2513.0 | 2628.6 |

Full-session time changed -7.98% with the fixed budget first and -4.34% in reverse order. Code changed -6.66%, writing -5.71%. The 4 pairs without a thermal or transfer retry changed -6.18%.

Timing improved across the four sessions. The average first reply saved 184 ms, but its setup alone saved 236 ms. The apparent opening gain therefore vanishes if we measure from the end of setup. The full session still saved 585 ms excluding setup. The last pair crossed a window boundary. The first three pairs, taken in one window, saved 6.70% overall. The two capacity studies used different builds, so compare both policies in one build using the app’s actual session preparation.

### Prepared conversation budgets

Device record. The public session preparer had 2.006–2.123 s before Send and read 960 opening experts per timed run. Time starts at Send. Each session contains an initial code or writing request, then three new messages asking for reasoning, revision and a correction. The app can save a previous prompt. No reset or repeated request occurs within a session. The eight checks matched serial across 1,664 target draws. All 18 timed sessions matched tokens and seeds without recording full scores. Each policy occupied each order position once per subject.

The fixed cache was 4,096 MiB. The larger cache was 4,608 MiB in 12 timed sessions. Extra at decode starts with 4,096 MiB usable until the first generation pass.

| Change | Period | Reference, s | Trial, s | Time | Faster | First text | Fewer misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed → All at open | Open | 3.033 | 3.246 | +7.02% | 1/6 | +15.98% | 191.0 |
| Fixed → All at open | Follow-ups | 4.830 | 4.372 | -9.48% | 6/6 | -18.23% | 1540.0 |
| Fixed → All at open | Full | 7.862 | 7.617 | -3.11% | 5/6 | +1.48% | 1731.0 |
| Fixed → Extra at decode | Open | 3.033 | 3.259 | +7.45% | 1/6 | +15.52% | 179.0 |
| Fixed → Extra at decode | Follow-ups | 4.830 | 4.384 | -9.22% | 6/6 | -18.32% | 1540.0 |
| Fixed → Extra at decode | Full | 7.862 | 7.643 | -2.79% | 4/6 | +1.18% | 1719.0 |
| All at open → Extra at decode | Open | 3.246 | 3.259 | +0.40% | 3/6 | -0.40% | -12.0 |
| All at open → Extra at decode | Follow-ups | 4.372 | 4.384 | +0.29% | 1/6 | -0.11% | 0.0 |
| All at open → Extra at decode | Full | 7.617 | 7.643 | +0.34% | 3/6 | -0.30% | -12.0 |

Fixed → All at open changed full conversations -7.02% on code and +0.77% on writing. The 6 pairs without retries changed -3.11%. Fixed → Extra at decode changed full conversations -6.65% on code and +1.05% on writing. The 6 pairs without retries changed -2.79%. All at open → Extra at decode changed full conversations +0.40% on code and +0.28% on writing. The 6 pairs without retries changed +0.34%.

The final writing comparison crossed a window boundary after the fixed control. Across the first five complete groups, the four calls averaged 7.858 s at 4,096 MiB, 7.470 s with 4,608 MiB available immediately and 7.574 s with deferred slots. Both larger policies reduced follow-up misses, but neither avoided slower openings. Withholding slots in already allocated banks gave no consistent advantage. Drop that implementation. Test allocating the extra banks after the first token.

### Automatic cache recovery on the Duo

The Duo record covers 1,248 draws in 24 calls. Each session used the same code prompt and three new follow-ups as the prepared conversation test. The complete scores, sampled IDs, text and seeds match both serial references. The 4,352 MiB test capped spare memory in the planner. The allocation test returned nil instead of requesting the twelfth Metal bank. The pressure cases called the cache-reduction path after opening, before the first prompt. These are controlled failures, not iOS low-memory terminations. The isolated test weights were removed.

| Case | Planned MiB | Selected MiB | Usable MiB | Preloaded | Reductions | Draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 4096 | 4096 | 4095.1 | 960 | 0 | 208 |
| Refuse final cache bank | 4608 | 4096 | 4095.1 | 960 | 0 | 208 |
| 4,352, deferred | 4352 | 4352 | 4351.6 | 960 | 0 | 208 |
| Pressure, deferred | 4608 | 4608 | 3462.5 | 960 | 1 | 208 |
| 4,352, eager | 4352 | 4352 | 4351.6 | 960 | 0 | 208 |
| Pressure, eager | 4608 | 4608 | 3462.5 | 960 | 1 | 208 |

The largest allocation was optional. Refusing its last bank selected 4,096 MiB. A memory-pressure request left 3,462.5 MiB and retired the withheld slots in the deferred case. None of the four-call conversations changed.

### Searching the expert cache in groups

The reader normally scans the available slots to find an eviction victim. The alternatives cache one candidate per group of slots, then rescan a group as needed. Each run recorded a fingerprint of the ordered slot choices. The selection rule and the protection of upcoming layers stay unchanged. These counts describe the search on the CPU.

The Duo ran 10 checks across 2 prompt and length combinations. The prefill scores, all 1,280 sampled score vectors, output tokens and final sampling state agreed with the respective serial run. The 16 timed requests omitted score capture. They repeated the same tokens and final sampling state. The number of thermal or transfer retries was 0. Trial data

Counts are summed over the check trials only.

| Variant | Checks | Searches | Slot visits | Group visits | Checks per search |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 2 | 5,366 | 22,896,722 | 0 | 4,267.0 |
| 32 slots | 2 | 5,366 | 722,694 | 719,044 | 268.7 |
| 64 slots | 2 | 5,366 | 889,492 | 359,522 | 232.8 |
| 128 slots | 2 | 5,366 | 1,220,628 | 182,444 | 261.5 |

Elapsed times are changes in sums over matched rounds. Negative values are faster. Generation starts at the first token. Read wait overlaps GPU work. Wins count faster pairs for that column.

| Variant | Pairs | Ran first | Read wait | First token | Generation | Wins | Total | Total wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 slots | 4 | 2 | +0.44% | +2.83% | -0.33% | 3/4 | +1.08% | 2/4 |
| 64 slots | 4 | 2 | +0.04% | +0.10% | -0.56% | 3/4 | -0.27% | 2/4 |
| 128 slots | 4 | 2 | -0.24% | +3.87% | -0.82% | 3/4 | +1.27% | 2/4 |

Keep the current linear search. Groups of 64 reduced checks per eviction from 4,267 to 233 but saved just 0.27% overall, with two wins in four pairs. The other sizes increased total time. All three kept the same eviction sequence.

### Growing the cache after the first token

Raw records: [duo-a20-dec21-after-send.json](../Benchmarks/results/duo-a20-dec21-after-send.json).

Each session prepared the engine for about two seconds, then sent a code or writing request and three new follow-ups. The fixed cache used 4,096 MiB. The two larger settings used 4,608 MiB in all 12 timed sessions. One allocated everything while opening. The other read the first prompt with 4,096 MiB and added the remaining Metal banks once the first token was ready.

| Change | Period | Reference, s | Trial, s | Time | Faster | First text | Fewer misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed → all at open | Open | 3.338 | 3.498 | +4.82% | 0/6 | +11.25% | 191 |
| Fixed → all at open | Follow-ups | 4.843 | 4.403 | -9.08% | 6/6 | -18.56% | 1,540 |
| Fixed → all at open | Full | 8.181 | 7.902 | -3.41% | 6/6 | -0.22% | 1,731 |
| Fixed → after the first token | Open | 3.338 | 3.285 | -1.58% | 3/6 | -5.03% | 179 |
| Fixed → after the first token | Follow-ups | 4.843 | 4.393 | -9.30% | 6/6 | -18.07% | 1,540 |
| Fixed → after the first token | Full | 8.181 | 7.678 | -6.15% | 6/6 | -10.05% | 1,719 |

Whole conversations fell 8.73% on code and 3.65% on writing. Each policy ran once in every order position for each prompt. Eleven separate checks matched serial decoding on all 2,288 target draws. They include a refused Metal allocation, a 4,352 MiB ceiling and a cache reduction before the first prompt.

Keep growth after the first token. It avoids the slower first reply seen when all banks are allocated at open.

### Where the time goes with six-bit weights

Raw records: [duo-a20-dec20-six-storage.json](../Benchmarks/results/duo-a20-dec20-six-storage.json), [duo-a20-dec21-stage-clocks.json](../Benchmarks/results/duo-a20-dec21-stage-clocks.json).

These runs use six-bit dense weights, paired prompt panels unless noted, and 8,192 context. They record when each command was submitted, started and finished, and when each flash read ran. The recording adds overhead, so these times do not count as speed results.

| Prompt | Phase | Window, ms | GPU busy | Reads while the GPU waits, ms |
| --- | --- | ---: | ---: | ---: |
| Writing, 51 tokens | Prompt | 2,081 | 28% | 1,137 |
| Writing, 51 tokens | Reply | 1,992 | 75% | 236 |
| 627 tokens | Prompt | 4,265 | 35% | 2,201 |
| 627 tokens | Reply | 723 | 53% | 69 |
| 3,652 tokens, one panel at a time | Prompt | 11,593 | 83% | 746 |

Replaying the recorded dependencies at the original speed reproduced every window. With reads 1.5 times as fast, predicted replies gained 10.3% on code, 6.9% on writing, 5.0% after 627 tokens and 6.6% after 3,652 tokens. With instant reads the limits are 22.7%, 13.5%, 9.7% and 15.2%.

The reply windows after long prompts include a slow first pass. Metal needs hundreds of milliseconds to bring back weights that the prompt did not use. That explains why the GPU looks less busy in those replies.

### Profiling the A20 Pro and its flash

Raw records: [duo-a20-dec21-chip.json](../Benchmarks/results/duo-a20-dec21-chip.json).

A separate probe in the lab app ran twice from a nominal thermal state, in shuffled order. Ranges show the two runs.

**GPU speed after a gap.** Each row repeats the same compute kernel, which takes 162–170 µs back to back.

| Gap | CPU sleeps, µs | CPU stays busy, µs | Tiny GPU command, µs |
| ---: | ---: | ---: | ---: |
| 0.15 ms | 262 | 162–187 | 162 |
| 0.4 ms | 525–527 | 170–187 | 162 |
| 1 ms | 524–525 | 170–187 | 206 |
| 2 ms | 522 | 206–218 | 162–187 |
| 4 ms | 522–523 | 392 | not run |

This pattern fits a GPU that lowers its clock when the phone goes idle. Expert reads create such gaps in every reply, but recorded replies do not show the slowdown after gaps of up to 1.6 ms. An earlier version of this section blamed the gap for 10–15% longer commands. A [later check](#second-hardware-review-of-the-a20-pro) found that those commands computed an extra expert.

**Flash.** One expert is about 1 MB.

| Readers | Speed, GB/s | Median read, ms |
| ---: | ---: | ---: |
| 1 | 2.3 | 0.43 |
| 2 | 2.9 | 0.69 |
| 4 | 2.9 | 1.37 |
| 8 | 2.9 | 2.75 |
| 32 | 2.9 | 10.95 |

**A demand read next to other reads.**

| Other readers | Their priority | Demand read, ms | Other reads, GB/s |
| ---: | --- | ---: | ---: |
| 0 | | 0.63–0.64 | |
| 4 | Same | 1.65 | 2.5 |
| 4 | Lower | 0.96 | 2.3 |
| 8 | Same | 3.02 | 2.7 |
| 8 | Lower | 0.97 | 2.2–2.3 |

Lower disk priority helps most, and it costs the other readers little speed. The usual scheduling classes changed less.

### Signals between the CPU and GPU

Raw records: [duo-a20-dec21-signals.json](../Benchmarks/results/duo-a20-dec21-signals.json).

The probe ran twice at the nominal thermal state. It prepared 162 µs of GPU work, waited, and then gave the start signal. The table shows the median time from the signal until the work finished.

| Way to start | 0.2 ms wait, µs | 0.8 ms wait, µs | 2.5 ms wait, µs |
| --- | ---: | ---: | ---: |
| Submit after the wait | 661 | 270–273 | 545–583 |
| Submit early, open with an event | 635–641 | 246–265 | 838–845 |
| Submit after the wait, tiny command on a second queue | 242–246 | 214–248 | 213–245 |
| Submit early, tiny command on a second queue | 211–226 | 204–227 | 203–226 |

The idle GPU often ran the same work at about a third of its speed, 522–526 µs instead of 162. That did not happen in every group, so the first two rows vary with the wait. With the tiny command it never happened.

A memory flag cannot replace an event. A running command kept reading the old value until it reached its limit.

### Shorter handoffs between the GPU and CPU

Raw records: [duo-a20-dec21-handoff.json](../Benchmarks/results/duo-a20-dec21-handoff.json).

Each conversation has an opening message and three follow-ups. The table compares each change with the current engine in the same round. The first three changes ran twice for each prompt in one session. The last three ran once for each prompt in a second session.

| Change | Whole conversation, median | Pairs ahead | Follow-ups, median | Pairs ahead |
| --- | ---: | ---: | ---: | ---: |
| Poll and submit early | −3.0% | 4 of 4 | −4.1% | 4 of 4 |
| Poll, submit early, read forecasts alongside | −1.6% | 2 of 4 | −3.3% | 3 of 4 |
| Read forecasts alongside | −0.6% | 2 of 4 | +0.1% | 2 of 4 |
| Poll | −1.8% | 2 of 2 | −3.6% | 2 of 2 |
| Submit early | +2.5% | 1 of 2 | −1.1% | 2 of 2 |
| Poll with yields, submit early | −1.7% | 2 of 2 | −1.6% | 1 of 2 |

One run of the current engine took 10.39 s. Its other writing runs took 7.67–7.92 s. It stays in the record, so medians are the fair comparison here and averages are not.

iOS ended the lab app twice during these sessions because the phone ran short of memory. Finished conversations were already saved. The two missing ones ran again after a restart. No earlier session in the phone’s remaining memory reports ended this way. The larger expert cache from [the growth test](#growing-the-cache-after-the-first-token) raised the app’s peak from 4.48 to 4.86 GiB, so memory headroom is the next measurement.

### Memory headroom across the whole phone

Raw records: [duo-a20-dec22-headroom.json](../Benchmarks/results/duo-a20-dec22-headroom.json).

iOS ended the lab app twice on the night of December 21, both times with the larger cache that grows after the first token. These runs recorded memory for the whole phone 20 times a second to find out why.

| Expert cache | Pinned at peak, GiB | Least free or reclaimable, GiB | App at peak, GiB |
| ---: | ---: | ---: | ---: |
| 4,096 MiB | 7.9–8.0 | 1.9 | 4.4 |
| 4,352 MiB | 8.1–8.3 | 1.6 | 4.6 |
| 4,608 MiB | 8.4–8.6 | 1.3 | 4.9 |

The phone pins about 1.7 GiB before the model opens. The model’s own memory explains the rest, so none of these runs came near a limit.

The phone’s own reports look different. In eight of eleven, 9.4–9.8 GiB was pinned while the lab app had its usual size. That is about 1.2 GiB more than in the sampled runs. The Neural Engine service was active in seven of those eight. In the remaining one, two copies of it were idle. It was idle in all three lower reports. Photo and video analysis was running at both kills. This points to Neural Engine work from iOS as the source of the extra memory, but the reports do not name its owner.

With a cache of 4,096 MiB or an earlier test at 5,120, the lab app survived up to 9.68 GiB pinned. With 4,608 MiB it was ended at 9.76 and 9.78. The engine’s own check could not prevent this. It asks how much memory iOS allows the app, which was still 1.2 GiB in the sampled runs.

The extra cache is worth having. The table compares each size with 4,096 MiB across 12 pairs.

| Expert cache | Whole conversation | Pairs ahead | Follow-ups | Pairs ahead | Fewer reads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,352 MiB | −3.1% | 10 of 12 | −6.1% | 12 of 12 | 10% |
| 4,608 MiB | −6.1% | 11 of 12 | −9.9% | 12 of 12 | 18% |

The next test keeps the larger cache and gives the extra part back when the phone runs short.

### Memory warnings and the larger cache

Raw records: [duo-a20-dec22-memory-warnings.json](../Benchmarks/results/duo-a20-dec22-memory-warnings.json).

The growth test measured a lab app that ignores memory warnings. Rill answers each one by dropping a quarter of its expert cache. These runs answer warnings the way Rill does and compare three setups with the same conversations.

| Setup | Whole conversation | Pairs ahead | Follow-ups | Pairs ahead | Writing | Code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 4,096 MiB | reference | | reference | | reference | reference |
| Grow to 4,608 MiB, drop a quarter at the warning | −3.2% | 6 of 10 | −6.9% | 8 of 10 | +1.6% | −7.9% |
| Grow to 4,608 MiB, keep it while the phone has room | −5.2% | 10 of 10 | −9.3% | 10 of 10 | −2.0% | −8.3% |

The warning arrives at 4,915 MiB, which is 80% of the app’s limit on this phone. Writing conversations cross that line in the last follow-up. The code conversations here never cross it. The phone still had 1.3–1.8 GiB free or reclaimable at each timed warning.

The new policy checks the whole phone. It keeps the cache at a warning when the phone has at least 1,200 MiB of room and the app has at least 768 MiB left. Otherwise it returns only the extra 512 MiB. Between steps it also returns the extra part when room falls below 900 MiB. It grows again after a pause once room is back above 1,700 MiB.

The checks forced a shrink during a reply and a second growth. Every token, seed and score matched the serial engine. Without a shortage, the policy changed the median conversation by 0.04% across six pairs and read the same experts.

### Keeping the GPU awake during reads

Raw records: [duo-a20-dec21-awake.json](../Benchmarks/results/duo-a20-dec21-awake.json).

The chip profile showed two delays between layers. The GPU slows down when it has nothing to do for 0.4 ms, and a forecast read can hold up a read the reply needs. These runs test a remedy for each in whole conversations. They also repeat polling with early submission.

| Change | Whole conversation, median | Pairs ahead | Follow-ups, median | Pairs ahead |
| --- | ---: | ---: | ---: | ---: |
| Poll and submit early | −3.2% | 4 of 4 | −3.7% | 4 of 4 |
| Poll, submit early, keep the GPU awake during reads | +0.1% | 2 of 4 | −0.4% | 2 of 4 |
| Keep the GPU awake during reads | +0.7% | 2 of 4 | +1.9% | 0 of 4 |
| Lower disk priority for forecasts | +0.9% | 2 of 4 | +0.9% | 1 of 4 |

The tiny commands helped in the isolated probe, where the GPU had no other work. In a reply, the cached experts already keep it busy during most reads, so they mostly compete with real work. Keeping the GPU awake all the time was far worse and was only checked once.

The engine now uses polling and early submission on the A20 Pro. The engine version adds one check: at the end of each pass it confirms that the last command succeeded. The combined check on the Duo still has to cover that version.

### Returning the extra cache in a simulated shortage

Raw records: [duo-a20-dec22-pinned.json](../Benchmarks/results/duo-a20-dec22-pinned.json).

These runs copy the shortage that ended the lab app. From the second reply the app holds 640 MiB of random data, which iOS cannot compress, and a 900 MiB block that the GPU has pinned. Both stay until the fourth reply is done.

| Setup | Conversations | Code | Writing | Least room |
| --- | ---: | ---: | ---: | ---: |
| 4,608 MiB, never returned | 2 | 8.35 s | 8.50 s | 727–741 MiB |
| 4,608 MiB, returned in a shortage | 4 | 8.44 and 8.65 s | 8.36 and 8.94 s | 725–850 MiB |
| Fixed 4,096 MiB | 2 | 8.88 s | 8.63 s | 1,010–1,037 MiB |

The safeguard returned the extra 508 MiB in every run, during the second reply. The app’s own memory fell from about 5,520 to 5,010 MiB, which is the level of the fixed 4,096 MiB setup. These are too few runs to compare speed. They show no large cost.

The unprotected build also survived. The shortage reached 9.2–9.3 GiB pinned while it was held, and the real kills came at 9.76 and 9.78 GiB. An app cannot pin that much itself, because iOS and Metal limit it earlier. So these runs prove that the safeguard acts and keeps the reply correct. They do not prove that it would have prevented the two kills.

Three more conversations compared scores under the same pressure. The cache shrank in the middle of a reply in two of them, and one grew back to full size later. All 624 target draws matched the serial engine.

The engine now includes the safeguard and the new response to memory warnings on the A20 Pro.

### Keeping model memory ready

Raw records: [duo-a20-dec22-weights-ready.json](../Benchmarks/results/duo-a20-dec22-weights-ready.json).

Metal prepares memory for the GPU when a command first needs it, and it can release that memory again while the user reads. These runs ask for it earlier. Twelve checks matched 2,496 serial target draws before any timing.

**Long prompts.** Two prompts with 627 and 3,652 tokens, each in both orders. Three follow-ups come after each one.

| Requested | First reply | Pairs ahead | Whole conversation | Pairs ahead | Follow-ups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weights near the end of a long prompt | −3.7% | 4 of 4 | −2.4% | 4 of 4 | +1.4% |
| Weights and experts near the end of a long prompt | −2.5% | 3 of 4 | +0.5% | 2 of 4 | +4.2% |
| Weights and experts before Send and with each message | −5.5% | 4 of 4 | −2.5% | 4 of 4 | +2.9% |
| Same, never released | −5.2% | 4 of 4 | −3.1% | 4 of 4 | +0.0% |

**Short prompts with 20 seconds between messages.** Two prompts, each in both orders.

| Requested | First word of follow-ups | Rest of the follow-ups | Whole conversation | Pairs ahead |
| --- | ---: | ---: | ---: | ---: |
| Weights with each message | +2.9% | +1.1% | +1.0% | 2 of 4 |
| Weights and experts with each message | −17.1% | +4.4% | −1.0% | 2 of 4 |
| Weights and experts before Send and with each message | −9.0% | +5.5% | −0.1% | 2 of 4 |
| Same, never released | −13.0% | +0.5% | +9.9% | 0 of 4 |

All changes are medians against the current engine of that build, which did not yet poll or submit early.

Three of the four versions release their request after the first reply step. Metal then has to prepare the memory again while the reply is running, which fits the slower follow-ups. The version that never releases avoids that, but its first short reply took 26% longer. The cache grows right after the first token, and that version requests all of it again at that moment.

Most conversations with pauses also had one start that was 0.2–0.4 s slower than the others. It appeared in every setup, at different messages. Time spent reading and on the GPU was the same as in normal starts. The next build adds time markers to find it.

The next build holds the memory until the reply ends and leaves the added banks out of the running request.

### Reading the last token during the first layer

Raw records: [duo-a20-dec22-late-inputs.json](../Benchmarks/results/duo-a20-dec22-late-inputs.json).

Every reply pass starts with inputs for its tokens. Each token needs its embedding and 16 lexical rows, which are separate small reads from flash. Drafting already hides these reads for every token except the last one, because that token is only known when drafting ends. Without drafting, nothing hides them. Traces showed the GPU idle for about 1.4 ms at that point in every pass.

The model first uses the lexical rows in its second layer. The change loads the embedding, starts the first layer and reads the rows on another thread. The second layer waits until they arrive. A separate change splits the 16 reads across four threads.

| Change | After the first token, median | Pairs ahead | Whole conversation, median | Pairs ahead |
| --- | ---: | ---: | ---: | ---: |
| Read during the first layer | −1.1% | 4 of 4 | −2.0% | 2 of 4 |
| Four threads | −0.7% | 3 of 4 | −1.2% | 2 of 4 |
| Both | −1.8% | 4 of 4 | −3.0% | 4 of 4 |
| Both, without drafting | −3.3% | 4 of 4 | −3.3% | 4 of 4 |

The change does not touch the first prompt, but its time varied by up to 0.3 s between runs. That adds to the whole-conversation figures here, so the time after the first token is the fairer measure.

Ten checks matched 2,080 serial target draws, seeds and scores. The engine now includes both parts. The combined check on the Duo still has to cover that version.

### Holding model memory until the reply ends

Raw records: [duo-a20-dec22-ready-replies.json](../Benchmarks/results/duo-a20-dec22-ready-replies.json).

The [previous test](#keeping-model-memory-ready) released its requests after the first reply step, and replies got slower. These versions hold the memory until the reply ends. Every version ran on the current engine with polling, early submission and the larger cache.

| Requested | 20-second pauses | Pairs ahead | No pauses | Pairs ahead | Long prompts | Pairs ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| With each message | −4.8% | 2 of 4 | +0.2% | 2 of 4 | −0.2% | 3 of 4 |
| Also before the first Send and near the end of a long prompt | −8.5% | 4 of 4 | −3.1% | 4 of 4 | −3.8% | 3 of 4 |
| Same, weights only | −4.4% | 3 of 4 | +1.0% | 1 of 4 | −2.4% | 3 of 4 |

These are medians for whole conversations. Holding the memory removed the slowdown. The replies themselves took the same time as before, within 0.6% at the median for short prompts. Without any pause, follow-ups started 10–25 ms later because the memory was released and requested again at once.

**Why some starts are slow.** The build recorded the phone’s memory 20 times a second. About a second after a reply, Metal releases the model’s memory and pinned memory falls from about 8.5 to 1.7 GiB. iOS then sometimes compresses the expert cache. In one conversation the compressor grew from 1.0 to 4.9 GiB during a 20-second pause. The next prompt waited about 0.4 s in its first layers while iOS unpacked it. In the worst case this took 2.1 s, and the first token arrived after 2.5 s instead of 0.4 s. Starts without this growth had no delay.

The expert cache holds quantized weights, which hardly compress. iOS gains almost nothing from the work. A request at Send comes too late to hide the unpacking, so every version still had some slow starts. The next test makes the request while the user types.

**A missed cache growth.** After the 3,652-token prompt, the two versions that requested the reply weights early did not get the larger cache. The phone was briefly below the 1,700 MiB that growth requires. The engine only checked again after 30 s, which was longer than the conversation. The next build checks after 2 s.

### Preparing memory while the user types

Raw records: [duo-a20-dec22-typing.json](../Benchmarks/results/duo-a20-dec22-typing.json).

iOS [compresses the idle expert cache](#holding-model-memory-until-the-reply-ends) while the user reads, and the next prompt has to wait for it. These versions bring the memory back two seconds before each follow-up, as an app could do when the user starts typing. The full version also prepares it before the first Send and three layers before the end of a long prompt. Both hold it until the reply ends.

Each version ran four conversations of four replies per setup, in both orders. The numbers are medians against the current engine.

| Setup | Version | Whole conversation | Pairs ahead | First word of follow-ups |
| --- | --- | ---: | ---: | ---: |
| 20-second pauses | Before follow-ups | −6.0% | 3 of 4 | −34.8% |
| 20-second pauses | Full | −8.6% | 4 of 4 | −33.9% |
| 60-second pauses | Before follow-ups | −22.8% | 4 of 4 | −54.0% |
| 60-second pauses | Full | −24.9% | 4 of 4 | −57.2% |
| Long prompts, 20-second pauses | Full | −11.9% | 4 of 4 | −50.7% |

Longer pauses cost the current engine more, because iOS has more time to compress. After 60 seconds its follow-ups took 0.93 s to the first token at the median and 2.43 s at worst. With the full version they took 0.38 s and 0.88 s. The speed of the replies themselves did not change with short prompts.

**Long prompts.** Preparing the reply weights near the end of the prompt removed a slow first reply pass. On long prompts without the typing request, conversations took 6.3% less time, 3 of 4 pairs ahead. The larger cache now arrived after every long prompt. In three conversations the phone was briefly too short of memory for it, and the check two seconds later succeeded.

**A real shortage.** In one conversation iOS sent a memory warning during the pause. Other work then pinned about 1.1 GiB just as the memory was being prepared. Total pinned memory reached 9.3 GiB, and iOS had ended the test app at 9.76 GiB before. The safeguard returned 508 MiB before the prompt started, and the conversation finished with the same tokens. That pair counts in the table and is the one that the first version lost.

**In the engine.** `Session.prepareReply()` does this for apps. Nothing checks for a shortage while the user types, so the public version adds a limit. It releases the memory 10 seconds after the last call, on a memory warning and before encoding an image. For the first message, `SessionPreparation` makes the request as soon as the model has loaded. The public version has passed its own tests, and its [run on the phone](#typing-preparation-in-the-released-engine) followed on December 31.

### The gap between two draft steps

The engine drafts up to three tokens before each pass. After every draft step the CPU reads the winner and starts the next step. Running the steps as one chain on the GPU would remove that round trip.

This uses four replies recorded on the iPhone Duo on December 21, two with code and two with writing. They hold 208 draft steps. Of those, 82 followed another step in the same pass, so only their gaps could disappear.

| Reply | Steps that follow another | Median gap | All gaps | Share of reply time |
| --- | ---: | ---: | ---: | ---: |
| Code, first recording | 26 | 0.32 ms | 8.4 ms | 0.53% |
| Code, second recording | 26 | 0.30 ms | 7.6 ms | 0.48% |
| Writing, first recording | 15 | 0.38 ms | 6.6 ms | 0.33% |
| Writing, second recording | 15 | 0.37 ms | 7.0 ms | 0.37% |

The recordings are older than [polling](#shorter-handoffs-between-the-gpu-and-cpu), which has shortened these round trips since. The real saving would be smaller still. Each step also needs its token’s lexical rows from flash, which a chain on the GPU could not read. The idea is dropped.

The same recordings had the GPU idle for 9–13% of reply time outside of expert reads. That is too much to drop the idea of submitting a whole pass at once. A build that measures what is left in the current engine is ready for the phone.

### Second hardware review of the A20 Pro

Seven separate reviews looked for changes that only make sense on this chip and phone. Each covered one part: GPU cores and Neural Accelerators, the Neural Engine, CPU cores, flash, memory, submission and heat, and the schedule as a whole. The [idea list](duo-experiments.md#follow-up-ideas-by-family) has the results by family.

Nothing in this section ran on the Duo. The numbers come from recorded Duo runs and from the model files. They show how much an idea could save at most. The traces are from December 20 and 21, before polling, early submission and late input reads.

**GPU speed after a gap, corrected.** Median time in µs of the command that finishes one recurrent layer and routes the next, with one row. The number of commands is in brackets.

| New experts | No gap | 0.1–0.4 ms | 0.4–0.8 ms | 0.8–1.6 ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 424 (2,329) | | | |
| 1 | 463 (437) | 465 (229) | 460 (436) | |
| 2 | 492 (19) | 490 (111) | 488 (154) | 492 (62) |

A new expert adds 30–40 µs of work. A gap adds nothing. Layers without a new expert have no gap at all.

**A reply pass.** Its length is close to 28.6 ms plus 5.1 ms per row plus 0.24 ms per missed expert. The fixed part is mostly reading dense weights. That favours more accepted tokens per pass and fewer missed experts.

**Waiting for reads.** Milliseconds per pass beyond the GPU work of that layer.

| Rows | Read was never forecast | Forecast was right but late |
| ---: | ---: | ---: |
| 1 | 2.8–4.1 | 1.3–2.0 |
| 2 | 2.7–3.3 | 3.3–5.3 |
| 3, writing | 3.2–3.3 | 2.5–2.6 |
| 3, code | 4.1–4.8 | 9.3–10.2 |
| 4, code | 3.9–4.0 | 11.8–12.5 |

**Loading more experts before the first Send.** Average number of experts that six short prompts still had to read after Send. The learned order never included the prompt being tested.

| Loaded early | Current order | Current order, later layers protected | Learned order, later layers protected |
| ---: | ---: | ---: | ---: |
| 960, today | 3,334 | 3,308 | 3,308 |
| 1,920 | 3,006 | 2,867 | 2,451 |
| 3,200 | 2,788 | 2,245 | 1,561 |
| 3,800 | 2,829 | 1,969 | 1,307 |

At 0.35 ms per expert, 3,800 early reads could save 0.4–0.7 s before the first word. The six prompts share their opening and are few, and iOS may compress the loaded experts before the user presses Send. Only the Duo can answer that.

**The last prompt layer.** Time from the end of its routing to the end of the prompt, with drafting.

| Prompt tokens | Time, ms | Share of the prompt |
| ---: | ---: | ---: |
| 51–52 | 43–52 | 1.9–2.5% |
| 627 | 191–223 | 4.7–5.6% |
| 3,652 | 271–438 | 2.4–4.1% |

The first word needs only the last row and the vocabulary projection, which took 6–10 ms in most runs.

**Compression.** We compressed every 40th expert, 256 in total, with LZ4, LZFSE, zlib, LZMA and LZBitmap. The results were 99.9–100.9% of the original size.

### Builds prepared while the Duo was away

Nothing in this section ran on the Duo. The Mac checks compare results only and say nothing about speed on the phone.

**Second chip probe.** Each section answers one question that an idea in the [list](duo-experiments.md#follow-up-ideas-by-family) depends on.

| Section | Question | Decides |
| --- | --- | --- |
| Tiles | How fast are the Neural Accelerators with half, full, 8-bit and mixed inputs, with 8 to 32 rows, and with one or four SIMD groups? | Half-precision inputs |
| Experts | How long does one EXL3 expert take with 8 to 64 rows on the accelerators and with the current matrix kernel? | Small expert groups on the accelerators |
| Rows | Does a row change when other rows in its group change? | Whether grouping can stay exact |
| Dense | Is it faster to unpack six-bit weights straight into the matrix unit? | Direct unpacking |
| Reply | How fast are six-bit and EXL3 weights read with one to four rows? | Dense weights in EXL3 form |
| Chain | How much data can one command leave in the GPU cache for the next? | Strips that fit the cache |
| Processor | What happens to the CPU matrix unit and the GPU when both work? | Sharing expert work with the CPU |
| Overlap | How long do dense and expert work take one after the other and side by side? | The shared expert beside the cached ones |
| Filler | How soon does the GPU start after a signal if filler ran before it? | Filler only on layers that miss |
| Unpack | How fast do one, two, four and six threads bring back a compressed cache? | Unpacking on several cores |

The eleventh section records where the matrix unit keeps each value.

**Four ideas in one build.** Each has its own switch, so the Duo can compare them alone and together against the current engine in the same app.

| Version | Change |
| --- | --- |
| Tail | The last layer computes experts only for the last prompt token |
| Beside | The shared expert runs as a separate command |
| Wide, every | Forecast reads start together with needed reads in passes of three or more rows, or in every pass |
| Fill, learned | 3,200 or 3,800 experts load before the first Send |

The Mac does not run the A20 Pro’s own prompt kernels, so each version still has to match the serial reference on the Duo before it is timed.

### Idle time in the current engine

Raw records: [duo-a20-dec31-idle.json](../Benchmarks/results/duo-a20-dec31-idle.json).

This trace records every GPU command, expert read and CPU wait in four conversations of four replies. It is the first one with polling, early submission, late input reads and held memory together. The test app was rebuilt for it, and its replies match the serial engine and the hashes recorded earlier in December.

Milliseconds per reply pass:

| Conversation | Pass | GPU busy | Waiting for reads | Before the first layer | Layers without reads | After the projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 58.0 | 74% | 14.1 | 0.84 | 0.06 | 0.22 |
| Writing | 42.8 | 88% | 4.4 | 0.63 | 0.10 | 0.18 |
| 627-token prompt | 47.6 | 83% | 5.8 | 1.91 | 0.11 | 0.20 |
| 3,652-token prompt | 51.4 | 82% | 8.2 | 0.73 | 0.10 | 0.21 |

**Submission.** On layers without reads the GPU now waits about 0.1 ms in a whole pass, spread over some 40 gaps. Submitting a pass as one command could save 0.2% at most, so the idea is dropped.

**Reads.** Nearly all idle time in a pass is a wait for flash. It grows with the number of rows. A code pass with four rows misses 121 experts and only 12% of its layers miss nothing. With one row, 58–79% of the layers miss nothing.

**Prompts.** The GPU was busy for 37% of a 52-token prompt, 40% of a 627-token prompt and 96% of a 3,652-token prompt. Prompts of up to a few hundred tokens wait for flash, so loading experts before the first Send could help both of the shorter ones.

**A second choice for the first draft.** When the first drafted token was wrong, the draft head's second choice was often right. A pass could check both.

| Confidence in the first choice | Drafts | First right | Second right |
| ---: | ---: | ---: | ---: |
| 0.2–0.4 | 56 | 25% | 21% |
| 0.4–0.6 | 110 | 35% | 27% |
| 0.6–0.8 | 100 | 48% | 33% |
| 0.8–1.0 | 232 | 82% | 10% |

One more row costs 5.1 ms plus 0.24 ms for each expert it misses, about 8–14 ms together. A right second choice saves one token, or about 24 ms. In the best range that is 33% of 24 ms, or 8 ms. The two choices would also need separate recurrent states. The idea is dropped.

**Stopping a wrong row part-way.** The passes checked 965 rows and rejected 149. If the engine always knew halfway through a pass, it would save about 5 ms for each of them, 3.5% of reply time. Knowing needs a vocabulary check in the middle of every pass. A check with the full projection takes 3.3–4.0 ms, which is 7–8% of a pass. The compact check of the draft head is cheaper, but it still needs a mixer and a round trip to the CPU in every pass, and every row it stops by mistake costs a token. Too little is left to build it, so the idea is dropped.

### How far the draft head can be trusted

Raw records: [duo-a20-dec31-drafts.json](../Benchmarks/results/duo-a20-dec31-drafts.json).

The engine drafts up to three tokens and stops early when the draft head seems unsure. This recording drafts seven tokens at every position of 30 replies and commits only one, so each draft can be compared with the real reply. It covers code, code edits, writing, maths, databases, history, email and three other languages.

| Confidence of a draft | Drafts | Right |
| ---: | ---: | ---: |
| below 0.3 | 112 | 16% |
| 0.3–0.5 | 416 | 29% |
| 0.5–0.7 | 657 | 46% |
| 0.7–0.8 | 307 | 54% |
| 0.8–0.9 | 416 | 64% |
| 0.9–0.95 | 298 | 77% |
| 0.95–0.99 | 536 | 79% |
| 0.99 and above | 3,081 | 98% |

The head is too sure of itself below 0.99, but its confidence means the same thing for the first draft and the seventh. As long as it stays sure, longer blocks remain safe.

**A calibrated rule.** A logistic fit turns the confidence and the recent acceptance rate into a probability. The rule multiplies these along the block, keeps a row above 35% and drafts another one above 70%. Using the [cost of passes and rows](#second-hardware-review-of-the-a20-pro), it was scored on the same recordings, always leaving out the prompt being scored.

| Longest block | Time per token against today’s rule |
| ---: | ---: |
| 4 | about the same |
| 5 | −2% |
| 6 | −3% |
| 8 | −3.5% |

Today’s thresholds with eight rows would reach 1–2%. These are estimates. Both versions are built and will be timed on the Duo.

### Learning which experts to load first

Raw records: [duo-a20-dec31-routes.json](../Benchmarks/results/duo-a20-dec31-routes.json).

A session loads 960 experts before the first Send, in an order derived from a few prompts. This recording logs every expert that 20 different opening prompts used, 3,569 each on average. The new order ranks experts by how many of the prompts used them. Each prompt was scored with an order learned from the other 19.

| Loaded before Send | Still to read, today’s order | Still to read, learned order |
| ---: | ---: | ---: |
| 960, today | 2,615 | 2,624 |
| 1,920 | 2,237 | 1,692 |
| 3,200 | 1,728 | 990 |
| 3,800 | 1,504 | 781 |
| 4,150 | 1,385 | 688 |

At 0.35 ms per expert, 3,800 experts in the learned order could save about 0.6 s before the first word. Loading them takes about 1.3 s, which has to fit in the time the user spends typing. The order never saw the code and writing prompts used for timing.

**Draft experts.** The same recording counted 13,520 expert picks by the draft head. Its 256 experts take about 200 MB. The busiest 128 cover 81% of the picks, so with half of them in memory every draft step would miss 1.5 experts on average. The step would have to stop, read its routes on the CPU and wait for flash. By estimate that costs about 1 ms per pass, or 2% of reply time. The freed 100 MB would hold 100 more model experts. The last 512 MiB of cache saved 6% of a conversation, so 100 MB is worth about 1%. The idea is dropped.

### Passes with up to eight rows

Raw records: [duo-a20-dec31-wide.json](../Benchmarks/results/duo-a20-dec31-wide.json).

New kernels let one pass check up to eight tokens. This trace shows what such a pass costs. It covers code, writing and an editing conversation, in which the user asks for the same code with small changes.

| Rows | Passes | Time | Missed experts | Tokens kept | Time per token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78 | 39.0 ms | 16 | 1.00 | 39.0 ms |
| 2 | 393 | 45.5 ms | 35 | 1.64 | 27.8 ms |
| 3 | 74 | 53.6 ms | 52 | 2.61 | 20.5 ms |
| 4 | 189 | 71.4 ms | 94 | 3.83 | 18.7 ms |
| 8 | 68 | 125.4 ms | 201 | 7.10 | 17.7 ms |

Passes with five to seven rows were rare. A pass takes about 25.4 ms, plus 5.4 ms per row, plus 0.27 ms per missed expert. The average error over 819 passes is 3.3 ms.

Each row brings about 25 new experts, however many rows share the pass. So a wide pass spreads the fixed cost over more tokens but saves no reads. An eight-row pass only beats a four-row pass when nearly every token is right. These single traced runs do not decide whether wider blocks are worth keeping. The timed runs will.

**Models that draft a whole block.** DSpine2 proposes seven tokens in one step, and its authors report 4.02 kept tokens per pass. On this phone such a pass takes about 125 ms before any time for the draft model. That is 31 ms per kept token. The built-in head already needs just 23–28 ms. If the drafter always knew how many tokens to send, a five-row pass would take about 89 ms, or 22 ms per token, and running the draft model would use up that margin. It would also need 200 MB or more of memory. The idea is dropped, and with it the plan to run a draft model on the Neural Engine.

### Checking the new settings against the serial engine

Raw records: [duo-a20-dec31-parity.json](../Benchmarks/results/duo-a20-dec31-parity.json).

Every idea in the queue has its own switch in one test build. Before timing, each switch ran whole conversations on the Duo against the serial engine. The check covers the score of every vocabulary entry, the token IDs and the random state after each draw.

| Settings | Checked on |
| --- | --- |
| Current engine | Code, writing, code edits, 627 and 3,652-token prompts |
| Finish the last token first | Code, writing and both long prompts |
| Shared expert as its own command, earlier forecasts, longer forecasts, more forecast slots, stopping or keeping wrong forecasts, split reads, higher read priority, larger early loading in both orders | Code and writing |
| Blocks of up to eight rows | Code, code edits and the 627-token prompt |
| Calibrated drafting rule with four and eight rows | Code, writing and code edits |
| Copied drafts, with four and eight rows | Code and code edits |
| Late lexical reads | Code and both long prompts |
| Forecasts during short prompts | Code and the 627-token prompt |
| Fewer forecasts, cache refill, blocks of up to five rows | Code |

All 224 replies matched, with 13,358 draws. Before a setting is kept, it also gets the checks it still lacks.

### Release check of 0.1.0

Raw records: [duo-a20-release.jsonl](../Benchmarks/results/duo-a20-release.jsonl).

This is the exact engine published as 0.1.0, in iEXL3 Lab, with the automatic settings: 8,192-token context, six-bit dense weights and 4,096 MiB of expert cache at the start. Each value is the median of three trials after 30 seconds of rest. Prepared trials open the model two seconds before Send.

| Prompt | Mode | First token | Whole reply | Decode |
| --- | --- | ---: | ---: | ---: |
| Code, 52 tokens | Serial | 3.09 s | 7.88 s | 26.5 tok/s |
| | Automatic | 2.62 s | 5.29 s | 47.2 tok/s |
| | Prepared | 1.41 s | 4.15 s | 46.6 tok/s |
| Writing, 51 tokens | Serial | 3.02 s | 7.46 s | 28.5 tok/s |
| | Automatic | 2.69 s | 6.05 s | 37.8 tok/s |
| | Prepared | 1.33 s | 4.69 s | 37.9 tok/s |
| 3,652 tokens | Serial | 9.84 s | 10.88 s | 21.0 tok/s |
| | Automatic | 10.05 s | 10.93 s | 26.1 tok/s |
| | Prepared | 8.99 s | 9.88 s | 25.9 tok/s |

All 27 replies matched in every mode. The first two replies are 128 tokens long and the third is 24.

The cache grew to 4,608 MiB in 15 trials and stayed at 4,096 MiB in 12. Growth waits for free memory and tries again every two seconds, so a short reply can end first. The six long-prompt trials with drafting never got the larger cache, while two of the three serial ones did.

**A correction to the method.** The runs in experiments 2081–2091 asked for a fixed 4,096 MiB cache and a 4,096-token context. That turns cache growth off, and RillApp does not use those settings. The matches with the serial engine still count. The pass times and miss counts describe the smaller cache. Experiments 2082–2084 and 2090 dropped four ideas on the strength of those traces, so the traces will be repeated with the automatic settings. All later timed runs use them too.

### Typing preparation in the released engine

Raw records: [duo-a20-dec31-released.json](../Benchmarks/results/duo-a20-dec31-released.json).

This is the final phone run of `Session.prepareReply()` in its public form. One version calls it three seconds before each follow-up, the other never does. Both use the automatic settings. Each row covers four pairs of four-reply conversations, two on code and two on writing, in both orders. The errors are standard errors.

| Pauses | Whole conversation | Pairs ahead | First word of follow-ups |
| --- | ---: | ---: | ---: |
| 20 seconds | −3.0% ± 0.5 | 4 of 4 | −17.2% ± 3.2 |
| 60 seconds | −9.4% ± 2.5 | 4 of 4 | −33.7% ± 8.2 |

**Why this is less than on December 22.** That test reported 8.6% and 24.9% against an engine that never asked for its memory early. The released engine already asks when the model has loaded and at the start of each prompt, and it holds the memory until the reply ends. What remains is the part that only an app can add.

Follow-ups also start about 80 ms later than on December 22, with and without the call. The next section rules out the cleanup as the cause.

### Speed before and after the cleanup

Raw records: [duo-a20-dec31-released.json](../Benchmarks/results/duo-a20-dec31-released.json).

About 2,100 lines left the engine on December 28, after its speed had been measured. Here the engine from just before that cleanup and the one after it ran in the same test app, installed in the order before, after, after, before. Every conversation called `prepareReply()` one second after each reply and sent the next message three seconds later.

| | Before | After |
| --- | ---: | ---: |
| Generation, code | 4.37 s | 4.38 s |
| Generation, writing | 5.21 s | 5.08 s |
| Median first word of a follow-up | 0.45 s | 0.41 s |
| Follow-ups above 0.7 s | 5 of 24 | 3 of 24 |

Each value covers four conversations per workload, and all tokens matched. The cleanup did not slow the engine. The older engine shows the same later follow-ups as the current one, so the difference from December 22 lies in the test app or in the state of the phone.

**Rare long waits.** Eight of these 48 follow-ups took 0.7–1.8 s to show their first word, in both versions. Two came from one conversation in which the phone ran short of memory and the engine returned its extra cache. The other six are unexplained. They came within minutes of installing the app, and only 2 of the 24 follow-ups with typing preparation in the longer test took more than 0.7 s.

### The traces repeated with the settings RillApp uses

Raw records: [duo-a20-dec31-auto.json](../Benchmarks/results/duo-a20-dec31-auto.json).

These are the traces from experiments 2081–2084 and 2089–2090 again, now with the automatic settings. The cache grew in seven of the eight conversations, to 4,608 MiB in six and to 4,352 MiB in one.

| Conversation | Pass, fixed 4,096 MiB | Pass, automatic | Waiting for reads, automatic |
| --- | ---: | ---: | ---: |
| Code | 58.0 ms | 53.5 ms | 9.1 ms |
| Writing | 42.8 ms | 43.0 ms | 4.1 ms |
| 627-token prompt | 47.6 ms | 44.3 ms | 4.8 ms |
| 3,652-token prompt | 51.4 ms | 52.6 ms | 8.1 ms |

The cache did not grow after the longest prompt, so that conversation is a plain repeat.

**The four dropped ideas stay dropped.**

- Layers without reads leave 0.10–0.18 ms of idle time per pass, apart from the growth stall below. Submitting a whole pass at once still has nothing to win.
- The draft head’s second choice was right for 10–34% of drafts, depending on confidence. Before it was 10–33%.
- The engine rejected the same 149 of 965 rows.
- A pass now costs 24.7 ms, plus 6.6 ms per row, plus 0.23 ms per missed expert. An eight-row pass takes 113 ms instead of 125 ms. At 4.02 kept tokens that is 28 ms per token before any time for a draft model, against 21–29 ms for the built-in head.

**Growing the cache stalls the first pass.** The added 256–512 MiB is empty memory that the GPU has never used. iOS prepares it when the first command needs it, and the GPU waits. In five of seven conversations this left one gap of 17–56 ms right after the first word. With a fixed cache the longest gap in a first pass was 2–8 ms, apart from one 149 ms wait for the draft head. The pages could be prepared in the background and used from a later pass. A switch for that is built.

### Draft depth and calibrated thresholds

Raw records: [duo-a20-jan02-depth.json](../Benchmarks/results/duo-a20-jan02-depth.json).

This comparison tests longer verification blocks and the calibrated drafting rule from experiment 2086 with the automatic settings (8,192-token context, six-bit dense weights, dynamic cache starting at 4,096 MiB) and 30 s rest across four rounds in alternating order on code, writing and code-editing conversations. All 244 replies across the 12 complete blocks produced identical token IDs, answers and RNG states.

The run spanned four app launches (`screen-depth3` through `screen-depth6`) because of an interrupted run, a pause and an early exit. The first trial of `screen-depth4` and `screen-depth5` paid a cold open (3.83 s and 4.23 s); excluding those two cold `current` anchors leaves 10 warm same-cache pairs for `charged` and `charged-four` and 9 for `eight`.

| Arm | Workload | Same-cache pairs | Decode change | Full change | Faster full |
| --- | --- | ---: | ---: | ---: | ---: |
| Calibrated, 4 rows (`charged-four`) | Code | 4 | +0.89% ± 0.4 | +0.47% ± 0.3 | 1 of 4 |
| | Writing | 3 | +3.13% ± 0.6 | +2.27% ± 0.5 | 0 of 3 |
| | Editing | 3 | +1.20% ± 1.0 | +0.62% ± 0.5 | 1 of 3 |
| | Combined | 10 | +1.65% ± 0.5 | +1.05% ± 0.3 | 2 of 10 |
| Current thresholds, 8 rows (`eight`) | Code | 3 | +3.54% ± 0.1 | +2.43% ± 0.4 | 0 of 3 |
| | Writing | 3 | +0.44% ± 0.7 | +2.63% ± 2.1 | 1 of 3 |
| | Editing | 3 | −6.33% ± 0.7 | −4.35% ± 0.8 | 3 of 3 |
| | Combined | 9 | −0.87% ± 1.5 | +0.18% ± 1.3 | 4 of 9 |
| Calibrated, 8 rows (`charged`) | Code | 3 | −1.31% ± 0.8 | −0.89% ± 0.7 | 2 of 3 |
| | Writing | 3 | +1.60% ± 0.2 | +1.06% ± 0.1 | 0 of 3 |
| | Editing | 4 | −6.82% ± 1.0 | −4.56% ± 0.7 | 4 of 4 |
| | Combined | 10 | −2.71% ± 1.3 | −1.80% ± 0.9 | 6 of 10 |

**Why each arm behaved this way.** At 4,607 MiB cache:

- **Calibrated first-draft gate is too strict on writing.** Both `charged-four` and `charged` filtered 41 first drafts per writing conversation against 16 for `current`, saving only 53 misses while adding serial passes. That cost +3.13% decode at four rows and +1.60% at eight.
- **Unmodified eight-row thresholds over-draft on code.** `eight` proposed 212 tokens instead of 167 and added 325 misses (9,651 vs 9,326), costing +3.54% decode.
- **Eight-row verification wins cleanly on predictable text.** On editing, both `charged` (−6.82% decode, −4.56% full, 4 of 4) and `eight` (−6.33% decode, −4.35% full, 3 of 3) gained substantially, and `charged` also trimmed code by 1.31% decode with no extra misses.

Drop `charged-four` and unmodified `eight`. Do not ship `charged` as-is because of the writing regression; if revisited, keep today’s thresholds for rows 1–4 and gate only rows 5–8 (or copied drafts) on high confidence.

### Preparing added cache memory in the background

Raw records: [duo-a20-jan02-growth.json](../Benchmarks/results/duo-a20-jan02-growth.json).

Experiment 2095 showed a 17–56 ms GPU gap in the first pass after the first word when the expert cache grows. Here, twelve alternating traced pairs across code, writing and editing (two replies each, 20 s rest, automatic settings) compare immediate extension (`current`) against allocating the new banks and calling `[MTLResidencySet requestResidency]` on a background queue before adopting them (`background`, `grow=1`). Two scored trials checked parity against serial decoding first (104 draws, all matching), and all 26 trials finished at nominal temperature with identical outputs across arms.

| Metric | Current | Background (`grow=1`) | Change |
| --- | ---: | ---: | ---: |
| First pass median (12 runs) | 128.5 ms | 142.6 ms | +14.1 ms |
| Longest GPU gap in first pass, median (max) | 28.8 ms (78.8 ms) | 49.5 ms (112.3 ms) | +20.7 ms |
| Whole conversation, all 12 pairs | — | — | +0.90% ± 0.4% (3 of 12 ahead) |
| Whole conversation, 6 same-cache pairs | — | — | +1.00% ± 0.7% (1 of 6 ahead) |
| Decode, 6 same-cache pairs | — | — | +1.32% ± 1.1% (1 of 6 ahead) |

The cache grew in all 24 timed runs, and adopting the prepared banks took 0.3 ms at the median, but requesting residency concurrently on a background queue contended with the first pass’s GPU work and widened the stall instead of hiding it. Drop background growth.

### Filling the expert cache before the first Send

Raw records: [duo-a20-jan02-fill.json](../Benchmarks/results/duo-a20-jan02-fill.json).

`SessionPreparation` previously preloaded up to 960 experts while the user typed. This study compares that baseline against 3,200 experts in `PrefillOrder` (`fill`), 3,800 experts in the order learned from 20 prompts in experiment 2087 (`learned`) and 4,150 experts in the learned order (`learned-most`), all protecting later layers’ staged experts during the first prompt (`batch >= 16`). It ran four alternating rounds across code, writing and the 627-token prompt (`corpus-1`) with automatic settings, 30 s rest and 6 s lead time before the first Send. All 60 trials ran at nominal temperature and all 120 replies matched across arms.

| Arm | Workload | Pairs | First word | Decode | Whole conversation | Faster full | Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,200, `PrefillOrder` (`fill`) | Combined | 12 | −14.2% ± 4.0% | −0.3% ± 0.4% | −5.8% ± 1.6% | 10 of 12 | −20.7% |
| 3,800, learned (`learned`) | Code | 4 | −34.6% ± 7.0% | −1.5% ± 0.2% | −12.9% ± 1.8% | 4 of 4 | −32.0% |
| | Writing | 4 | −44.4% ± 11.8% | −1.5% ± 0.3% | −14.8% ± 2.6% | 4 of 4 | −40.5% |
| | 627 tokens (`corpus-1`) | 4 | −13.1% ± 6.2% | −0.1% ± 0.5% | −7.2% ± 3.4% | 3 of 4 | −32.2% |
| | Combined | 12 | −31.9% ± 7.2% | −1.0% ± 0.3% | −11.7% ± 1.8% | 11 of 12 | −35.0% |
| 4,150, learned (`learned-most`) | Combined | 12 | −27.8% ± 6.2% | −0.4% ± 0.3% | −10.1% ± 1.5% | 12 of 12 | −36.0% |

Mean first-word latency fell from 1.470 to 0.967 s on code, from 1.396 to 0.793 s on writing and from 3.797 to 3.318 s on `corpus-1` with 3,800 learned experts. Both trial orders agreed (even rounds −12.6% full, 6 of 6; odd rounds −10.8% full, 5 of 6). 3,800 beat 4,150 on code, writing and combined time while leaving headroom for initial misses without thrashing. Keep 3,800 experts in the learned order with first-prompt layer protection; the first 960 still follow `OpeningOrder`, and `stagePrefix` checks cancellation every 16 experts so an early Send returns immediately.

### Release check of 0.1.1

Raw records: [duo-a20-release.jsonl](../Benchmarks/results/duo-a20-release.jsonl).

This is the startup suite on commit `fe24f17` with the automatic settings (8,192-token context, six-bit dense weights, dynamic cache starting at 4,096 MiB) and 30 s rest. Each value is the median of three nominal trials; prepared trials open the model two seconds before Send.

| Prompt | Mode | First token | Whole reply | Decode | Early experts |
| --- | --- | ---: | ---: | ---: | ---: |
| Code, 52 tokens | Serial | 2.79 s | 7.50 s | 27.0 tok/s | 0 |
| | Automatic | 2.45 s | 5.11 s | 47.9 tok/s | 0 |
| | Prepared | 0.69 s | 3.37 s | 47.6 tok/s | 3,616 |
| Writing, 51 tokens | Serial | 2.61 s | 7.12 s | 28.2 tok/s | 0 |
| | Automatic | 2.33 s | 5.65 s | 38.2 tok/s | 0 |
| | Prepared | 0.56 s | 3.86 s | 38.4 tok/s | 3,520 |
| 3,652 tokens | Serial | 9.41 s | 10.50 s | 21.0 tok/s | 0 |
| | Automatic | 9.71 s | 10.61 s | 26.1 tok/s | 0 |
| | Prepared | 8.82 s | 9.70 s | 26.2 tok/s | 3,440 |

All 27 trials matched serial exactly, ran at nominal temperature, and grew to 4,608 MiB cache. Against the 0.1.0 release check, prepared first-token latency fell from 1.41 to 0.69 s on code (−51%) and from 1.33 to 0.56 s on writing (−58%), with 3,440–3,616 experts loaded within the two-second window and clean handoff on Send (`loadSeconds` 5–6 ms).

### Prompt scheduling and input reads on 0.1.1

Raw records: [duo-a20-jan02-openings.json](../Benchmarks/results/duo-a20-jan02-openings.json).

This screen compares three prompt-phase changes directly on top of the 0.1.1 baseline (3,800 learned preloaded experts with first-prompt layer protection): finishing the last token first in the last layer (`tail=1`), deferring prompt lexical reads until after submitting the first route (`defer=1`), and forecasting next-layer experts during 16–128-token prompts (`ahead=48`). It ran two alternating rounds of two-reply conversations across code, writing, 627 tokens (`corpus-1`) and 3,652 tokens (`corpus-6`) with 5 s lead time and 25 s rest after a short warm-up trial. All 40 timed trials ran at nominal temperature and all 80 replies matched across arms.

| Arm | Pairs | Opening first word | Follow-up first word | Decode | Whole conversation | Faster full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Defer lexical reads (`defer=1`) | 8 | +1.78% ± 4.5% | −0.61% ± 1.6% | +0.14% ± 0.4% | +0.73% ± 1.4% | 3 of 8 |
| Last token first (`tail=1`) | 8 | +1.52% ± 4.7% | −1.85% ± 1.3% | −0.55% ± 0.5% | −0.60% ± 1.4% | 4 of 8 |
| Forecast short prompts (`ahead=48`) | 8 | +3.77% ± 5.0% | −5.44% ± 0.5% | −0.82% ± 0.3% | +1.25% ± 1.8% | 3 of 8 |

**Results by arm:**
- **`defer=1` (drop):** Slower overall (+0.73% full, +0.69% in 5 same-cache pairs) and slower on the 3,652-token prompt where lexical reads are largest (+4.31% opening, +3.74% full, 0 of 2 ahead). Closes the prompt input reads family.
- **`tail=1` (drop):** Indistinguishable from noise overall (−0.60% ± 1.4% full; +0.12% ± 1.7% in 4 same-cache pairs, 2 of 4 ahead).
- **`ahead=48` (confirm):** Only runs on 16–128-token prompts, so the 627- and 3,652-token opening times are unaffected controls. On follow-ups (all 16–128 tokens), it improved all 8 of 8 pairs by −5.44% ± 0.5% (−5.05% ± 0.5% in 6 same-cache pairs) and reduced decode by −0.82% ± 0.3% (7 of 8). On 51–52-token opening prompts, useful forecast reads jumped 35–65% (code 707 → 1,165, writing 764 → 1,034) and code finished 4.0% sooner (2 of 2). Run a dedicated matched four-reply confirmation on short prompts.

### Forecasting next-layer experts during short prompts

Raw records: [duo-a20-jan02-ahead.json](../Benchmarks/results/duo-a20-jan02-ahead.json).

Six alternating rounds of four-reply code and writing conversations (25 s rest, 5 s lead, automatic settings on top of 0.1.1) compare static `PrefillOrder` priming against forecasting layer `i+1` routes from layer `i` during single-tile prompts of 16–128 tokens and reading up to 48 predicted experts above score 0.79 (`ahead=48`). Preceded by a scored serial parity check on writing (208 target draws, all matching); all 108 replies matched across arms. One `current` trial heated to fair and was automatically retried at nominal temperature. Three pairs differed in whether the cache grew to 4,608 MiB, leaving nine same-cache nominal pairs (4 code, 5 writing).

| Scope (same-cache nominal pairs) | Pairs | Opening first word | Follow-ups | Decode | Whole conversation | Faster full | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 4 | −27.8% ± 11.4% | −4.11% ± 0.4% | −0.48% ± 0.4% | −5.26% ± 1.9% | 4 of 4 | −1.17% (4/4) |
| Writing | 5 | +3.9% ± 10.1% | −2.03% ± 1.7% | −0.35% ± 0.5% | −0.01% ± 1.6% | 3 of 5 | −0.21% (5/5) |
| Even rounds (current first) | 5 | −13.3% ± 12.5% | −3.18% ± 1.1% | −0.33% ± 0.3% | −2.70% ± 2.0% | 4 of 5 | −0.79% (5/5) |
| Odd rounds (ahead first) | 4 | −9.5% ± 16.8% | −2.68% ± 1.9% | −0.50% ± 0.6% | −1.98% ± 2.6% | 3 of 4 | −0.45% (4/4) |
| **Combined** | **9** | **−11.6% ± 9.5%** | **−2.96% ± 1.0%** | **−0.41% ± 0.3%** | **−2.38% ± 1.5%** | **7 of 9** | **−0.64% (9/9)** |

Memory footprint was unchanged (4,834 MiB peak on both arms; `w.guesses` grows by 8 KiB). Both orders improved, follow-up first-token time fell 3.0% ± 1.0% (after −5.4% ± 0.5% in 8 of 8 pairs in experiment 2106), whole conversations finished 2.4% ± 1.5% sooner (5.3% on code, 4 of 4), and misses fell in all 9 of 9 pairs. Keep short-prompt next-layer forecasting and close the prompt scheduling family.

### Release check of 0.1.2

Raw records: [duo-a20-release.jsonl](../Benchmarks/results/duo-a20-release.jsonl).

This is the startup suite on commit `389dd5a` with the automatic settings (8,192-token context, six-bit dense weights, dynamic cache starting at 4,096 MiB) and 30 s rest. Each value is the median of three nominal trials; prepared trials open the model two seconds before Send.

| Prompt | Mode | First token | Whole reply | Decode | Early experts |
| --- | --- | ---: | ---: | ---: | ---: |
| Code, 52 tokens | Serial | 2.30 s | 6.98 s | 27.1 tok/s | 0 |
| | Automatic | 2.17 s | 4.84 s | 47.6 tok/s | 0 |
| | Prepared | 0.58 s | 3.24 s | 47.7 tok/s | 3,552 |
| Writing, 51 tokens | Serial | 2.23 s | 6.64 s | 28.6 tok/s | 0 |
| | Automatic | 2.18 s | 5.53 s | 38.2 tok/s | 0 |
| | Prepared | 0.49 s | 3.84 s | 38.3 tok/s | 3,552 |
| 3,652 tokens | Serial | 9.54 s | 10.68 s | 21.3 tok/s | 0 |
| | Automatic | 9.69 s | 10.56 s | 26.1 tok/s | 0 |
| | Prepared | 8.90 s | 9.78 s | 26.1 tok/s | 3,360 |

All 27 trials matched serial exactly, ran at nominal temperature, and grew to 4,608 MiB cache. Against the 0.1.1 release check, automatic first-token latency fell from 2.45 to 2.17 s on code (−11%) and from 2.33 to 2.18 s on writing (−6%); prepared first-token latency fell further from 0.69 to 0.58 s on code (−16%) and from 0.56 to 0.49 s on writing (−13%).

