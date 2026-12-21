import CryptoKit
import Darwin
import Foundation
import iEXL3Kit


struct Workload: Decodable, Sendable {
    let text: String
    let tokens: Int
    let text_sha256: String
    let token_sha256: String

    static let languages = ["chinese", "japanese", "russian", "spanish", "finnish", "arabic"]
    static let turns = ["code", "writing", "list", "proof"]
    static let prompts = ["corpus-1", "corpus-6"]

    static func read(_ name: String, from url: URL? = nil) throws -> Workload {
        guard let source = url ?? Bundle.main.url(forResource: "Workloads", withExtension: "json"),
              let item = try JSONDecoder().decode([String: Workload].self, from: Data(contentsOf: source))[name],
              !item.text.utf8.contains(0), (1...3967).contains(item.tokens),
              SHA256.hash(data: Data(item.text.utf8)).map({ String(format: "%02x", $0) }).joined() == item.text_sha256
        else { throw IEXL3Failure("Missing or damaged benchmark prompt.") }
        return item
    }
}

struct TurnTrial: Codable, Sendable {
    let date: Date
    let build: BenchmarkBuild
    let hardware, operatingSystem, platform: String
    let simulator: Bool
    let thermalStart, thermalEnd: String
    let lowPower: Bool
    let profile: Profile
    let transferHash: String?
    let revision: String
    let cacheMiB: Int
    let actualCacheBytes: UInt64
    let round: Int
    let task, name, textHash, tokenHash, outputHash: String
    let prefillLogitsHash: String?
    let targetTraceHash: String?
    let projectedCacheMisses: [Int: UInt64]?
    let prediction: Bool
    let baselinePredictorHash: String?
    let limit, tokens: Int
    let samples: [UInt32]
    let loadSeconds, prefillSeconds: Double
    let decodeSeconds: Double?
    let timing: GenerationMeasurement.Timing?
    let passes, verified, accepted: Int
    let iexl3: Telemetry?

    var rate: Double {
        if let decodeSeconds { return Double(samples.count-1)/decodeSeconds }
        return Double(tokens)/prefillSeconds
    }

    private struct Result {
        let prompt, samples: [UInt32]
        let load, prefill, decode: Double
        let allocation: UInt64
        let passes, verified, accepted: Int
        let revision: String
        let iexl3: Telemetry?
    }

    private static func baseline(_ profile: Profile, _ item: Workload, folder: URL,
                                 cache: Int, limit: Int, prediction: Bool,
                                 packed: Model.Part?) throws -> Result {
        var settings = ["MTP": prediction ? "1" : "0"]
        if prediction {
            let path = folder.appendingPathComponent("mtp_experts_nvfp4.safetensors").path
            guard FileManager.default.fileExists(atPath: path) == (packed != nil) else {
                throw IEXL3Failure("Verify the transfer before testing TensorFold draft experts.")
            }
            if packed != nil { settings["MTP_EXPERTS"] = path }
        }
        let receipt = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: receipt) }
        var input = [UInt32](repeating: 0, count: item.tokens)
        var samples = [UInt32](repeating: 0, count: limit)
        var count = 0
        var opened = TFQwen4Stats()
        let (stats, bytes) = try Trial.invoke(profile, cache: cache, extra: settings,
                                              receiptAt: receipt) { stats in
            guard let session = tf_qwen4_open(folder.path, 4096, &opened) else { stats = opened; return -1 }
            defer { tf_qwen4_close(session) }
            let code = tf_qwen4_chat(session, item.text, item.text.utf8.count, limit, 0, nil, nil, &stats)
            if code == 0 {
                count = iexl3_lab_last_turn(session, &input, item.tokens, &samples, limit)
            }
            return code
        }
        let steps = count-1
        let passes = prediction ? Int(stats.passes) : steps
        guard count > 0, count <= limit, stats.prompt_tokens == item.tokens,
              abs(stats.decode_tokens_per_second * stats.decode_seconds - Double(steps)) < 1e-5,
              !prediction || stats.passes > 0 else {
            throw IEXL3Failure("TensorFold did not return the expected chat counters.")
        }
        return Result(prompt: input, samples: Array(samples.prefix(count)), load: opened.load_seconds,
                      prefill: stats.prefill_seconds, decode: stats.decode_seconds, allocation: bytes,
                      passes: passes, verified: Int(stats.drafted), accepted: Int(stats.accepted),
                      revision: Trial.engine + "/" + Trial.checkpoint, iexl3: nil)
    }

    static func settings(_ profile: Profile, cache: Int, batch: Int, prediction: Bool) -> Settings {
        var options = Settings()
        options.cacheMiB = cache
        options.preparedWeights = true
        options.batch = batch
        options.context = 4096
        options.residentBits = profile.residentBits
        options.temperature = 0
        options.effort = .off
        options.prediction = prediction
        return options
    }

    static func warm(_ profile: Profile, prediction: Bool, cache: Int, transfer: Transfer) async throws {
        try transfer.check()
        let options = settings(profile, cache: cache, batch: 1024, prediction: prediction)
        _ = try await DeviceBenchmark.generate(directory: profile.directory(transfer.root), settings: options,
                                               message: "Warm up.", limit: 1)
    }

    static func run(_ profile: Profile, name: String, prediction: Bool, cache: Int, round: Int,
                    transfer: Transfer?, root: URL = Trial.documentRoot, library: URL? = nil,
                    workloads: URL? = nil, promptBatch: Int = 1024, replayCaches: Bool = false) async throws -> TurnTrial {
        #if os(iOS)
        let platform = "iOS"
        #else
        let platform = "macOS"
        #endif
        let folderRoot = transfer?.root ?? root
        try transfer?.check()
        if profile.baseline, let transfer, !transfer.hasBaselineTemplate {
            throw IEXL3Failure("Add the pinned chat_template.jinja to IEXL3Comparison/nv and check files again.")
        }
        try Task.checkCancellation()
        guard profile.ready(folderRoot) else { throw IEXL3Failure("Check the files in \(profile.folder).") }
        let item = try Workload.read(name, from: workloads)
        let prefillOnly = Workload.prompts.contains(name)
        guard promptBatch == 1024 || (promptBatch == 128 && !prefillOnly && item.tokens <= 128) else {
            throw IEXL3Failure("Use the short prompt batch only for the fixed reply tests.")
        }
        let limit = prefillOnly ? 1 : 128
        guard !(prefillOnly && prediction) else { throw IEXL3Failure("Prompt timing requires prediction off.") }
        let folder = profile.directory(folderRoot)
        let build = try BenchmarkBuild.current(library: library)
        var machine = utsname()
        uname(&machine)
        let hardware = withUnsafeBytes(of: &machine.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let info = ProcessInfo.processInfo
        let start = Date(), thermal = Trial.thermal(), low = info.isLowPowerModeEnabled
        if thermal == "critical" { throw IEXL3Failure("Let this device cool down.") }
        let result: Result
        let prefillLogitsHash: String?
        var targetTraceHash: String?
        var projectedCacheMisses: [Int: UInt64]?
        var timing: GenerationMeasurement.Timing?
        if profile.baseline {
            prefillLogitsHash = nil
            result = try autoreleasepool {
                try baseline(profile, item, folder: folder, cache: cache, limit: limit, prediction: prediction,
                             packed: transfer?.baselinePredictor)
            }
        } else {
            if prediction, let transfer, !transfer.predictors.contains(profile.checkpoint) {
                throw IEXL3Failure("Prepare the transfer with --prediction to test the draft layer.")
            }
            let options = settings(profile, cache: cache, batch: promptBatch, prediction: prediction)
            let model = try Model.identify(folder: folder)
            let turn = try await DeviceBenchmark.generate(directory: folder, library: library, settings: options,
                                                          message: item.text, limit: limit, replayCaches: replayCaches)
            let end = turn.end
            prefillLogitsHash = turn.prefillLogitsHash
            if !prefillOnly && !replayCaches { timing = turn.timing }
            targetTraceHash = turn.targetTraceHash
            projectedCacheMisses = turn.projectedCacheMisses
            result = Result(prompt: turn.prompt, samples: turn.samples, load: turn.loadSeconds,
                            prefill: turn.prefillSeconds, decode: turn.decodeSeconds, allocation: end.cacheBytes,
                            passes: turn.passes, verified: Int(end.verifiedPairs), accepted: Int(end.acceptedPairs),
                            revision: model.revision, iexl3: end)
        }
        let finish = Trial.thermal()
        guard result.prompt.count == item.tokens, Trace.digest(result.prompt) == item.token_sha256 else {
            throw IEXL3Failure("The engine used a different token sequence for \(name).")
        }
        let requested = UInt64(cache) << 20
        guard result.allocation <= requested, requested - result.allocation < 2 << 20 else {
            throw IEXL3Failure("The engine allocated \(result.allocation >> 20) of \(cache) MiB. Lower the budget for both engines.")
        }
        let steps = result.samples.count - 1
        guard steps == result.passes + result.accepted, result.accepted <= result.verified,
              result.samples.count <= limit, result.samples.allSatisfy({ $0 < 248_320 }),
              result.samples.count == limit || result.samples.last == Tokenizer.end || result.samples.last == Tokenizer.endMessage,
              result.prefill > 0, prefillOnly || (steps > 0 && result.decode > 0) else {
            throw IEXL3Failure("Inconsistent generated tokens or timing.")
        }
        let task = prefillOnly ? "prefill" : Workload.languages.contains(name) ? "languages" : "chat"
        return Self(date: start, build: build, hardware: hardware, operatingSystem: info.operatingSystemVersionString,
                    platform: platform, simulator: Trial.simulated, thermalStart: thermal, thermalEnd: finish,
                    lowPower: low || info.isLowPowerModeEnabled, profile: profile, transferHash: transfer?.hash,
                    revision: result.revision, cacheMiB: cache, actualCacheBytes: result.allocation, round: round,
                    task: task, name: name, textHash: item.text_sha256,
                    tokenHash: item.token_sha256, outputHash: Trace.digest(result.samples),
                    prefillLogitsHash: prefillLogitsHash, targetTraceHash: targetTraceHash,
                    projectedCacheMisses: projectedCacheMisses, prediction: prediction,
                    baselinePredictorHash: prediction && profile.baseline ? transfer?.baselinePredictor?.sha256 : nil,
                    limit: limit, tokens: item.tokens, samples: result.samples,
                    loadSeconds: result.load, prefillSeconds: result.prefill,
                    decodeSeconds: prefillOnly ? nil : result.decode, timing: timing,
                    passes: result.passes, verified: result.verified, accepted: result.accepted, iexl3: result.iexl3)
    }
}
