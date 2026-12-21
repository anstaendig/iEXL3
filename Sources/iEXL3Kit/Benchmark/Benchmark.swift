import Foundation
import CryptoKit
import Darwin
import Metal

public struct BenchmarkBuild: Codable, Equatable, Sendable {
    public struct Source: Codable, Equatable, Sendable {
        public let sha256: String
        public let baseRevision: String?
        public let modified: Bool?
    }

    public let source: Source?
    public let version: String?
    public let build: String?
    public let executableSHA256: String
    public let debugLibrarySHA256: String?
    public let shadersSHA256: String
    public let tensorLibrarySHA256: String?
    public let gpu: String?
    public let maximumBufferBytes: Int?

    static func digest(_ url: URL) throws -> String {
        let reader = try FileHandle(forReadingFrom: url)
        defer { try? reader.close() }
        var hash = SHA256()
        while let block = try reader.read(upToCount: 1024 * 1024), !block.isEmpty {
            hash.update(data: block)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func current(library: URL? = nil) throws -> BenchmarkBuild {
        let bundle = Bundle.main
        guard let executable = bundle.executableURL,
              let shaders = library ?? Session.bundledLibrary(in: bundle) else {
            throw IEXL3Failure("Cannot identify the benchmark executable and Metal library.")
        }
        let debug = bundle.url(forResource: executable.lastPathComponent + ".debug", withExtension: "dylib")
        let beside = shaders.deletingLastPathComponent().appendingPathComponent("IEXL3Tensor.metallib")
        let tensors = FileManager.default.fileExists(atPath: beside.path)
            ? beside
            : (library == nil ? bundle.url(forResource: "IEXL3Tensor", withExtension: "metallib") : nil)
        let device = MTLCreateSystemDefaultDevice()
        let source = try bundle.url(forResource: "iEXL3Source", withExtension: "json").map {
            try JSONDecoder().decode(Source.self, from: Data(contentsOf: $0))
        }
        return try BenchmarkBuild(source: source,
                                  version: bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String,
                                  build: bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
                                  executableSHA256: digest(executable), debugLibrarySHA256: debug.map(digest),
                                  shadersSHA256: digest(shaders),
                                  tensorLibrarySHA256: tensors.map(digest), gpu: device?.name,
                                  maximumBufferBytes: device?.maxBufferLength)
    }
}

public struct Trace: Decodable, Sendable {
    public let tokens: [UInt32]
    public let sha256: String
    public let teacher: [UInt32]
    public let referenceHash: String
    public static func standard() throws -> Trace {
        guard let url = Bundle.module.url(forResource: "Benchmark", withExtension: "json") else {
            throw IEXL3Failure("Missing benchmark trace.")
        }
        let trace = try JSONDecoder().decode(Trace.self, from: Data(contentsOf: url))
        guard trace.tokens.count == 400, trace.tokens.allSatisfy({ $0 < 248320 }),
              trace.teacher.count == trace.tokens.count, trace.teacher.allSatisfy({ $0 < 248320 }),
              trace.referenceHash.count == 64,
              digest(trace.tokens) == trace.sha256 else { throw IEXL3Failure("Invalid benchmark trace.") }
        return trace
    }
    public static func digest(_ ids: [UInt32]) -> String {
        ids.withUnsafeBytes { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() }
    }
}

public struct Measurement: Codable, Sendable {
    public let date: Date
    public let build: BenchmarkBuild
    public let hardware: String
    public let os: String
    public let simulator: Bool
    public let lowPower: Bool
    public let thermalStart: String
    public let thermalEnd: String
    public let model: String
    public let revision: String
    public let storageSaver: Bool
    public let settings: Settings
    public let traceHash: String
    public let referenceHash: String
    public let outputsHash: String
    public let predictedIDs: [UInt32]
    public let loadSeconds: Double
    public let firstSeconds: Double
    public let decodeSeconds: Double
    public let decodeSteps: Int
    public let decodeRate: Double?
    public let stepMilliseconds: [Double]?
    public let p50Milliseconds: Double?
    public let p95Milliseconds: Double?
    public let peakSampledFootprint: UInt64
    public let end: Telemetry
    public let logits: Bool
    public let agreement: Double
    public let quality: Quality?
}

public enum DeviceBenchmark {
    private static func hardware() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
    }

    private static var thermal: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    private static var time: Double { ProcessInfo.processInfo.systemUptime }

    public static func run(model: Model, directory: URL, library: URL? = nil, settings requested: Settings,
                           logits: URL? = nil, reference: URL? = nil,
                           progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws -> Measurement {
        var settings = requested
        settings.prediction = false
        let trace = try Trace.standard()
        let build = try BenchmarkBuild.current(library: library)
        guard settings.context >= trace.tokens.count else { throw IEXL3Failure("Select a longer context.") }
        let comparison = try reference.map { try Comparison(reference: $0, trace: trace) }
        let timed = logits == nil && comparison == nil
        let date = Date()
        let start = time
        let thermalStart = thermal
        let engine = try Native(directory: directory, library: library, settings: settings) { progress(0.1 * $0) }
        let loaded = time
        let info = ProcessInfo.processInfo
        #if targetEnvironment(simulator)
        let simulator = true
        #else
        let simulator = false
        #endif
        return try await withTaskCancellationHandler(operation: {
            let temporary = logits?.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
            defer { if let temporary { try? FileManager.default.removeItem(at: temporary) } }
            var output: FileHandle?
            if let temporary, let logits {
                guard !FileManager.default.fileExists(atPath: logits.path),
                      FileManager.default.createFile(atPath: temporary.path, contents: nil) else {
                    throw IEXL3Failure("Unable to create the benchmark file.")
                }
                output = try FileHandle(forWritingTo: temporary)
            }
            var scores = [Float](repeating: 0, count: timed ? 0 : Comparison.vocabulary)
            var ids = [UInt32]()
            var seed: UInt64 = 0
            let greedy = Sampling(temperature: 0, topP: 0.95, topK: 20, presencePenalty: 0)
            try engine.setPresencePenalty(0)
            var peak = engine.telemetry.footprintBytes
            var elapsed = [Double]()
            elapsed.reserveCapacity(trace.tokens.count - 1)
            ids.reserveCapacity(trace.tokens.count)
            var first = loaded
            let ready = time
            for (index, id) in trace.tokens.enumerated() {
                try Task.checkCancellation()
                let a = time
                if !timed {
                    try engine.score([id], logits: &scores)
                    try comparison?.append(scores)
                    if let output { try scores.withUnsafeBytes { try output.write(contentsOf: Data($0)) } }
                } else {
                    try engine.feed([id])
                }
                ids.append(try engine.sample(greedy, seed: &seed))
                if index == 0 { first = time } else { elapsed.append((time - a) * 1000) }
                if index % 20 == 0 {
                    peak = max(peak, engine.telemetry.footprintBytes)
                    progress(0.1 + 0.9 * Double(index + 1)/Double(trace.tokens.count))
                    if info.thermalState == .critical { throw IEXL3Failure("The device needs to cool down. Try again later.") }
                }
            }
            let done = time
            try output?.close()
            try Task.checkCancellation()
            let end = engine.telemetry
            guard end.position == trace.tokens.count else { throw IEXL3Failure("Incomplete reference run.") }
            let quality = try comparison?.finish()
            let agreement = Double(zip(ids, trace.teacher).filter { $0 == $1 }.count) / Double(ids.count)
            if let temporary, let logits {
                guard fileSize(temporary) == Int64(trace.tokens.count) * 248_320 * 4 else {
                    throw IEXL3Failure("Truncated benchmark export.")
                }
                try FileManager.default.moveItem(at: temporary, to: logits)
            }
            let sorted = timed ? elapsed.sorted() : []
            progress(1)
            return Measurement(date: date, build: build, hardware: hardware(), os: info.operatingSystemVersionString,
                               simulator: simulator, lowPower: info.isLowPowerModeEnabled,
                               thermalStart: thermalStart, thermalEnd: thermal, model: model.id, revision: model.revision,
                               storageSaver: model.usesSmallTable,
                               settings: settings, traceHash: trace.sha256, referenceHash: trace.referenceHash,
                               outputsHash: Trace.digest(ids), predictedIDs: ids,
                               loadSeconds: loaded - start, firstSeconds: first - ready, decodeSeconds: done - first,
                               decodeSteps: elapsed.count, decodeRate: timed ? Double(elapsed.count)/(done-first) : nil,
                               stepMilliseconds: timed ? elapsed : nil,
                               p50Milliseconds: timed ? sorted[sorted.count / 2] : nil,
                               p95Milliseconds: timed ? sorted[sorted.count * 95 / 100] : nil,
                               peakSampledFootprint: max(peak, end.footprintBytes), end: end, logits: logits != nil,
                               agreement: agreement, quality: quality)
        }, onCancel: { engine.cancel() })
    }
}
