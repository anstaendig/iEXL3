import Foundation
import Metal
import iEXL3Kit

enum Profile: String, CaseIterable, Identifiable, Codable, Sendable {
    case fast = "TensorFold Fast"
    case compact = "IEXL3 2.17"
    case compactPlus = "IEXL3 K2"
    case balanced = "IEXL3 2.65"
    case balanced6 = "IEXL3 2.65 Q6"
    case balanced4 = "IEXL3 2.65 Q4"
    case precision = "IEXL3 4.17"
    case exact = "TensorFold Exact"

    var id: String { rawValue }


    var checkpoint: Profile { self == .balanced4 || self == .balanced6 ? .balanced : self }
    static var checkpoints: [Profile] { allCases.filter { $0.checkpoint == $0 } }
    var residentBits: Int {
        switch self {
        case .compact, .balanced4: 4
        case .balanced6: 6
        default: 8
        }
    }
    var nativeHead: Bool { checkpoint == .balanced || self == .compactPlus }

    var folder: String {
        switch self {
        case .fast, .exact: "nv"
        case .compact: "exl2.17"
        case .compactPlus: "exlK2"
        case .balanced, .balanced4, .balanced6: "exl2.65"
        case .precision: "exl4.17"
        }
    }

    var baseline: Bool { self == .fast || self == .exact }
    static let q2 = "Qwen4-35B-A3B-NVFP4.experts_q2"
    func directory(_ root: URL) -> URL { root.appendingPathComponent(folder, isDirectory: true) }

    func ready(_ root: URL) -> Bool {
        let path = directory(root)
        if !baseline {
            guard let item = try? Model.identify(folder: path) else { return false }
            return folder == "exl" + item.id && !item.usesSmallTable
        }
        let sizes: [Int64] = [4320101152,4320101160,4320101160,4320101168,3200074952,5001858732,
                              5003655704,4985053736,5003360472,4783456968,1620050576]
        func size(_ name: String) -> Int64? {
            let attrs = try? FileManager.default.attributesOfItem(atPath: path.appendingPathComponent(name).path)
            return (attrs?[.size] as? NSNumber)?.int64Value
        }
        for (i, length) in sizes.enumerated() {
            if size(String(format: "model-%05d-of-00011.safetensors",i+1)) != length { return false }
        }
        guard size("config.json") != nil, size("model.safetensors.index.json") == 13708825 else { return false }
        if self == .fast { return size(Self.q2) == 8084537344 && size("tf-resident-q4.bin") == 1286914048 }
        return size("tf-resident-q8.bin") == 2430648320
    }
}

struct Trial: Codable, Sendable {
    let date: Date
    let build: BenchmarkBuild
    let hardware: String
    let operatingSystem: String
    let simulator: Bool
    let thermalStart: String
    let thermalEnd: String
    let lowPower: Bool
    let profile: Profile
    let transferHash: String?
    let revision: String
    let cacheMiB: Int
    let actualCacheBytes: UInt64
    let round: Int
    let tokenHash: String
    let referenceHash: String
    let outputHash: String
    let predictedIDs: [UInt32]
    let agreement: Double
    let loadSeconds: Double
    let decodeSteps: Int
    let decodeSeconds: Double?
    let decodeRate: Double?
    let stepMilliseconds: [Double]?
    let quality: Quality?
    let iexl3: Telemetry?

    static let engine = "dfc9e456ce80a58ead9449ee56116dc331431ce5"
    static let checkpoint = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
    static let documentRoot = URL.documentsDirectory
    #if targetEnvironment(simulator)
    static let simulated = true
    #else
    static let simulated = false
    #endif

    static func thermal() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    static func run(_ profile: Profile, cache: Int, round: Int, reference: URL?,
                    transfer: Transfer?, root directory: URL = documentRoot, library: URL? = nil) async throws -> Trial {
        let root = transfer?.root ?? directory
        try transfer?.check()
        guard profile.ready(root) else { throw IEXL3Failure("Check the files in \(profile.folder).") }
        guard ProcessInfo.processInfo.thermalState != .critical else { throw IEXL3Failure("Let this device cool down.") }
        let folder = profile.directory(root)
        if profile.baseline {
            return try autoreleasepool {
                try tensorFold(profile, folder: folder, cache: cache, round: round, reference: reference,
                               transferHash: transfer?.hash, library: library)
            }
        }
        let model = try Model.identify(folder: folder)
        var options = Settings()
        options.cacheMiB = cache
        options.preparedWeights = true
        options.batch = 1024
        options.context = 4096
        options.residentBits = profile.residentBits
        let r = try await DeviceBenchmark.run(model: model, directory: folder, library: library, settings: options, reference: reference)
        let requested = UInt64(cache) << 20
        guard r.end.cacheBytes <= requested, requested - r.end.cacheBytes < 2 * 1024 * 1024 else {
            throw IEXL3Failure("IEXL3 allocated \(r.end.cacheBytes >> 20) of \(cache) MiB. Lower the budget for both engines.")
        }
        return Trial(date: r.date, build: r.build, hardware: r.hardware, operatingSystem: r.os, simulator: r.simulator,
                     thermalStart: r.thermalStart, thermalEnd: r.thermalEnd, lowPower: r.lowPower, profile: profile,
                     transferHash: transfer?.hash,
                     revision: r.revision, cacheMiB: cache, actualCacheBytes: r.end.cacheBytes,
                     round: round, tokenHash: r.traceHash,
                     referenceHash: r.referenceHash, outputHash: r.outputsHash, predictedIDs: r.predictedIDs,
                     agreement: r.agreement, loadSeconds: r.loadSeconds, decodeSteps: r.decodeSteps,
                     decodeSeconds: reference == nil ? r.decodeSeconds : nil, decodeRate: r.decodeRate,
                     stepMilliseconds: r.stepMilliseconds,
                     quality: r.quality, iexl3: r.end)
    }

    private static func tensorFold(_ profile: Profile, folder: URL, cache: Int, round: Int,
                                   reference: URL?, transferHash: String?, library: URL?) throws -> Trial {
        let trace = try Trace.standard()
        let build = try BenchmarkBuild.current(library: library)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let forced = root.appendingPathComponent("forced.u32")
        let dump = root.appendingPathComponent("candidate.bf16")
        let bytes = trace.tokens.dropFirst().withUnsafeBytes { Data($0) }
        try bytes.write(to: forced)
        guard bytes.count == 399*4, try Data(contentsOf: forced) == bytes else {
            throw IEXL3Failure("Invalid forced token file.")
        }
        var extra = ["CHECK_FIRST": String(trace.tokens[0]), "FORCED_IDS": forced.path]
        if reference != nil { extra["LOGITS_OUT"] = dump.path }
        var machine = utsname()
        uname(&machine)
        let hardware = withUnsafeBytes(of: &machine.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let start = Date(), thermalStart = thermal()
        let count = trace.tokens.count
        var output = [UInt32](repeating: 0, count: count)
        let (stats, allocation) = try invoke(profile, cache: cache, extra: extra,
                                             receiptAt: root.appendingPathComponent("receipt.txt")) { stats in
            tf_qwen4_greedy(folder.path, [trace.tokens[0]], 1, &output, count, 4096, &stats)
        }
        let thermalEnd = thermal()
        guard stats.generated == count else { throw IEXL3Failure("Truncated TensorFold output.") }
        let quality = try reference.map { try Quality.compareBF16(candidate: dump, reference: $0, predictions: output) }
        let agreement = Double(zip(trace.teacher,output).filter { $0 == $1 }.count)/Double(count)
        return Trial(date: start, build: build, hardware: hardware, operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
                     simulator: simulated, thermalStart: thermalStart, thermalEnd: thermalEnd,
                     lowPower: ProcessInfo.processInfo.isLowPowerModeEnabled, profile: profile,
                     transferHash: transferHash,
                     revision: engine + "/" + checkpoint,
                     cacheMiB: cache, actualCacheBytes: allocation,
                     round: round, tokenHash: trace.sha256, referenceHash: trace.referenceHash,
                     outputHash: Trace.digest(output), predictedIDs: output, agreement: agreement, loadSeconds: stats.load_seconds,
                     decodeSteps: count - 1, decodeSeconds: reference == nil ? stats.decode_seconds : nil,
                     decodeRate: reference == nil ? stats.decode_tokens_per_second : nil, stepMilliseconds: nil,
                     quality: quality, iexl3: nil)
    }
}
