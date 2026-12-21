import CryptoKit
import Foundation
import iEXL3Core

final class TargetTrace {
    private var hash = SHA256()
    private(set) var count = 0

    static let receive: IEXL3Target = { context, logits, vocabulary, token, seed in
        guard let context, let logits else { return }
        let trace = Unmanaged<TargetTrace>.fromOpaque(context).takeUnretainedValue()
        trace.add(UnsafeBufferPointer(start: logits, count: Int(vocabulary)), token, seed)
    }

    func add(_ scores: UnsafeBufferPointer<Float>, _ token: UInt32, _ seed: UInt64) {
        hash.update(bufferPointer: UnsafeRawBufferPointer(scores))
        withUnsafeBytes(of: token.littleEndian) { hash.update(bufferPointer: $0) }
        withUnsafeBytes(of: seed.littleEndian) { hash.update(bufferPointer: $0) }
        count += 1
    }

    func digest(expected: Int) throws -> String {
        guard count == expected else { throw IEXL3Failure("Incomplete target score trace.") }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

public struct GenerationMeasurement: Sendable {
    public struct Timing: Sendable, Codable {
        public let setupSeconds, firstTokenSeconds, totalSeconds: Double
        public let firstTextSeconds: Double?
    }

    public let timing: Timing
    public let prompt: [UInt32]
    public let samples: [UInt32]
    public let loadSeconds: Double
    public let prefillSeconds: Double
    public let prefillLogitsHash: String?
    public let targetTraceHash: String?
    public let projectedCacheMisses: [Int: UInt64]?
    public let decodeSeconds: Double
    public let passes: Int
    public let end: Telemetry
}

extension DeviceBenchmark {
    public static func generate(directory: URL, library: URL? = nil, settings: Settings,
                                message: String, limit: Int, replayCaches: Bool = false) async throws -> GenerationMeasurement {
        guard limit > 0, limit <= settings.context, settings.effort == .off,
              settings.temperature == 0, settings.prediction != nil else {
            throw IEXL3Failure("Use greedy decoding with reasoning off and an explicit prediction mode.")
        }
        let start = ProcessInfo.processInfo.systemUptime
        let tokenizer = try Tokenizer(directory: directory)
        let engine = try Native(directory: directory, library: library, settings: settings) { _ in }
        let load = ProcessInfo.processInfo.systemUptime - start
        let ids = try tokenizer.prompt(message, first: true)
        if replayCaches {
            guard ids.count < 128, limit <= 128, settings.cacheMiB > 0 else {
                throw IEXL3Failure("Use short prompts and replies with a fixed cache for replay.")
            }
            try engine.startCacheTrace()
        }
        guard ids.count + limit < settings.context else {
            throw IEXL3Failure("The prompt and reply exceed the benchmark context.")
        }
        return try await withTaskCancellationHandler(operation: {
            var samples = [UInt32]()
            samples.reserveCapacity(limit)
            var block = [UInt32](repeating: 0, count: Int(IEXL3_MAX_BLOCK))
            var seed: UInt64 = 42
            var passes = 0
            var stream = UTF8Stream()
            let trace = replayCaches ? TargetTrace() : nil
            var logits = [Float](repeating: 0, count: limit == 1 || replayCaches ? engine.vocabularySize : 0)
            try Task.checkCancellation()
            let ready = ProcessInfo.processInfo.systemUptime
            let greedy = Sampling(temperature: 0, topP: 0.95, topK: 20, presencePenalty: 0)
            try engine.setPresencePenalty(0)
            if logits.isEmpty {
                try engine.feed(ids)
            } else {
                try engine.score(ids, logits: &logits)
            }
            let first = ProcessInfo.processInfo.systemUptime
            block[0] = try engine.sample(greedy, seed: &seed)
            if let trace { logits.withUnsafeBufferPointer { trace.add($0, block[0], seed) } }
            let sampled = ProcessInfo.processInfo.systemUptime
            var firstText: Double?
            var count = 1
            reply: while true {
                try Task.checkCancellation()
                for token in block.prefix(count) {
                    samples.append(token)
                    if token == Tokenizer.end || token == Tokenizer.endMessage { break reply }
                    let text = stream.push(tokenizer.bytes(for: token))
                    if firstText == nil && !text.isEmpty { firstText = ProcessInfo.processInfo.systemUptime - start }
                }
                if samples.count == limit { break }
                count = try engine.advance(block[count-1], remaining: limit-samples.count, sampling: greedy,
                                           seed: &seed, into: &block, trace: trace)
                passes += 1
            }
            let done = ProcessInfo.processInfo.systemUptime
            let end = engine.telemetry
            let steps = samples.count - 1
            guard end.position == ids.count + steps, steps == passes + Int(end.acceptedPairs),
                  (end.draftBytes > 0) == settings.prediction else {
                throw IEXL3Failure("Unexpected generation state.")
            }
            let digest = limit != 1 ? nil : logits.withUnsafeBytes {
                SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined()
            }
            var projection: [Int: UInt64]?
            if replayCaches {
                var totals = [settings.cacheMiB: try engine.replayCache(settings.cacheMiB)]
                guard totals[settings.cacheMiB] == end.cacheMisses else {
                    throw IEXL3Failure("The control replay differs from the measured cache misses.")
                }
                for size in [2304, 3072, 4096, 4608, 5120, 6144, 8192] where size > settings.cacheMiB {
                    try Task.checkCancellation()
                    totals[size] = try engine.replayCache(size)
                }
                projection = totals
            }
            let timing = GenerationMeasurement.Timing(setupSeconds: max(0, ready-start-load), firstTokenSeconds: sampled-start,
                                                      totalSeconds: done-start, firstTextSeconds: firstText)
            return GenerationMeasurement(timing: timing, prompt: ids, samples: samples, loadSeconds: load,
                                         prefillSeconds: first-ready, prefillLogitsHash: digest,
                                         targetTraceHash: try trace?.digest(expected: samples.count),
                                         projectedCacheMisses: projection, decodeSeconds: done-first,
                                         passes: passes, end: end)
        }, onCancel: { engine.cancel() })
    }
}
