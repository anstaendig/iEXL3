import CryptoKit
import Foundation
import iEXL3Kit
import os

struct ReuseTrial: Encodable, Sendable {
    struct Startup: Encodable, Sendable {
        let mode: ComparisonPlan.Startup
        let context, requestedCacheMiB, requestedBits, batch, width: Int
        let cacheBudgetBytes: UInt64
        let preparationSeconds, visibleSeconds: Double
        let earlyExperts, earlyReadBytes, panels, residencyRequests, compactDrafts: UInt64
    }

    let task: String
    let startup: Startup?
    let platform = "iOS"
    let hardware: String
    let simulator = Trial.simulated
    let operatingSystem = ProcessInfo.processInfo.operatingSystemVersionString
    let build: BenchmarkBuild
    let profile: Profile
    let residentBits: Int
    let prediction: Bool
    let transferHash: String
    let cacheMiB, round, index, restSeconds: Int
    let shared: Bool
    let name, textHash, replyHash: String
    let tokens, generated: Int
    let loadSeconds, firstSeconds, totalSeconds, decodeRate: Double
    let misses, readBytes, actualCacheBytes, footprintBytes, reductions: UInt64
    let thermalStart, thermalEnd: String
    let lowPower: Bool
}

actor ReplyBlock {
    private var session: Session?

    func run(_ transfer: Transfer, build: BenchmarkBuild, job: ComparisonPlan.Job, cache: Int,
             index: Int, shared: Bool, rest: Int) async throws -> ReuseTrial {
        try transfer.check()
        let profile = job.profile
        let item = try Workload.read(job.name)
        var options = TurnTrial.settings(profile, cache: cache, batch: 1024, prediction: true)
        if let mode = job.startup {
            options = Settings()
            options.context = 8192
            options.keepRecentTurns = true
            options.preparedWeights = true
            options.temperature = 0
            if mode == .serial { options.prediction = false }
        }
        options.maxReply = job.name == "corpus-6" ? 24 : 128
        options.presencePenalty = 0
        options.seed = 42
        var machine = utsname()
        uname(&machine)
        let hardware = withUnsafeBytes(of: &machine.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let info = ProcessInfo.processInfo
        let thermal = Trial.thermal()
        guard !info.isLowPowerModeEnabled, ["nominal", "fair"].contains(thermal) else {
            throw IEXL3Failure("Let the phone cool and disable Low Power Mode.")
        }
        let directory = Profile.balanced.directory(transfer.root)
        let model: Session
        let start: Double
        var preparation = 0.0
        if let mode = job.startup {
            let opening = await SessionPreparation(preloadExperts: true)
            do {
                if mode == .prepared {
                    let begin = info.systemUptime
                    await opening.prepare(directory: directory, settings: options, predictorAvailable: true)
                    try await Task.sleep(for: .seconds(2))
                    preparation = info.systemUptime - begin
                }
                start = info.systemUptime
                model = try await opening.open(directory: directory, settings: options, predictorAvailable: true)
            } catch {
                await opening.cancelAndWait()
                throw error
            }
        } else if let session {
            start = info.systemUptime
            model = session
            try await model.reset()
        } else {
            start = info.systemUptime
            model = try Session(directory: directory, settings: options, predictorAvailable: true)
            if shared { session = model }
        }
        let before = await model.telemetry
        let ready = info.systemUptime
        let visible = OSAllocatedUnfairLock(initialState: Double(0))
        let reply: Reply
        if job.startup == nil {
            reply = try await model.reply(to: item.text)
        } else {
            reply = try await model.reply(to: item.text) { piece in
                if !piece.isEmpty { visible.withLock { if $0 == 0 { $0 = ProcessInfo.processInfo.systemUptime } } }
            }
        }
        let finish = info.systemUptime
        let end = reply.metrics
        guard before.position == 0, before.residentBits == profile.residentBits, end.residentBits == profile.residentBits,
              end.reusedWeights, (end.draftBytes > 0) == job.prediction, (job.startup == nil ? end.cacheBytes == before.cacheBytes : end.cacheBytes >= before.cacheBytes),
              reply.promptTokens == item.tokens, reply.tokens == options.maxReply, reply.limited, reply.omittedTurns == 0,
              reply.reusedPromptTokens == 0, end.cacheMisses >= before.cacheMisses, end.readBytes >= before.readBytes else {
            throw IEXL3Failure("Unexpected session state or reply length.")
        }
        let measuredCache: Int
        if job.startup != nil {
            guard let budget = end.cacheBudgetBytes, before.cacheBudgetBytes == 4096 << 20,
                  before.cacheBytes > 4094 << 20, before.cacheBytes <= 4096 << 20,
                  let selected = Int(exactly: budget >> 20), [4096, 4352, 4608].contains(selected),
                  budget == UInt64(selected) << 20, end.cacheBytes <= budget, budget - end.cacheBytes < 2 << 20,
                  visible.withLock({ $0 }) > start,
                  end.promptBatch == 1024, end.predictionWidth == (job.prediction ? 4 : 1),
                  end.cacheReductions == 0 else {
                throw IEXL3Failure("The automatic memory tier changed.")
            }
            measuredCache = selected
        } else {
            measuredCache = cache
        }
        let startup = job.startup.map {
            ReuseTrial.Startup(mode: $0, context: options.context, requestedCacheMiB: options.cacheMiB,
                               requestedBits: options.residentBits, batch: end.promptBatch, width: end.predictionWidth,
                               cacheBudgetBytes: UInt64(measuredCache) << 20,
                               preparationSeconds: preparation, visibleSeconds: visible.withLock { $0 } - start,
                               earlyExperts: before.openingExperts ?? 0,
                               earlyReadBytes: before.readBytes, panels: end.tensorPanelDispatches ?? 0,
                               residencyRequests: end.residencyRequests ?? 0, compactDrafts: end.compactDrafts ?? 0)
        }
        let digest = SHA256.hash(data: Data(reply.text.utf8)).map { String(format: "%02x", $0) }.joined()
        return ReuseTrial(task: startup == nil ? "reuse" : "startup", startup: startup, hardware: hardware,
                          build: build, profile: profile, residentBits: end.residentBits, prediction: job.prediction,
                          transferHash: transfer.hash, cacheMiB: measuredCache, round: job.round,
                          index: index, restSeconds: rest, shared: shared, name: job.name, textHash: item.text_sha256, replyHash: digest,
                          tokens: item.tokens, generated: reply.tokens, loadSeconds: ready-start,
                          firstSeconds: ready-start+reply.secondsToFirst, totalSeconds: finish-start, decodeRate: reply.decodeRate,
                          misses: end.cacheMisses-before.cacheMisses, readBytes: end.readBytes-before.readBytes,
                          actualCacheBytes: end.cacheBytes, footprintBytes: end.footprintBytes, reductions: end.cacheReductions ?? 0,
                          thermalStart: thermal, thermalEnd: Trial.thermal(), lowPower: info.isLowPowerModeEnabled)
    }
}

extension ReuseTrial {
    func reading(_ window: TrialQueue.Stamp?) throws -> ComparisonPlan.Reading {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let json = try encoder.encode(TrialQueue.Row(value: self, window: window))
        let text = String(format: "%@ · %.2f s to first token", name, firstSeconds)
        return ComparisonPlan.Reading(json: json, text: text, output: replyHash,
                                      nominal: !lowPower && thermalStart == "nominal" && thermalEnd == "nominal")
    }
}
