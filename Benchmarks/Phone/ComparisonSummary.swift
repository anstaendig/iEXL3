import Foundation
import iEXL3Kit


struct ComparisonSummary: Encodable {
    struct Score: Encodable, Identifiable {
        let profile: Profile
        var id: Profile { profile }
        let decode, meanKL: Double
        let prefill, chat, predicted: Double?
    }

    let rounds, cacheMiB: Int
    let scores: [Score]
    let packedPredictor: Bool

    private struct Entry: Decodable {
        let session: UUID
        let sequence, rounds, count: Int
        let restSeconds: Int?
        let phase: String
        let record: Record
    }

    private struct Record: Decodable {
        struct Stats: Decodable {
            let nativeHeadBits: Double?
            let promptBatch, residentBits: Int
            let mappedBytes, preparedBytes: UInt64
            let reusedWeights: Bool
        }
        struct QualityReading: Decodable { let mean: Double }
        let build: BenchmarkBuild
        let hardware, operatingSystem, thermalStart, thermalEnd: String
        let lowPower, simulator: Bool
        let transferHash, outputHash: String
        let cacheMiB, round: Int
        let actualCacheBytes: UInt64
        let profile: Profile
        let quality: QualityReading?
        let iexl3: Stats?
        let decodeSteps, tokens: Int?
        let decodeSeconds, prefillSeconds: Double?
        let name, task, baselinePredictorHash: String?
        let prediction: Bool?
        let samples: [UInt32]?
    }

    private struct Timing {
        var units = 0
        var seconds = 0.0
        mutating func add(_ n: Int?, _ duration: Double?) throws {
            guard let n, n > 0, let duration, duration.isFinite, duration > 0 else {
                throw IEXL3Failure("Incomplete timing.")
            }
            units += n
            seconds += duration
        }
    }

    private static func median(_ values: [Timing]) throws -> Double {
        guard values.allSatisfy({ $0.units > 0 && $0.seconds > 0 }) else {
            throw IEXL3Failure("A comparison round has no timing.")
        }
        let rates = values.map { Double($0.units) / $0.seconds }.sorted()
        let m = rates.count / 2
        return rates.count.isMultiple(of: 2) ? (rates[m-1] + rates[m]) / 2 : rates[m]
    }

    init(plan: ComparisonPlan, data: Data) throws {
        let decoder = JSONDecoder()
        let entries = try data.split(separator: 10).map { try decoder.decode(Entry.self, from: $0) }
        guard plan.combined, (3...8).contains(plan.rounds), entries.count == plan.jobs.count,
              let first = entries.first?.record, first.hardware == "iPhone19,4", !first.simulator,
              first.build.tensorLibrarySHA256 != nil, first.build.debugLibrarySHA256 == nil,
              first.transferHash.count == 64 else {
            throw IEXL3Failure("Use a complete Release comparison on iPhone Duo with a verified transfer.")
        }

        let profiles = Profile.allCases.filter { profile in entries.contains { $0.record.profile == profile } }
        guard profiles.contains(where: \.baseline), profiles.contains(where: { !$0.baseline }) else {
            throw IEXL3Failure("Include both engines.")
        }
        guard Set(profiles.map(\.checkpoint)).count == profiles.count else {
            throw IEXL3Failure("Choose one resident precision per checkpoint.")
        }
        var allocation = [Profile: UInt64]()
        var outputs = [String: String]()
        var draftFiles = Set<String>()
        for (index, item) in entries.enumerated() {
            let job = plan.jobs[index], row = item.record
            guard item.session == plan.id, item.count == entries.count, item.rounds == plan.rounds,
                  (item.restSeconds ?? 0) == plan.restSeconds,
                  item.sequence == index, item.phase == job.phase.rawValue, row.profile == job.profile,
                  row.round == job.round, (row.name ?? "") == job.name,
                  (row.prediction ?? false) == job.prediction,
                  row.task == (job.name.isEmpty ? nil : item.phase),
                  (row.quality != nil) == (job.phase == .quality) else {
                throw IEXL3Failure("Incomplete comparison schedule.")
            }
            guard row.hardware == first.hardware, !row.simulator, row.operatingSystem == first.operatingSystem,
                  row.build == first.build, row.transferHash == first.transferHash,
                  row.cacheMiB == first.cacheMiB, row.actualCacheBytes > 0,
                  (allocation[row.profile] ?? row.actualCacheBytes) == row.actualCacheBytes,
                  !row.lowPower, row.thermalStart == "nominal", row.thermalEnd == "nominal" else {
                throw IEXL3Failure("Testing conditions changed. Use this file for diagnostics only.")
            }
            if !job.profile.baseline {
                guard let r = row.iexl3, r.promptBatch == 1024, r.residentBits == job.profile.residentBits,
                      (r.nativeHeadBits ?? 0) == (job.profile.nativeHead ? 4 : 0),
                      r.mappedBytes > 0, r.preparedBytes >= r.mappedBytes, job.phase == .warmup || r.reusedWeights else {
                    throw IEXL3Failure("Model preparation changed. Check available memory and restart the comparison.")
                }
            } else if job.prediction {
                draftFiles.insert(row.baselinePredictorHash ?? "BF16")
            }
            guard (outputs[job.control] ?? row.outputHash) == row.outputHash, draftFiles.count <= 1 else {
                throw IEXL3Failure("The output or prediction file changed between trials.")
            }
            allocation[row.profile] = row.actualCacheBytes
            outputs[job.control] = row.outputHash
        }

        rounds = plan.rounds
        cacheMiB = first.cacheMiB
        packedPredictor = draftFiles.first.map { $0 != "BF16" } ?? false
        let empty = Array(repeating: Timing(), count: plan.rounds)
        scores = try profiles.map { profile in
            var decode = empty, prompt = empty, chat = empty, predicted = empty
            var kl: Double?
            for (job, entry) in zip(plan.jobs, entries) where job.profile == profile {
                let row = entry.record, r = job.round
                switch job.phase {
                case .warmup: continue
                case .decode:
                    guard row.decodeSteps == 399 else { throw IEXL3Failure("Incomplete decode trial.") }
                    try decode[r].add(row.decodeSteps, row.decodeSeconds)
                case .quality: kl = row.quality?.mean
                case .prefill: try prompt[r].add(row.tokens, row.prefillSeconds)
                case .chat:
                    let steps = (row.samples?.count ?? 0) - 1
                    if job.prediction { try predicted[r].add(steps, row.decodeSeconds) }
                    else { try chat[r].add(steps, row.decodeSeconds) }
                }
            }
            guard let kl, kl.isFinite, kl >= 0 else { throw IEXL3Failure("Missing quality measurement.") }
            return try Score(profile: profile, decode: Self.median(decode), meanKL: kl,
                             prefill: prompt[0].units > 0 ? Self.median(prompt) : nil,
                             chat: chat[0].units > 0 ? Self.median(chat) : nil,
                             predicted: predicted[0].units > 0 ? Self.median(predicted) : nil)
        }
    }
}
