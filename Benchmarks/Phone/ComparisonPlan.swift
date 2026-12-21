import Foundation
import iEXL3Kit


struct ComparisonPlan: Sendable {
    enum Phase: String, Encodable, Sendable {
        case warmup, decode, quality, prefill, chat
    }

    enum Startup: String, Encodable, Sendable, CaseIterable {
        case serial, automatic, prepared
        static let prompts = ["code", "writing", "corpus-6"]
    }

    struct Job: Sendable {
        let phase: Phase
        let profile: Profile
        let prediction: Bool
        let round: Int
        let name: String
        var startup: Startup?

        var label: String {
            if let startup { return "Startup · \(startup.rawValue) · \(name)" }
            let mode = profile.rawValue + (prediction ? " + MTP" : "")
            switch phase {
            case .warmup: return "Warm up · " + mode
            case .decode: return "Decode · " + mode
            case .quality: return "KL · " + mode
            case .prefill, .chat: return mode + " · " + name
            }
        }


        var control: String { profile.rawValue + "/" + name }
    }

    private struct Entry<Record: Encodable>: Encodable {
        let session: UUID
        let sequence, rounds, count, restSeconds: Int
        let suite: String?
        let phase: Phase
        let record: Record
    }

    struct Reading: Sendable {
        let json: Data
        let text, output: String
        let nominal: Bool
    }

    let id: UUID
    let jobs: [Job]
    let combined: Bool
    let repliesOnly: Bool
    let rounds, restSeconds: Int

    init(profiles: Set<Profile>, rounds: Int, prediction: Set<Profile>,
         only: Phase? = nil, conversations: Bool = false, id: UUID = UUID(), restSeconds: Int = 0,
         repliesOnly: Bool = false, reuse: Bool = false, startup: Bool = false,
         replies: [String] = Workload.turns) {
        self.id = id
        self.rounds = rounds
        self.restSeconds = restSeconds
        combined = only == nil
        self.repliesOnly = repliesOnly && only == nil
        if startup {
            let names = Startup.prompts
            let modes = Startup.allCases
            jobs = (0..<(rounds * names.count * modes.count)).map { i in
                let round = i / modes.count / names.count
                let prompt = i / modes.count % names.count
                let mode = modes[(round + prompt + i % modes.count) % modes.count]
                return Job(phase: .chat, profile: .balanced6, prediction: mode != .serial, round: round,
                           name: names[prompt], startup: mode)
            }
            return
        }
        if reuse {
            let names = Workload.turns
            let profile: Profile = profiles.contains(.balanced6) ? .balanced6 : .balanced4
            jobs = (0..<(rounds * 2 * names.count)).map { i in
                let slot = TrialQueue.ReplySlot(sequence: i, turns: names.count)
                return Job(phase: .chat, profile: profile, prediction: true, round: slot.round,
                           name: names[(slot.round + slot.index) % names.count])
            }
            return
        }
        var phases: [Phase] = [.warmup, .decode, .quality]
        if conversations { phases += [.prefill, .chat] }
        if self.repliesOnly { phases = [.chat] }
        let ordered = Profile.allCases.filter { profiles.contains($0) }
        var result = [Job]()
        for phase in only.map({ [$0] }) ?? phases {
            let names = phase == .chat ? replies : phase == .prefill ? Workload.prompts : [""]
            let modes: [(Profile, Bool)] = ordered.flatMap { model in
                phase == .chat && prediction.contains(model) ? [(model, false), (model, true)] : [(model, false)]
            }
            if self.repliesOnly {
                for (model, enabled) in modes {
                    result.append(Job(phase: .warmup, profile: model, prediction: enabled,
                                      round: 0, name: Workload.turns[0]))
                }
            }
            let repeats = phase == .warmup || phase == .quality ? 1 : rounds
            for round in 0..<repeats {
                for (part, name) in names.enumerated() {
                    for slot in modes.indices {
                        let mode = modes[(round + part + slot) % modes.count]
                        result.append(Job(phase: phase, profile: mode.0, prediction: mode.1, round: round, name: name))
                    }
                }
            }
        }
        jobs = result
    }

    func measure(at index: Int, cache: Int, reference: URL?, transfer: Transfer?,
                 root: URL = Trial.documentRoot, library: URL? = nil, workloads: URL? = nil,
                 replayCaches: Bool = false, window: TrialQueue.Stamp? = nil) async throws -> Reading {
        let job = jobs[index]
        func encode<T: Encodable>(_ row: T) throws -> Data {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            encoder.dateEncodingStrategy = .iso8601
            if !combined { return try encoder.encode(TrialQueue.Row(value: row, window: window)) }
            let entry = Entry(session: id, sequence: index, rounds: rounds, count: jobs.count,
                              restSeconds: restSeconds, suite: repliesOnly ? "replies" : nil, phase: job.phase, record: row)
            return try encoder.encode(TrialQueue.Row(value: entry, window: window))
        }

        if job.name.isEmpty {
            guard job.phase != .quality || reference != nil else {
                throw IEXL3Failure("Include reference.bf16 for a quality measurement.")
            }
            let row = try await Trial.run(job.profile, cache: cache, round: job.round,
                                          reference: job.phase == .quality ? reference : nil,
                                          transfer: transfer, root: root, library: library)
            let result = row.quality.map { String(format: "%.5f nats", $0.mean) }
                ?? String(format: "%.2f tok/s", row.decodeRate ?? 0)
            return try Reading(json: encode(row), text: job.label + " · " + result,
                               output: row.outputHash,
                               nominal: !row.lowPower && row.thermalStart == "nominal" && row.thermalEnd == "nominal")
        }


        let row = try await TurnTrial.run(job.profile, name: job.name, prediction: job.prediction,
                                         cache: cache, round: job.round, transfer: transfer,
                                         root: root, library: library, workloads: workloads,
                                         promptBatch: repliesOnly || replayCaches ? 128 : 1024, replayCaches: replayCaches)
        if let counts = row.projectedCacheMisses {
            guard let trace = row.targetTraceHash else { throw IEXL3Failure("Missing target scores.") }
            return try Reading(json: encode(row), text: job.label + " · \(counts[cache] ?? 0) misses",
                               output: row.outputHash + trace,
                               nominal: !row.lowPower && row.thermalStart == "nominal" && row.thermalEnd == "nominal")
        }
        return try Reading(json: encode(row), text: job.label + String(format: " · %.2f tok/s", row.rate),
                           output: row.outputHash + (row.prefillLogitsHash ?? ""),
                           nominal: !row.lowPower && row.thermalStart == "nominal" && row.thermalEnd == "nominal")
    }
}

extension TrialQueue.Settings {
    func schedule(id: UUID) throws -> ComparisonPlan {
        let selected = Set(profiles.compactMap(Profile.init(rawValue:)))
        let prediction = Set(predictors.compactMap(Profile.init(rawValue:)))
        guard !selected.isEmpty, selected.count == profiles.count, prediction.count == predictors.count,
              prediction.isSubset(of: selected), (1...8).contains(rounds),
              suite != .languages || !selected.contains(where: \.baseline),
              suite != .startup || (selected == [.balanced6] && prediction == selected && cache == 4096),
              suite != .reuse || ((selected == [.balanced4] || selected == [.balanced6]) && prediction == selected) else {
            throw IEXL3Failure("Invalid saved trial settings.")
        }
        let phase: ComparisonPlan.Phase?
        switch suite {
        case .chat, .languages, .cache, .reuse, .startup: phase = .chat
        case .prefill: phase = .prefill
        case .decode: phase = .decode
        case .quality: phase = .quality
        case .full, .paired, .replies: phase = nil
        }
        return ComparisonPlan(profiles: selected, rounds: rounds, prediction: prediction,
                              only: phase, conversations: suite == .full, id: id, restSeconds: restSeconds,
                              repliesOnly: suite == .replies, reuse: suite == .reuse, startup: suite == .startup,
                              replies: suite == .languages ? Workload.languages : Workload.turns)
    }
}
