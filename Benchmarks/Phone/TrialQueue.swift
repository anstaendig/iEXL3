import CryptoKit
import Foundation

struct LabWindow: Sendable {
    static let choices = [5, 10, 15, 30, 60]
    static let trialReserve = 15

    enum Pause: Int {
        case requested = 1, inactive, deadline, conditions
    }

    static func retryAfterCooling(trials: Int, stop: Bool, lowPower: Bool, hot: Bool) -> Bool {
        trials == 1 && !stop && !lowPower && hot
    }

    let id = UUID()
    let minutes: Int
    let deadline: ContinuousClock.Instant

    init(minutes: Int, now: ContinuousClock.Instant = .now) {
        self.minutes = minutes
        deadline = now.advanced(by: .seconds(minutes * 60))
    }

    func remaining(at now: ContinuousClock.Instant = .now) -> Int {
        max(0, Int(now.duration(to: deadline).components.seconds))
    }

    func fits(rest: Int, trials: Int = 1, remainingRest: Int? = nil, at now: ContinuousClock.Instant = .now) -> Bool {
        remaining(at: now) >= (trials-1) * (rest + Self.trialReserve) + (remainingRest ?? rest) + Self.trialReserve
    }
}

struct TrialQueue: Codable, Identifiable {
    enum Suite: String, Codable {
        case paired, full, replies, prefill, chat, languages, cache, reuse, startup, decode, quality

        var combined: Bool { self == .paired || self == .full || self == .replies }
    }

    struct Settings: Codable, Equatable {
        let suite: Suite
        let profiles, predictors: [String]
        let cache, rounds, restSeconds: Int
    }

    struct Stamp: Codable {
        let session, id: UUID
        let sequence, count, minutes, restSeconds: Int
        let thermalRetries, coolingSeconds: Int
        let transferRetried: Bool
        let transferRechecks: Int?
    }

    struct Row<Value: Encodable>: Encodable {
        let value: Value
        let window: Stamp?

        private enum Keys: CodingKey { case window }

        func encode(to encoder: Encoder) throws {
            try value.encode(to: encoder)
            if let window {
                var fields = encoder.container(keyedBy: Keys.self)
                try fields.encode(window, forKey: .window)
            }
        }
    }

    struct Failure: LocalizedError {
        let errorDescription: String?
        init(_ text: String) { errorDescription = text }
    }

    static let directory = URL.applicationSupportDirectory.appendingPathComponent("TrialQueues", isDirectory: true)
    let id: UUID
    let settings: Settings
    let count: Int
    let identity: String
    private(set) var completed = 0
    private(set) var data = Data()
    private var controls = [String: String]()
    private var pendingRetries: Int?
    private var pendingTransferRetry: Bool?

    var filename: String { "\(settings.suite.combined ? "Comparison" : "Results")-\(id.uuidString).jsonl" }

    static func fingerprint(build: some Encodable, transfer: String, workloads: Data, os: String, settings: Settings) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        var hash = SHA256()
        hash.update(data: try encoder.encode(build))
        hash.update(data: try encoder.encode([transfer, os]))
        hash.update(data: try encoder.encode(settings))
        hash.update(data: workloads)
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    init(id: UUID, settings: Settings, count: Int, identity: String) {
        self.id = id
        self.settings = settings
        self.count = count
        self.identity = identity
    }

    mutating func recordThermalRetry() {
        pendingRetries = (pendingRetries ?? 0) + 1
    }

    mutating func recordTransferRetry(trials: Int, stop: Bool) -> Bool {
        guard trials == 1, !stop, pendingTransferRetry != true else { return false }
        pendingTransferRetry = true
        return true
    }

    func stamp(_ window: LabWindow, cooling: Duration = .zero, rechecks: Int = 0) -> Stamp {
        Stamp(session: id, id: window.id, sequence: completed, count: count, minutes: window.minutes,
              restSeconds: settings.restSeconds, thermalRetries: pendingRetries ?? 0,
              coolingSeconds: Int(cooling.components.seconds), transferRetried: pendingTransferRetry == true,
              transferRechecks: rechecks)
    }

    private static func file(_ id: UUID, in folder: URL) -> URL {
        folder.appendingPathComponent(id.uuidString + ".json")
    }

    static func load(_ id: UUID, in folder: URL = directory) throws -> Self {
        let queue = try JSONDecoder().decode(Self.self, from: Data(contentsOf: file(id, in: folder)))
        guard queue.id == id, (1...1024).contains(queue.count), (0...queue.count).contains(queue.completed),
              queue.data.count(where: { $0 == 10 }) == queue.completed,
              queue.data.isEmpty || queue.data.last == 10 else {
            throw Failure("Invalid saved trial queue.")
        }
        return queue
    }

    static func pending(in folder: URL = directory) throws -> [Self] {
        guard FileManager.default.fileExists(atPath: folder.path) else { return [] }
        let paths = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        return paths.compactMap { path in
            guard path.pathExtension == "json", let id = UUID(uuidString: path.deletingPathExtension().lastPathComponent)
            else { return nil }
            return try? load(id, in: folder)
        }.sorted { $0.id.uuidString < $1.id.uuidString }
    }

    func create(in folder: URL = directory, documents: URL = .documentsDirectory) throws {
        let files = FileManager.default
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        guard !files.fileExists(atPath: documents.appendingPathComponent(filename).path),
              !files.fileExists(atPath: Self.file(id, in: folder).path) else {
            throw Failure("This session already exists.")
        }
        try JSONEncoder().encode(self).write(to: Self.file(id, in: folder), options: .atomic)
    }

    func validate(identity: String, count: Int) throws {
        guard self.identity == identity, self.count == count else {
            throw Failure("The build, iOS version, workloads, transfer or trial schedule changed. Start a new session.")
        }
    }

    func check(control: String, output: String) throws {
        guard controls[control, default: output] == output else {
            throw Failure("Output changed between repeats or prediction modes.")
        }
    }

    mutating func append(_ row: Data, control: String, output: String) throws {
        guard completed < count, !row.isEmpty, !row.contains(10) else { throw Failure("Invalid trial record.") }
        try check(control: control, output: output)
        controls[control] = output
        data.append(row)
        data.append(10)
        pendingRetries = nil
        pendingTransferRetry = nil
        completed += 1
    }

    func save(in folder: URL = directory, documents: URL = .documentsDirectory) throws {
        let file = Self.file(id, in: folder)
        let export = documents.appendingPathComponent(filename)
        if FileManager.default.fileExists(atPath: export.path) {
            let previous = try Data(contentsOf: export)
            guard previous.last == 10, data.starts(with: previous) else {
                throw Failure("The exported trials changed outside iEXL3 Lab.")
            }
        }
        try JSONEncoder().encode(self).write(to: file, options: .atomic)
        if !data.isEmpty { try data.write(to: export, options: .atomic) }
        if completed == count { try FileManager.default.removeItem(at: file) }
    }
}

extension TrialQueue {
    struct ReplySlot {
        let round, index, blockSize: Int
        let shared: Bool

        init(sequence: Int, turns: Int) {
            let block = sequence / turns
            round = block / 2
            index = sequence % turns
            shared = (round + block % 2) % 2 == 1
            blockSize = shared ? turns : 1
        }
    }
}
