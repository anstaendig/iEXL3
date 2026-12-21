import Foundation

@main
struct QueueCheck {
    static func rejects(_ operation: () throws -> Void) throws {
        do { try operation(); fatalError("Expected the queue to reject this change.") }
        catch is TrialQueue.Failure {}
    }

    static func main() throws {
        let start = ContinuousClock.now
        let first = LabWindow(minutes: 5, now: start)
        precondition(first.fits(rest: 15, at: start + .seconds(270)))
        precondition(!first.fits(rest: 15, at: start + .seconds(271)))
        precondition(first.fits(rest: 15, remainingRest: 0, at: start + .seconds(285)))
        precondition(first.remaining(at: start + .seconds(301)) == 0)
        precondition(!first.fits(rest: 120, trials: 4, at: start))
        precondition(LabWindow.retryAfterCooling(trials: 1, stop: false, lowPower: false, hot: true))
        precondition(!LabWindow.retryAfterCooling(trials: 4, stop: false, lowPower: false, hot: true))
        precondition(!LabWindow.retryAfterCooling(trials: 1, stop: true, lowPower: false, hot: true))
        precondition(!LabWindow.retryAfterCooling(trials: 1, stop: false, lowPower: true, hot: true))
        precondition(!LabWindow.retryAfterCooling(trials: 1, stop: false, lowPower: false, hot: false))
        let slots = (0..<16).map { TrialQueue.ReplySlot(sequence: $0, turns: 4) }
        precondition(slots.map(\.shared) == (0..<16).map { (4..<12).contains($0) })
        precondition(slots[8].blockSize == 4 && slots[8].index == 0 && slots[8].round == 1)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("private")
        let config = TrialQueue.Settings(suite: .chat, profiles: ["IEXL3"], predictors: [], cache: 5120, rounds: 3, restSeconds: 15)
        let id = UUID()
        let key = try TrialQueue.fingerprint(build: "app", transfer: "model", workloads: Data(), os: "os", settings: config)
        var queue = TrialQueue(id: id, settings: config, count: 2, identity: key)
        try queue.create(in: folder, documents: root)
        try rejects { try queue.create(in: folder, documents: root) }
        let file = root.appendingPathComponent(queue.filename)
        let encoder = JSONEncoder()
        let row = try encoder.encode(TrialQueue.Row(value: ["round": 0], window: queue.stamp(first)))
        try queue.append(row, control: "prompt", output: "a")
        try queue.save(in: folder, documents: root)
        let original = try Data(contentsOf: file)
        try queue.append(row, control: "prompt", output: "a")
        queue = try TrialQueue.load(id, in: folder)
        precondition(queue.completed == 1 && queue.settings == config && queue.data == original)
        try queue.validate(identity: key, count: 2)
        try rejects { try queue.validate(identity: "another build", count: 2) }
        try rejects { try queue.validate(identity: key, count: 3) }
        try rejects { try queue.append(row, control: "prompt", output: "b") }
        try Data("edited\n".utf8).write(to: file)
        try rejects { try queue.save(in: folder, documents: root) }
        try FileManager.default.removeItem(at: file)
        try queue.save(in: folder, documents: root)
        let recovered = try Data(contentsOf: file)
        precondition(recovered == original)
        queue.recordThermalRetry()
        precondition(!queue.recordTransferRetry(trials: 4, stop: false))
        precondition(!queue.recordTransferRetry(trials: 1, stop: true))
        precondition(queue.recordTransferRetry(trials: 1, stop: false))
        try queue.save(in: folder, documents: root)
        queue = try TrialQueue.load(id, in: folder)
        precondition(queue.stamp(first).thermalRetries == 1 && queue.data == original)
        precondition(queue.stamp(first).transferRetried && !queue.recordTransferRetry(trials: 1, stop: false))
        queue.recordThermalRetry()
        let second = LabWindow(minutes: 10)
        let next = try encoder.encode(TrialQueue.Row(value: ["round": 1], window: queue.stamp(second, cooling: .seconds(29), rechecks: 3)))
        try queue.append(next, control: "prompt", output: "a")
        precondition(queue.stamp(second).thermalRetries == 0 && !queue.stamp(second).transferRetried)
        try queue.save(in: folder, documents: root)
        let pending = try TrialQueue.pending(in: folder)
        let data = try Data(contentsOf: file)
        precondition(pending.isEmpty && data == original + next + Data([10]))
        for (i, line) in data.split(separator: 10).enumerated() {
            struct Record: Decodable { let round: Int; let window: TrialQueue.Stamp }
            let record = try JSONDecoder().decode(Record.self, from: line)
            precondition(record.window.transferRetried == (i == 1))
            precondition(record.window.transferRechecks == [0, 3][i])
            precondition(record.round == i && record.window.sequence == i && record.window.session == id)
            precondition(record.window.id == [first.id, second.id][i])
            precondition(record.window.thermalRetries == [0, 2][i] && record.window.coolingSeconds == [0, 29][i])
        }
        print("Trial queue recovery checks passed.")
    }
}
