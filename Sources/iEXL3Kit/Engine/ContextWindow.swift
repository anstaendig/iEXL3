struct ContextWindow: Sendable {
    let header: [UInt32]
    let capacity: Int
    let rolling: Bool
    private(set) var turns: [[UInt32]] = []
    private(set) var omitted = 0

    init(header: [UInt32], capacity: Int, rolling: Bool) {
        self.header = header
        self.capacity = capacity
        self.rolling = rolling
    }

    struct Plan {
        let start: Int
        let available: Int
    }

    mutating func clear() {
        turns.removeAll()
        omitted = 0
    }

    func restored(count: Int, encode: (Int) throws -> [UInt32]) throws -> Self {
        var result = Self(header: header, capacity: capacity, rolling: rolling)
        var room = capacity - header.count - 1
        for i in (0..<count).reversed() {
            let ids = try encode(i)
            if ids.count > room {
                guard rolling else { throw Self.full }
                result.omitted = i + 1
                break
            }
            result.turns.append(ids)
            room -= ids.count
        }
        result.turns.reverse()
        return result
    }

    private static var full: IEXL3Failure {
        IEXL3Failure("This chat is full. Increase the context, keep recent turns, or start a new chat.", contextExhausted: true)
    }

    func plan(prompt: [UInt32], replyLimit: Int) throws -> Plan {
        var room = capacity - header.count - prompt.count
        guard room > 0 else {
            throw IEXL3Failure("This message is longer than the available context. Shorten it or increase the context.", contextExhausted: true)
        }
        let reserve = rolling ? min(room, replyLimit, max(1, capacity / 4)) : 1
        var start = turns.count
        while start > 0 && turns[start - 1].count <= room - reserve {
            start -= 1
            room -= turns[start].count
        }
        guard rolling || start == 0 else { throw Self.full }
        return Plan(start: start, available: room)
    }

    func planContinuation(replyLimit: Int, appending prompt: [UInt32] = []) throws -> Plan {
        guard let last = turns.last, header.count + last.count < capacity else {
            throw IEXL3Failure("This reply filled the context. Increase the context in Settings to continue.", contextExhausted: true)
        }
        var history = self
        history.turns.removeLast()
        return try history.plan(prompt: last + prompt, replyLimit: replyLimit)
    }

    func replay(_ plan: Plan, prompt: [UInt32]) -> [UInt32] {
        var ids = header
        ids.reserveCapacity(capacity - plan.available)
        for turn in turns[plan.start...] { ids += turn }
        ids += prompt
        return ids
    }

    mutating func commit(_ plan: Plan, prompt: [UInt32], answer: [UInt32], continuing: Bool = false) {
        turns.removeFirst(plan.start)
        omitted += plan.start
        if continuing {
            turns[turns.count - 1] += prompt + answer
        } else {
            turns.append(prompt + answer)
        }
    }
}
