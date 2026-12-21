import Foundation

public struct IEXL3Failure: LocalizedError, Sendable {
    public let message: String
    public let contextExhausted: Bool
    public init(_ message: String) { self.message = message; contextExhausted = false }
    public init(_ message: String, contextExhausted: Bool) { self.message = message; self.contextExhausted = contextExhausted }
    public var errorDescription: String? { message }
}

public enum Reasoning: String, Sendable, CaseIterable, Codable {
    case off, low, high, xhigh
}

public final class Tokenizer: Sendable {
    public static let end: UInt32 = 248_044
    public static let beginMessage: UInt32 = 248_045
    public static let endMessage: UInt32 = 248_046
    public static let think: UInt32 = 248_068
    public static let endThink: UInt32 = 248_069
    private let ranks: [Data: UInt32]
    private let pieces: [Data]
    private let index = NSLock()
    private final class CachedIndex: @unchecked Sendable {
        var value: VocabularyIndex?
    }
    private let cached = CachedIndex()
    func vocabularyIndex() -> VocabularyIndex {
        index.withLock {
            if let value = cached.value { return value }
            let value = VocabularyIndex(pieces, ranks: ranks)
            cached.value = value
            return value
        }
    }
    private let split: NSRegularExpression
    private static let pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    public init(directory: URL) throws {
        let url = directory.appendingPathComponent("tiktoken.model")
        guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size < 12_000_000 else {
            throw IEXL3Failure("The token vocabulary is too large.")
        }
        var source = try String(contentsOf: url, encoding: .utf8)
        var vocabulary = [Data: UInt32]()
        var table = [Data](repeating: Data(), count: Int(Self.end))
        vocabulary.reserveCapacity(table.count)
        try Self.parseTokens(&source, &vocabulary, &table)
        guard vocabulary.count == table.count,
              (0...255).allSatisfy({ vocabulary[Data([UInt8($0)])] != nil }) else {
            throw IEXL3Failure("This is not a complete Qwen4 vocabulary.")
        }
        pieces = table
        ranks = vocabulary
        split = try NSRegularExpression(pattern: Self.pattern)
    }

    private static func parseTokens(_ source: inout String, _ vocabulary: inout [Data: UInt32], _ table: inout [Data]) throws {
        if source.utf8.contains(where: { $0 >= 128 }) {
            source = source.split(whereSeparator: \.isNewline).joined(separator: "\n")
        }
        var values = [UInt8](repeating: 255, count: 256)
        for (i, v) in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".utf8.enumerated() {
            values[Int(v)] = UInt8(i)
        }
        try withUnsafeTemporaryAllocation(of: UInt8.self, capacity: 1026) { buffer in
            func decode(_ encoded: Slice<UnsafeBufferPointer<UInt8>>) -> Data? {
                func fallback() -> Data? { Data(base64Encoded: String(decoding: encoded, as: UTF8.self)) }
                let length = encoded.count
                guard !encoded.isEmpty, length.isMultiple(of: 4), length <= 1368 else { return fallback() }
                let end = encoded.endIndex
                let pad = encoded[end-1] == 61 ? (encoded[end-2] == 61 ? 2 : 1) : 0
                if pad == 2 && values[Int(encoded[end - 3])] & 15 != 0 { return fallback() }
                if pad == 1 && values[Int(encoded[end - 2])] & 3 != 0 { return fallback() }
                var count = 0
                for i in stride(from: encoded.startIndex, to: end, by: 4) {
                    let a = values[Int(encoded[i])]
                    let b = values[Int(encoded[i+1])]
                    let c = i+2 >= end-pad ? 0 : values[Int(encoded[i+2])]
                    let d = i+3 >= end-pad ? 0 : values[Int(encoded[i+3])]
                    if (a | b | c | d) > 63 { return fallback() }
                    buffer[count] = a << 2 | b >> 4
                    buffer[count+1] = b << 4 | c >> 2
                    buffer[count+2] = c << 6 | d
                    count += 3
                }
                return Data(bytes: buffer.baseAddress!, count: count - pad)
            }
            try source.withUTF8 { input in
                var start = 0
                for end in 0...input.count where end == input.count || (10...13).contains(input[end]) {
                    defer { start = end + 1 }
                    guard start < end else { continue }
                    while start < end, input[start] == 32 { start += 1 }
                    var space = start
                    while space < end, input[space] != 32 { space += 1 }
                    var pos = space + 1
                    let negative = pos < end && input[pos] == 45
                    if pos < end, negative || input[pos] == 43 { pos += 1 }
                    guard space > start, pos < end else { throw IEXL3Failure("Invalid token vocabulary.") }
                    var id: UInt32 = 0
                    for i in pos..<end {
                        let digit = input[i] &- 48
                        guard digit <= 9, id < Self.end else { throw IEXL3Failure("Invalid token vocabulary.") }
                        id = id * 10 + UInt32(digit)
                    }
                    guard id < Self.end, !negative || id == 0,
                          let bytes = decode(input[start..<space]),
                          !bytes.isEmpty, bytes.count <= 1024, table[Int(id)].isEmpty,
                          vocabulary.updateValue(id, forKey: bytes) == nil else {
                        throw IEXL3Failure("Invalid token vocabulary.")
                    }
                    table[Int(id)] = bytes
                }
            }
        }
    }

    private struct Pair: Comparable {
        let rank: UInt32
        let start: Int
        let middle: Int
        let end: Int
        static func < (lhs: Self, rhs: Self) -> Bool {
            lhs.rank == rhs.rank ? lhs.start < rhs.start : lhs.rank < rhs.rank
        }
    }

    private func combine(_ bytes: Data, into result: inout [UInt32]) throws {
        if let code = ranks[bytes] { result.append(code); return }
        let count = bytes.count
        guard count > 0 else { return }
        var previous = Array(-1..<count)
        var next = Array(1...count) + [count]
        var heap = [Pair]()
        func offer(_ i: Int) {
            guard i >= 0, i < count, next[i] < count else { return }
            let j = next[i], end = next[j]
            guard end-i <= 1024, let rank = ranks[bytes[i..<end]] else { return }
            let pair = Pair(rank: rank, start: i, middle: j, end: end)
            heap.append(pair)
            var k = heap.count-1
            while k > 0 {
                let parent = (k-1)/2
                guard heap[k] < heap[parent] else { break }
                heap.swapAt(k, parent)
                k = parent
            }
        }
        for i in 0..<count {
            if i & 0x3fff == 0 { try Task.checkCancellation() }
            offer(i)
        }
        var merges = 0
        while !heap.isEmpty {
            merges += 1
            if merges & 0x3fff == 0 { try Task.checkCancellation() }
            let best = heap[0]
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                var k = 0
                while 2*k+1 < heap.count {
                    var child = 2*k+1
                    if child+1 < heap.count, heap[child+1] < heap[child] { child += 1 }
                    guard heap[child] < heap[k] else { break }
                    heap.swapAt(k, child)
                    k = child
                }
            }
            guard next[best.start] == best.middle, next[best.middle] == best.end else { continue }
            next[best.start] = best.end
            next[best.middle] = -1
            previous[best.end] = best.start
            offer(previous[best.start])
            offer(best.start)
        }
        var index = 0
        while index < count {
            guard next[index] > index, let id = ranks[bytes[index..<next[index]]] else {
                throw IEXL3Failure("Could not encode the prompt.")
            }
            result.append(id)
            index = next[index]
        }
    }

    public func encode(_ text: String) throws -> [UInt32] {
        let source = text as NSString
        guard source.length <= 1_000_000 else { throw IEXL3Failure("Message too long.", contextExhausted: true) }
        var result = [UInt32]()
        var consumed = 0
        var failure: Error?
        split.enumerateMatches(in: text, range: NSRange(location: 0, length: source.length)) { match, _, stop in
            do {
                try Task.checkCancellation()
                guard let match, match.range.location == consumed else { throw IEXL3Failure("Unrecognized text boundary.") }
                try self.combine(Data(source.substring(with: match.range).utf8), into: &result)
                consumed += match.range.length
            } catch {
                failure = error
                stop.pointee = true
            }
        }
        if let failure { throw failure }
        guard consumed == source.length else { throw IEXL3Failure("Incomplete tokenization.") }
        return result
    }

    public func bytes(for id: UInt32) -> Data {
        guard id < Self.end else { return Data() }
        return pieces[Int(id)]
    }

    public func decode(_ ids: [UInt32]) -> String {
        var data = Data()
        for id in ids { data.append(bytes(for: id)) }
        return String(decoding: data, as: UTF8.self)
    }

    static let toolCall: UInt32 = 248_058
    static let endToolCall: UInt32 = 248_059

    func toolBytes(for id: UInt32) -> Data {
        switch id {
        case Self.toolCall: return Data("<tool_call>".utf8)
        case Self.endToolCall: return Data("</tool_call>".utf8)
        default: return bytes(for: id)
        }
    }

    func window(for settings: Settings) throws -> ContextWindow {
        let header = try systemHeader(effort: settings.effort, systemPrompt: settings.systemPrompt, tools: settings.tools)
        return ContextWindow(header: header, capacity: settings.context, rolling: settings.keepRecentTurns == true)
    }

    private func boundary() throws -> [UInt32] {
        [Self.endMessage] + (try encode("\n")) + [Self.beginMessage]
    }

    func systemHeader(effort: Reasoning, systemPrompt: String? = nil,
                      tools: [ToolDefinition] = []) throws -> [UInt32] {
        var text = "system\nReasoning effort is set to \(effort.rawValue)."
        if !tools.isEmpty {
            guard Set(tools.map(\.name)).count == tools.count else { throw IEXL3Failure("Duplicate tool names.") }
            text += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            text += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            for tool in tools { text += try tool.signature() + "\n" }
            text += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        }
        var ids = [Self.beginMessage] + (try encode(text))
        if !tools.isEmpty {
            ids.append(Self.toolCall)
            ids += try encode("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
            ids.append(Self.endToolCall)
        }
        if let systemPrompt {
            ids += try boundary()
            ids += try encode("system\n" + systemPrompt)
        }
        return ids
    }

    private func assistant(_ effort: Reasoning) throws -> [UInt32] {
        var ids = try boundary()
        ids += try encode("assistant\n")
        ids.append(Self.think)
        if effort == .off { ids.append(Self.endThink) }
        return ids
    }

    public func prompt(_ message: String, first: Bool, effort: Reasoning = .off,
                       systemPrompt: String? = nil, tools: [ToolDefinition] = []) throws -> [UInt32] {
        try prompt(message, first: first, effort: effort, images: [], systemPrompt: systemPrompt, tools: tools)
    }

    func prompt(_ message: String, first: Bool, effort: Reasoning, images: [VisionInput],
                systemPrompt: String? = nil, tools: [ToolDefinition] = []) throws -> [UInt32] {
        var ids = first ? try systemHeader(effort: effort, systemPrompt: systemPrompt, tools: tools) : []
        ids += try boundary()
        if images.isEmpty {
            ids += try encode("user\n" + message)
        } else {
            ids += try encode("user\n")
            for image in images { ids += image.tokens }
            ids += try encode(message)
        }
        ids += try assistant(effort)
        return ids
    }

    func toolPrompt(_ results: [ToolResult], calls: [ToolCall], effort: Reasoning) throws -> [UInt32] {
        var ids = [UInt32]()
        for result in try ToolCall.ordered(results, for: calls) {
            ids += try boundary()
            ids += try encode("tool\n" + result.content + "\n")
        }
        ids += try assistant(effort)
        return ids
    }

    func replay(_ turn: Turn, settings: Settings) throws -> [UInt32] {
        var ids = try prompt(turn.question, first: false, effort: settings.effort)
        for round in turn.toolRounds {
            ids += try answer(round.text, round.calls, settings: settings)
            ids += try toolPrompt(round.results, calls: round.calls, effort: settings.effort)
        }
        return try ids + answer(turn.answer, turn.toolCalls, settings: settings, unfinished: turn.limited)
    }

    static func replayedText(_ text: String, calls: [ToolCall], settings: Settings, unfinished: Bool) -> String {
        guard !settings.tools.isEmpty || settings.systemPrompt != nil || !calls.isEmpty else { return text }
        guard unfinished else { return text.trimmingCharacters(in: .whitespacesAndNewlines) }
        return String(String.UnicodeScalarView(text.unicodeScalars.drop { CharacterSet.whitespacesAndNewlines.contains($0) }))
    }

    func answer(_ text: String, _ calls: [ToolCall], settings: Settings, unfinished: Bool = false) throws -> [UInt32] {
        var ids = settings.effort != .off ? [Self.endThink] : []
        ids += try encode(Self.replayedText(text, calls: calls, settings: settings, unfinished: unfinished))
        for call in calls {
            ids.append(Self.toolCall)
            ids += try encode(call.body())
            ids.append(Self.endToolCall)
        }
        return ids
    }
}

public struct UTF8Stream: Sendable {
    private var carry = Data()
    public init() {}
    public mutating func push(_ data: Data, final: Bool = false) -> String {
        carry.append(data)
        if carry.isEmpty { return "" }
        var end = carry.endIndex
        if !final {
            var start = end-1
            while start > carry.startIndex, carry[start] & 0xC0 == 0x80, end-start < 4 { start -= 1 }
            let lead = carry[start]
            let expected = (0xC2...0xDF).contains(lead) ? 2 : (0xE0...0xEF).contains(lead) ? 3 :
                (0xF0...0xF4).contains(lead) ? 4 : 1
            if end-start < expected { end = start }
        }
        let result = String(decoding: carry[..<end], as: UTF8.self)
        carry = Data(carry[end...])
        return result
    }
}
