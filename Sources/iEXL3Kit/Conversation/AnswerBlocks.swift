import Foundation

public enum AnswerBlock: Equatable, Sendable {
    case paragraph(String)
    case heading(Int, String)
    case bullet(String, String)
    case quote(String)
    case rule
    case code(String, String)
    case table([[String]])

    public static func parse(_ text: String) -> [AnswerBlock] {
        parse(lines(text)) { _, _ in }
    }

    fileprivate static func lines(_ text: String) -> [String] {
        let pieces = text.utf8.split(separator: 10, omittingEmptySubsequences: false)
        return pieces.enumerated().map { index, bytes in
            let cr = index + 1 < pieces.count && bytes.last == 13
            return String(decoding: bytes.dropLast(cr ? 1 : 0), as: UTF8.self)
        }
    }

    fileprivate static func parse(_ lines: [String], stable: (Int, Int) -> Void) -> [AnswerBlock] {
        var blocks = [AnswerBlock]()
        var pending = [String]()
        var i = 0
        func flush() {
            if !pending.isEmpty {
                blocks.append(.paragraph(pending.joined(separator: "\n")))
                pending.removeAll(keepingCapacity: true)
            }
        }
        func cells(_ line: String) -> [String] {
            var value = line.trimmingCharacters(in: .whitespaces)
            guard value.contains("|"), !value.contains("\\|") else { return [] }
            if value.first == "|" { value.removeFirst() }
            if value.last == "|" { value.removeLast() }
            return value.split(separator: "|", omittingEmptySubsequences: false)
                .map { $0.trimmingCharacters(in: .whitespaces) }
        }
        while i < lines.count {
            let raw = lines[i]
            let line = raw.trimmingCharacters(in: .whitespaces)
            i += 1
            if line.isEmpty {
                flush()
                if i < lines.count { stable(i, blocks.count) }
                continue
            }
            let fence = line.prefix { $0 == line.first }
            if fence.count >= 3, line.first == "~"
                || (line.first == "\u{60}" && !line.dropFirst(fence.count).contains("\u{60}")) {
                flush()
                var code = [String]()
                let language = line.dropFirst(fence.count).trimmingCharacters(in: .whitespaces)
                while i < lines.count {
                    let source = lines[i]
                    i += 1
                    let end = source.trimmingCharacters(in: .whitespaces)
                    if end.hasPrefix(fence), end.allSatisfy({ $0 == fence.first }) { break }
                    code.append(source)
                }
                blocks.append(.code(language, code.joined(separator: "\n")))
                if i < lines.count { stable(i, blocks.count) }
                continue
            }
            if line.contains("|"), i < lines.count {
                let header = cells(line), boundary = cells(lines[i])
                if (2...12).contains(header.count), boundary.count == header.count,
                   boundary.allSatisfy({ cell in
                       let dashes = cell.trimmingCharacters(in: CharacterSet(charactersIn: ":"))
                       return dashes.count >= 3 && dashes.allSatisfy { $0 == "-" }
                   }) {
                    flush()
                    i += 1
                    var rows = [header]
                    while i < lines.count {
                        let row = cells(lines[i])
                        if row.count != header.count { break }
                        rows.append(row)
                        i += 1
                    }
                    blocks.append(.table(rows))
                    continue
                }
            }
            func finishedLine() {
                if i < lines.count && !line.contains("|") { stable(i, blocks.count) }
            }
            if ["---","***","___"].contains(line) { flush(); blocks.append(.rule); finishedLine(); continue }
            if line.hasPrefix("> ") {
                flush()
                blocks.append(.quote(String(line.dropFirst(2))))
                finishedLine()
                continue
            }
            if let space = line.firstIndex(of: " ") {
                let prefix = line[..<space]
                let tail = String(line[line.index(after: space)...])
                if (1...6).contains(prefix.count), prefix.allSatisfy({ $0 == "#" }) {
                    flush(); blocks.append(.heading(prefix.count, tail)); finishedLine(); continue
                }
                if ["-","+","*"].contains(String(prefix)) {
                    flush(); blocks.append(.bullet("•", tail)); finishedLine(); continue
                }
                if (2...5).contains(prefix.count), prefix.last == "." || prefix.last == ")",
                   prefix.dropLast().allSatisfy(\.isNumber) {
                    flush(); blocks.append(.bullet(String(prefix), tail)); finishedLine(); continue
                }
            }
            pending.append(raw)
        }
        flush()
        return blocks
    }
}

public struct AnswerStream: Sendable {
    public private(set) var text = ""
    public private(set) var blocks = [AnswerBlock]()
    private var tail = ""
    private var sealed = 0

    public init(_ prefix: String = "") { append(prefix) }

    public mutating func append(_ piece: String) {
        guard !piece.isEmpty else { return }
        text += piece
        tail += piece
        let lines = AnswerBlock.lines(tail)
        var cut = 0, count = 0
        let current = AnswerBlock.parse(lines) { index, total in
            cut = index
            count = total
        }
        blocks.replaceSubrange(sealed..., with: current)
        if cut > 0 {
            sealed += count
            let bytes = tail.utf8
            var start = bytes.startIndex
            for _ in 0..<cut {
                guard let lf = bytes[start...].firstIndex(of: 10) else { return }
                start = bytes.index(after: lf)
            }
            tail = String(decoding: bytes[start...], as: UTF8.self)
        }
    }
}

public enum ToolEvent: Equatable, Sendable {
    case text(String)
    case call(ToolCall)
}

public struct ToolCallStream: Sendable {
    private static let open = Array("<tool_call>".utf8)
    private static let close = Array("</tool_call>".utf8)
    private static let think = Array("<think>".utf8)
    private static let endThink = Array("</think>".utf8)
    private let tools: [ToolDefinition]
    private let hidesReasoning: Bool
    private var utf8 = UTF8Stream()
    private var prefix = [UInt8]()
    private var body = [UInt8]()
    private enum State { case visible, hidden, call }
    private var state = State.visible

    public init(tools: [ToolDefinition] = [], hidesReasoning: Bool = true) {
        self.tools = tools
        self.hidesReasoning = hidesReasoning
    }

    public static func parse(_ text: String, tools: [ToolDefinition] = []) -> [ToolEvent] {
        var stream = Self(tools: tools)
        return stream.push(Data(text.utf8), final: true)
    }

    public mutating func push(_ data: Data, final: Bool = false) -> [ToolEvent] {
        var events = [ToolEvent]()
        var visible = Data()
        func flush(_ end: Bool) {
            let piece = utf8.push(visible, final: end)
            if !piece.isEmpty { events.append(.text(piece)) }
            visible.removeAll(keepingCapacity: true)
        }
        for byte in data {
            prefix.append(byte)
            switch state {
            case .hidden:
                while !Self.endThink.starts(with: prefix) { prefix.removeFirst() }
                if prefix == Self.endThink { state = .visible; prefix.removeAll() }
            case .visible:
                while !Self.open.starts(with: prefix) && !(hidesReasoning && Self.think.starts(with: prefix)) {
                    visible.append(prefix.removeFirst())
                }
                if prefix == Self.open || (hidesReasoning && prefix == Self.think) {
                    flush(true)
                    state = prefix == Self.open ? .call : .hidden
                    prefix.removeAll()
                }
            case .call:
                while !Self.close.starts(with: prefix) { body.append(prefix.removeFirst()) }
                if prefix == Self.close {
                    if let text = String(bytes: body, encoding: .utf8), let call = parseBody(text) {
                        events.append(.call(call))
                    } else {
                        visible.append(contentsOf: Self.open + body + Self.close)
                    }
                    body.removeAll()
                    prefix.removeAll()
                    state = .visible
                }
            }
        }
        if final {
            if state == .call { visible.append(contentsOf: Self.open + body) }
            if state != .hidden { visible.append(contentsOf: prefix) }
            state = .visible; body.removeAll(); prefix.removeAll()
        }
        flush(final)
        return events
    }

    private func declared(_ name: String) -> Bool {
        ToolCall.valid(name) && (tools.isEmpty || tools.contains { $0.name == name })
    }

    private func parseBody(_ text: String) -> ToolCall? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let decoder = JSONDecoder()
        if trimmed.hasPrefix("{") {
            guard let fields = RawJSON.members(Array(trimmed.utf8)[...]),
                  fields.allSatisfy({ SchemaJSONValue.strict(String(decoding: $0.value, as: UTF8.self)) != nil }),
                  let nameField = fields.last(where: { $0.key == "name" })?.value,
                  let name = try? decoder.decode(String.self, from: Data(nameField)), declared(name),
                  let argumentField = fields.last(where: { $0.key == "arguments" })?.value,
                  let call = ToolCall.parse(id: UUID().uuidString, name: name,
                                            arguments: String(decoding: argumentField, as: UTF8.self)),
                  call.arguments.keys.allSatisfy(ToolCall.valid) else { return nil }
            return call
        }
        var rest = trimmed[...]
        func take(_ marker: String) -> Bool {
            guard rest.hasPrefix(marker) else { return false }
            rest = rest.dropFirst(marker.count)
            return true
        }
        func through(_ marker: String) -> String? {
            guard let range = rest.range(of: marker) else { return nil }
            let value = String(rest[..<range.lowerBound])
            rest = rest[range.upperBound...]
            return value
        }
        guard take("<function="), let name = through(">\n"), declared(name) else { return nil }
        let schema = tools.first { $0.name == name }?.parameters["properties"]
        var arguments = [String: JSONValue]()
        var spelled = [String: String]()
        var order = [String]()
        while take("<parameter=") {
            guard let key = through(">\n"), ToolCall.valid(key), arguments[key] == nil,
                  let raw = through("\n</parameter>\n") else { return nil }
            var type: JSONValue?
            if case .object(let fields) = schema, case .object(let field) = fields[key] { type = field["type"] }
            let kinds: [JSONValue] = type.flatMap { if case .array(let kinds) = $0 { kinds } else { nil } } ?? []
            if kinds.contains(.string("null")) && raw == "null" { arguments[key] = .null }
            else if type == "string" || kinds.contains(.string("string")) { arguments[key] = .string(raw) }
            else if let value = JSONValue.exact(raw) {
                arguments[key] = value
                if case .string = value {} else { spelled[key] = raw }
            } else if type == nil { arguments[key] = .string(raw) }
            else { return nil }
            order.append(key)
        }
        guard rest == "</function>" else { return nil }
        let call = ToolCall(name: name, arguments: arguments, argumentOrder: order, raw: spelled)
        return (try? call.argumentsJSON()).flatMap(SchemaJSONValue.strict) == nil ? nil : call
    }
}
