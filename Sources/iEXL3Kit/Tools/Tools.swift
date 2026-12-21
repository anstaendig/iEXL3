import Foundation

public enum JSONValue: Equatable, Sendable {
    case null
    case bool(Bool)
    case integer(Int64)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])
}

extension JSONValue: Codable {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Int64.self) { self = .integer(v) }
        else if let v = try? c.decode(Double.self) { self = .number(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([JSONValue].self) { self = .array(v) }
        else if let v = try? c.decode([String: JSONValue].self) { self = .object(v) }
        else { throw DecodingError.dataCorruptedError(in: c, debugDescription: "Value is not a valid JSON value.") }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case .bool(let v): try c.encode(v)
        case .integer(let v): try c.encode(v)
        case .number(let v): try c.encode(v)
        case .string(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .object(let v): try c.encode(v)
        }
    }
}

extension JSONValue: ExpressibleByStringLiteral {
    public init(stringLiteral value: String) { self = .string(value) }
}

extension JSONValue: ExpressibleByIntegerLiteral {
    public init(integerLiteral value: Int64) { self = .integer(value) }
}

extension JSONValue: ExpressibleByBooleanLiteral {
    public init(booleanLiteral value: Bool) { self = .bool(value) }
}

extension JSONValue: ExpressibleByArrayLiteral {
    public init(arrayLiteral elements: JSONValue...) { self = .array(elements) }
}

extension JSONValue: ExpressibleByDictionaryLiteral {
    public init(dictionaryLiteral elements: (String, JSONValue)...) {
        var object = [String: JSONValue](minimumCapacity: elements.count)
        for (key, value) in elements { object[key] = value }
        self = .object(object)
    }
}

public struct ToolDefinition: Codable, Equatable, Sendable {
    public let name: String
    public let description: String
    public let parameters: [String: JSONValue]

    public init(name: String, description: String, parameters: [String: JSONValue]) {
        self.name = name
        self.description = description
        self.parameters = parameters
    }

    func signature() throws -> String {
        guard ToolCall.valid(name) else { throw IEXL3Failure("Invalid tool name.") }
        let function = try "{\"name\": " + JSONValue.string(name).wireJSON()
            + ", \"description\": " + JSONValue.string(description).wireJSON()
            + ", \"parameters\": " + JSONValue.object(parameters).wireJSON() + "}"
        return "{\"type\": \"function\", \"function\": " + function + "}"
    }
}

public struct ToolResult: Codable, Equatable, Sendable {
    public let toolCallID: String
    public let content: String

    public init(toolCallID: String, content: String) {
        self.toolCallID = toolCallID
        self.content = content
    }
}

public struct ToolCall: Identifiable, Codable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let arguments: [String: JSONValue]
    public let argumentOrder: [String]
    let rawArguments: [String: String]?

    public init(id: String = UUID().uuidString, name: String, arguments: [String: JSONValue],
                argumentOrder: [String]? = nil) {
        self.init(id: id, name: name, arguments: arguments, argumentOrder: argumentOrder, raw: nil)
    }

    init(id: String = UUID().uuidString, name: String, arguments: [String: JSONValue],
         argumentOrder: [String]? = nil, raw: [String: String]?) {
        self.id = id
        self.name = name
        self.arguments = arguments
        self.argumentOrder = argumentOrder ?? arguments.keys.sorted()
        let lossy = raw?.filter { key, spelled in
            guard let wire = try? arguments[key]?.wireJSON(), let exact = SchemaJSONValue.strict(spelled) else { return false }
            return exact != SchemaJSONValue.strict(wire)
        }
        rawArguments = lossy?.isEmpty == false ? lossy : nil
    }

    package static func parse(id: String, name: String, arguments text: String) -> ToolCall? {
        guard SchemaJSONValue.strict(text) != nil, let members = RawJSON.members(Array(text.utf8)[...]) else { return nil }
        var arguments = [String: JSONValue](), raw = [String: String]()
        for (key, slice) in members {
            let spelled = String(decoding: slice, as: UTF8.self)
            guard arguments[key] == nil, let value = JSONValue.exact(spelled) else { return nil }
            arguments[key] = value
            if case .string = value {} else { raw[key] = spelled }
        }
        return ToolCall(id: id, name: name, arguments: arguments, argumentOrder: members.map(\.key), raw: raw)
    }

    package func argumentsJSON() throws -> String {
        let listed = argumentOrder.count == arguments.count && Set(argumentOrder) == Set(arguments.keys)
        let fields = try (listed ? argumentOrder : arguments.keys.sorted()).map { key in
            try JSONValue.string(key).wireJSON() + ":" + (rawArguments?[key] ?? arguments[key]!.wireJSON())
        }
        return "{" + fields.joined(separator: ",") + "}"
    }

    package static func valid(_ name: String) -> Bool {
        !name.isEmpty && !name.contains(where: { $0.isWhitespace || "<>".contains($0) })
    }

    func body() throws -> String {
        guard Self.valid(name), argumentOrder.count == arguments.count,
              Set(argumentOrder) == Set(arguments.keys), argumentOrder.allSatisfy(Self.valid) else {
            throw IEXL3Failure("Invalid tool name or parameter list.")
        }
        var body = "\n<function=\(name)>\n"
        for key in argumentOrder {
            guard let value = arguments[key] else { continue }
            let raw: String
            if case .string(let text) = value { raw = text }
            else { raw = try rawArguments?[key] ?? value.wireJSON() }
            body += "<parameter=\(key)>\n\(raw)\n</parameter>\n"
        }
        return body + "</function>\n"
    }

    static func ordered(_ results: [ToolResult], for calls: [ToolCall]) throws -> [ToolResult] {
        let ids = calls.map(\.id)
        guard !ids.isEmpty, Set(ids).count == ids.count, results.count == calls.count,
              Set(results.map(\.toolCallID)) == Set(ids) else {
            throw IEXL3Failure("Supply exactly one result for each outstanding call.")
        }
        let byID = Dictionary(uniqueKeysWithValues: results.map { ($0.toolCallID, $0) })
        return ids.compactMap { byID[$0] }
    }
}

public struct ToolRound: Codable, Equatable, Sendable {
    public let text: String
    public let calls: [ToolCall]
    public let results: [ToolResult]

    public init(text: String, calls: [ToolCall], results: [ToolResult]) {
        self.text = text
        self.calls = calls
        self.results = results
    }
}

extension JSONValue {
    static func exact(_ text: String) -> JSONValue? {
        let text = text.trimmingCharacters(in: CharacterSet(charactersIn: " \t\r\n"))
        guard let parsed = SchemaJSONValue.strict(text) else { return nil }
        if case .number = parsed {
            return Int64(text).map(JSONValue.integer) ?? Double(text).flatMap { $0.isFinite ? .number($0) : nil }
        }
        return try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    func wireJSON() throws -> String {
        switch self {
        case .array(let array):
            return "[" + (try array.map { try $0.wireJSON() }.joined(separator: ", ")) + "]"
        case .object(let map):
            let fields = try map.sorted { $0.key < $1.key }.map { key, value in
                try JSONValue.string(key).wireJSON() + ": " + value.wireJSON()
            }
            return "{" + fields.joined(separator: ", ") + "}"
        case .number(let value):
            guard value.isFinite else { throw IEXL3Failure("Invalid JSON number.") }
            return String(value)
        default:
            let encoder = JSONEncoder()
            encoder.outputFormatting = .withoutEscapingSlashes
            return String(decoding: try encoder.encode(self), as: UTF8.self)
        }
    }
}
