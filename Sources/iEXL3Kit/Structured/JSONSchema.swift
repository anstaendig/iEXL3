import Foundation

internal indirect enum SchemaJSONValue: Equatable, Sendable {
    case object([String: SchemaJSONValue])
    case array([SchemaJSONValue])
    case string(String)
    case number(String)
    case bool(Bool)
    case null

    static func == (lhs: Self, rhs: Self) -> Bool {
        switch (lhs, rhs) {
        case (.object(let a), .object(let b)):
            a.count == b.count && a.allSatisfy { key, value in
                b.index(forKey: key).map { b[$0].key.utf8.elementsEqual(key.utf8) && b[$0].value == value } ?? false
            }
        case (.array(let a), .array(let b)): a == b
        case (.string(let a), .string(let b)): a.utf8.elementsEqual(b.utf8)
        case (.number(let a), .number(let b)): a == b || DecimalNumber(a).map { $0 == DecimalNumber(b) } ?? false
        case (.bool(let a), .bool(let b)): a == b
        case (.null, .null): true
        default: false
        }
    }
}

internal struct DecimalNumber: Equatable {
    let negative: Bool
    let digits: [UInt8]
    let exponent: Int

    init?(_ text: String) {
        let bytes = Array(text.utf8)
        func run(from start: Int) -> Int {
            var end = start
            while end < bytes.count, (48...57).contains(bytes[end]) { end += 1 }
            return end
        }
        let negative = bytes.first == 45
        let start = negative ? 1 : 0
        let point = run(from: start)
        guard point > start else { return nil }
        var end = point
        var fraction = ArraySlice<UInt8>()
        if end < bytes.count, bytes[end] == 46 {
            end = run(from: point + 1)
            fraction = bytes[(point + 1)..<end]
        }
        var digits = Array((bytes[start..<point] + fraction).drop { $0 == 48 })
        var power = 0
        if end < bytes.count, bytes[end] == 101 || bytes[end] == 69 {
            let signed = end + 1 < bytes.count && (bytes[end + 1] == 43 || bytes[end + 1] == 45)
            let first = end + (signed ? 2 : 1)
            guard run(from: first) == bytes.count, first < bytes.count else { return nil }
            if !digits.isEmpty {
                guard let value = Int(String(decoding: bytes[(end + 1)...], as: UTF8.self)),
                      value.magnitude < 1 << 40 else { return nil }
                power = value
            }
            end = bytes.count
        }
        guard end == bytes.count else { return nil }
        var exponent = power - fraction.count
        while digits.last == 48 { digits.removeLast(); exponent += 1 }
        self.negative = negative && !digits.isEmpty
        self.digits = digits
        self.exponent = digits.isEmpty ? 0 : exponent
    }

    var integral: Bool { exponent >= 0 }

    var natural: Int? {
        guard !negative, integral, digits.count + exponent <= 18 else { return nil }
        return digits.isEmpty ? 0 : Int(String(decoding: digits, as: UTF8.self) + String(repeating: "0", count: exponent))
    }
}

internal struct SchemaNode: Sendable {
    var types: Set<String>?
    var properties: [String: Int] = [:]
    var required: Set<String> = []
    var additional: Int?
    var items: Int?
    var prefix: [Int] = []
    var minimum: Int = 0
    var maximum: Int = .max
    var alternatives: [Int]?
    var reference: Int?
    var values: Set<SchemaJSONValue>?
    var numerals = [[UInt8]]()
    var allowed: Bool = true

    var transparent: Bool { reference != nil || alternatives != nil }
    func element(_ index: Int) -> Int? { index < prefix.count ? prefix[index] : items }
    func property(_ name: String) -> Int? {
        guard let index = properties.index(forKey: name), properties.keys[index].utf8.elementsEqual(name.utf8) else { return nil }
        return properties.values[index]
    }
}

public enum ResponseFormat: Sendable, Codable, Equatable {
    case jsonObject
    case jsonSchema(JSONSchema)

    var schema: JSONSchema {
        switch self {
        case .jsonObject: return Self.object
        case .jsonSchema(let schema): return schema
        }
    }
    private static let object = try! JSONSchema(#"{"type":"object"}"#)
}

public struct JSONSchema: Sendable, Codable, Equatable {
    public let source: String
    let nodes: [SchemaNode]
    let branches: [[Int]]
    let heights: [[String: Int]]
    let floors: [Int]
    let owners: [Int]
    let names: [String: [UInt8]]
    let anything: Int
    static let maxDepth = 128
    static let numberLength = 256
    static let containers: Set<String> = ["object", "array"]
    static let unrestricted = JSONSchema()

    private init() {
        source = "{}"
        nodes = [SchemaNode()]
        branches = [[0]]
        heights = [["object": 1, "array": 1, "string": 0, "number": 0, "integer": 0, "boolean": 0, "null": 0]]
        floors = [0]
        owners = [0]
        names = [:]
        anything = 0
    }

    public init(_ source: String) throws {
        guard source.utf8.count <= 1_048_576, let root = SchemaJSONValue.strict(source) else {
            throw IEXL3Failure("Invalid JSON schema document, or one nested deeper than 128 levels.")
        }
        var compiler = Compiler(root: root)
        try compiler.compile()
        let (branches, owners) = try compiler.leaves()
        let (heights, floors) = compiler.inhabit(branches, owners)
        nodes = compiler.nodes
        self.branches = branches
        self.heights = heights
        self.floors = floors
        self.owners = owners
        names = compiler.names
        anything = compiler.anything
        self.source = source
        guard reachable(0, room: Self.maxDepth) else {
            throw IEXL3Failure("This JSON schema accepts no value.")
        }
    }

    package static func embedded(in document: Data, at path: [String]) throws -> JSONSchema? {
        guard let slice = RawJSON.value(in: [UInt8](document), at: path) else { return nil }
        return try JSONSchema(String(decoding: slice, as: UTF8.self))
    }

    public static func == (lhs: Self, rhs: Self) -> Bool { lhs.source.utf8.elementsEqual(rhs.source.utf8) }
    public init(from decoder: Decoder) throws {
        try self.init(decoder.singleValueContainer().decode(String.self))
    }
    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(source)
    }


    func permits(_ id: Int, _ kind: String, room: Int) -> Bool {
        heights[id][kind].map { $0 <= room } ?? false
    }

    func fits(_ id: Int, room: Int) -> Bool {
        heights[id].values.contains { $0 <= room }
    }

    func reachable(_ member: Int?, room: Int) -> Bool {
        floors[member ?? anything] <= room
    }

    func declaredSpelling(_ name: String) -> Bool {
        names[name].map { $0.elementsEqual(name.utf8) } ?? true
    }

    struct MatchKey: Hashable { let id: Int; let value: SchemaJSONValue }
    typealias Matches = [MatchKey: Bool]

    func matches(_ value: SchemaJSONValue, _ id: Int) -> Bool {
        var memo = Matches()
        return matches(value, id, memo: &memo)
    }

    func matches(_ value: SchemaJSONValue, _ id: Int, memo: inout Matches) -> Bool {
        let owner = owners[id]
        let key = MatchKey(id: owner, value: value)
        if let known = memo[key] { return known }
        let result = branches[owner].contains { leaf in
            leaf == owner ? evaluate(value, leaf, memo: &memo) : matches(value, leaf, memo: &memo)
        }
        memo[key] = result
        return result
    }

    private func evaluate(_ value: SchemaJSONValue, _ id: Int, memo: inout Matches) -> Bool {
        let n = nodes[id]
        guard n.accepts(value.kind), n.values?.contains(value) ?? true else { return false }
        switch value {
        case .object(let dict):
            guard dict.keys.allSatisfy(declaredSpelling),
                  n.required.allSatisfy({ name in dict.keys.contains { $0.utf8.elementsEqual(name.utf8) } }) else { return false }
            for (name, item) in dict {
                guard let schema = n.property(name) ?? n.additional else { continue }
                guard matches(item, schema, memo: &memo) else { return false }
            }
            return true
        case .array(let array):
            guard array.count >= n.minimum && array.count <= n.maximum else { return false }
            for (i, item) in array.enumerated() {
                guard let schema = n.element(i) else { continue }
                guard matches(item, schema, memo: &memo) else { return false }
            }
            return true
        default: return true
        }
    }
}

extension SchemaNode {
    func accepts(_ kind: String) -> Bool {
        allowed && (types == nil || types!.contains(kind) || (kind == "integer" && types!.contains("number")))
    }

    var kinds: Set<String> {
        guard allowed else { return [] }
        var kinds: Set<String> = ["object", "array", "string", "number", "integer", "boolean", "null"]
        if let types { kinds.formIntersection(types.contains("number") ? types.union(["integer"]) : types) }
        if let values { kinds.formIntersection(values.map(\.kind)) }
        if minimum > maximum { kinds.remove("array") }
        return kinds
    }
}

extension SchemaJSONValue: Hashable {
    func hash(into hasher: inout Hasher) {
        switch self {
        case .object(let fields): hasher.combine(0); hasher.combine(fields)
        case .array(let items): hasher.combine(1); hasher.combine(items)
        case .string(let text): hasher.combine(2); hasher.combine(text)
        case .number(let raw):
            hasher.combine(3)
            if let number = DecimalNumber(raw) {
                hasher.combine(number.negative); hasher.combine(number.digits); hasher.combine(number.exponent)
            } else { hasher.combine(raw) }
        case .bool(let flag): hasher.combine(4); hasher.combine(flag)
        case .null: hasher.combine(5)
        }
    }
}

extension SchemaJSONValue {
    static func strict(_ text: String) -> SchemaJSONValue? {
        var parser = Grammar(JSONSchema.unrestricted, keepsValues: true)
        guard text.utf8.allSatisfy({ parser.consume($0) }), parser.consume(32) else { return nil }
        return parser.result
    }

    var kind: String {
        switch self {
        case .object: "object"
        case .array: "array"
        case .string: "string"
        case .number(let s):
            if !s.contains(where: { ".eE".contains($0) }) { "integer" }
            else if DecimalNumber(s)?.integral ?? !(s.contains("e-") || s.contains("E-")) { "integer" }
            else { "number" }
        case .bool: "boolean"
        case .null: "null"
        }
    }
}

private struct Compiler {
    let root: SchemaJSONValue
    var nodes = [SchemaNode]()
    var paths = [[UInt8]: Int]()
    var pending = [(id: Int, pointer: String)]()
    var names = [String: [UInt8]]()
    var anything = 0
    let invalid = IEXL3Failure("Invalid or unsupported JSON Schema keyword value or local reference.")
    static let annotations: Set<String> = ["title", "description", "default", "examples", "$comment", "$schema",
                                           "deprecated", "readOnly", "writeOnly", "$defs", "definitions"]

    mutating func compile() throws {
        _ = try add(root, path: "#")
        while let (id, pointer) = pending.popLast() {
            nodes[id].reference = try resolve(pointer)
        }
        anything = nodes.count
        nodes.append(SchemaNode())
    }

    private func unescaped(_ part: ArraySlice<UInt8>) throws -> String {
        var bytes = [UInt8](), tilde = false
        for b in part {
            if tilde {
                guard b == 48 || b == 49 else { throw invalid }
                bytes.append(b == 48 ? 126 : 47)
                tilde = false
            } else if b == 126 { tilde = true } else { bytes.append(b) }
        }
        guard !tilde else { throw invalid }
        return String(decoding: bytes, as: UTF8.self)
    }

    private mutating func resolve(_ pointer: String) throws -> Int {
        if let id = paths[Array(pointer.utf8)] { return id }
        var item = root
        for part in Array(pointer.utf8).split(separator: 47, omittingEmptySubsequences: false).dropFirst() {
            let key = try unescaped(part)
            switch item {
            case .object(let obj):
                guard let at = obj.index(forKey: key), obj[at].key.utf8.elementsEqual(key.utf8) else { throw invalid }
                item = obj[at].value
            case .array(let list):
                guard let i = Int(key), String(i) == key, list.indices.contains(i) else { throw invalid }
                item = list[i]
            default: throw invalid
            }
        }
        return try add(item, path: pointer)
    }

    private mutating func add(_ value: SchemaJSONValue, path: String? = nil, depth: Int = 0) throws -> Int {
        if let path, let id = paths[Array(path.utf8)] { return id }
        guard depth < Self.maxNesting else { throw IEXL3Failure("This JSON schema nests deeper than 128 levels.") }
        guard nodes.count < 8191 else { throw IEXL3Failure("This JSON schema has more than 8191 subschemas.") }
        let id = nodes.count
        nodes.append(SchemaNode())
        if let path { paths[Array(path.utf8)] = id }
        if case .bool(let allowed) = value { nodes[id].allowed = allowed; return id }
        guard case .object(let fields) = value else { throw invalid }
        let constraints = Set(fields.keys).subtracting(Self.annotations)
        if constraints.contains("$ref") || constraints.contains("anyOf"), constraints.count > 1 {
            throw IEXL3Failure("‘$ref’ and ‘anyOf’ must be the only constraint in their schema object.")
        }
        func child(_ value: SchemaJSONValue) throws -> Int {
            try add(value, depth: depth + 1)
        }
        func strings(_ value: SchemaJSONValue) throws -> Set<String> {
            guard case .array(let list) = value else { throw invalid }
            let names = try list.map { item -> String in
                guard case .string(let s) = item else { throw invalid }
                return s
            }
            guard Set(names).count == names.count else { throw invalid }
            return Set(names)
        }
        func scalars(_ list: [SchemaJSONValue]) throws -> [SchemaJSONValue] {
            for value in list {
                switch value {
                case .object, .array:
                    throw IEXL3Failure("‘enum’ and ‘const’ values must be strings, numbers, booleans or null.")
                case .number(let raw):
                    guard raw.utf8.count <= JSONSchema.numberLength, DecimalNumber(raw) != nil else {
                        throw IEXL3Failure("Unsupported number in ‘enum’ or ‘const’.")
                    }
                default: break
                }
            }
            return list
        }
        var n = SchemaNode()
        var spellings = [SchemaJSONValue]()
        for (key, v) in fields.sorted(by: { $0.key < $1.key }) {
            switch key {
            case "type":
                if case .string(let s) = v { n.types = [s] } else { n.types = try strings(v) }
                guard let types = n.types, !types.isEmpty,
                      types.isSubset(of: ["object","array","string","number","integer","boolean","null"]) else { throw invalid }
            case "properties":
                guard case .object(let dict) = v else { throw invalid }
                for (name, schema) in dict.sorted(by: { $0.key < $1.key }) {
                    try register(name)
                    n.properties[name] = try child(schema)
                }
            case "$defs", "definitions":
                guard case .object = v else { throw invalid }
            case "required":
                n.required = try strings(v)
                for name in n.required { try register(name) }
            case "additionalProperties": n.additional = try child(v)
            case "items": n.items = try child(v)
            case "prefixItems", "anyOf":
                guard case .array(let list) = v, !list.isEmpty else { throw invalid }
                let ids = try list.map { try child($0) }
                if key == "prefixItems" { n.prefix = ids } else { n.alternatives = ids }
            case "minItems", "maxItems":
                guard case .number(let raw) = v, let count = DecimalNumber(raw)?.natural else { throw invalid }
                if key == "minItems" { n.minimum = count } else { n.maximum = count }
            case "enum":
                guard case .array(let list) = v, !list.isEmpty else { throw invalid }
                let listed = try scalars(list)
                spellings += listed
                n.values = n.values.map { $0.intersection(listed) } ?? Set(listed)
            case "const":
                let constant = try scalars([v])
                spellings += constant
                n.values = n.values.map { $0.intersection(constant) } ?? Set(constant)
            case "$ref":
                guard case .string(let ref) = v, ref.utf8.first == 35, let pointer = ref.removingPercentEncoding,
                      pointer == "#" || pointer.utf8.starts(with: "#/".utf8) else { throw invalid }
                n.reference = id
                pending.append((id, pointer))
            case "oneOf": throw IEXL3Failure("Unsupported JSON Schema keyword ‘oneOf’; use ‘anyOf’.")
            case _ where Self.annotations.contains(key): break
            default: throw IEXL3Failure("Unsupported JSON Schema keyword ‘\(key)’.")
            }
        }
        n.values = n.values?.filter { n.accepts($0.kind) }
        var numerals = Set<[UInt8]>()
        for case .number(let raw) in spellings where n.values?.contains(.number(raw)) == true { numerals.insert(Array(raw.utf8)) }
        n.numerals = Array(numerals)
        nodes[id] = n
        return id
    }

    static let maxNesting = 128

    mutating func register(_ name: String) throws {
        let bytes = Array(name.utf8)
        if let seen = names[name], seen != bytes {
            throw IEXL3Failure("Property names that differ only in Unicode normalization are unsupported.")
        }
        names[name] = bytes
    }

    static let maxLeaves = 1 << 16

    func leaves() throws -> (leaves: [[Int]], owners: [Int]) {
        var done = [[Int]?](repeating: nil, count: nodes.count)
        var owners = Array(nodes.indices)
        var open = Set<Int>()
        var total = 0
        for start in nodes.indices where done[start] == nil {
            var stack = [(id: start, expanded: false)]
            while let (id, expanded) = stack.popLast() {
                guard done[id] == nil else { continue }
                let node = nodes[id]
                guard node.transparent else { done[id] = node.allowed ? [id] : []; continue }
                let options = node.reference.map { [$0] } ?? node.alternatives ?? []
                let targets = Set(options.map { owners[$0] })
                if expanded, targets.count == 1 {
                    done[id] = done[options[0]]
                    owners[id] = owners[options[0]]
                    open.remove(id)
                } else if expanded {
                    var seen = Set<Int>(), result = [Int]()
                    for target in targets.sorted() {
                        for leaf in done[target]! where seen.insert(leaf).inserted { result.append(leaf) }
                    }
                    total += result.count
                    guard total <= Self.maxLeaves else { throw IEXL3Failure("This JSON schema is too complex.") }
                    done[id] = result
                    open.remove(id)
                } else {
                    guard open.insert(id).inserted else {
                        throw IEXL3Failure("This JSON schema has a ‘$ref’ or ‘anyOf’ cycle that never reaches a type.")
                    }
                    stack.append((id, true))
                    stack += options.filter { done[$0] == nil }.map { ($0, false) }
                }
            }
        }
        return (done.map { $0! }, owners)
    }

    func inhabit(_ branches: [[Int]], _ owners: [Int]) -> (heights: [[String: Int]], floors: [Int]) {
        var heights = nodes.map { node -> [String: Int] in
            guard !node.transparent else { return [:] }
            return Dictionary(uniqueKeysWithValues: node.kinds.subtracting(JSONSchema.containers).map { ($0, 0) })
        }
        var floors = [Int?](repeating: nil, count: nodes.count)
        func lowest(_ member: Int?) -> Int? {
            let owner = owners[member ?? anything]
            if let known = floors[owner] { return known == .max ? nil : known }
            let floor = branches[owner].compactMap { heights[$0].values.min() }.min() ?? .max
            floors[owner] = floor
            return floor == .max ? nil : floor
        }
        for _ in 0...JSONSchema.maxDepth {
            floors = [Int?](repeating: nil, count: nodes.count)
            var changed = false
            for (id, node) in nodes.enumerated() where !node.transparent {
                let kinds = node.kinds
                var needs = [String: [Int?]]()
                if kinds.contains("object") {
                    needs["object"] = node.required.map { node.property($0) ?? node.additional }
                }
                if kinds.contains("array") {
                    needs["array"] = (0..<min(node.minimum, node.prefix.count + 1)).map { node.element($0) }
                }
                for (kind, members) in needs {
                    var height = 1
                    for member in members {
                        guard let below = lowest(member) else { height = .max; break }
                        height = max(height, below + 1)
                    }
                    guard height <= JSONSchema.maxDepth, height < heights[id][kind] ?? .max else { continue }
                    heights[id][kind] = height
                    changed = true
                }
            }
            if !changed { break }
        }
        floors = [Int?](repeating: nil, count: nodes.count)
        return (heights, nodes.indices.map { lowest($0) ?? .max })
    }
}
