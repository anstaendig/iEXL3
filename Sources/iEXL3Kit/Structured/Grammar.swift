import Foundation

struct Grammar {
    private enum Phase { case value, firstKey, key, colon, firstItem, after }
    private struct Frame {
        var rules: [Int]
        var object: Bool
        var depth: Int
        var keys = Set<String>()
        var count = 0
        var members = [String: SchemaJSONValue]()
        var elements = [SchemaJSONValue]()
        var key = ""
    }
    private enum NumberState {
        case sign, zero, whole, dot, fraction, exponent, exponentSign, power
        var terminal: Bool { self == .zero || self == .whole || self == .fraction || self == .power }
    }
    private enum Mode {
        case structure, string, escape, hex(Int, UInt32), slash, u
        case literal([UInt8], SchemaJSONValue), number(NumberState)
    }
    private let schema: JSONSchema
    private var stack = [Frame]()
    private var phase = Phase.value
    private var mode = Mode.structure
    private var rules: [Int]
    private var buffer = [UInt8]()
    private var remaining = 0
    private var continuation: ClosedRange<UInt8> = 128...191
    private var surrogate: UInt32 = 0
    private var names: [[UInt8]]?
    private var window = 0..<0
    private var integerOnly = false
    private var gapSpaces = 0
    private var gapBreak = false
    var boundedWhitespace = false
    private(set) var result: SchemaJSONValue?

    private let keepsValues: Bool

    init(_ schema: JSONSchema, keepsValues: Bool = false) {
        self.schema = schema
        self.keepsValues = keepsValues
        rules = schema.branches[0].filter { schema.fits($0, room: JSONSchema.maxDepth) }
    }

    var complete: Bool {
        if result != nil { return true }
        guard stack.isEmpty, case .number(let state) = mode, state.terminal else { return false }
        var copy = self
        return copy.consume(32)
    }

    var outsideString: Bool {
        switch mode {
        case .structure, .number, .literal: return true
        default: return false
        }
    }

    var literalSuffixes: [ArraySlice<UInt8>]? {
        guard case .string = mode, let names else { return nil }
        return names[window].map { $0.dropFirst(buffer.count) }
    }

    var unrestrictedBody: Bool {
        if case .string = mode { return remaining == 0 && names == nil }
        return false
    }

    var simpleString: Bool {
        guard unrestrictedBody, phase == .value else { return false }
        return !rules.contains { schema.nodes[$0].values != nil }
    }

    var repeatableDigits: Bool {
        guard case .number(.whole) = mode, integerOnly else { return false }
        return !rules.contains { schema.nodes[$0].values != nil }
    }

    var numberRoom: Int { JSONSchema.numberLength - buffer.count }

    private func permits(_ id: Int, _ kind: String) -> Bool {
        schema.permits(id, kind, room: JSONSchema.maxDepth - stack.count)
    }

    private func slot(_ frame: Frame, _ id: Int) -> Int? {
        let n = schema.nodes[id]
        let member = frame.object ? n.property(frame.key) ?? n.additional
            : frame.count < n.maximum ? n.element(frame.count) : -1
        return member == -1 ? nil : schema.owners[member ?? schema.anything]
    }

    private func open(_ frame: Frame) -> Bool {
        frame.rules.contains { slot(frame, $0).map { schema.reachable($0, room: JSONSchema.maxDepth - frame.depth) } ?? false }
    }

    private mutating func choose(_ choices: [String]) {
        names = Array(Set(choices.map { Array($0.utf8) })).sorted { $0.lexicographicallyPrecedes($1) }
        window = names!.indices
    }

    private func keys(_ frame: Frame) -> [String]? {
        var options = Set<String>()
        for id in frame.rules {
            let n = schema.nodes[id]
            let room = JSONSchema.maxDepth - frame.depth
            guard let additional = n.additional, !schema.reachable(additional, room: room) else { return nil }
            for (key, member) in n.properties where !frame.keys.contains(key) && schema.reachable(member, room: room) {
                options.insert(key)
            }
        }
        return Array(options)
    }

    private mutating func finish(_ value: SchemaJSONValue) -> Bool {
        var memo = JSONSchema.Matches()
        rules = rules.filter { schema.matches(value, $0, memo: &memo) }
        return settle(value)
    }

    private mutating func settle(_ value: SchemaJSONValue) -> Bool {
        guard !rules.isEmpty else { return false }
        mode = .structure
        buffer = []
        names = nil
        guard var frame = stack.popLast() else { result = value; return true }
        let survivors = Set(rules)
        var verdicts = [Int: Bool]()
        frame.rules = frame.rules.filter { id in
            guard let owner = slot(frame, id) else { return false }
            if let known = verdicts[owner] { return known }
            let verdict = schema.branches[owner].contains(where: survivors.contains)
            verdicts[owner] = verdict
            return verdict
        }
        guard !frame.rules.isEmpty else { return false }
        if frame.object {
            frame.keys.insert(frame.key)
            if keepsValues { frame.members[frame.key] = value }
        } else {
            frame.count += 1
            if keepsValues { frame.elements.append(value) }
        }
        stack.append(frame)
        phase = .after
        return true
    }

    private mutating func close(_ byte: UInt8) -> Bool {
        guard let frame = stack.popLast(), byte == (frame.object ? 125 : 93) else { return false }
        rules = frame.rules.filter { id in
            let n = schema.nodes[id]
            return frame.object ? n.required.allSatisfy(frame.keys.contains) : frame.count >= n.minimum
        }
        guard keepsValues else { return settle(.null) }
        return settle(frame.object ? .object(frame.members) : .array(frame.elements))
    }

    private mutating func start(_ b: UInt8) -> Bool {
        guard [123, 91, 34, 116, 102, 110, 45].contains(b) || (48...57).contains(b) else { return false }
        if let frame = stack.last {
            var owners = Set<Int>(), seen = Set<Int>(), expanded = [Int]()
            for rule in frame.rules {
                guard let owner = slot(frame, rule), owners.insert(owner).inserted else { continue }
                for id in schema.branches[owner] where schema.fits(id, room: JSONSchema.maxDepth - frame.depth)
                    && seen.insert(id).inserted { expanded.append(id) }
            }
            rules = expanded
        }
        phase = .value
        switch b {
        case 123, 91:
            let kind = b == 123 ? "object" : "array"
            let viable = rules.filter { permits($0, kind) }
            guard !viable.isEmpty, stack.count < JSONSchema.maxDepth else { return false }
            stack.append(Frame(rules: viable, object: b == 123, depth: stack.count + 1))
            phase = b == 123 ? .firstKey : .firstItem
        case 34:
            let viable = rules.filter { permits($0, "string") }
            guard !viable.isEmpty else { return false }
            rules = viable
            var choices = [String]()
            names = nil
            mode = .string
            for id in viable {
                guard let options = schema.nodes[id].values else { return true }
                for case .string(let s) in options { choices.append(s) }
            }
            guard !choices.isEmpty else { return false }
            choose(choices)
        case 116, 102, 110:
            let value: SchemaJSONValue = b == 110 ? .null : .bool(b == 116)
            guard rules.contains(where: { schema.matches(value, $0) }) else { return false }
            mode = .literal(Array((b == 110 ? "ull" : b == 116 ? "rue" : "alse").utf8.reversed()), value)
        case 45, 48...57:
            let numeric = rules.filter { permits($0, "number") || permits($0, "integer") }
            guard !numeric.isEmpty else { return false }
            rules = numeric
            let decimal = rules.contains { permits($0, "number") }
            let spelled = rules.contains { id in
                schema.nodes[id].numerals.contains { $0.contains { $0 == 46 || $0 == 69 || $0 == 101 } }
            }
            integerOnly = !decimal && !spelled
            mode = .number(b == 45 ? .sign : b == 48 ? .zero : .whole)
            buffer = [b]
            return possibleNumber()
        default: return false
        }
        return true
    }

    private func possibleNumber() -> Bool {
        guard case .number(let state) = mode, numberRoom >= (state.terminal ? 0 : 1) else { return false }
        let integral = !buffer.contains { $0 == 46 || $0 == 69 || $0 == 101 }
        return rules.contains { id in
            guard schema.nodes[id].values != nil else { return integral || permits(id, "number") }
            return schema.nodes[id].numerals.contains { $0.starts(with: buffer) }
        }
    }

    private mutating func number(_ state: NumberState, _ b: UInt8) -> Bool {
        switch (state, b) {
        case (.sign, 48): mode = .number(.zero)
        case (.sign, 49...57), (.whole, 48...57): mode = .number(.whole)
        case (.zero, 46), (.whole, 46):
            guard !integerOnly else { return false }
            mode = .number(.dot)
        case (.dot, 48...57), (.fraction, 48...57): mode = .number(.fraction)
        case (.exponent, 43), (.exponent, 45): mode = .number(.exponentSign)
        case (.exponent, 48...57), (.exponentSign, 48...57), (.power, 48...57): mode = .number(.power)
        default:
            guard state.terminal else { return false }
            if (b == 69 || b == 101) && state != .power && !integerOnly {
                mode = .number(.exponent)
            } else {
                guard [9, 10, 13, 32, 44, 93, 125].contains(b) else { return false }
                return finish(.number(String(decoding: buffer, as: UTF8.self))) && consume(b)
            }
        }
        buffer.append(b)
        return possibleNumber()
    }

    private mutating func append(_ b: UInt8) -> Bool {
        buffer.append(b)
        guard let names else { return true }
        let at = buffer.count - 1
        func below(_ name: [UInt8], _ inclusive: Bool) -> Bool {
            name.count <= at || (inclusive ? name[at] <= b : name[at] < b)
        }
        func boundary(_ inclusive: Bool) -> Int {
            var low = window.lowerBound, high = window.upperBound
            while low < high {
                let middle = (low + high) / 2
                if below(names[middle], inclusive) { low = middle + 1 } else { high = middle }
            }
            return low
        }
        window = boundary(false)..<boundary(true)
        return !window.isEmpty
    }

    private func possibleEscape(_ prefix: UInt32, digits: Int) -> Bool {
        let shift = (4-digits)*4
        let first = prefix << shift
        let last = first + (1 << shift) - 1
        if surrogate != 0 {
            guard first <= 0xdfff && last >= 0xdc00 else { return false }
        } else if first >= 0xdc00 && last <= 0xdfff { return false }
        guard let names else { return true }
        if digits == 0 && surrogate == 0 { return names[window].contains { $0.count > buffer.count } }
        return names[window].contains { name in
            var bytes = name.dropFirst(buffer.count).makeIterator()
            var decoder = UTF8()
            guard case .scalarValue(let scalar) = decoder.decode(&bytes) else { return false }
            let value = scalar.value
            let high = value < 0x10000 ? value : 0xd800 + (value - 0x10000) >> 10
            if surrogate != 0 { return value >= 0x10000 && high == surrogate && (0xdc00 + value & 0x3ff) >> shift == prefix }
            return high >> shift == prefix
        }
    }

    private mutating func string(_ b: UInt8) -> Bool {
        if remaining > 0 {
            guard continuation.contains(b) else { return false }
            remaining -= 1
            continuation = 128...191
            return append(b)
        }
        switch b {
        case 34:
            let s = String(decoding: buffer, as: UTF8.self)
            if phase == .value { return finish(.string(s)) }
            guard schema.declaredSpelling(s), var frame = stack.popLast(), !frame.keys.contains(s) else { return false }
            frame.key = s
            frame.rules = frame.rules.filter { slot(frame, $0).map { schema.reachable($0, room: JSONSchema.maxDepth - frame.depth) } ?? false }
            guard !frame.rules.isEmpty else { return false }
            stack.append(frame)
            names = nil
            buffer = []
            mode = .structure
            phase = .colon
            return true
        case 92: mode = .escape; return possibleEscape(0, digits: 0)
        case 32...127: break
        case 194...223: remaining = 1
        case 224...239:
            remaining = 2
            if b == 224 { continuation = 160...191 }
            if b == 237 { continuation = 128...159 }
        case 240...244:
            remaining = 3
            if b == 240 { continuation = 144...191 }
            if b == 244 { continuation = 128...143 }
        default: return false
        }
        return append(b)
    }

    private mutating func whitespace(_ b: UInt8) -> Bool {
        guard boundedWhitespace else { return true }
        switch b {
        case 10:
            guard !gapBreak, gapSpaces == 0 else { return false }
            gapBreak = true
            return true
        case 13: return false
        default:
            gapSpaces += 1
            return gapSpaces <= 20
        }
    }

    mutating func consume(_ b: UInt8) -> Bool {
        switch mode {
        case .structure: break
        case .number(let state): return number(state, b)
        case .literal(var rest, let value):
            guard rest.popLast() == b else { return false }
            if rest.isEmpty { return finish(value) }
            mode = .literal(rest, value)
            return true
        case .string: return string(b)
        case .escape:
            mode = .string
            switch b {
            case 34, 47, 92: return append(b)
            case 98: return append(8)
            case 102: return append(12)
            case 110: return append(10)
            case 114: return append(13)
            case 116: return append(9)
            case 117: mode = .hex(0, 0); return true
            default: return false
            }
        case .slash: mode = .u; return b == 92
        case .u: mode = .hex(0, 0); return b == 117
        case .hex(let count, let prefix):
            let digit: UInt8
            switch b {
            case 48...57: digit = b-48
            case 65...70: digit = b-55
            case 97...102: digit = b-87
            default: return false
            }
            var value = prefix*16 + UInt32(digit)
            guard possibleEscape(value, digits: count+1) else { return false }
            if count < 3 { mode = .hex(count+1, value); return true }
            if surrogate != 0 {
                guard (0xdc00...0xdfff).contains(value) else { return false }
                value = 0x10000 + (surrogate-0xd800)*1024 + (value-0xdc00)
                surrogate = 0
            } else if (0xd800...0xdbff).contains(value) {
                surrogate = value
                mode = .slash
                return true
            }
            guard let scalar = Unicode.Scalar(value) else { return false }
            mode = .string
            return scalar.utf8.allSatisfy { append($0) }
        }
        if stack.isEmpty && result == nil && rules.isEmpty { return false }
        if b == 32 || b == 9 || b == 10 || b == 13 { return whitespace(b) }
        gapSpaces = 0
        gapBreak = false
        guard result == nil else { return false }
        switch phase {
        case .firstKey, .key:
            if phase == .firstKey && b == 125 { return close(b) }
            guard b == 34 else { return false }
            names = nil
            if let keys = keys(stack.last!) { choose(keys) }
            mode = .string
            return names?.isEmpty != true
        case .colon: phase = .value; return b == 58
        case .firstItem:
            if b == 93 { return close(b) }
            return start(b)
        case .value: return start(b)
        case .after:
            guard b == 44 else { return close(b) }
            let frame = stack.last!
            phase = frame.object ? .key : .value
            return frame.object ? keys(frame)?.isEmpty != true : open(frame)
        }
    }
}
