import Foundation

enum RawJSON {
    static func value(in document: [UInt8], at path: [String]) -> ArraySlice<UInt8>? {
        var current = document[...]
        for key in path {
            guard let next = members(current)?.last(where: { $0.key == key })?.value else { return nil }
            current = next
        }
        var scanner = Scanner(bytes: current)
        scanner.space()
        let start = scanner.index
        guard scanner.skipValue() else { return nil }
        return current[start..<scanner.index]
    }

    static func members(_ object: ArraySlice<UInt8>) -> [(key: String, value: ArraySlice<UInt8>)]? {
        var scanner = Scanner(bytes: object)
        scanner.space()
        guard scanner.take(123) else { return nil }
        var result = [(key: String, value: ArraySlice<UInt8>)]()
        scanner.space()
        if !scanner.take(125) {
            repeat {
                scanner.space()
                let keyStart = scanner.index
                guard scanner.peek == 34, scanner.skipValue(),
                      let key = try? JSONDecoder().decode(String.self, from: Data(object[keyStart..<scanner.index])) else { return nil }
                scanner.space()
                guard scanner.take(58) else { return nil }
                scanner.space()
                let valueStart = scanner.index
                guard scanner.skipValue() else { return nil }
                result.append((key, object[valueStart..<scanner.index]))
                scanner.space()
            } while scanner.take(44)
            guard scanner.take(125) else { return nil }
        }
        scanner.space()
        return scanner.index == object.endIndex ? result : nil
    }

    private struct Scanner {
        let bytes: ArraySlice<UInt8>
        var index: Int

        init(bytes: ArraySlice<UInt8>) {
            self.bytes = bytes
            index = bytes.startIndex
        }

        var peek: UInt8 { index < bytes.endIndex ? bytes[index] : 0 }

        mutating func space() {
            while [9, 10, 13, 32].contains(peek) { index += 1 }
        }

        mutating func take(_ byte: UInt8) -> Bool {
            guard peek == byte else { return false }
            index += 1
            return true
        }

        mutating func skipString() -> Bool {
            index += 1
            while index < bytes.endIndex, bytes[index] != 34 { index += bytes[index] == 92 ? 2 : 1 }
            guard index < bytes.endIndex else { return false }
            index += 1
            return true
        }

        mutating func skipValue() -> Bool {
            switch peek {
            case 34: return skipString()
            case 123, 91:
                var depth = 0
                repeat {
                    switch peek {
                    case 0: return false
                    case 34: guard skipString() else { return false }; continue
                    case 123, 91: depth += 1
                    case 125, 93: depth -= 1
                    default: break
                    }
                    index += 1
                } while depth > 0
                return true
            default:
                let start = index
                while index < bytes.endIndex, !Array(",}] \t\r\n".utf8).contains(bytes[index]) { index += 1 }
                return index > start
            }
        }
    }
}
