public enum CodeStyle {
    public enum Tone: Sendable { case plain, keyword, type, literal, number, comment }
    public struct Span: Sendable {
        public let text: Substring
        public let tone: Tone
    }

    private enum Family {
        case swift, c, js, python, shell, sql, json

        init?(_ name: String) {
            switch name.prefix(32).lowercased().split(whereSeparator: \.isWhitespace).first {
            case "swift": self = .swift
            case "c", "cpp", "c++", "metal", "objc", "objective-c", "java", "kotlin", "rust", "rs", "go", "csharp", "cs": self = .c
            case "ts", "tsx", "js", "jsx", "javascript", "typescript": self = .js
            case "python", "py": self = .python
            case "sh", "shell", "bash", "zsh": self = .shell
            case "sql": self = .sql
            case "json": self = .json
            default: return nil
            }
        }

        var slashComments: Bool { self == .swift || self == .c || self == .js }
    }

    private static let common: Set<Substring> = Set("""
    as async await break case catch class const continue default do else enum export extension false
    final fn for from func function guard if import in init interface is let match mut namespace new
    nil null override private protocol public return self static struct super switch this throw throws
    true try type typeof undefined using var void where while yield
    """.split(whereSeparator: \.isWhitespace))
    private static let python: Set<Substring> = Set("""
    and as assert async await break class continue def del elif else except False finally for from
    global if import in is lambda None nonlocal not or pass raise return True try while with yield
    """.split(whereSeparator: \.isWhitespace))
    private static let sql: Set<String> = Set("""
    all alter and as asc by case create delete desc distinct drop else end exists false from group
    having in inner insert into is join left like limit not null offset on or order outer right select
    set table then true union update values when where with
    """.split(whereSeparator: \.isWhitespace).map(String.init))
    private static let shell: Set<Substring> = ["case","do","done","elif","else","esac","export","fi",
                                               "for","function","if","in","local","return","then","while"]

    private static func startsWord(_ index: String.Index, in source: String) -> Bool {
        guard index > source.startIndex else { return true }
        let previous = source[source.index(before: index)]
        return previous.isWhitespace || ";&|()<>".contains(previous)
    }

    public static func spans(_ source: String, language: String) -> [Span] {
        let plain = [Span(text: source[...], tone: .plain)]
        guard source.utf8.count <= 32_768, let family = Family(language) else { return plain }
        var tail = source[...], start = source.startIndex, result = [Span]()
        while let first = tail.first {
            let begin = tail.startIndex
            let tone: Tone
            if (family.slashComments && tail.hasPrefix("//")) || (family == .python && first == "#")
                || (family == .shell && first == "#" && startsWord(begin, in: source)) || (family == .sql && tail.hasPrefix("--")) {
                while let c = tail.first, !c.isNewline { tail.removeFirst() }
                tone = .comment
            } else if (family.slashComments || family == .sql) && tail.hasPrefix("/*") {
                tail.removeFirst(2)
                while !tail.isEmpty && !tail.hasPrefix("*/") { tail.removeFirst() }
                if !tail.isEmpty { tail.removeFirst(2) }
                tone = .comment
            } else if first == "\"" || (first == "'" && family != .swift) || (first == "`" && family == .js) {
                tail.removeFirst()
                while let c = tail.popFirst() {
                    if c == first { break }
                    if c == "\\" && !tail.isEmpty { tail.removeFirst() }
                }
                tone = .literal
            } else if first.isNumber {
                tail.removeFirst()
                while let c = tail.first, c.isNumber || c == "_" || c == "." { tail.removeFirst() }
                tone = .number
            } else if first.isLetter || first == "_" {
                tail.removeFirst()
                while let c = tail.first, c.isLetter || c == "_" || c.isNumber { tail.removeFirst() }
                let word = source[begin..<tail.startIndex]
                if tail.hasPrefix("://"), ["http", "https", "ftp", "file", "ws", "wss"].contains(word.lowercased()) {
                    tail.removeFirst(3)
                    while let c = tail.first, !c.isWhitespace, !"'\"`<>();,".contains(c) { tail.removeFirst() }
                    tone = .literal
                } else {
                    switch family {
                    case .python: tone = python.contains(word) ? .keyword : .plain
                    case .shell: tone = shell.contains(word) ? .keyword : .plain
                    case .sql: tone = sql.contains(word.lowercased()) ? .keyword : .plain
                    case .json: tone = ["true", "false", "null"].contains(word) ? .keyword : .plain
                    default: tone = common.contains(word) ? .keyword : first.isUppercase ? .type : .plain
                    }
                }
            } else {
                tail.removeFirst()
                continue
            }
            if tone != .plain {
                if start < begin { result.append(Span(text: source[start..<begin], tone: .plain)) }
                start = tail.startIndex
                result.append(Span(text: source[begin..<start], tone: tone))
                if result.count > 2048 { return plain }
            }
        }
        if start < source.endIndex { result.append(Span(text: source[start...], tone: .plain)) }
        return result.isEmpty ? plain : result
    }
}
