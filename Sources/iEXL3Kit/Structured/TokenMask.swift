import Foundation
import iEXL3Core

private extension Array where Element == UInt64 {
    mutating func allow(_ id: Int) { self[id >> 6] |= 1 << (id & 63) }
}

final class VocabularyIndex: Sendable {
    static let count = 248_320
    let pieces: [Data]
    let body: [UInt64]
    let ordinary: [[Int]]
    let structural: [[Int]]
    let outside: [[Int]]
    let ranks: [Data: UInt32]
    let digitRun: Int
    let longest: Int

    init(_ pieces: [Data], ranks: [Data: UInt32]? = nil) {
        self.ranks = ranks ?? Dictionary(uniqueKeysWithValues: pieces.enumerated().map { ($1, UInt32($0)) })
        let alphabet = Set(" []{}:,0123456789-+.eEtrufalsn".utf8)
        self.pieces = pieces
        var body = [UInt64](repeating: 0, count: (max(Self.count, pieces.count) + 63) / 64)
        var ordinary = [[Int]](repeating: [], count: 256)
        var structural = ordinary
        var outside = ordinary
        for (id, piece) in pieces.enumerated() {
            guard let first = piece.first else { continue }
            if piece.allSatisfy({ $0 >= 32 && $0 != 34 && $0 != 92 }),
               String(data: piece, encoding: .utf8) != nil {
                body.allow(id)
                ordinary[Int(first)].append(id)
                if piece.allSatisfy({ alphabet.contains($0) }) { outside[Int(first)].append(id) }
            } else {
                structural[Int(first)].append(id)
            }
        }
        self.body = body
        self.ordinary = ordinary
        self.structural = structural
        self.outside = outside
        digitRun = pieces.map { $0.prefix { (48...57).contains($0) }.count }.max() ?? 0
        longest = pieces.map(\.count).max() ?? 0
    }

    func mask(_ grammar: Grammar, words count: Int) -> [UInt64] {
        let fast = grammar.unrestrictedBody
        var words = fast ? body : [UInt64](repeating: 0, count: count)
        if fast, count > words.count { words += [UInt64](repeating: 0, count: count - words.count) }
        if words.count > count { words.removeLast(words.count - count) }
        let plain = grammar.outsideString ? outside : ordinary
        let suffixes = grammar.literalSuffixes
        if let suffixes {
            for suffix in suffixes {
                var prefix = Data()
                for b in suffix.prefix(longest) {
                    if b < 32 || b == 34 || b == 92 { break }
                    prefix.append(b)
                    if let id = ranks[prefix] { words.allow(Int(id)) }
                }
            }
        }
        let skipPlain = fast || suffixes != nil
        for byte in 0..<256 {
            if structural[byte].isEmpty && (skipPlain || plain[byte].isEmpty) { continue }
            var prefix = grammar
            guard prefix.consume(UInt8(byte)) else { continue }
            func probe(_ ids: [Int]) {
                for id in ids {
                    var copy = prefix
                    if pieces[id].dropFirst().allSatisfy({ copy.consume($0) }) { words.allow(id) }
                }
            }
            if !skipPlain { probe(plain[byte]) }
            probe(structural[byte])
        }
        if grammar.complete {
            words.allow(Int(Tokenizer.end))
            words.allow(Int(Tokenizer.endMessage))
        }
        return words
    }
}

final class TokenMask {
    let index: VocabularyIndex
    let vocab: Int
    let vocabWords: Int
    private(set) var grammar: Grammar
    private(set) var reasoning: Bool
    private var cached: [UInt64]?
    private var failed = false

    init(_ schema: JSONSchema, index: VocabularyIndex, reasoning: Bool, continuing: Grammar? = nil,
         vocab: Int = 248_320) {
        grammar = continuing ?? Grammar(schema)
        grammar.boundedWhitespace = true
        self.index = index
        self.reasoning = reasoning
        self.vocab = vocab
        vocabWords = (vocab + 63) / 64
    }

    func words() -> [UInt64] {
        if let cached { return cached }
        var result: [UInt64]
        if reasoning {
            result = [UInt64](repeating: 0, count: vocabWords)
            for i in index.pieces.indices { result.allow(i) }
            result.allow(Int(Tokenizer.think))
            result.allow(Int(Tokenizer.endThink))
        } else {
            result = index.mask(grammar, words: vocabWords)
        }
        cached = result
        return result
    }

    func accept(_ token: UInt32) {
        if reasoning {
            if token == Tokenizer.endThink { reasoning = false; cached = nil }
            return
        }
        if token == Tokenizer.end || token == Tokenizer.endMessage { return }
        let id = Int(token)
        let reusable = grammar.simpleString && index.body[id >> 6] & (1 << (id & 63)) != 0
        let digits = grammar.repeatableDigits && index.pieces[id].allSatisfy { (48...57).contains($0) }
            && grammar.numberRoom >= index.pieces[id].count + index.digitRun
        if !reusable && !digits { cached = nil }
        if !index.pieces[id].allSatisfy({ grammar.consume($0) }) { failed = true }
    }

    func withConstraint<T>(_ body: (UnsafePointer<IEXL3Constraint>) -> T) -> T {
        var hook = IEXL3Constraint(user: Unmanaged.passUnretained(self).toOpaque(), mask: { user, bits, count in
            guard let user, let bits else { return 1 }
            let mask = Unmanaged<TokenMask>.fromOpaque(user).takeUnretainedValue()
            guard !mask.failed, count == mask.vocab else { return 1 }
            mask.words().withUnsafeBufferPointer { bits.update(from: $0.baseAddress!, count: $0.count) }
            return 0
        }, accept: { user, token in
            Unmanaged<TokenMask>.fromOpaque(user!).takeUnretainedValue().accept(token)
        })
        return withExtendedLifetime(self) { body(&hook) }
    }
}
