import CryptoKit
import Foundation

public struct Quality: Codable, Sendable {
    public let referenceHash: String
    public let mean: Double
    public let median: Double
    public let p95: Double
    public let perPosition: [Double]

    public static func compareBF16(candidate: URL, reference: URL, predictions: [UInt32]) throws -> Quality {
        let trace = try Trace.standard()
        guard predictions.count == trace.tokens.count,
              fileSize(candidate) == Int64(trace.tokens.count * Comparison.vocabulary * 2) else {
            throw IEXL3Failure("Incomplete BF16 candidate.")
        }
        let comparison = try Comparison(reference: reference, trace: trace)
        let file = try FileHandle(forReadingFrom: candidate)
        defer { try? file.close() }
        for token in predictions {
            try Task.checkCancellation()
            try autoreleasepool {
                let row = try Comparison.readRow(file)
                let values = row.withUnsafeBytes { bytes in
                    (0..<Comparison.vocabulary).map { i in
                        let value = bytes.loadUnaligned(fromByteOffset: 2 * i, as: UInt16.self)
                        return Float(bitPattern: UInt32(UInt16(littleEndian: value)) << 16)
                    }
                }
                guard let peak = values.max(), values.firstIndex(of: peak) == Int(token) else {
                    throw IEXL3Failure("The candidate logits do not match the recorded predictions.")
                }
                try comparison.append(values)
            }
        }
        return try comparison.finish()
    }
}

final class Comparison {
    static let vocabulary = 248_320
    private let expected: Trace
    private let input: FileHandle
    private var hash = SHA256()
    private var divergences = [Double]()

    init(reference: URL, trace: Trace) throws {
        guard fileSize(reference) == Int64(trace.tokens.count * Self.vocabulary * 2) else {
            throw IEXL3Failure("Choose the 198,656,000-byte BF16 reference for IEXL3’s 400-token test.")
        }
        expected = trace
        input = try FileHandle(forReadingFrom: reference)
    }

    deinit { try? input.close() }

    static func divergence(_ row: Data, _ scores: [Float]) throws -> (Double, UInt32) {
        guard !scores.isEmpty, row.count == 2 * scores.count else {
            throw IEXL3Failure("Incomplete logit row.")
        }
        return try row.withUnsafeBytes { bytes in
            func reference(_ i: Int) -> Double {
                let b = bytes.loadUnaligned(fromByteOffset: 2 * i, as: UInt16.self)
                return Double(Float(bitPattern: UInt32(UInt16(littleEndian: b)) << 16))
            }
            var mp = -Double.infinity, mq = -Double.infinity
            var best = 0
            for i in scores.indices {
                let x = reference(i), y = Double(scores[i])
                guard x.isFinite, y.isFinite else { throw IEXL3Failure("Nonfinite logit in quality test.") }
                if x > mp { best = i; mp = x }
                mq = max(mq, y)
            }
            var p = 0.0, q = 0.0, weighted = 0.0
            for i in scores.indices {
                let x = reference(i) - mp, y = Double(scores[i]) - mq
                let weight = exp(x)
                p += weight
                q += exp(y)
                weighted += weight * (x - y)
            }
            return (max(0, log(q / p) + weighted / p), UInt32(best))
        }
    }

    static func readRow(_ input: FileHandle) throws -> Data {
        let count = vocabulary * 2
        var row = Data()
        row.reserveCapacity(count)
        while row.count < count {
            guard let part = try input.read(upToCount: count - row.count), !part.isEmpty else {
                throw IEXL3Failure("Truncated BF16 reference.")
            }
            row.append(part)
        }
        return row
    }

    func append(_ scores: [Float]) throws {
        guard scores.count == Self.vocabulary, divergences.count < expected.tokens.count else {
            throw IEXL3Failure("Unexpected number of benchmark scores.")
        }
        try autoreleasepool {
            let row = try Self.readRow(input)
            hash.update(data: row)
            let (kl, top) = try Self.divergence(row, scores)
            guard top == expected.teacher[divergences.count] else { throw IEXL3Failure("The reference does not match this test.") }
            divergences.append(kl)
        }
    }

    func finish() throws -> Quality {
        let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard divergences.count == expected.tokens.count, digest == expected.referenceHash else {
            throw IEXL3Failure("The BF16 reference failed verification. No score was recorded.")
        }
        let sorted = divergences.sorted()
        func quantile(_ q: Double) -> Double {
            let at = q * Double(sorted.count - 1), lo = Int(at)
            return sorted[lo] + (sorted[min(lo + 1, sorted.count - 1)] - sorted[lo]) * (at - Double(lo))
        }
        return Quality(referenceHash: digest, mean: sorted.reduce(0, +) / Double(sorted.count),
                       median: quantile(0.5), p95: quantile(0.95), perPosition: divergences)
    }
}
