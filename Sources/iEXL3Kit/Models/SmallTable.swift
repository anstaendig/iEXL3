import Foundation
import CryptoKit
import iEXL3Core

package enum SmallTable {
    static let source = Model.Part(name: "ngram_embedding.safetensors", size: 20_800_491_544,
        sha256: "6250caaf5ddfde094eabcffbf0ae712029b85b2d9a01a951d0ba9c5e9427ee13")
    package static let packed = Model.Part(name: "ngram.ng4", size: 10_560_240_928,
        sha256: "79a19a641b3c7df1c70455f03334f09e93484a38fde7e18f19d10c4830967d23")
    private static let layout = "81c4d73354c38d935d06cc4f30fb568d57c6afde7a28f95174a5b0d96755aa08"

    package static func checkSourceLayout(_ header: Data) throws {
        let digest = SHA256.hash(data: header.prefix(Int(sourceHeader - meta))).map { String(format: "%02x", $0) }.joined()
        guard header.count >= Int(sourceHeader - meta), digest == layout else { throw IEXL3Failure("Unexpected layout for the n-gram table.") }
    }
    static let magic = Data("RILLNG41".utf8)
    static let meta: Int64 = 4_376
    static let header = Int64(magic.count) + meta
    static let sourceHeader: Int64 = 21_248 + meta
    static let sourceStride: Int64 = 130
    static let stride: Int64 = 66

    static func completeBytes(_ output: Int64) -> Int64 {
        guard output >= header else { return 0 }
        return output - (output - header) % stride
    }

    static func sourceOffset(_ output: Int64) -> Int64 {
        guard output >= header else { return 0 }
        return sourceHeader + ((output - header) / stride) * sourceStride
    }

    static func slice(at output: Int64, maxBytes: Int64) -> (offset: Int64, length: Int64, produced: Int64) {
        let start = sourceOffset(output)
        let prefix: Int64 = start == 0 ? sourceHeader : 0
        let capacity = min(source.size - start, max(prefix + sourceStride, maxBytes))
        let rows = max(0, capacity-prefix) / sourceStride
        return (start, prefix + rows * sourceStride, (start == 0 ? header : 0) + rows * stride)
    }

    static func packRows(_ data: Data) throws -> Data {
        guard !data.isEmpty, data.count % Int(sourceStride) == 0 else {
            throw IEXL3Failure("An n-gram row is incomplete.")
        }
        let count = data.count / Int(sourceStride) * Int(stride)
        var result = Data(count: count)
        let status = data.withUnsafeBytes { src in
            result.withUnsafeMutableBytes { dst in
                iexl3_pack_ng4(src.bindMemory(to: UInt8.self).baseAddress, src.count,
                              dst.bindMemory(to: UInt8.self).baseAddress, dst.count)
            }
        }
        guard status == 0 else { throw IEXL3Failure("Could not pack the n-gram table.") }
        return result
    }

    package static func pack(_ input: URL, to output: URL, progress: (Int64) -> Void) throws {
        let size = try input.resourceValues(forKeys: [.fileSizeKey]).fileSize
        guard size.map(Int64.init) == source.size else { throw IEXL3Failure("Unexpected n-gram table size.") }
        let descriptor = open(output.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard descriptor >= 0 else { throw IEXL3Failure("Cannot create output n-gram table.") }
        let out = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        var hash = SHA256()
        do {
            try append(input, fileOffset: 0, length: source.size, includesHeader: true,
                       to: out, hash: &hash, progress: progress)
            try out.close()
            let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
            guard digest == packed.sha256 else { throw IEXL3Failure("The packed n-gram table does not match.") }
        } catch {
            try? out.close()
            try? FileManager.default.removeItem(at: output)
            throw error
        }
    }

    static func append(_ url: URL, fileOffset: Int64, length: Int64, includesHeader: Bool,
                       to out: FileHandle, hash: inout SHA256, progress: (Int64) -> Void) throws {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        try file.seek(toOffset: UInt64(fileOffset))
        var bytes = length
        var written: Int64 = 0
        func read(_ count: Int) throws -> Data {
            var result = Data()
            while result.count < count {
                guard let chunk = try file.read(upToCount: count - result.count), !chunk.isEmpty else {
                    throw IEXL3Failure("The n-gram table ended unexpectedly.")
                }
                result.append(chunk)
            }
            return result
        }
        func emit(_ data: Data) throws {
            try out.write(contentsOf: data)
            hash.update(data: data)
            written += Int64(data.count)
            progress(written)
        }
        if includesHeader {
            let input = try read(Int(sourceHeader))
            try checkSourceLayout(input)
            try emit(magic + input.suffix(Int(meta)))
            bytes -= sourceHeader
        }
        guard bytes >= 0, bytes % sourceStride == 0 else { throw IEXL3Failure("Incomplete n-gram range.") }
        while bytes > 0 {
            try Task.checkCancellation()
            let n = min(bytes, 32_768 * sourceStride)
            try autoreleasepool {
                try emit(packRows(read(Int(n))))
            }
            bytes -= n
        }
    }
}

extension Model {
    public var usesSmallTable: Bool { files.contains(SmallTable.packed) }

    public func withSmallTable(_ enabled: Bool) -> Model {
        let from = enabled ? SmallTable.source : SmallTable.packed
        let to = enabled ? SmallTable.packed : SmallTable.source
        return Model(id: id, repository: repository, revision: revision,
                     files: files.map { $0 == from ? to : $0 }, predictor: predictor)
    }
}
