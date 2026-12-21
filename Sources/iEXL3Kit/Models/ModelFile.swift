import CryptoKit
import Darwin
import Foundation

public enum ModelFile {
    static let blockSize = 4 << 20

    public static func sha256(at source: URL, size: Int64,
                              progress: (Int64) -> Void = { _ in }) throws -> String {
        var hash = SHA256()
        try transfer(source, offset: 0, count: size, to: nil, hash: &hash, wholeFile: true, progress: progress)
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func transfer(_ source: URL, offset: Int64, count: Int64,
                         to destination: FileHandle?, hash: inout SHA256, wholeFile: Bool = false,
                         progress: (Int64) -> Void) throws {
        try Task.checkCancellation()
        guard source.isFileURL, offset >= 0, count >= 0 else { throw IEXL3Failure("Invalid model file range.") }
        let fd = open(source.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { throw IEXL3Failure("Cannot open \(source.lastPathComponent).") }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
              offset <= info.st_size, count <= info.st_size - offset,
              !wholeFile || (offset == 0 && count == info.st_size) else {
            throw IEXL3Failure("Unexpected size or type for \(source.lastPathComponent).")
        }
        guard count > 0 else { return }
        if count >= 32 << 20 { _ = fcntl(fd, F_NOCACHE, 1) }
        let capacity = min(blockSize, Int(count))
        let block = UnsafeMutableRawPointer.allocate(byteCount: capacity, alignment: 16_384)
        defer { block.deallocate() }
        var done: Int64 = 0
        while done < count {
            try Task.checkCancellation()
            let n = pread(fd, block, min(capacity, Int(count - done)), offset + done)
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else { throw IEXL3Failure("Could not read all of \(source.lastPathComponent).") }
            if let destination {
                var sent = 0
                while sent < n {
                    let wrote = Darwin.write(destination.fileDescriptor, block.advanced(by: sent), n - sent)
                    if wrote < 0 && errno == EINTR { continue }
                    guard wrote > 0 else {
                        if errno == ENOSPC { throw IEXL3Failure("Storage is full. Free some space, then resume.") }
                        throw IEXL3Failure("Could not save \(source.lastPathComponent).")
                    }
                    sent += wrote
                }
            }
            hash.update(bufferPointer: UnsafeRawBufferPointer(start: block, count: n))
            done += Int64(n)
            progress(done)
        }
        if wholeFile {
            var end = stat()
            guard fstat(fd, &end) == 0, end.st_size == count else {
                throw IEXL3Failure("The model file changed while checking it.")
            }
        }
    }
}
