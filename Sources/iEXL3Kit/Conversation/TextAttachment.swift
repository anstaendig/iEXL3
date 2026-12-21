import Foundation
import Darwin

public struct TextAttachment: Identifiable, Sendable {
    public static let byteLimit = 750_000
    public let id = UUID()
    public let name: String
    public let text: String
    public let byteCount: Int

    public init(name: String, data: Data) throws {
        guard data.count <= Self.byteLimit else {
            throw IEXL3Failure("Choose a text file up to 750 KB or paste a shorter excerpt.")
        }
        let decoded: String?
        if data.starts(with: [0xff, 0xfe]) || data.starts(with: [0xfe, 0xff]) {
            decoded = data.count.isMultiple(of: 2)
                ? String(data: data.dropFirst(2), encoding: data.first == 0xff ? .utf16LittleEndian : .utf16BigEndian)
                : nil
        } else {
            decoded = String(data: data.dropFirst(data.starts(with: [0xef, 0xbb, 0xbf]) ? 3 : 0), encoding: .utf8)
        }
        guard let decoded, !decoded.utf8.contains(0) else {
            throw IEXL3Failure("Choose a plain text, Markdown, code or data file in UTF-8 or UTF-16.")
        }
        guard decoded.contains(where: { !$0.isWhitespace }) else { throw IEXL3Failure("This file is empty.") }
        let leaf = (name as NSString).lastPathComponent
        let clean = String(leaf.unicodeScalars.filter {
            !CharacterSet.controlCharacters.contains($0) && !CharacterSet.newlines.contains($0)
        }).trimmingCharacters(in: .whitespaces)
        self.name = clean.isEmpty ? "Document" : clean
        text = decoded
        byteCount = data.count
    }

    public func prompt(for question: String) -> String {
        question + "\n\nFile — " + name + "\n" + text
    }

    public static func read(from url: URL) throws -> Self {
        guard url.isFileURL else { throw IEXL3Failure("Choose a file in Files.") }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        var result: Result<Self, Error>?
        var error: NSError?
        NSFileCoordinator().coordinate(readingItemAt: url, options: [], error: &error) { file in
            result = Result {
                let fd = open(file.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
                guard fd >= 0 else { throw IEXL3Failure("IEXL3 couldn’t open this file.") }
                let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
                defer { try? handle.close() }
                var info = stat()
                guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
                    throw IEXL3Failure("Select one regular text file.")
                }
                guard info.st_size <= byteLimit else {
                    throw IEXL3Failure("Choose a text file up to 750 KB or paste a shorter excerpt.")
                }
                var data = Data()
                while data.count <= byteLimit {
                    try Task.checkCancellation()
                    guard let part = try handle.read(upToCount: byteLimit + 1 - data.count), !part.isEmpty else { break }
                    data.append(part)
                }
                return try Self(name: url.lastPathComponent, data: data)
            }
        }
        if let error { throw error }
        guard let result else { throw IEXL3Failure("IEXL3 couldn’t read this file.") }
        return try result.get()
    }
}
