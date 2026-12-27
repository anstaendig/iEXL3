import Foundation
import CryptoKit
import Darwin

public struct Model: Identifiable, Hashable, Sendable {
    public struct Part: Hashable, Sendable, Decodable {
        public let name: String
        public let size: Int64
        public let sha256: String
    }
    public let id: String
    public let repository: String
    public let revision: String
    public let files: [Part]
    public let predictor: Part?
    init(id: String, repository: String, revision: String, files: [Part], predictor: Part? = nil) {
        self.id = id
        self.repository = repository
        self.revision = revision
        self.files = files
        self.predictor = predictor
    }
    public var bytes: Int64 { files.reduce(0) { $0 + $1.size } }
    public var card: URL { URL(string: "https://huggingface.co/\(repository)/tree/\(revision)")! }
    public var folderName: String { "Qwen4-\(id)-\(revision.prefix(10))" }
    public var isImportOnly: Bool { id == "K2" }

    func source(for part: Part) throws -> URL {
        if isImportOnly {
            guard let base = try Self.catalog().first(where: { $0.id == "2.65" }),
                  part == predictor, part == base.predictor else {
                throw IEXL3Failure("Select the converted model folder in Files.")
            }
            return try base.source(for: part)
        }
        return URL(string: "https://huggingface.co/\(repository)/resolve/\(revision)/\(part.name)")!
    }

    private struct Entry: Decodable {
        let id, repository, revision: String
        let trunkRevision: String?
        let files: [Part]
        let predictor: Part
    }

    public static func catalog(includingImports: Bool = false) throws -> [Model] {
        func entries(_ name: String) throws -> [Entry] {
            guard let url = Bundle.module.url(forResource: name, withExtension: "json") else {
                throw IEXL3Failure("The bundled model catalog is missing.")
            }
            return try JSONDecoder().decode([Entry].self, from: Data(contentsOf: url))
        }
        var items = try entries("Models")
        if includingImports {
            let imports = try entries("Imports")
            guard let base = items.first(where: { $0.id == "2.65" }),
                  imports.count == 1, let k2 = imports.first, k2.id == "K2",
                  k2.repository == "kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4",
                  k2.trunkRevision == base.revision, k2.predictor == base.predictor else {
                throw IEXL3Failure("Invalid local model catalog.")
            }
            items.append(k2)
        }
        guard !items.isEmpty, Set(items.map(\.id)).count == items.count else {
            throw IEXL3Failure("Invalid model catalog.")
        }
        return try items.map { entry in
            let count = entry.files.count - 3
            var names: Set<String> = ["config.json", "tiktoken.model", "ngram_embedding.safetensors"]
            guard (1...8).contains(count) else { throw IEXL3Failure("Unexpected shard count.") }
            for i in 1...count { names.insert(String(format: "model-%05d-of-%05d.safetensors", i, count)) }
            let imported = includingImports && entry.id == "K2"
            let released = entry.repository == "turboderp/Qwen4-35B-A3B-exl3"
                && entry.id.range(of: #"^\d\.\d\d$"#, options: .regularExpression) != nil
            let predictor = imported ? "mtp2.safetensors" : "mtp\(entry.id.prefix(1)).safetensors"
            guard imported || released,
                  entry.revision.range(of: #"^[0-9a-f]{40}$"#, options: .regularExpression) != nil,
                  names == Set(entry.files.map(\.name)), entry.files.contains(SmallTable.source),
                  entry.predictor.name == predictor,
                  entry.predictor.size < 1_000_000_000,
                  (entry.files + [entry.predictor]).allSatisfy({ (1...30_000_000_000).contains($0.size) &&
                      $0.sha256.range(of: #"^[0-9a-f]{64}$"#, options: .regularExpression) != nil }) else {
                throw IEXL3Failure("Invalid model manifest.")
            }
            return Model(id: entry.id, repository: entry.repository, revision: entry.revision,
                         files: entry.files, predictor: entry.predictor)
        }
    }

    public func hasPredictor(in folder: URL) -> Bool {
        guard let predictor else { return false }
        return fileSize(folder.appendingPathComponent(predictor.name)) == predictor.size
    }

    public static func identify(folder: URL) throws -> Model {
        for model in try catalog(includingImports: true).flatMap({ [$0, $0.withSmallTable(true)] }) {
            if model.files.allSatisfy({ fileSize(folder.appendingPathComponent($0.name)) == $0.size }) {
                return model
            }
        }
        throw IEXL3Failure("Select the folder containing the EXL3 model shards, n-gram table, config.json and tiktoken.model.")
    }
}

public struct LocalModel: Sendable, Equatable {
    public let folder: URL
    public let model: Model
    public let hasPredictor: Bool

    public static func forFirstOpen(named name: String, transfers: [String: LocalModel],
                                    states: [String: ModelState]) -> LocalModel? {
        guard !name.isEmpty, transfers.count == 1, let (id, copy) = transfers.first,
              copy.model.id == id, states[id] != nil,
              !states.values.contains(where: { $0.removable }),
              copy.folder.lastPathComponent == name else { return nil }
        let expected = copy.model.folderName + (copy.model.usesSmallTable ? "-NG4" : "")
            + (copy.hasPredictor ? "-MTP" : "")
        return name == expected ? copy : nil
    }

    public func installedBytes(storageSaver: Bool, includePrediction: Bool) -> Int64 {
        let target = storageSaver ? model.withSmallTable(true) : model
        let sidecar = includePrediction && hasPredictor ? (model.predictor?.size ?? 0) : 0
        return target.bytes + sidecar
    }
}

public struct Installation: Sendable, Equatable {
    public enum Phase: Sendable { case downloading, copying, verifying, packing }
    public let phase: Phase
    public let file: String
    public let completed: Int64
    public let total: Int64
    public var fraction: Double { Double(completed)/Double(max(total, 1)) }
}

public struct ModelState: Sendable {
    public let directory: URL?
    public let partialBytes: Int64
    public let reusableBytes: Int64
    public let damaged: Bool
    public var preparedBytes: Int64 = 0
    public var networkBytes: Int64 = 0
    public var tableStarted = false
    public var predictorInstalled = false
    public var predictorPartialBytes: Int64 = 0
    public var predictorNetworkBytes: Int64 = 0
    public var installed: Bool { directory != nil }
    public var removable: Bool { installed || damaged || partialBytes > 0 }
}

func fileSize(_ url: URL) -> Int64? {
    guard let info = try? FileManager.default.attributesOfItem(atPath: url.path),
          info[.type] as? FileAttributeType == .typeRegular,
          let size = info[.size] as? NSNumber else { return nil }
    return size.int64Value
}

public actor ModelLibrary {
    public typealias Report = @Sendable (Installation) -> Void
    let root: URL
    private let manager = FileManager.default
    private var busy = false
    private let session: URLSession
    private let chunkSize: Int64
    private let reserve: Int64

    public init() throws {
        let support = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                                  appropriateFor: nil, create: true)
        root = support.appendingPathComponent("IEXL3/Models", isDirectory: true)
        let config = URLSessionConfiguration.ephemeral
        config.allowsCellularAccess = false
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.urlCache = nil
        config.timeoutIntervalForRequest = 90
        config.timeoutIntervalForResource = 3600
        session = URLSession(configuration: config)
        chunkSize = 128 << 20
        reserve = 1 << 30
    }

    init(root: URL, session: URLSession = .shared, chunkSize: Int64 = 128 << 20, reserve: Int64 = 0) {
        self.root = root
        self.session = session
        self.chunkSize = chunkSize
        self.reserve = reserve
    }

    private func ready(_ item: Model) -> URL { root.appendingPathComponent(item.folderName, isDirectory: true) }
    private func stage(_ item: Model) -> URL { root.appendingPathComponent(".\(item.folderName).incoming", isDirectory: true) }
    private func trusted(_ item: Model) -> Bool {
        let dir = ready(item)
        guard (try? String(contentsOf: dir.appendingPathComponent(".complete"), encoding: .utf8)) == item.revision else { return false }
        return item.files.allSatisfy { fileSize(dir.appendingPathComponent($0.name)) == $0.size }
    }

    private func existing(_ part: Model.Part, excluding id: String) -> URL? {
        guard let catalog = try? Model.catalog(includingImports: true) else { return nil }
        for model in catalog where model.id != id {
            for other in [model, model.withSmallTable(true)] where
                (other.files.contains(part) || other.predictor == part) && trusted(other) {
                let path = ready(other).appendingPathComponent(part.name)
                if fileSize(path) == part.size { return path }
            }
        }
        return nil
    }

    public func resolve(_ model: Model, preferSmall: Bool) -> Model {
        for dir in [ready(model), stage(model)] {
            for part in [SmallTable.packed, SmallTable.source] {
                if manager.fileExists(atPath: dir.appendingPathComponent(part.name).path) {
                    return model.withSmallTable(part == SmallTable.packed)
                }
            }
        }
        return model.withSmallTable(preferSmall)
    }

    public func state(_ model: Model) -> ModelState {
        if trusted(model) {
            let prepared = (fileSize(ready(model).appendingPathComponent(".iexl3-resident")) ?? 0)
                         + (fileSize(ready(model).appendingPathComponent(".iexl3-draft")) ?? 0)
            var state = ModelState(directory: ready(model), partialBytes: 0, reusableBytes: 0, damaged: false,
                                   preparedBytes: prepared, tableStarted: true)
            if let part = model.predictor {
                state.predictorInstalled = fileSize(ready(model).appendingPathComponent(part.name)) == part.size
                state.predictorPartialBytes = fileSize(predictorPartial(model)) ?? 0
                if !state.predictorInstalled && (state.predictorPartialBytes > 0 || existing(part, excluding: model.id) == nil) {
                    state.predictorNetworkBytes = max(0, part.size - state.predictorPartialBytes)
                }
            }
            return state
        }
        var have: Int64 = 0, shared: Int64 = 0, network: Int64 = 0
        var tableStarted = false
        var damaged = manager.fileExists(atPath: ready(model).path)
        for part in model.files {
            let path = stage(model).appendingPathComponent(part.name)
            var start: Int64 = 0
            if manager.fileExists(atPath: path.path) {
                if part == SmallTable.packed || part == SmallTable.source { tableStarted = true }
                if let count = fileSize(path), count <= part.size { have += count; start = count }
                else { damaged = true }
            } else if existing(part, excluding: model.id) != nil { shared += part.size; continue }
            if part == SmallTable.packed {
                if existing(SmallTable.source, excluding: model.id) == nil {
                    network += SmallTable.source.size - SmallTable.sourceOffset(start)
                }
            } else { network += part.size - start }
        }
        let extra = model.predictor.flatMap { existing($0, excluding: model.id) == nil ? $0.size : nil } ?? 0
        return ModelState(directory: nil, partialBytes: have, reusableBytes: shared, damaged: damaged,
                          networkBytes: network, tableStarted: tableStarted, predictorNetworkBytes: extra)
    }

    public func freeStorage() -> Int64? {
        let attrs = try? manager.attributesOfFileSystem(forPath: root.deletingLastPathComponent().path)
        return (attrs?[.systemFreeSize] as? NSNumber)?.int64Value
    }

    private func isDirectory(_ url: URL) -> Bool {
        let info = try? manager.attributesOfItem(atPath: url.path)
        return info?[.type] as? FileAttributeType == .typeDirectory
    }

    private func transferRoots(in documents: URL) -> [URL] {
        guard documents.isFileURL, isDirectory(documents) else { return [] }
        let package = documents.appendingPathComponent("Ready for iPhone", isDirectory: true)
        return isDirectory(package) ? [documents, package] : [documents]
    }

    private func transferFolders(for model: Model, in roots: [URL]) -> [URL] {
        let base = model.folderName
        let full = [base + "-MTP", base], small = [base + "-NG4-MTP", base + "-NG4"]
        let candidates = model.usesSmallTable ? small + full : full + small
        var folders: [URL] = []
        for root in roots {
            for name in candidates {
                let folder = root.appendingPathComponent(name, isDirectory: true)
                guard isDirectory(folder) else { continue }
                folders.append(folder)
                let nested = folder.appendingPathComponent(name, isDirectory: true)
                if isDirectory(nested) { folders.append(nested) }
            }
        }
        return folders
    }

    public func localReference(in documents: URL, for models: [Model] = []) -> URL? {
        let roots = transferRoots(in: documents)
        let folders = roots + models.flatMap { transferFolders(for: $0, in: roots) }
        for folder in folders {
            let file = folder.appendingPathComponent("reference.bf16")
            if fileSize(file) == 198_656_000 { return file }
        }
        return nil
    }

    public func transfers(in documents: URL, for models: [Model]) -> [String: URL] {
        localModels(in: documents, for: models).mapValues(\.folder)
    }

    public func localModels(in documents: URL, for models: [Model]) -> [String: LocalModel] {
        var matches: [String: LocalModel] = [:]
        let roots = transferRoots(in: documents)
        for model in models {
            let folders = roots.flatMap { transferFolders(for: model, in: [$0]) + [$0] }
            for folder in folders {
                let hasPredictor = model.hasPredictor(in: folder)
                if folder.lastPathComponent.hasSuffix("-MTP"), model.predictor != nil, !hasPredictor { continue }
                let variants = [model, model.withSmallTable(!model.usesSmallTable)]
                if let source = variants.first(where: { version in
                    version.files.allSatisfy { fileSize(folder.appendingPathComponent($0.name)) == $0.size }
                }) {
                    matches[model.id] = LocalModel(folder: folder, model: source, hasPredictor: hasPredictor)
                    break
                }
            }
        }
        return matches
    }

    public func remove(_ model: Model) throws {
        guard !busy else { throw IEXL3Failure("Pause the current installation first.") }
        for url in [ready(model), stage(model)] where manager.fileExists(atPath: url.path) {
            try manager.removeItem(at: url)
        }
    }

    public func clearPreparedWeights(_ model: Model) throws {
        guard !busy else { throw IEXL3Failure("Pause the current installation first.") }
        for name in [".iexl3-resident", ".iexl3-building", ".iexl3-draft", ".iexl3-draft-building"] {
            let url = ready(model).appendingPathComponent(name)
            if fileSize(url) != nil { try manager.removeItem(at: url) }
        }
    }

    public func install(_ model: Model, from local: URL? = nil, includePrediction: Bool = false,
                        progress: @escaping Report = { _ in }) async throws -> URL {
        guard !busy else { throw IEXL3Failure("Another model is being installed.") }
        guard !model.isImportOnly || local != nil else {
            throw IEXL3Failure("Select the converted model folder in Files.")
        }
        busy = true
        defer { busy = false }
        let extra = includePrediction ? model.predictor : nil
        let total = model.bytes + (extra?.size ?? 0)
        let directory = try await installCheckpoint(model, from: local, reservePrediction: extra != nil) { status in
            progress(Installation(phase: status.phase, file: status.file, completed: status.completed, total: total))
        }
        if extra != nil {
            try await installPredictionLayer(model, from: local) { status in
                progress(Installation(phase: status.phase, file: status.file,
                                      completed: model.bytes + status.completed, total: total))
            }
        }
        return directory
    }

    private func installCheckpoint(_ model: Model, from local: URL?, reservePrediction: Bool,
                                   progress: @escaping Report) async throws -> URL {
        try Task.checkCancellation()
        var folder = root
        try manager.createDirectory(at: folder, withIntermediateDirectories: true)
        var attrs = URLResourceValues()
        attrs.isExcludedFromBackup = true
        try folder.setResourceValues(attrs)
        guard resolve(model, preferSmall: model.usesSmallTable) == model else {
            throw IEXL3Failure("This profile is already started with another n-gram format. Resume the existing installation.")
        }
        let storage = state(model)
        if let installed = storage.directory { return installed }
        let dest = ready(model), partial = stage(model)
        guard !storage.damaged else {
            throw IEXL3Failure("This installation is incomplete. Remove it in Models, then try again.")
        }
        try manager.createDirectory(at: partial, withIntermediateDirectories: true)
        let additional = model.bytes - storage.partialBytes - storage.reusableBytes +
            (reservePrediction ? storage.predictorNetworkBytes : 0)
        try checkSpace(local == nil ? additional + min(chunkSize, additional) : 0)
        var complete: Int64 = 0
        for part in model.files {
            try Task.checkCancellation()
            let path = partial.appendingPathComponent(part.name)
            let base = complete
            let report: @Sendable (Installation.Phase, Int64) -> Void = { phase, done in
                progress(Installation(phase: phase, file: part.name, completed: base + done, total: model.bytes))
            }
            try await installPart(part, at: path, model: model, local: local, report: report)
            complete += part.size
        }
        try Task.checkCancellation()
        try model.revision.write(to: partial.appendingPathComponent(".complete"), atomically: true, encoding: .utf8)
        try manager.moveItem(at: partial, to: dest)
        return dest
    }

    private func predictorPartial(_ model: Model) -> URL {
        ready(model).appendingPathComponent(".prediction.partial")
    }

    public func installPredictor(_ model: Model, from local: URL? = nil,
                                 progress: @escaping Report = { _ in }) async throws {
        guard !busy else { throw IEXL3Failure("Another installation is in progress.") }
        busy = true
        defer { busy = false }
        try await installPredictionLayer(model, from: local, progress: progress)
    }

    private func installPredictionLayer(_ model: Model, from local: URL?, progress: @escaping Report) async throws {
        guard trusted(model), let part = model.predictor else {
            throw IEXL3Failure("Install a supported model first.")
        }
        try Task.checkCancellation()
        let target = ready(model).appendingPathComponent(part.name)
        if fileSize(target) == part.size { return }
        let partial = predictorPartial(model)
        if local == nil && (existing(part, excluding: model.id) == nil || fileSize(partial) != nil) {
            let remaining = max(0, part.size - (fileSize(partial) ?? 0))
            try checkSpace(remaining + min(remaining, chunkSize))
        } else {
            try checkSpace(0)
        }
        try await installPart(part, at: partial, model: model, local: local) { phase, done in
            progress(Installation(phase: phase, file: part.name, completed: done, total: part.size))
        }
        try Task.checkCancellation()
        if fileSize(target) != nil { try manager.removeItem(at: target) }
        try manager.moveItem(at: partial, to: target)
    }

    public func removePredictor(_ model: Model) throws {
        guard !busy else { throw IEXL3Failure("Pause the current installation first.") }
        guard let part = model.predictor else { return }
        for path in [predictorPartial(model), ready(model).appendingPathComponent(part.name)] {
            if fileSize(path) != nil { try manager.removeItem(at: path) }
        }
    }

    private func cloneIfPossible(_ source: URL, to path: URL, size: Int64) -> Bool {
        guard source.isFileURL, path.isFileURL else { return false }
        let fd = open(source.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var metadata = stat()
        guard fstat(fd, &metadata) == 0, (metadata.st_mode & S_IFMT) == S_IFREG,
              metadata.st_size == size else { return false }
        return fclonefileat(fd, AT_FDCWD, path.path, UInt32(CLONE_NOOWNERCOPY)) == 0
    }

    private func installPart(_ part: Model.Part, at path: URL, model: Model, local: URL?,
                             report: @escaping @Sendable (Installation.Phase, Int64) -> Void) async throws {
        try Task.checkCancellation()
        if !manager.fileExists(atPath: path.path), let other = existing(part, excluding: model.id) {
            try manager.linkItem(at: other, to: path)
        }
        if !manager.fileExists(atPath: path.path), let local {
            _ = cloneIfPossible(local.appendingPathComponent(part.name), to: path, size: part.size)
        }
        if !manager.fileExists(atPath: path.path) {
            guard manager.createFile(atPath: path.path, contents: nil) else {
                throw IEXL3Failure("Unable to create the model file.")
            }
        }
        guard var start = fileSize(path), start <= part.size else {
            throw IEXL3Failure("Unexpected partial file. Remove the partial download and try again.")
        }
        let prepacked = local.map { fileSize($0.appendingPathComponent(part.name)) == part.size } ?? false
        let packing = part == SmallTable.packed && !prepacked
        if packing && SmallTable.completeBytes(start) != start {
            start = SmallTable.completeBytes(start)
            let out = try FileHandle(forWritingTo: path)
            defer { try? out.close() }
            try out.truncate(atOffset: UInt64(start))
        }
        var hash = SHA256()
        if start > 0 {
            try ModelFile.transfer(path, offset: 0, count: start, to: nil, hash: &hash) { report(.verifying, $0) }
        }
        if start < part.size {
            if local != nil { try checkSpace(part.size - start) }
            let out = try FileHandle(forWritingTo: path)
            defer { try? out.close() }
            try out.seek(toOffset: UInt64(start))
            if packing {
                try await pack(model, local: local, start: start, into: out, hash: &hash, report: report)
            } else if let local {
                let source = local.appendingPathComponent(part.name)
                guard fileSize(source) == part.size else { throw IEXL3Failure("Missing or incomplete \(part.name).") }
                try ModelFile.transfer(source, offset: start, count: part.size-start, to: out, hash: &hash) {
                    report(.copying, start + $0)
                }
            } else {
                var offset = start
                while offset < part.size {
                    try Task.checkCancellation()
                    let chunk = min(chunkSize, part.size-offset)
                    try checkSpace(chunk * 2)
                    let origin = offset
                    report(.downloading, origin)
                    let file = try await download(model.source(for: part), offset: offset,
                                                  count: chunk, total: part.size) { bytes in
                        report(.downloading, origin + bytes)
                    }
                    defer { try? manager.removeItem(at: file) }
                    try ModelFile.transfer(file, offset: 0, count: chunk, to: out, hash: &hash) { _ in }
                    offset += chunk
                    report(.downloading, offset)
                }
            }
            try out.synchronize()
        }
        try Task.checkCancellation()
        let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard fileSize(path) == part.size, digest == part.sha256 else {
            try manager.removeItem(at: path)
            throw IEXL3Failure("The checksum for \(part.name) did not match. Retry to fetch that file again.")
        }
        report(.verifying, part.size)
    }

    private func pack(_ model: Model, local: URL?, start: Int64, into out: FileHandle,
                      hash: inout SHA256, report: @escaping @Sendable (Installation.Phase, Int64) -> Void) async throws {
        let input = SmallTable.source
        let source = local?.appendingPathComponent(input.name) ?? existing(input, excluding: model.id)
        if let source, fileSize(source) != input.size { throw IEXL3Failure("Missing or incomplete n-gram table.") }
        var offset = start
        while offset < SmallTable.packed.size {
            try Task.checkCancellation()
            let base = offset
            let slice = SmallTable.slice(at: base, maxBytes: chunkSize)
            try checkSpace(slice.produced + (source == nil ? slice.length : 0))
            let file: URL
            if let source { file = source }
            else {
                file = try await download(model.source(for: input), offset: slice.offset,
                                          count: slice.length, total: input.size) { bytes in
                    report(.downloading, base + bytes * slice.produced / slice.length)
                }
            }
            defer { if source == nil { try? manager.removeItem(at: file) } }
            try SmallTable.append(file, fileOffset: source == nil ? 0 : slice.offset,
                                  length: slice.length, includesHeader: base == 0, to: out, hash: &hash) { done in
                report(.packing, base + (source == nil ? slice.produced : done))
            }
            offset += slice.produced
        }
    }

    private func checkSpace(_ count: Int64) throws {
        let attrs = try manager.attributesOfFileSystem(forPath: root.path)
        if let available = (attrs[.systemFreeSize] as? NSNumber)?.int64Value, available < count + reserve {
            let need = ByteCountFormatter.string(fromByteCount: count + reserve - available, countStyle: .file)
            throw IEXL3Failure("Free another \(need) of storage to continue.")
        }
    }

    func download(_ url: URL, offset: Int64, count: Int64, total: Int64,
                  progress: @escaping @Sendable (Int64) -> Void) async throws -> URL {
        let end = offset + count - 1
        var request = URLRequest(url: url)
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if offset != 0 || count != total {
            request.setValue("bytes=\(offset)-\(end)", forHTTPHeaderField: "Range")
        }
        let delegate = SegmentProgress(limit: count, report: progress)
        for attempt in 0...3 {
            try Task.checkCancellation()
            do {
                let (file, response) = try await session.download(for: request, delegate: delegate)
                do {
                    try Task.checkCancellation()
                    guard let reply = response as? HTTPURLResponse, reply.url?.scheme == "https" else {
                        throw IEXL3Failure("Invalid download response.")
                    }
                    if reply.statusCode == 429 || (500...599).contains(reply.statusCode) {
                        throw URLError(.resourceUnavailable)
                    }
                    guard Self.accepts(reply, offset: offset, count: count, total: total),
                          fileSize(file) == count else {
                        throw IEXL3Failure("Unexpected model data (HTTP \(reply.statusCode)). Retry on Wi-Fi.")
                    }
                    return file
                } catch {
                    try? manager.removeItem(at: file)
                    throw error
                }
            } catch let err as URLError {
                try Task.checkCancellation()
                if err.code == .cancelled { throw IEXL3Failure("Unexpected model data. Retry on Wi-Fi.") }
                guard attempt < 3, [.timedOut, .networkConnectionLost, .resourceUnavailable, .cannotConnectToHost]
                    .contains(err.code) else { throw err }
                try await Task.sleep(for: .seconds(2 << attempt))
            }
        }
        throw IEXL3Failure("Unable to download this model.")
    }

    static func accepts(_ response: HTTPURLResponse, offset: Int64, count: Int64, total: Int64) -> Bool {
        if response.statusCode == 200 { return offset == 0 && count == total }
        let range = "bytes \(offset)-\(offset + count - 1)/\(total)"
        return response.statusCode == 206 && response.value(forHTTPHeaderField: "Content-Range") == range
    }
}

private final class SegmentProgress: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let limit: Int64
    private let report: @Sendable (Int64) -> Void
    private let lock = NSLock()
    private var last: TimeInterval = 0
    private var observation: NSKeyValueObservation?

    init(limit: Int64, report: @escaping @Sendable (Int64) -> Void) {
        self.limit = limit
        self.report = report
    }

    func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
        observation = task.observe(\.countOfBytesReceived) { [weak self] task, _ in self?.update(task) }
    }

    private func update(_ task: URLSessionTask) {
        guard let reply = task.response as? HTTPURLResponse, reply.statusCode < 300 else { return }
        guard task.countOfBytesExpectedToReceive <= limit, task.countOfBytesReceived <= limit else {
            task.cancel()
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        let post = lock.withLock {
            if now - last < 0.15 { return false }
            last = now
            return true
        }
        if post { report(task.countOfBytesReceived) }
    }
}
