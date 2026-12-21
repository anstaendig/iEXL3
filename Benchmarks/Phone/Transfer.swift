import CryptoKit
import Darwin
import Foundation
import iEXL3Kit


struct Transfer: Sendable {
    private struct Part: Decodable, Sendable {
        let path: String
        let size: Int64
        let sha256: String
    }
    private struct Export: Decodable {
        let version: Int
        let files: [Part]
    }
    private struct Baseline: Decodable {
        let revision: String
        let files: [Model.Part]
        let chatTemplate: Model.Part
        let predictor: Model.Part?
    }
    private struct Stamp: Equatable, Sendable {
        let info: String
        let device: Int32
        let inode: UInt64

        init(_ url: URL, directory: Bool = false, size: Int64? = nil) throws {
            var s = stat()
            guard url.path.withCString({ lstat($0, &s) }) == 0,
                  s.st_mode & S_IFMT == (directory ? S_IFDIR : S_IFREG),
                  size == nil || size == s.st_size else {
                throw IEXL3Failure("Check \(url.lastPathComponent) in the transfer folder.")
            }
            device = s.st_dev
            inode = s.st_ino
            info = "\(s.st_dev):\(s.st_ino):\(s.st_size):\(s.st_mtimespec.tv_sec):\(s.st_mtimespec.tv_nsec):\(s.st_ctimespec.tv_sec):\(s.st_ctimespec.tv_nsec)"
        }
    }

    static let directory = "IEXL3Comparison"
    private static let table = "ngram_embedding.safetensors"
    let root: URL
    let profiles: [Profile]
    let predictors: Set<Profile>
    let baselinePredictor: Model.Part?
    let reference: URL?
    let hash: String
    private let stamps: [URL: Stamp]

    var hasBaselineTemplate: Bool {
        stamps[root.appendingPathComponent("nv/chat_template.jinja")] != nil
    }

    private static func hex(_ digest: SHA256Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }


    func check() throws {
        for (url, stamp) in stamps where try Stamp(url) != stamp {
            throw IEXL3Failure("Transfer changed at \(url.lastPathComponent). Check files again.")
        }
        for item in profiles { _ = try Stamp(item.directory(root), directory: true) }
        _ = try Stamp(root, directory: true)
    }

    func rechecked() async throws -> Self {
        let current = try await Self.verify(root, refresh: false) { _ in }
        guard current.hash == hash, current.stamps.keys == stamps.keys else {
            throw IEXL3Failure("The transfer changed. Check files again.")
        }
        return current
    }

    static func verify(_ root: URL, refresh: Bool, progress: @Sendable (Double) -> Void) async throws -> Self {
        let files = FileManager.default
        _ = try Stamp(root, directory: true)
        let manifest = root.appendingPathComponent("transfer.json")
        let initial = try Stamp(manifest)
        guard (try manifest.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? Int.max) < 65_536 else {
            throw IEXL3Failure("Invalid transfer manifest.")
        }
        let data = try Data(contentsOf: manifest)
        let input = try JSONDecoder().decode(Export.self, from: data)
        let paths = Set(input.files.map(\.path))
        guard input.version == 1, input.files.count == paths.count else { throw IEXL3Failure("Invalid file list.") }

        let catalog = try Model.catalog(includingImports: true)
        var expected = [String: (Int64, String?)]()
        var active = [Profile]()
        var predictors = Set<Profile>()
        var baselinePredictor: Model.Part?
        var legacyTemplate: Model.Part?


        for item in Profile.checkpoints where !item.baseline {
            guard paths.contains(item.folder + "/config.json"),
                  let model = catalog.first(where: { item.folder == "exl" + $0.id }) else { continue }
            active.append(item)
            if let part = model.predictor, paths.contains(item.folder + "/" + part.name) {
                expected[item.folder + "/" + part.name] = (part.size, part.sha256)
                predictors.insert(item)
            }
            for part in model.files {
                let key = part.name == table ? table : item.folder + "/" + part.name
                if let prior = expected[key], prior.1 != part.sha256 { throw IEXL3Failure("Conflicting table hashes.") }
                expected[key] = (part.size, part.sha256)
            }
        }
        if paths.contains("nv/config.json") {
            #if os(macOS)

            let url = URL(fileURLWithPath: "Benchmarks/nv-files.json")
            #else
            guard let url = Bundle.main.url(forResource: "nv-files", withExtension: "json") else {
                throw IEXL3Failure("Missing comparison catalog.")
            }
            #endif
            let baseline = try JSONDecoder().decode(Baseline.self, from: Data(contentsOf: url))
            guard baseline.revision == Trial.checkpoint else { throw IEXL3Failure("Comparison revision mismatch.") }
            for part in baseline.files { expected["nv/" + part.name] = (part.size, part.sha256) }
            let template = baseline.chatTemplate
            guard template.name == "chat_template.jinja" else { throw IEXL3Failure("Invalid chat template pin.") }
            if paths.contains("nv/" + template.name) {
                expected["nv/" + template.name] = (template.size, template.sha256)
            } else {


                legacyTemplate = template
            }
            if let part = baseline.predictor, part.name == "mtp_experts_nvfp4.safetensors",
               paths.contains("nv/" + part.name) {
                expected["nv/" + part.name] = (part.size, part.sha256)
                baselinePredictor = part
            }
            if paths.contains("nv/" + Profile.q2) {
                expected["nv/" + Profile.q2] = (8084537344, nil)
                expected["nv/tf-resident-q4.bin"] = (1286914048, nil)
                active.append(.fast)
            }
            if paths.contains("nv/tf-resident-q8.bin") {
                expected["nv/tf-resident-q8.bin"] = (2430648320, nil)
                active.append(.exact)
            }
            guard active.contains(where: \.baseline) else { throw IEXL3Failure("Missing TensorFold caches.") }
        }
        let hasReference = paths.contains("reference.bf16")
        if hasReference { expected["reference.bf16"] = (400*248320*2, try Trace.standard().referenceHash) }
        guard !active.isEmpty, Set(expected.keys) == paths else { throw IEXL3Failure("Incomplete transfer manifest.") }
        for item in active { _ = try Stamp(item.directory(root), directory: true) }
        let total = expected.values.reduce(Int64(0)) { $0 + $1.0 }
        var done: Int64 = 0
        var checked = [manifest: initial]
        for part in input.files {
            try Task.checkCancellation()
            guard let (size, pin) = expected[part.path], size == part.size, pin == nil || pin == part.sha256,
                  part.sha256.range(of: "^[0-9a-f]{64}$", options: .regularExpression) != nil else {
                throw IEXL3Failure("Wrong model revision or size for \(part.path).")
            }
            let url = root.appendingPathComponent(part.path)
            let stamp = try Stamp(url, size: size)
            let key = "checked." + part.path
            let signature = stamp.info + ":" + part.sha256
            if refresh || UserDefaults.standard.string(forKey: key) != signature {
                let digest = try ModelFile.sha256(at: url, size: size) { offset in
                    if offset % (128 << 20) == 0 { progress(Double(done + offset) / Double(total)) }
                }
                guard digest == part.sha256, try Stamp(url) == stamp else {
                    throw IEXL3Failure("Checksum mismatch for \(part.path).")
                }
                UserDefaults.standard.set(signature, forKey: key)
            }
            checked[url] = stamp
            done += size
            progress(Double(done) / Double(total))
        }
        if let part = legacyTemplate {
            let url = root.appendingPathComponent("nv/" + part.name)
            if files.fileExists(atPath: url.path) {
                let stamp = try Stamp(url, size: part.size)
                guard try ModelFile.sha256(at: url, size: part.size) == part.sha256,
                      try Stamp(url) == stamp else {
                    throw IEXL3Failure("Wrong TensorFold chat template.")
                }
                checked[url] = stamp
            }
        }
        let common = root.appendingPathComponent(table)
        for item in active where !item.baseline {
            try Task.checkCancellation()
            let link = item.directory(root).appendingPathComponent(table)
            guard let origin = checked[common], try Stamp(common) == origin else {
                throw IEXL3Failure("The shared table changed during verification.")
            }
            if !files.fileExists(atPath: link.path) {
                try files.linkItem(at: common, to: link)
            }
            let copy = try Stamp(link)
            guard copy.inode == origin.inode && copy.device == origin.device else {
                throw IEXL3Failure("A different table already exists in \(item.folder).")
            }

            for path in Array(checked.keys) where path.lastPathComponent == table { checked[path] = copy }
            checked[link] = copy
        }
        if let stamp = checked[common], let digest = expected[table]?.1 {
            UserDefaults.standard.set(stamp.info + ":" + digest, forKey: "checked." + table)
        }
        let result = Self(root: root, profiles: Profile.allCases.filter { active.contains($0) },
                          predictors: predictors, baselinePredictor: baselinePredictor,
                          reference: hasReference ? root.appendingPathComponent("reference.bf16") : nil,
                          hash: hex(SHA256.hash(data: data)), stamps: checked)
        try result.check()
        return result
    }
}
