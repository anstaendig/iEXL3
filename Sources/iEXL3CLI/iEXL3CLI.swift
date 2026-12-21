import Foundation
import iEXL3Kit
import iEXL3Server

@main
struct iEXL3CLI {
    static let version = "0.0.1"
    static let usage = "Usage: iexl3 [--image PATH ...] MODEL_DIRECTORY PROMPT [ANOTHER_TURN ...]  or  iexl3 --self-test  or  iexl3 --plan AVAILABLE_MIB  or  iexl3 --serve MODEL_DIRECTORY [--host IP] [--port PORT]  or  iexl3 --bench-driver ...  or  iexl3 --bench-generate ...  or  iexl3 --pack-ng4 INPUT OUTPUT  or  iexl3 --version"

    static func plan(_ args: [String], _ env: [String: String]) throws {
        guard args.count == 2, let room = UInt64(args[1]), room > 0, room <= UInt64.max >> 20 else {
            throw IEXL3Failure("Pass the available memory in whole MiB, for example iexl3 --plan 6144.")
        }
        func number(_ name: String, _ fallback: Int) throws -> Int {
            guard let text = env[name] else { return fallback }
            guard let n = Int(text) else { throw IEXL3Failure("Expected a whole number for \(name).") }
            return n
        }
        var settings = Settings()
        settings.context = try number("IEXL3_CONTEXT", settings.context)
        settings.maxReply = min(settings.maxReply, settings.context)
        settings.cacheMiB = try number("IEXL3_CACHE_MIB", 0)
        settings.residentBits = try number("IEXL3_BITS", 0)
        settings.attentionBits = try number("IEXL3_KV_BITS", 16)
        settings.preparedWeights = true
        switch env["IEXL3_MTP"] {
        case nil, "auto": settings.prediction = nil
        case "1": settings.prediction = true
        case "0": settings.prediction = false
        default: throw IEXL3Failure("Use IEXL3_MTP=auto, 0 or 1 for memory planning.")
        }

        print("Estimated MiB with \(room) available to the process and a \(settings.context)-token context")
        print("Model    Dense    Weights    Reserve    Experts    Batch    Width")
        var fits = false
        for model in try Model.catalog(includingImports: true) {
            let name = model.id.padding(toLength: 5, withPad: " ", startingAt: 0)
            do {
                let p = try settings.estimate(for: model, predictorAvailable: model.predictor != nil, availableBytes: room << 20)
                print(name + String(format: "%9ld%11llu%11llu%11llu%9ld%9ld",
                                    p.residentBits, p.weightsBytes >> 20, p.reserveBytes >> 20, p.cacheBytes >> 20, p.batch, p.predictionWidth))
                fits = true
            } catch { print("\(name)    \(error.localizedDescription)") }
        }
        guard fits else { throw IEXL3Failure("No profile fits these settings.") }
        print("Dense is bits per weight. Width includes the target token. Assumes installed predictors.")
        print("Actual allocations depend on free memory and Metal limits when the model opens.")
    }

    static func main() async {
        do {
            let args = Array(CommandLine.arguments.dropFirst()), env = ProcessInfo.processInfo.environment
            if args == ["--version"] || args == ["-v"] { return print("iEXL3 \(version)") }
            if args.first == "--plan" { return try plan(args, env) }
            if args.first == "--bench-driver" { return try BenchCLI.driver(Array(args.dropFirst()), env: env) }
            if args.first == "--bench-generate" { return try BenchCLI.generate(Array(args.dropFirst())) }
            if args.first == "--pack-ng4" { return try BenchCLI.packNG4(Array(args.dropFirst()), env: env) }
            let library: URL
            if let value = env["IEXL3_LIBRARY"] {
                library = URL(fileURLWithPath: value)
            } else {
                let executable = URL(fileURLWithPath: Bundle.main.executablePath ?? CommandLine.arguments[0]).deletingLastPathComponent()
                let beside = executable.appendingPathComponent("iEXL3.metallib")
                let sibling = executable.deletingLastPathComponent().appendingPathComponent("shaders/macosx/iEXL3.metallib")
                let local = URL(fileURLWithPath: ".build/shaders/macosx/iEXL3.metallib")
                library = [beside, sibling, local].first { FileManager.default.fileExists(atPath: $0.path) } ?? sibling
            }
            if args == ["--self-test"] {
                try Session.testGPU(library: library)
                return print("Metal self-test passed.")
            }
            guard args.count >= 2 else { throw IEXL3Failure(usage) }
            var settings = Settings()
            func integer(_ name: String, _ fallback: Int) throws -> Int {
                guard let value = env[name] else { return fallback }
                guard let number = Int(value) else { throw IEXL3Failure("\(name) must be an integer.") }
                return number
            }
            if let value = env["IEXL3_REASONING"] {
                guard let effort = Reasoning(rawValue: value) else {
                    throw IEXL3Failure("IEXL3_REASONING must be off, low, high, or xhigh.")
                }
                settings.effort = effort
            }
            if let value = env["IEXL3_TEMPERATURE"] {
                guard let temp = Float(value), temp.isFinite, (0...2).contains(temp) else {
                    throw IEXL3Failure("IEXL3_TEMPERATURE must be between 0 and 2.")
                }
                settings.temperature = temp
            }
            if let value = env["IEXL3_TOP_P"] {
                guard let p = Float(value), p.isFinite, p > 0, p <= 1 else {
                    throw IEXL3Failure("IEXL3_TOP_P must be in (0, 1].")
                }
                settings.topP = p
            }
            if let value = env["IEXL3_TOP_K"] {
                guard let k = Int(value), (1...256).contains(k) else {
                    throw IEXL3Failure("IEXL3_TOP_K must be between 1 and 256.")
                }
                settings.topK = k
            }
            if let value = env["IEXL3_PRESENCE_PENALTY"] {
                guard let penalty = Float(value), penalty.isFinite, (-2...2).contains(penalty) else {
                    throw IEXL3Failure("IEXL3_PRESENCE_PENALTY must be between -2 and 2.")
                }
                settings.presencePenalty = penalty
            }
            settings.residentBits = try integer("IEXL3_BITS", 0)
            settings.cacheMiB = try integer("IEXL3_CACHE_MIB", 0)
            if let value = env["IEXL3_PREPARE"] {
                guard value == "1" || value == "0" else { throw IEXL3Failure("IEXL3_PREPARE must be 0 or 1.") }
                settings.preparedWeights = value == "1"
            }
            if let value = env["IEXL3_MTP"] {
                switch value {
                case "1": settings.prediction = true
                case "0": settings.prediction = false
                case "auto": settings.prediction = nil
                default: throw IEXL3Failure("IEXL3_MTP must be auto, 0, or 1.")
                }
            }
            settings.context = try integer("IEXL3_CONTEXT", 4096)
            if let value = env["IEXL3_KV_BITS"] {
                guard let bits = Int(value), [4, 8, 16].contains(bits) else {
                    throw IEXL3Failure("IEXL3_KV_BITS must be 4, 8 or 16.")
                }
                settings.attentionBits = bits
            }
            settings.maxReply = try integer("IEXL3_MAX", min(512, settings.context))
            if args.first == "--serve" { return try await Server.serve(args, library: library, settings: settings) }
            var imagePaths: [String] = []
            var positional: [String] = []
            var index = 0
            while index < args.count {
                if args[index] == "--image" {
                    guard index + 1 < args.count else { throw IEXL3Failure("Expected a path after --image.") }
                    imagePaths.append(args[index + 1])
                    index += 2
                } else {
                    positional.append(args[index])
                    index += 1
                }
            }
            guard positional.count >= 2 else { throw IEXL3Failure(usage) }
            let folder = URL(fileURLWithPath: positional[0])
            let predictor = (try? Model.identify(folder: folder))?.hasPredictor(in: folder) ?? false
            let model = try Session(directory: folder, library: library, settings: settings, predictorAvailable: predictor)
            var encodedImages: [VisionInput] = []
            for path in imagePaths {
                let data = try Data(contentsOf: URL(fileURLWithPath: path))
                encodedImages.append(try await model.encodeImage(data))
            }
            for (turn, prompt) in positional.dropFirst().enumerated() {
                let images = turn == 0 ? encodedImages : []
                let answer = try await model.reply(to: prompt, images: images, onText: { FileHandle.standardOutput.write(Data($0.utf8)) })
                print()
                writeStderr(String(format: "%d tokens, %.2f s to first token, %.2f tok/s, %d active context\n",
                                   answer.tokens, answer.secondsToFirst, answer.decodeRate, answer.metrics.position))
                if answer.metrics.predictionWidth > 1 {
                    writeStderr("MTP accepted \(answer.metrics.acceptedPairs) of \(answer.metrics.verifiedPairs) predictions this session\n")
                }
            }
        } catch {
            writeStderr("\(error.localizedDescription)\n")
            exit(1)
        }
    }
}
