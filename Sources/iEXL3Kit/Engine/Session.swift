import Foundation
import iEXL3Core

public struct MemoryEstimate: Sendable, Equatable {
    public let availableBytes, weightsBytes, reserveBytes, cacheBytes: UInt64
    public let attentionBytes: UInt64
    public let batch, residentBits, predictionWidth: Int
}

public struct Sampling: Sendable, Codable, Equatable {
    public var temperature: Float
    public var topP: Float
    public var topK: Int
    public var presencePenalty: Float

    public init(temperature: Float, topP: Float, topK: Int, presencePenalty: Float = 0) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.presencePenalty = presencePenalty
    }

    public static func recommended(for effort: Reasoning) -> Sampling {
        switch effort {
        case .off:
            return Sampling(temperature: 0.7, topP: 0.8, topK: 20, presencePenalty: 1.5)
        case .low, .high, .xhigh:
            return Sampling(temperature: 1.0, topP: 0.95, topK: 20, presencePenalty: 0.0)
        }
    }
}

public struct Settings: Sendable, Codable, Equatable {
    public var systemPrompt: String?
    private var definitions: [ToolDefinition]?
    public var tools: [ToolDefinition] {
        get { definitions ?? [] }
        set { definitions = newValue.isEmpty ? nil : newValue }
    }
    public var context = 4096
    public var cacheMiB = 0
    public var batch = 0
    public var residentBits = 0
    public var attentionBits: Int?
    public var bypassCache = true
    public var lookahead = true
    public var preparedWeights: Bool?
    public var prediction: Bool?
    public var keepRecentTurns: Bool?
    public var effort: Reasoning = .off
    public var responseFormat: ResponseFormat?
    public var maxReply = 512
    private var customTemperature: Float?
    public var topP: Float?
    public var topK: Int?
    public var presencePenalty: Float?
    public var seed: UInt64 = 1234

    public var temperature: Float {
        get { customTemperature ?? Sampling.recommended(for: effort).temperature }
        set { customTemperature = newValue }
    }

    public var sampling: Sampling {
        let base = Sampling.recommended(for: effort)
        return Sampling(temperature: customTemperature ?? base.temperature,
                        topP: topP ?? base.topP,
                        topK: topK ?? base.topK,
                        presencePenalty: presencePenalty ?? base.presencePenalty)
    }

    public mutating func resetSamplingToRecommended() {
        customTemperature = nil
        topP = nil
        topK = nil
        presencePenalty = nil
    }

    private enum CodingKeys: String, CodingKey {
        case systemPrompt, definitions, context, cacheMiB, batch, residentBits, attentionBits,
             bypassCache, lookahead, preparedWeights, prediction, keepRecentTurns, effort,
             responseFormat, maxReply, customTemperature = "temperature", topP, topK, presencePenalty, seed
    }

    public init(systemPrompt: String? = nil, tools: [ToolDefinition] = []) {
        self.systemPrompt = systemPrompt
        self.tools = tools
    }

    public enum Reuse: Sendable { case conversation, weights, none }

    func spelledLike(_ other: Settings) -> Bool {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        guard self == other, let mine = try? encoder.encode(self), let theirs = try? encoder.encode(other) else { return false }
        return mine == theirs
    }

    public func reuse(with next: Settings) -> Reuse {
        var copy = self
        copy.customTemperature = next.customTemperature
        copy.topP = next.topP
        copy.topK = next.topK
        copy.presencePenalty = next.presencePenalty
        copy.maxReply = next.maxReply
        if copy.spelledLike(next) { return .conversation }
        copy.responseFormat = next.responseFormat
        copy.systemPrompt = next.systemPrompt
        copy.tools = next.tools
        copy.effort = next.effort
        copy.seed = next.seed
        copy.keepRecentTurns = next.keepRecentTurns
        return copy == next ? .weights : .none
    }

    public func estimate(for model: Model, predictorAvailable: Bool = false,
                         availableBytes: UInt64? = nil) throws -> MemoryEstimate {
        let rates: (UInt32, UInt32)
        switch model.id {
        case "2.17": rates = (4, 6)
        case "K2": rates = (4, 8)
        case "2.65": rates = (5, 8)
        case "3.17": rates = (6, 8)
        case "4.17": rates = (8, 10)
        case "5.13": rates = (10, 12)
        default: throw IEXL3Failure("Unknown checkpoint for memory planning.")
        }
        guard prediction != true || predictorAvailable else {
            throw IEXL3Failure("Install the prediction layer or switch prediction to Automatic.")
        }
        let settings = try options(predictorAvailable: predictorAvailable)
        let room = availableBytes ?? iexl3_available_memory()
        var plan = IEXL3Plan()
        var e = IEXL3Error()
        guard iexl3_plan(settings, rates.0, rates.1, room, &plan, &e) == 0 else { throw failure(&e) }
        return MemoryEstimate(availableBytes: room, weightsBytes: plan.weights_estimate,
                              reserveBytes: plan.reserve_estimate, cacheBytes: plan.cache_estimate,
                              attentionBytes: plan.kv_bytes,
                              batch: Int(plan.options.batch), residentBits: Int(plan.options.resident_bits),
                              predictionWidth: Int(plan.prediction_width))
    }

    fileprivate func validate() throws {
        guard [4,8,16].contains(attentionBits ?? 16),
              (attentionBits ?? 16) == 16 || context >= 8192 else {
            throw IEXL3Failure("Choose a 4-bit or 8-bit attention cache with at least 8,192 tokens, or use full precision.")
        }
        let s = sampling
        guard (128...65_536).contains(context), (0...2048).contains(batch), (0...8192).contains(cacheMiB),
              [0,4,5,6,8,16].contains(residentBits), s.temperature.isFinite, (0...2).contains(s.temperature),
              s.topP.isFinite, s.topP > 0, s.topP <= 1, (1...256).contains(s.topK),
              s.presencePenalty.isFinite, (-2...2).contains(s.presencePenalty),
              maxReply >= 1, maxReply <= context else { throw IEXL3Failure("Invalid generation settings.") }
    }

    fileprivate func options(predictorAvailable: Bool) throws -> IEXL3Options {
        try validate()
        var result = iexl3_defaults()
        result.context = UInt32(context)
        result.batch = UInt32(batch)
        result.cache_mib = UInt32(cacheMiB)
        result.resident_bits = UInt32(residentBits)
        if attentionBits == 4 { result.flags |= UInt32(IEXL3_KV4) }
        if attentionBits == 8 { result.flags |= UInt32(IEXL3_KV8) }
        if !bypassCache { result.flags &= ~UInt32(IEXL3_BYPASS_FILE_CACHE) }
        if !lookahead { result.flags &= ~UInt32(IEXL3_LOOKAHEAD) }
        if preparedWeights == true { result.flags |= UInt32(IEXL3_FILE_WEIGHTS) }
        if prediction == true { result.flags |= UInt32(IEXL3_MTP) }
        if prediction == nil && predictorAvailable { result.flags |= UInt32(IEXL3_AUTO_MTP) }
        return result
    }
}

public struct Telemetry: Sendable, Codable {
    public let position: Int
    public let cacheBytes: UInt64
    public let cacheReductions: UInt64?
    public let largestPromptWindow: Int?
    public let peakStagingBytes: UInt64?
    public let promptMetalBytes: UInt64?
    public let promptAvailableBytes: UInt64?
    public let attentionBytes: UInt64?
    public let boundAttentionBytes, cacheBudgetBytes, returnedCaches: UInt64?
    public let weightsBytes: UInt64
    public let mappedBytes: UInt64
    public let preparedBytes: UInt64
    public let reusedWeights: Bool
    public let footprintBytes: UInt64
    public let metalBytes: UInt64
    public let readBytes: UInt64
    public let expertBits: Double
    public let residentBits: Int
    public let promptBatch: Int
    public let tensorDispatches: UInt64?
    public let tensorPanelDispatches, foldedExpertTiles: UInt64?
    public let residencyRequests, compactDrafts: UInt64?
    public let promptCheckpointBytes: UInt64?
    public let promptRewinds: UInt64?
    public let nativeHeadBits: Double?
    public let cacheHits: UInt64
    public let cacheMisses: UInt64
    public let predictedReads: UInt64
    public let usefulPredictions: UInt64
    public let openingExperts: UInt64?
    public let proposedTokens: UInt64
    public let filteredProposals: UInt64?
    public let filteredFirst: UInt64?
    public let verifiedPairs: UInt64
    public let acceptedPairs: UInt64
    public let predictionWidth: Int
    public let verifiedTriples: UInt64
    public let acceptedTriples: UInt64
    public let verifiedQuads: UInt64
    public let acceptedQuads: UInt64
    public let draftBytes: UInt64
    public let draftSeconds: Double
    public let gpuSeconds: Double
    public let readWaitSeconds: Double

    init(_ raw: IEXL3Stats, execution: IEXL3ExecutionStats? = nil) {
        position = Int(raw.position)
        cacheBytes = raw.cache_bytes
        cacheReductions = raw.cache_reductions
        largestPromptWindow = Int(raw.prompt_window)
        peakStagingBytes = raw.staging_bytes
        promptMetalBytes = raw.prompt_metal_bytes
        promptAvailableBytes = raw.prompt_room_bytes
        attentionBytes = raw.kv_bytes
        boundAttentionBytes = execution?.bound_kv_bytes
        cacheBudgetBytes = execution?.cache_budget_bytes
        returnedCaches = execution?.returned_caches
        weightsBytes = raw.weights_bytes
        mappedBytes = raw.mapped_bytes
        tensorDispatches = raw.tensor_dispatches
        tensorPanelDispatches = execution?.panel_dispatches
        foldedExpertTiles = execution?.folded_expert_tiles
        residencyRequests = execution?.residency_requests
        compactDrafts = execution?.compact_drafts
        promptCheckpointBytes = raw.prompt_bytes
        promptRewinds = raw.prompt_rewinds
        preparedBytes = raw.prepared_bytes
        reusedWeights = raw.reused_weights != 0
        footprintBytes = raw.footprint_bytes
        metalBytes = raw.working_bytes
        readBytes = raw.bytes_read
        expertBits = Double(raw.expert_half_bits) / 2
        residentBits = Int(raw.resident_bits)
        promptBatch = Int(raw.batch)
        nativeHeadBits = raw.head_half_bits == 0 ? nil : Double(raw.head_half_bits) / 2
        cacheHits = raw.cache_hits
        cacheMisses = raw.cache_misses
        predictedReads = raw.predicted_reads
        usefulPredictions = raw.useful_predictions
        openingExperts = raw.opening_experts
        proposedTokens = raw.proposals
        filteredProposals = raw.filtered_proposals
        filteredFirst = raw.filtered_first
        verifiedPairs = raw.verified_pairs
        acceptedPairs = raw.accepted_pairs
        predictionWidth = Int(raw.prediction_width)
        verifiedTriples = raw.verified_triples
        acceptedTriples = raw.accepted_triples
        verifiedQuads = raw.verified_quads
        acceptedQuads = raw.accepted_quads
        draftBytes = raw.draft_bytes
        draftSeconds = raw.draft_seconds
        gpuSeconds = raw.gpu_seconds
        readWaitSeconds = raw.read_wait_seconds
    }
}

public struct Reply: Sendable, Codable {
    public let text: String
    public let reasoning: String?
    public let promptTokens: Int
    public let reusedPromptTokens: Int?
    public let omittedTurns: Int
    public let tokens: Int
    public let secondsToFirst: Double
    public let decodeRate: Double
    public let limited: Bool
    public let metrics: Telemetry
    public let contextTokens: Int?
    let calls: [ToolCall]?
    public var toolCalls: [ToolCall] { calls ?? [] }
}

public enum ReplyProgress: Sendable, Equatable {
    case reading(tokens: Int, fraction: Double)
    case thinking(tokens: Int)
}

private final class LoadObserver {
    let report: @Sendable (Double) -> Void
    init(_ report: @escaping @Sendable (Double) -> Void) { self.report = report }
}

private func failure(_ e: inout IEXL3Error) -> IEXL3Failure {
    IEXL3Failure(String(cString: iexl3_error_text(&e)))
}

final class Native: @unchecked Sendable {
    private let pointer: OpaquePointer
    init(directory: URL, library: URL?, settings: Settings, predictorAvailable: Bool = false,
         progress: @escaping @Sendable (Double) -> Void) throws {
        let options = try settings.options(predictorAvailable: predictorAvailable)
        var e = IEXL3Error()
        let observer = LoadObserver(progress)
        let raw = withExtendedLifetime(observer) {
            iexl3_open(directory.path, library?.path, options, { context, done, count in
                guard let context else { return 1 }
                Unmanaged<LoadObserver>.fromOpaque(context).takeUnretainedValue().report(Double(done)/Double(count))
                return Task.isCancelled ? 1 : 0
            }, Unmanaged.passUnretained(observer).toOpaque(), &e)
        }
        guard let raw else { throw failure(&e) }
        pointer = raw
    }
    deinit { iexl3_close(pointer) }
    var telemetry: Telemetry { Telemetry(iexl3_stats(pointer), execution: iexl3_execution_stats(pointer)) }
    var vocabularySize: Int { Int(iexl3_model_info(pointer).vocab_size) }
    var hiddenSize: Int { Int(iexl3_model_info(pointer).hidden_size) }
    func startCacheTrace() throws {
        var error = IEXL3Error()
        guard iexl3_start_cache_trace(pointer, &error) == 0 else { throw failure(&error) }
    }
    func replayCache(_ mib: Int) throws -> UInt64 {
        var error = IEXL3Error()
        var misses: UInt64 = 0
        guard let budget = UInt32(exactly: mib), budget > 0 else { throw IEXL3Failure("Invalid cache budget.") }
        guard iexl3_replay_cache(pointer, budget, &misses, &error) == 0 else { throw failure(&error) }
        return misses
    }
    func stagePrefix() {
        _ = iexl3_stage_prefix(pointer, { _, _, _ in
            let system = ProcessInfo.processInfo
            return Task.isCancelled || system.isLowPowerModeEnabled ||
                system.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue ? 1 : 0
        }, nil, nil)
    }
    func cancel() { iexl3_cancel(pointer) }
    func clearCancel() { iexl3_clear_cancel(pointer) }
    func prepareReply() { iexl3_prepare_reply(pointer) }
    func finishReply() { iexl3_finish_reply(pointer) }
    func requestCacheReduction() -> Bool { iexl3_request_cache_reduction(pointer) == 0 }
    func serviceCache() throws {
        var e = IEXL3Error()
        guard iexl3_service_cache(pointer, &e) == 0 else { throw failure(&e) }
    }
    func savePrompt() -> Bool { iexl3_save_prompt(pointer, nil) == 0 }
    func rewindPrompt() -> Bool { iexl3_rewind_prompt(pointer, nil) == 0 }
    func dropPrompt() { iexl3_drop_prompt(pointer) }
    func reset() throws {
        var e = IEXL3Error()
        guard iexl3_reset(pointer, &e) == 0 else { throw failure(&e) }
    }
    func feed(_ ids: [UInt32]) throws {
        var e = IEXL3Error()
        guard iexl3_eval(pointer, ids, ids.count, nil, 0, 0, &e) == 0 else { throw failure(&e) }
    }
    func prefill(_ ids: [UInt32], images: [VisionInput] = [], firstPad: Int = 0, progress: @escaping @Sendable (Double) -> Void) throws {
        var e = IEXL3Error()
        let observer = LoadObserver(progress)
        let code = withExtendedLifetime(observer) {
            let callback: IEXL3Progress = { context, done, count in
                guard let context, count > 0 else { return 1 }
                Unmanaged<LoadObserver>.fromOpaque(context).takeUnretainedValue().report(Double(done)/Double(count))
                return Task.isCancelled ? 1 : 0
            }
            let context = Unmanaged.passUnretained(observer).toOpaque()
            if images.isEmpty { return iexl3_prefill(pointer, ids, ids.count, callback, context, &e) }
            return VisionInput.withSpans(images, firstPad: firstPad) { spans in
                iexl3_prefill_vision(pointer, ids, ids.count, spans, spans.count, callback, context, &e)
            }
        }
        guard code == 0 else { throw failure(&e) }
    }
    func encodeImage(_ prepared: PreparedImage, progress: @escaping @Sendable (Double) -> Void) throws -> [UInt16] {
        var words = [UInt16](repeating: 0, count: prepared.mergedRows * hiddenSize)
        var e = IEXL3Error()
        let observer = LoadObserver(progress)
        let code = withExtendedLifetime(observer) {
            let context = Unmanaged.passUnretained(observer).toOpaque()
            let count = words.count
            return prepared.rgb.withUnsafeBufferPointer { rgb in
                words.withUnsafeMutableBufferPointer { out in
                    iexl3_encode_image(pointer, rgb.baseAddress,
                                      UInt32(prepared.width), UInt32(prepared.height),
                                      out.baseAddress, count, { ctx, done, total in
                                          guard let ctx, total > 0 else { return 1 }
                                          Unmanaged<LoadObserver>.fromOpaque(ctx).takeUnretainedValue()
                                              .report(Double(done) / Double(total))
                                          return Task.isCancelled ? 1 : 0
                                      }, context, &e)
                }
            }
        }
        guard code == 0 else { throw failure(&e) }
        return words
    }
    func score(_ ids: [UInt32], logits: inout [Float]) throws {
        var e = IEXL3Error()
        let count = logits.count
        let status = logits.withUnsafeMutableBufferPointer {
            iexl3_eval(pointer, ids, ids.count, $0.baseAddress, count, 0, &e)
        }
        guard status == 0 else { throw failure(&e) }
    }
    func setPresencePenalty(_ penalty: Float, seen: [UInt32] = []) throws {
        var e = IEXL3Error()
        let status = seen.withUnsafeBufferPointer {
            iexl3_set_presence_penalty(pointer, penalty, $0.baseAddress, $0.count, &e)
        }
        guard status == 0 else { throw failure(&e) }
    }
    func sample(_ sampling: Sampling, seed: inout UInt64, mask: TokenMask? = nil) throws -> UInt32 {
        var token: UInt32 = 0
        var e = IEXL3Error()
        let status = mask?.withConstraint {
            iexl3_sample_constrained(pointer, sampling.temperature, sampling.topP, UInt32(sampling.topK),
                                    &seed, &token, $0, &e)
        } ?? iexl3_sample(pointer, sampling.temperature, sampling.topP, UInt32(sampling.topK),
                         &seed, &token, &e)
        guard status == 0 else { throw failure(&e) }
        return token
    }

    func advance(_ token: UInt32, remaining: Int, sampling: Sampling,
                 seed: inout UInt64, into ready: inout [UInt32], mask: TokenMask? = nil,
                 trace: TargetTrace? = nil) throws -> Int {
        guard trace == nil || mask == nil else { throw IEXL3Failure("Cannot trace constrained generation.") }
        let capacity = min(remaining, ready.count)
        var count: UInt32 = 0
        var e = IEXL3Error()
        let status = ready.withUnsafeMutableBufferPointer { buffer in
            if let trace {
                return withExtendedLifetime(trace) {
                    iexl3_advance_scored(pointer, token, UInt32(capacity), sampling.temperature, sampling.topP,
                                        UInt32(sampling.topK), &seed, buffer.baseAddress, &count,
                                        TargetTrace.receive, Unmanaged.passUnretained(trace).toOpaque(), &e)
                }
            }
            return mask?.withConstraint {
                iexl3_advance_constrained(pointer, token, UInt32(capacity), sampling.temperature,
                                         sampling.topP, UInt32(sampling.topK),
                                         &seed, buffer.baseAddress, &count, $0, &e)
            } ?? iexl3_advance(pointer, token, UInt32(capacity), sampling.temperature,
                              sampling.topP, UInt32(sampling.topK), &seed, buffer.baseAddress, &count, &e)
        }
        guard status == 0 else { throw failure(&e) }
        guard count > 0, count <= capacity else { throw IEXL3Failure("Invalid verification result.") }
        return Int(count)
    }
}

public struct Turn: Sendable, Codable, Equatable, Identifiable {
    public let id: UUID
    public let question: String
    public let answer: String
    public let reasoning: String?
    public let imageCount: Int?
    private let hitLimit: Bool?
    public var limited: Bool { hitLimit == true }
    private let rounds: [ToolRound]?
    private let calls: [ToolCall]?
    public var toolRounds: [ToolRound] { rounds ?? [] }
    public var toolCalls: [ToolCall] { calls ?? [] }

    public init(question: String, answer: String, limited: Bool = false,
                toolRounds: [ToolRound] = [], toolCalls: [ToolCall] = [],
                reasoning: String? = nil, imageCount: Int? = nil) {
        rounds = toolRounds.isEmpty ? nil : toolRounds
        calls = toolCalls.isEmpty ? nil : toolCalls
        id = UUID()
        self.question = question
        self.answer = answer
        self.reasoning = reasoning?.isEmpty == true ? nil : reasoning
        self.imageCount = imageCount.flatMap { $0 > 0 ? $0 : nil }
        hitLimit = limited ? true : nil
    }
}

public actor Session {
    private let core: Native
    public nonisolated let tokenizer: Tokenizer
    private var settings: Settings
    private let cacheLastPrompt: Bool
    private var savedInput: [UInt32]?
    private var seed: UInt64
    private var window: ContextWindow
    private var needsReplay = false
    private var lastImageTurn: Int?
    private var pending: UInt32?
    private var unfinished: UTF8Stream?
    private var partialGrammar: Grammar?
    private var unfinishedReasoning: UTF8Stream?
    private var inReasoning = false
    private var reasonedText = ""
    private var unfinishedReply = [UInt32]()
    private var contextSerial: UInt64 = 0
    public private(set) var completedContext: UInt64?

    private var toolStream: ToolCallStream?
    private var outstanding = [ToolCall]()
    private var inUse = false
    private var heldMemory: Task<Void, Never>?
    private static let holdLimit = Duration.seconds(10)

    public init(directory: URL, library: URL? = nil, settings: Settings = Settings(), predictorAvailable: Bool = false,
                cacheLastPrompt: Bool = false,
                progress: @escaping @Sendable (Double) -> Void = { _ in }) throws {
        self.settings = settings
        self.cacheLastPrompt = cacheLastPrompt
        seed = settings.seed
        let tokenizer = try Tokenizer(directory: directory)
        self.tokenizer = tokenizer
        window = try tokenizer.window(for: settings)
        core = try Native(directory: directory, library: library, settings: settings,
                          predictorAvailable: predictorAvailable, progress: progress)
    }

    public static var availableMemory: UInt64 { iexl3_available_memory() }
    public static func bundledLibrary(in bundle: Bundle = .main) -> URL? {
        bundle.url(forResource: "iEXL3", withExtension: "metallib")
            ?? bundle.url(forResource: "default", withExtension: "metallib")
    }
    public func prepareReply() {
        guard !inUse else { return }
        core.prepareReply()
        heldMemory?.cancel()
        heldMemory = Task { [weak self] in
            try? await Task.sleep(for: Self.holdLimit)
            if !Task.isCancelled { await self?.releaseMemory() }
        }
    }
    private func releaseMemory() {
        if !inUse { core.finishReply() }
    }
    func prepareFirstTurn() {
        if !inUse && !Task.isCancelled { core.stagePrefix() }
    }

    public var telemetry: Telemetry { core.telemetry }
    @discardableResult
    public nonisolated func requestCacheReduction() -> Bool {
        guard core.requestCacheReduction() else { return false }
        Task { try? await serviceCache() }
        return true
    }

    private func serviceCache() throws {
        defer { savedInput = nil }
        releaseMemory()
        try core.serviceCache()
    }
    public static func testGPU(library: URL? = nil) throws {
        _ = try checkedKernels(library: library)
    }

    public static func checkedKernels(library: URL? = nil) throws -> [String] {
        var e = IEXL3Error()
        var checks = IEXL3KernelChecks()
        guard iexl3_check_kernels(library?.path, &checks, &e) == 0 else { throw failure(&e) }
        var names = ["lexical", "codebook", "projection", "experts"]
        if checks.prompt_attention != 0 { names.append("promptAttention") }
        if checks.vision_attention != 0 { names.append("visionAttention") }
        if checks.folded_experts != 0 { names.append("foldedExperts") }
        if checks.draft_shortlist != 0 { names.append("draftShortlist") }
        if checks.recurrent_updates != 0 { names.append("recurrentUpdates") }
        for bits in [4, 5, 6, 8, 16] where checks.panel_bits & (1 << bits) != 0 {
            names.append("tensorPanel\(bits)")
        }
        return names
    }

    public func reset() throws {
        guard !inUse else { throw IEXL3Failure("Please stop the reply first.") }
        try core.reset()
        savedInput = nil
        window.clear()
        lastImageTurn = nil
        toolStream = nil
        outstanding = []
        seed = settings.seed
        pending = nil
        unfinished = nil
        partialGrammar = nil
        unfinishedReasoning = nil
        inReasoning = false
        reasonedText = ""
        unfinishedReply = []
        completedContext = nil
        needsReplay = false
    }

    public func updateSampling(temperature: Float, maxReply: Int) throws {
        guard !inUse else { throw IEXL3Failure("Stop the current reply first.") }
        var next = settings
        next.temperature = temperature
        next.maxReply = maxReply
        try next.validate()
        settings = next
    }

    public func updateSampling(_ sampling: Sampling, maxReply: Int? = nil) throws {
        guard !inUse else { throw IEXL3Failure("Stop the current reply first.") }
        var next = settings
        next.temperature = sampling.temperature
        next.topP = sampling.topP
        next.topK = sampling.topK
        next.presencePenalty = sampling.presencePenalty
        if let maxReply { next.maxReply = maxReply }
        try next.validate()
        settings = next
    }

    public func restore(_ turns: [Turn], variation: UInt64 = 0, reusingPrompt: Bool = false,
                        settings requested: Settings? = nil) throws {
        guard !inUse else { throw IEXL3Failure("Stop the current reply first.") }
        let next = requested ?? settings
        try next.validate()
        guard settings.reuse(with: next) != .none else {
            throw IEXL3Failure("Open another session for these model or memory settings.")
        }
        let template = try tokenizer.window(for: next)
        let restored = try template.restored(count: turns.count) { i in
            try Task.checkCancellation()
            return try tokenizer.replay(turns[i], settings: next)
        }
        var restoredGrammar: Grammar?
        if let last = turns.last, last.limited, let format = next.responseFormat {
            let answer = Tokenizer.replayedText(last.answer, calls: last.toolCalls, settings: next, unfinished: true)
            var grammar = Grammar(format.schema)
            grammar.boundedWhitespace = true
            guard answer.utf8.allSatisfy({ grammar.consume($0) }) else {
                throw IEXL3Failure("The saved answer does not match the response format.")
            }
            restoredGrammar = grammar
        }
        let deferReset = reusingPrompt && savedInput != nil && !needsReplay
        if !deferReset { try reset() }
        settings = next
        pending = nil
        unfinished = nil
        partialGrammar = restoredGrammar
        completedContext = nil
        unfinishedReply = []
        seed = settings.seed &+ variation
        window = restored
        toolStream = nil
        outstanding = restored.turns.isEmpty ? [] : turns.last?.toolCalls ?? []
        needsReplay = deferReset || !restored.turns.isEmpty
        if !restored.turns.isEmpty, turns.last?.limited == true {
            unfinished = UTF8Stream()
            unfinishedReasoning = nil
            inReasoning = false
            reasonedText = turns.last?.reasoning ?? ""
            if let last = turns.last {
                unfinishedReply = try tokenizer.answer(last.answer, last.toolCalls, settings: next, unfinished: true)
            }
        }
    }

    package static func continues(from context: UInt64?, completed: UInt64?, current: Settings, next: Settings) -> Bool {
        guard let context, context == completed else { return false }
        return current.reuse(with: next) == .conversation
    }

    public func restoreOrContinue(_ turns: [Turn], settings next: Settings, from context: UInt64?) throws {
        if !inUse, Self.continues(from: context, completed: completedContext, current: settings, next: next) {
            try next.validate()
            settings = next
            seed = next.seed
            return
        }
        try restore(turns, settings: next)
    }

    public func restore(_ chat: Conversation) throws {
        var next = settings
        next.systemPrompt = chat.systemPrompt
        next.tools = chat.tools
        try restore(chat.turns, settings: next)
    }

    public func reply(to text: String, onText: @escaping @Sendable (String) -> Void = { _ in }) async throws -> Reply {
        try await reply(to: text, onProgress: { _ in }, onText: onText)
    }

    public func reply(to text: String, onProgress: @escaping @Sendable (ReplyProgress) -> Void = { _ in },
                      onReasoning: (@Sendable (String) -> Void)? = nil,
                      onToolCall: @escaping @Sendable (ToolCall) -> Void = { _ in },
                      onText: @escaping @Sendable (String) -> Void = { _ in }) async throws -> Reply {
        try await run(text, onReasoning: onReasoning, onProgress: onProgress, onToolCall: onToolCall, onText: onText)
    }

    public func reply(toolResults: [ToolResult],
                      onProgress: @escaping @Sendable (ReplyProgress) -> Void = { _ in },
                      onReasoning: (@Sendable (String) -> Void)? = nil,
                      onToolCall: @escaping @Sendable (ToolCall) -> Void = { _ in },
                      onText: @escaping @Sendable (String) -> Void = { _ in }) async throws -> Reply {
        try await run(nil, results: toolResults, onReasoning: onReasoning, onProgress: onProgress, onToolCall: onToolCall, onText: onText)
    }

    public func encodeImage(_ imageData: Data, maxPixels: Int = 589_824,
                            progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws -> VisionInput {
        guard !inUse else { throw IEXL3Failure("A reply is already in progress.") }
        inUse = true
        defer { inUse = false }
        let engine = core
        engine.clearCancel()
        engine.finishReply()
        let prepared = try ImagePreprocessor.prepare(imageData, maxPixels: maxPixels)
        return try await withTaskCancellationHandler(operation: {
            do {
                try Task.checkCancellation()
                let words = try engine.encodeImage(prepared, progress: progress)
                try Task.checkCancellation()
                return try VisionInput(gridT: 1, gridH: prepared.gridH, gridW: prepared.gridW,
                                       embeddings: words, format: .fp16)
            } catch {
                if Task.isCancelled { throw CancellationError() }
                throw error
            }
        }, onCancel: { engine.cancel() })
    }

    public func reply(to text: String, images: [VisionInput],
                      onProgress: @escaping @Sendable (ReplyProgress) -> Void = { _ in },
                      onReasoning: (@Sendable (String) -> Void)? = nil,
                      onToolCall: @escaping @Sendable (ToolCall) -> Void = { _ in },
                      onText: @escaping @Sendable (String) -> Void = { _ in }) async throws -> Reply {
        try await run(text, images: images, onReasoning: onReasoning, onProgress: onProgress, onToolCall: onToolCall, onText: onText)
    }

    public func continueReply(onProgress: @escaping @Sendable (ReplyProgress) -> Void = { _ in },
                              onReasoning: (@Sendable (String) -> Void)? = nil,
                              onToolCall: @escaping @Sendable (ToolCall) -> Void = { _ in },
                              onText: @escaping @Sendable (String) -> Void = { _ in }) async throws -> Reply {
        guard unfinished != nil else { throw IEXL3Failure("There is no unfinished reply to continue.") }
        return try await run(nil, onReasoning: onReasoning, onProgress: onProgress, onToolCall: onToolCall, onText: onText)
    }

    package func generateReply(to text: String, onReasoning: @escaping @Sendable (String) -> Void,
                               shouldStop: @escaping @Sendable () -> Bool,
                               onToolCall: @escaping @Sendable (ToolCall) -> Void = { _ in },
                               onText: @escaping @Sendable (String) -> Void) async throws -> Reply {
        try await run(text, onReasoning: onReasoning, shouldStop: shouldStop,
                      onProgress: { _ in }, onToolCall: onToolCall, onText: onText)
    }

    package func generateReply(toolResults: [ToolResult], onReasoning: @escaping @Sendable (String) -> Void,
                               shouldStop: @escaping @Sendable () -> Bool,
                               onToolCall: @escaping @Sendable (ToolCall) -> Void = { _ in },
                               onText: @escaping @Sendable (String) -> Void) async throws -> Reply {
        try await run(nil, results: toolResults, onReasoning: onReasoning, shouldStop: shouldStop,
                      onProgress: { _ in }, onToolCall: onToolCall, onText: onText)
    }

    private func run(_ text: String?, results: [ToolResult]? = nil, images: [VisionInput] = [],
                     onReasoning: (@Sendable (String) -> Void)? = nil,
                     shouldStop: @escaping @Sendable () -> Bool = { false },
                     onProgress: @escaping @Sendable (ReplyProgress) -> Void,
                     onToolCall: @escaping @Sendable (ToolCall) -> Void,
                     onText: @escaping @Sendable (String) -> Void) async throws -> Reply {
        guard !inUse else { throw IEXL3Failure("A reply is already in progress.") }
        inUse = true
        defer { inUse = false }
        let engine = core
        engine.clearCancel()
        heldMemory?.cancel()
        defer { engine.finishReply() }
        return try await withTaskCancellationHandler(operation: {
            try generate(text, results: results, images: images, onReasoning: onReasoning,
                         shouldStop: shouldStop, onProgress: onProgress, onToolCall: onToolCall, onText: onText)
        }, onCancel: { engine.cancel() })
    }

    private func generate(_ text: String?, results: [ToolResult]?, images: [VisionInput],
                          onReasoning: (@Sendable (String) -> Void)?,
                          shouldStop: @Sendable () -> Bool,
                          onProgress: @escaping @Sendable (ReplyProgress) -> Void,
                          onToolCall: @Sendable (ToolCall) -> Void,
                          onText: @Sendable (String) -> Void) throws -> Reply {
        completedContext = nil
        let start = ProcessInfo.processInfo.systemUptime
        if images.isEmpty, let text, text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw IEXL3Failure("Enter a message.")
        }
        let continuing = text == nil && results == nil
        let prompt: [UInt32]
        if let results {
            guard unfinished == nil else { throw IEXL3Failure("Finish the reply before submitting results.") }
            prompt = try tokenizer.toolPrompt(results, calls: outstanding, effort: settings.effort)
        } else if let text {
            prompt = try tokenizer.prompt(text, first: false, effort: settings.effort, images: images)
        } else { prompt = [] }
        let plan = try text == nil ? window.planContinuation(replyLimit: settings.maxReply, appending: prompt)
                                   : window.plan(prompt: prompt, replyLimit: settings.maxReply)
        let retainedImage = lastImageTurn.map { $0 >= plan.start } ?? false
        if retainedImage && (needsReplay || plan.start > 0) {
            throw IEXL3Failure("Replaying this conversation requires the original images. Reset and resend them.")
        }
        let limit = min(plan.available, settings.maxReply)
        let oldSeed = seed
        do {
            try Task.checkCancellation()
            var input = prompt
            var reused = false
            if needsReplay || plan.start > 0 || window.turns.isEmpty {
                input = window.replay(plan, prompt: prompt)
                if needsReplay || plan.start > 0 {
                    if images.isEmpty, !continuing, let savedInput, input == savedInput, core.rewindPrompt() {
                        reused = true
                    } else {
                        try core.reset()
                        savedInput = nil
                    }
                }
            } else if let pending {
                input.insert(pending, at: 0)
            }
            let count = input.count
            if !reused {
                if !continuing, savedInput != nil {
                    core.dropPrompt()
                    savedInput = nil
                }
                let firstPad = images.isEmpty ? 0 : count - prompt.count + (prompt.firstIndex(of: 248053) ?? 0) + 1
                try core.prefill(input, images: images, firstPad: firstPad) { onProgress(.reading(tokens: count, fraction: $0)) }
                let contextLength = settings.context - plan.available
                if cacheLastPrompt, images.isEmpty, !retainedImage, !continuing, contextLength >= 128, core.savePrompt() {
                    savedInput = count == contextLength ? input : window.replay(plan, prompt: prompt)
                }
            }
            var replyTokens: [UInt32] = []
            var stream = continuing ? (unfinished ?? UTF8Stream()) : UTF8Stream()
            var first = start
            var content = ""
            var calls = [ToolCall]()
            var parser: ToolCallStream?
            if settings.responseFormat == nil {
                parser = continuing ? toolStream : nil
                if parser == nil, !settings.tools.isEmpty { parser = ToolCallStream(tools: settings.tools, hidesReasoning: false) }
            }
            @discardableResult
            func emit(_ bytes: Data, final: Bool = false) -> Bool {
                var emittedText = false
                if let events = parser?.push(bytes, final: final) {
                    for event in events {
                        switch event {
                        case .text(let piece): content += piece; onText(piece); emittedText = true
                        case .call(let call): calls.append(call); onToolCall(call)
                        }
                    }
                } else {
                    let piece = stream.push(bytes, final: final)
                    if !piece.isEmpty { content += piece; onText(piece); emittedText = true }
                }
                return emittedText
            }
            var ended = false
            var reasoning = continuing ? inReasoning : settings.effort != .off
            let mask = settings.responseFormat.map {
                TokenMask($0.schema, index: tokenizer.vocabularyIndex(), reasoning: reasoning,
                          continuing: continuing ? partialGrammar : nil, vocab: core.vocabularySize)
            }
            var thought = continuing ? (unfinishedReasoning ?? UTF8Stream()) : UTF8Stream()
            var reasoningText = continuing ? reasonedText : ""
            var hiddenTokens = 0
            let sampling = settings.sampling
            try core.setPresencePenalty(sampling.presencePenalty, seen: continuing ? unfinishedReply : [])
            var ready = [UInt32](repeating: 0, count: Int(IEXL3_MAX_BLOCK))
            ready[0] = try core.sample(sampling, seed: &seed, mask: mask)
            var next = 0, end = 1
            for index in 0..<limit {
                try Task.checkCancellation()
                let token = ready[next]
                next += 1
                if index == 0 { first = ProcessInfo.processInfo.systemUptime }
                if token == Tokenizer.end || token == Tokenizer.endMessage {
                    ended = true
                    break
                }
                replyTokens.append(token)
                if token == Tokenizer.endThink {
                    reasoning = false
                    if let onReasoning {
                        let tail = thought.push(Data(), final: true)
                        if !tail.isEmpty { reasoningText += tail; onReasoning(tail) }
                    }
                } else if token == Tokenizer.think { reasoning = true }
                else if reasoning {
                    if let onReasoning {
                        let piece = thought.push(tokenizer.bytes(for: token))
                        if !piece.isEmpty { reasoningText += piece; onReasoning(piece) }
                    }
                    hiddenTokens += 1
                    if hiddenTokens == 1 || hiddenTokens.isMultiple(of: 8) {
                        onProgress(.thinking(tokens: hiddenTokens))
                    }
                } else {
                    if emit(parser == nil ? tokenizer.bytes(for: token) : tokenizer.toolBytes(for: token)),
                       shouldStop() {
                        break
                    }
                }
                if next == end && index + 1 < limit {
                    end = try core.advance(token, remaining: limit - index - 1, sampling: sampling,
                                           seed: &seed, into: &ready, mask: mask)
                    next = 0
                }
            }
            try Task.checkCancellation()
            if let onReasoning {
                let tail = thought.push(Data(), final: ended)
                if !tail.isEmpty { reasoningText += tail; onReasoning(tail) }
            }
            emit(Data(), final: ended)
            if reasoning && !ended && onReasoning == nil {
                needsReplay = true
                seed = oldSeed
                throw IEXL3Failure("The reasoning budget ran out before an answer. Try a longer reply or turn reasoning off.")
            }
            window.commit(plan, prompt: prompt, answer: replyTokens, continuing: text == nil)
            if !retainedImage { lastImageTurn = nil }
            if !images.isEmpty { lastImageTurn = window.turns.count - 1 }
            toolStream = ended ? nil : parser
            outstanding = continuing ? outstanding + calls : calls
            pending = ended ? nil : replyTokens.last
            unfinished = ended ? nil : stream
            partialGrammar = ended ? nil : mask?.grammar
            unfinishedReasoning = ended ? nil : thought
            inReasoning = ended ? false : reasoning
            reasonedText = ended ? "" : reasoningText
            unfinishedReply = ended ? [] : (continuing ? unfinishedReply : []) + replyTokens
            if ended && outstanding.isEmpty {
                contextSerial &+= 1
                completedContext = contextSerial
            }
            needsReplay = !ended && next < end
            let elapsed = ProcessInfo.processInfo.systemUptime-first
            let steps = max(0, replyTokens.count - (ended ? 0 : 1))
            return Reply(text: content, reasoning: reasoningText.isEmpty ? nil : reasoningText,
                         promptTokens: count, reusedPromptTokens: reused ? count : 0,
                         omittedTurns: window.omitted, tokens: replyTokens.count,
                         secondsToFirst: first-start, decodeRate: Double(steps)/max(1e-9, elapsed),
                         limited: !ended, metrics: core.telemetry,
                         contextTokens: settings.context - plan.available, calls: calls.isEmpty ? nil : calls)
        } catch {
            needsReplay = true
            seed = oldSeed
            if Task.isCancelled { throw CancellationError() }
            throw error
        }
    }
}
