import Foundation
import os
import iEXL3Kit

struct Prompt: Sendable {
    enum Input: Sendable, Equatable {
        case user(String)
        case toolResults([ToolResult])
    }

    let history: [Turn]
    let input: Input
    let settings: Settings
    var continuation: UInt64?

    var question: String? {
        if case .user(let text) = input { return text }
        return nil
    }

    init(_ request: ChatRequest, body: Data, defaults: Settings) throws {
        var next = defaults
        next.maxReply = request.max_completion_tokens ?? request.max_tokens ?? next.maxReply
        guard (1...next.context).contains(next.maxReply),
              let effort = Reasoning(rawValue: request.reasoning_effort ?? next.effort.rawValue) else {
            throw HTTPError(400, "Invalid token limit or reasoning_effort.")
        }
        next.effort = effort
        if let temperature = request.temperature {
            guard temperature.isFinite, (0...2).contains(temperature) else {
                throw HTTPError(400, "Invalid temperature.")
            }
            next.temperature = Float(temperature)
        }
        if let topP = request.top_p {
            guard topP.isFinite, Float(topP) > 0, topP <= 1 else {
                throw HTTPError(400, "Invalid top_p.")
            }
            next.topP = Float(topP)
        }
        if let topK = request.top_k {
            guard (1...256).contains(topK) else {
                throw HTTPError(400, "Invalid top_k.")
            }
            next.topK = topK
        }
        if let penalty = request.presence_penalty {
            guard penalty.isFinite, (-2...2).contains(penalty) else {
                throw HTTPError(400, "Invalid presence_penalty.")
            }
            next.presencePenalty = Float(penalty)
        }
        next.seed = request.seed ?? next.seed

        guard request.messages.allSatisfy({ ($0.content?.utf16.count ?? 0) <= 1_000_000 }) else {
            throw HTTPError(400, "Each message must be at most 1,000,000 UTF-16 code units.")
        }
        if let tools = request.tools {
            guard Set(tools.map(\.function.name)).count == tools.count else {
                throw HTTPError(400, "Tool names must be unique.")
            }
            next.tools = try tools.map { tool in
                guard tool.type == "function", ToolCall.valid(tool.function.name) else {
                    throw HTTPError(400, "Each tool must be a function with a valid name.")
                }
                let params = tool.function.parameters ?? ["type": .string("object"), "properties": .object([:])]
                return ToolDefinition(name: tool.function.name, description: tool.function.description ?? "", parameters: params)
            }
        }
        switch request.tool_choice {
        case nil, .null, .string("auto"): break
        case .string("none"): next.tools = []
        default: throw HTTPError(400, "Only tool_choice \"auto\" or \"none\" is supported.")
        }
        switch request.response_format?.type {
        case nil, "text": next.responseFormat = nil
        case "json_object": next.responseFormat = .jsonObject
        case "json_schema":
            do {
                guard request.response_format?.json_schema?.schema != nil,
                      let schema = try JSONSchema.embedded(in: body, at: ["response_format", "json_schema", "schema"]) else {
                    throw HTTPError(400, "response_format json_schema requires a json_schema object.")
                }
                next.responseFormat = .jsonSchema(schema)
            } catch let error as IEXL3Failure { throw HTTPError(400, error.localizedDescription) }
        default: throw HTTPError(400, "Unsupported response_format type.")
        }

        var messages = request.messages[...]
        if messages.first?.role == "system" {
            guard let text = messages.removeFirst().content else {
                throw HTTPError(400, "System message requires text content.")
            }
            next.systemPrompt = text
        }
        settings = next

        var turns = [Turn]()
        while let user = messages.popFirst() {
            guard user.role == "user", let userText = user.content,
                  !userText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw HTTPError(400, "Expected a nonempty user message.")
            }
            if messages.isEmpty {
                (history, input) = (turns, .user(userText))
                return
            }
            var rounds = [ToolRound](), closed = false
            while let assistant = messages.popFirst() {
                guard assistant.role == "assistant" else { throw HTTPError(400, "Expected assistant history.") }
                if let rawCalls = assistant.tool_calls, !rawCalls.isEmpty {
                    let calls = try rawCalls.map(Self.parseToolCall)
                    var results = [ToolResult]()
                    while messages.first?.role == "tool" {
                        let msg = messages.removeFirst()
                        guard let id = msg.tool_call_id, !id.isEmpty, let body = msg.content else {
                            throw HTTPError(400, "Tool message requires tool_call_id and text content.")
                        }
                        results.append(ToolResult(toolCallID: id, content: body))
                    }
                    let callIDs = calls.map(\.id)
                    guard Set(callIDs).count == callIDs.count, results.count == calls.count,
                          Set(results.map(\.toolCallID)) == Set(callIDs) else {
                        throw HTTPError(400, "Supply exactly one tool result for each assistant tool call.")
                    }
                    if messages.isEmpty {
                        turns.append(Turn(question: userText, answer: assistant.content ?? "", toolRounds: rounds, toolCalls: calls))
                        (history, input) = (turns, .toolResults(results))
                        return
                    }
                    rounds.append(ToolRound(text: assistant.content ?? "", calls: calls, results: results))
                } else {
                    turns.append(Turn(question: userText, answer: assistant.content ?? "", toolRounds: rounds))
                    closed = true
                    break
                }
            }
            if !closed { throw HTTPError(400, "Expected assistant reply after tool results.") }
        }
        throw HTTPError(400, "End messages with a user question or tool result.")
    }

    private static func parseToolCall(_ call: OpenAIToolCall) throws -> ToolCall {
        guard call.type == "function", !call.id.isEmpty, ToolCall.valid(call.function.name) else {
            throw HTTPError(400, "Invalid assistant tool_call entry.")
        }
        guard let parsed = ToolCall.parse(id: call.id, name: call.function.name, arguments: call.function.arguments),
              parsed.arguments.keys.allSatisfy(ToolCall.valid) else {
            throw HTTPError(400, "Tool call arguments must be a JSON object string with valid parameter names.")
        }
        return parsed
    }
}

struct Usage: Sendable {
    let prompt, completion: Int, limited: Bool
    var context: UInt64? = nil
    var json: [String: Int] {
        ["prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion]
    }
}

enum Piece: Sendable {
    case content(String), reasoning(String), toolCall(ToolCall)
}

protocol Inference: Sendable {
    func generate(_ prompt: Prompt, emit: @escaping @Sendable (Piece) -> Bool) async throws -> Usage
}

extension Session: Inference {
    func generate(_ prompt: Prompt, emit: @escaping @Sendable (Piece) -> Bool) async throws -> Usage {
        let stopped = OSAllocatedUnfairLock(initialState: false)
        try restoreOrContinue(prompt.history, settings: prompt.settings, from: prompt.continuation)
        try Task.checkCancellation()
        let onReasoning: @Sendable (String) -> Void = { _ = emit(.reasoning($0)) }
        let shouldStop: @Sendable () -> Bool = { stopped.withLock { $0 } }
        let onToolCall: @Sendable (ToolCall) -> Void = { _ = emit(.toolCall($0)) }
        let onText: @Sendable (String) -> Void = { if emit(.content($0)) { stopped.withLock { $0 = true } } }
        let reply: Reply = switch prompt.input {
        case .user(let question):
            try await generateReply(to: question, onReasoning: onReasoning, shouldStop: shouldStop, onToolCall: onToolCall, onText: onText)
        case .toolResults(let results):
            try await generateReply(toolResults: results, onReasoning: onReasoning, shouldStop: shouldStop, onToolCall: onToolCall, onText: onText)
        }
        return Usage(prompt: reply.contextTokens ?? reply.promptTokens, completion: reply.tokens,
                     limited: reply.limited, context: completedContext)
    }
}

struct StopFilter: Sendable {
    private struct Pattern: Sendable {
        let scalars: [Unicode.Scalar]
        var fallback: [Int], matched = 0

        init(_ value: String) {
            scalars = Array(value.unicodeScalars)
            fallback = Array(repeating: 0, count: scalars.count)
            for i in 1..<scalars.count { advance(scalars[i]); fallback[i] = matched }
            matched = 0
        }

        mutating func advance(_ scalar: Unicode.Scalar) {
            while matched > 0 && scalars[matched] != scalar { matched = fallback[matched - 1] }
            if scalars[matched] == scalar { matched += 1 }
        }
    }

    private var patterns: [Pattern]
    private var pending: ArraySlice<Unicode.Scalar> = []
    private(set) var stopped = false

    init(_ stops: [String]?) throws {
        if let stops, !(1...4).contains(stops.count) || stops.contains("") {
            throw HTTPError(400, "Use one to four nonempty stop strings.")
        }
        patterns = (stops ?? []).map(Pattern.init)
    }

    mutating func push(_ text: String) -> String {
        if stopped { return "" }
        if patterns.isEmpty { return text }
        var output = ""
        for scalar in text.unicodeScalars {
            pending.append(scalar)
            var held = 0, complete = 0
            for i in patterns.indices {
                patterns[i].advance(scalar)
                let n = patterns[i].matched
                held = max(held, n)
                if n == patterns[i].scalars.count { complete = max(complete, n) }
            }
            if complete > 0 {
                stopped = true
                output.unicodeScalars.append(contentsOf: pending.dropLast(complete))
                pending = .init()
                break
            }
            while pending.count > held { output.unicodeScalars.append(pending.removeFirst()) }
        }
        return output
    }

    mutating func flush() -> String {
        defer { pending = .init() }
        return String(String.UnicodeScalarView(pending))
    }
}

actor InferenceQueue {
    private var active = false
    private var waiting: [(UUID, CheckedContinuation<Void, Error>)] = []
    var counts: (Int, Int) { (active ? 1 : 0, waiting.count) }

    func run(_ work: @Sendable () async throws -> Void) async throws {
        try Task.checkCancellation()
        if active {
            guard waiting.count < 8 else { throw HTTPError(503, "Inference queue full.") }
            let id = UUID()
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { waiting.append((id, $0)) }
            } onCancel: { Task { await self.remove(id) } }
        }
        active = true
        defer {
            if waiting.isEmpty { active = false }
            else { waiting.removeFirst().1.resume() }
        }
        try Task.checkCancellation()
        try await work()
    }

    private func remove(_ id: UUID) {
        if let i = waiting.firstIndex(where: { $0.0 == id }) {
            waiting.remove(at: i).1.resume(throwing: CancellationError())
        }
    }
}
