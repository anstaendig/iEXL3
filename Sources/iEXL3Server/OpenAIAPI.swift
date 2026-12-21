import Foundation
import os
import iEXL3Kit

struct OpenAITool: Decodable, Sendable {
    struct Function: Decodable, Sendable {
        let name: String
        let description: String?
        let parameters: [String: JSONValue]?
    }
    let type: String, function: Function
}

func spelledAlike(_ a: String?, _ b: String?) -> Bool {
    a.map { a in b.map { a.utf8.elementsEqual($0.utf8) } ?? false } ?? (b == nil)
}

struct OpenAIToolCall: Decodable, Sendable, Equatable {
    struct Function: Decodable, Sendable, Equatable {
        let name, arguments: String
        static func == (a: Self, b: Self) -> Bool { spelledAlike(a.name, b.name) && spelledAlike(a.arguments, b.arguments) }
    }
    let id, type: String, function: Function
    static func == (a: Self, b: Self) -> Bool { spelledAlike(a.id, b.id) && spelledAlike(a.type, b.type) && a.function == b.function }
}

struct OpenAIResponseFormat: Decodable, Sendable {
    struct SchemaSpec: Decodable, Sendable {
        struct Present: Decodable, Sendable { init(from decoder: Decoder) throws {} }
        let name: String?
        let schema: Present
        let strict: Bool?
    }
    let type: String
    let json_schema: SchemaSpec?
}

struct ChatMessage: Decodable, Sendable, Equatable {
    let role: String
    let content, tool_call_id: String?
    let tool_calls: [OpenAIToolCall]?
    static func == (a: Self, b: Self) -> Bool {
        spelledAlike(a.role, b.role) && spelledAlike(a.content, b.content)
            && spelledAlike(a.tool_call_id, b.tool_call_id) && a.tool_calls == b.tool_calls
    }
}

struct StopList: Decodable, Sendable {
    let values: [String]
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        values = try (try? container.decode(String.self)).map { [$0] } ?? container.decode([String].self)
    }
}

struct ChatRequest: Decodable, Sendable {
    struct StreamOptions: Decodable, Sendable { let include_usage: Bool? }
    let model: String
    let messages: [ChatMessage]
    let temperature: Double?
    let top_p: Double?
    let top_k: Int?
    let presence_penalty: Double?
    let max_tokens, max_completion_tokens: Int?
    let seed: UInt64?
    let stop: StopList?
    let reasoning_effort: String?
    let stream: Bool?
    let stream_options: StreamOptions?
    let tools: [OpenAITool]?
    let tool_choice: JSONValue?
    let response_format: OpenAIResponseFormat?
    let functions, function_call: JSONValue?
}

actor CompletionMemory {
    private struct Served { let messages: [ChatMessage]; let completion: String; let settings: Settings; let context: UInt64 }
    private var last: Served?

    func continuation(of messages: [ChatMessage], settings: Settings, question: String?) -> UInt64? {
        guard let last, let question, last.settings.reuse(with: settings) == .conversation,
              messages.count == last.messages.count + 2,
              Array(messages.dropLast(2)) == last.messages else { return nil }
        let echo = ChatMessage(role: "assistant", content: last.completion, tool_call_id: nil, tool_calls: nil)
        let tail = messages[messages.count - 1]
        guard messages[messages.count - 2] == echo, tail.role == "user", spelledAlike(tail.content, question),
              tail.tool_call_id == nil, tail.tool_calls == nil else { return nil }
        return last.context
    }

    func remember(_ messages: [ChatMessage], _ completion: String, _ settings: Settings, context: UInt64?) {
        last = context.map { Served(messages: messages, completion: completion, settings: settings, context: $0) }
    }
}

struct OpenAIAPI: Sendable {
    let model: String
    let settings: Settings
    let cacheBytes: UInt64
    let predictionWidth: Int
    let backend: any Inference
    let queue = InferenceQueue()
    private let memory = CompletionMemory()

    typealias Send = @Sendable (Data) async throws -> Void

    func handle(_ request: HTTPRequest, send: @escaping Send) async throws {
        guard HostPolicy.acceptable(request.host) else {
            throw HTTPError(403, "Host must be an IP address or localhost.")
        }
        switch request.path {
        case "/health":
            guard request.method == "GET" else { throw HTTPError(405, "Use GET.", allow: "GET") }
            let (active, queued) = await queue.counts
            try await send(Wire.response(status: 200, body: jsonData([
                "status": "ok", "model": model, "context": settings.context, "cache_bytes": cacheBytes,
                "prediction_width": predictionWidth, "active": active, "queued": queued
            ])))
        case "/v1/models":
            guard request.method == "GET" else { throw HTTPError(405, "Use GET.", allow: "GET") }
            let entry: [String: Any] = ["id": model, "object": "model", "created": 0, "owned_by": "iexl3"]
            try await send(Wire.response(status: 200, body: jsonData(["object": "list", "data": [entry]])))
        case "/v1/chat/completions":
            guard request.method == "POST" else { throw HTTPError(405, "Use POST.", allow: "POST") }
            guard let type = request.contentType?.lowercased().split(separator: ";", omittingEmptySubsequences: false).first?.trimmingCharacters(in: .whitespaces),
                  type == "application/json" else {
                throw HTTPError(415, "Use Content-Type: application/json.")
            }
            guard let chat = try? JSONDecoder().decode(ChatRequest.self, from: request.body) else {
                throw HTTPError(400, "Invalid chat JSON. Supply model and text messages.")
            }
            guard chat.model == model else { throw HTTPError(404, "Model not loaded.") }
            guard chat.functions == nil, chat.function_call == nil else {
                throw HTTPError(400, "functions and function_call are unsupported. Use tools.")
            }
            let prompt = try Prompt(chat, body: request.body, defaults: settings)
            guard prompt.settings.responseFormat == nil || (chat.stop?.values ?? []).isEmpty else {
                throw HTTPError(400, "stop cannot be combined with a json_object or json_schema response_format.")
            }
            let filter = try StopFilter(chat.stop?.values)
            do {
                try await queue.run {
                    var candidate = prompt
                    candidate.continuation = await self.memory.continuation(of: chat.messages, settings: prompt.settings,
                                                                            question: prompt.question)
                    let request = candidate
                    try await self.complete(chat, prompt: request, filter: filter, send: send)
                }
            } catch let error as IEXL3Failure where error.contextExhausted {
                throw HTTPError(400, error.localizedDescription)
            }
        default: throw HTTPError(404, "Unknown endpoint.")
        }
    }

    private enum Event: Sendable { case piece(Piece), finished(Usage, Bool) }

    private func produce(_ prompt: Prompt, _ filter: StopFilter,
                         _ sink: AsyncThrowingStream<Event, Error>.Continuation) async {
        let state = OSAllocatedUnfairLock(initialState: filter)
        do {
            let usage = try await backend.generate(prompt) { piece in
                state.withLock { filter in
                    guard !filter.stopped else { return true }
                    switch piece {
                    case .reasoning, .toolCall: sink.yield(.piece(piece))
                    case .content(let text):
                        let visible = filter.push(text)
                        if !visible.isEmpty { sink.yield(.piece(.content(visible))) }
                    }
                    return filter.stopped
                }
            }
            state.withLock { filter in
                let tail = filter.flush()
                if !tail.isEmpty { sink.yield(.piece(.content(tail))) }
                sink.yield(.finished(usage, filter.stopped))
            }
            sink.finish()
        } catch { sink.finish(throwing: error) }
    }

    private func complete(_ chat: ChatRequest, prompt: Prompt, filter: StopFilter,
                          send: @escaping Send) async throws {
        let streaming = chat.stream == true
        let includeUsage = chat.stream_options?.include_usage == true
        let base: [String: Any] = [
            "id": "chatcmpl-" + UUID().uuidString, "created": Int(Date().timeIntervalSince1970),
            "model": model, "object": streaming ? "chat.completion.chunk" : "chat.completion"
        ]
        func response(_ fields: [String: Any], reason: String? = nil, usage: Usage? = nil) -> Data {
            var json = base
            let choice: [String: Any] = ["index": 0, streaming ? "delta" : "message": fields,
                                         "finish_reason": (reason as Any?) ?? NSNull()]
            json["choices"] = streaming && usage != nil ? [] : [choice]
            if let usage { json["usage"] = usage.json }
            else if includeUsage { json["usage"] = NSNull() }
            let data = jsonData(json)
            return streaming ? Wire.event(String(decoding: data, as: UTF8.self)) : Wire.response(status: 200, body: data)
        }
        func encodedToolCall(_ call: ToolCall, index: Int? = nil) throws -> [String: Any] {
            let args = try call.argumentsJSON()
            var entry: [String: Any] = ["id": call.id, "type": "function", "function": ["name": call.name, "arguments": args]]
            if let index { entry["index"] = index }
            return entry
        }

        let (events, sink) = AsyncThrowingStream<Event, Error>.makeStream()
        async let generation: Void = produce(prompt, filter, sink)
        var started = false
        var delivered = false
        var message: [String: Any] = ["role": "assistant", "content": ""]
        var toolCalls = [[String: Any]]()
        var completion = ""
        do {
            for try await event in events {
                try Task.checkCancellation()
                if streaming && !started {
                    try await send(Wire.streamHead)
                    started = true
                    try await send(response(["role": "assistant"]))
                }
                switch event {
                case .piece(let piece):
                    switch piece {
                    case .content(let text):
                        completion += text
                        if streaming { try await send(response(["content": text])) }
                        else { message["content"] = (message["content"] as? String ?? "") + text }
                    case .reasoning(let text):
                        if streaming { try await send(response(["reasoning_content": text])) }
                        else { message["reasoning_content"] = (message["reasoning_content"] as? String ?? "") + text }
                    case .toolCall(let call):
                        let index = toolCalls.count
                        toolCalls.append(try encodedToolCall(call))
                        if streaming { try await send(response(["tool_calls": [try encodedToolCall(call, index: index)]])) }
                    }
                case .finished(let usage, let stopped):
                    let reason = usage.limited && !stopped ? "length"
                        : (!toolCalls.isEmpty && !stopped ? "tool_calls" : "stop")
                    let clean = reason == "stop" && toolCalls.isEmpty && !stopped
                    await memory.remember(chat.messages, completion, prompt.settings, context: clean ? usage.context : nil)
                    if streaming {
                        try await send(response([:], reason: reason))
                        if includeUsage { try await send(response([:], usage: usage)) }
                        delivered = true
                    } else {
                        if !toolCalls.isEmpty {
                            message["tool_calls"] = toolCalls
                            if (message["content"] as? String)?.isEmpty == true { message["content"] = NSNull() }
                        }
                        try await send(response(message, reason: reason, usage: usage))
                        delivered = true
                    }
                }
            }
            if !delivered { try Task.checkCancellation() }
            await generation
        } catch {
            if !delivered { await memory.remember(chat.messages, completion, prompt.settings, context: nil) }
            guard started else { throw error }
            guard !Task.isCancelled else { return }
            let failure = HTTPError(500, "Generation failed.")
            try? await send(Wire.event(String(decoding: failure.json, as: UTF8.self)))
        }
        if started { try? await send(Wire.event("[DONE]") + Wire.end) }
    }
}
