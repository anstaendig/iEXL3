import Foundation
import iEXL3Kit
import Testing
@testable import iEXL3Server

@Test func framingStopsAndConfig() throws {
    var parser = HTTPParser()
    let bytes = Data("POST /path?query HTTP/1.1\r\ncOntEnt-LenGth: 4\r\n\r\n🙂".utf8)
    for byte in bytes.dropLast() { #expect(try parser.append(Data([byte])) == nil) }
    let req = try #require(try parser.append(bytes.suffix(1)))
    #expect(req.method == "POST" && req.path == "/path" && req.body == Data("🙂".utf8))
    for (header, expected) in [("Content-Length: -1", 400), ("Content-Length: 1\r\nContent-Length: 1", 400),
                               ("Transfer-Encoding: chunked", 400), ("Content-Length : 1", 400),
                               ("Content-Length: 1048577", 413), ("X: " + String(repeating: "a", count: 16384), 413)] {
        do { var bad = HTTPParser(); _ = try bad.append(Data("POST / HTTP/1.1\r\n\(header)\r\n\r\n".utf8)); Issue.record() }
        catch let error as HTTPError { #expect(error.status == expected) }
    }
    let framed = String(decoding: Wire.response(status: 200, body: Data(#"{"ok":true}"#.utf8)), as: UTF8.self)
    let sse = String(decoding: Wire.streamHead + Wire.event(#"{"a":1}"#) + Wire.end, as: UTF8.self)
    #expect(framed.hasPrefix("HTTP/1.1 200 OK\r\n") && framed.hasSuffix("\r\n\r\n{\"ok\":true}"))
    #expect(sse.contains("Transfer-Encoding: chunked\r\n") && sse.contains("f\r\ndata: {\"a\":1}\n\n\r\n0\r\n\r\n"))
    var filter = try StopFilter(["aaab", "🙂x"]), unicode = try StopFilter(["🙂x", "🙂y"]), partial = try StopFilter(["END"])
    #expect(filter.push("aa") == "" && filter.push("aa") == "a" && filter.push("bsecret") == "" && filter.stopped)
    #expect(unicode.push("a🙂") == "a" && unicode.push("xafter") == "" && unicode.stopped && partial.push("HiEN") == "Hi" && partial.flush() == "EN")
    #expect(throws: HTTPError.self) { try StopFilter([""]) }
    #expect(try BindAddress([]).loopback && BindAddress([]).port.rawValue == 8080 && !BindAddress(["--host", "0.0.0.0"]).loopback)
    #expect(throws: IEXL3Failure.self) { try BindAddress(["--port", "0"]) }
    #expect(HostPolicy.acceptable("127.0.0.1:8080") && HostPolicy.acceptable("localhost") && HostPolicy.acceptable("[::1]:80")
            && HostPolicy.acceptable("192.168.1.5") && HostPolicy.acceptable("LOCALHOST"))
    for malformed in ["[localhost]", "[::1]:80:90", ":::80", "::1:8080", "::1", "[::1]x", "localhost:999999", "localhost:0", "127.0.0.1:", "localhost:٨٠"] {
        #expect(!HostPolicy.acceptable(malformed))
    }
    #expect(!HostPolicy.acceptable(nil) && !HostPolicy.acceptable("") && !HostPolicy.acceptable("evil.example")
            && !HostPolicy.acceptable("evil.example:8080") && !HostPolicy.acceptable("localhost.evil.example") && !HostPolicy.acceptable("[::1"))
}

private actor Mock: Inference {
    var calls = [String](), lastPrompt: Prompt?, cancelled = 0, active = 0, peak = 0
    var completed: UInt64?, serial: UInt64 = 0, continued = false, settings: Settings?
    func generate(_ prompt: Prompt, emit: @escaping @Sendable (Piece) -> Bool) async throws -> Usage {
        lastPrompt = prompt
        continued = Session.continues(from: prompt.continuation, completed: completed,
                                      current: settings ?? prompt.settings, next: prompt.settings)
        completed = nil
        settings = prompt.settings
        func finish() -> Usage { serial += 1; completed = serial; return Usage(prompt: 7, completion: 4, limited: false, context: serial) }
        switch prompt.input {
        case .user(let text): calls.append(text)
        case .toolResults(let results): calls.append("tool:\(results.map(\.content).joined(separator: ","))")
        }
        active += 1; peak = max(active, peak); defer { active -= 1 }
        if prompt.question == "fail" { throw IEXL3Failure("private detail") }
        if prompt.question == "context_full" { throw IEXL3Failure("This chat is full. Increase the context.", contextExhausted: true) }
        if prompt.question == "clean" { _ = emit(.content("Done")); return finish() }
        if prompt.question == "other" { _ = emit(.content("Other")); return finish() }
        if prompt.question == "call_tool" {
            _ = emit(.toolCall(ToolCall(id: "call_1", name: "weather", arguments: ["city": .string("Helsinki")])))
            return Usage(prompt: 9, completion: 5, limited: false)
        }
        if case .toolResults(let r) = prompt.input { _ = emit(.content("Answer: \(r[0].content)")); return Usage(prompt: 12, completion: 3, limited: false) }
        _ = emit(.reasoning("plan"))
        if prompt.question == "wait" { do { try await Task.sleep(for: .seconds(15)) } catch { cancelled += 1; throw error } }
        for text in ["Hi E", "N", "Dhidden"] where emit(.content(text)) { break }
        return Usage(prompt: 7, completion: 4, limited: true)
    }
}

private struct Fixture: Sendable {
    let port: UInt16, mock: Mock, api: OpenAIAPI, server: Server
    func req(_ path: String = "/v1/chat/completions", _ body: String? = nil) -> URLRequest {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!, timeoutInterval: 5)
        if let body { r.httpMethod = "POST"; r.httpBody = Data(body.utf8); r.setValue("application/json", forHTTPHeaderField: "Content-Type") }
        return r
    }
    func chat(_ text: String, stream: Bool = false) -> URLRequest {
        req("/v1/chat/completions", #"{"model":"mock","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"\#(text)"}],"stream":\#(stream),"stream_options":{"include_usage":true},"stop":"END"}"#)
    }
    func json(_ request: URLRequest, _ status: Int = 200) async throws -> [String: Any] {
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == status)
        let obj = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        if status != 200, let err = obj["error"] as? [String: String] {
            #expect(err["code"] == "http_\(status)" && err["message"] != "private detail")
        } else if status != 200 { Issue.record() }
        return obj
    }
    func post(_ fields: String, _ status: Int = 200) async throws -> [String: Any] {
        try await json(req("/v1/chat/completions", #"{"model":"mock",\#(fields)}"#), status)
    }
}

private func live(_ body: (Fixture) async throws -> Void) async throws {
    let mock = Mock(), api = OpenAIAPI(model: "mock", settings: Settings(), cacheBytes: 1024, predictionWidth: 3, backend: mock)
    let server = try Server(api: api)
    do { try await body(Fixture(port: try await server.start(), mock: mock, api: api, server: server)) }
    catch { await server.stop(); throw error }
    await server.stop()
}

@Test func completionsToolsAndFormats() async throws {
    try await live { f in
        let health = try await f.json(f.req("/health"))
        #expect(health["model"] as? String == "mock" && health["cache_bytes"] as? Int == 1024)
        #expect(((try await f.json(f.req("/v1/models")))["data"] as? [[String: Any]])?.first?["id"] as? String == "mock")
        let reply = try await f.json(f.chat("test")), choice = try #require((reply["choices"] as? [[String: Any]])?.first)
        #expect(choice["finish_reason"] as? String == "stop" && (reply["usage"] as? [String: Int])?["total_tokens"] == 11)
        #expect(choice["message"] as? [String: String] == ["role": "assistant", "reasoning_content": "plan", "content": "Hi "])
        #expect(await f.mock.lastPrompt?.settings.systemPrompt == "Be brief.")
        let (sseData, sseResp) = try await URLSession.shared.data(for: f.chat("test", stream: true))
        let events = String(decoding: sseData, as: UTF8.self).components(separatedBy: "\n\n")
        #expect((sseResp as? HTTPURLResponse)?.mimeType == "text/event-stream" && events.count == 7 && events.suffix(2) == ["data: [DONE]", ""])
        let tools = #"[{"type":"function","function":{"name":"weather","description":"Forecast","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#
        let toolChoice = try #require((try await f.post(#""messages":[{"role":"user","content":"call_tool"}],"tools":\#(tools),"tool_choice":"auto""#)["choices"] as? [[String: Any]])?.first)
        let toolMsg = try #require(toolChoice["message"] as? [String: Any])
        #expect(toolChoice["finish_reason"] as? String == "tool_calls" && toolMsg["content"] is NSNull)
        #expect(((toolMsg["tool_calls"] as? [[String: Any]])?.first?["function"] as? [String: String]) == ["name": "weather", "arguments": #"{"city":"Helsinki"}"#])
        let (toolSSE, _) = try await URLSession.shared.data(for: f.req("/v1/chat/completions", #"{"model":"mock","messages":[{"role":"user","content":"call_tool"}],"tools":\#(tools),"stream":true}"#))
        let toolText = String(decoding: toolSSE, as: UTF8.self)
        #expect(toolText.contains(#""id":"call_1""#) && toolText.contains(#""index":0"#) && toolText.contains(#""finish_reason":"tool_calls""#))
        let followUp = try await f.post(#""tools":\#(tools),"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Helsinki\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"3C"}]"#)
        #expect(((followUp["choices"] as? [[String: Any]])?.first?["message"] as? [String: String])?["content"] == "Answer: 3C")
        _ = try await f.post(#""tools":\#(tools),"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"bad key\":1}"}}]},{"role":"tool","tool_call_id":"call_1","content":"3C"}]"#, 400)
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}],"tools":\#(tools),"tool_choice":"none""#)
        #expect(await f.mock.lastPrompt?.settings.tools.isEmpty == true)
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}],"response_format":{"type":"text"}"#)
        #expect(await f.mock.lastPrompt?.settings.responseFormat == nil)
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}"#)
        #expect(await f.mock.lastPrompt?.settings.responseFormat == .jsonObject)
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"ans","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}}"#)
        if case .jsonSchema(let s) = await f.mock.lastPrompt?.settings.responseFormat { #expect(s.source.contains("additionalProperties")) } else { Issue.record() }
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"schema":{"title":"x","enum":[1e400,18446744073709551617]}}}"#)
        if case .jsonSchema(let s) = await f.mock.lastPrompt?.settings.responseFormat {
            #expect(s.source == #"{"title":"x","enum":[1e400,18446744073709551617]}"#)
        } else { Issue.record() }
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}]"#)
        #expect(await f.mock.lastPrompt?.settings.sampling == Sampling.recommended(for: .off))
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high""#)
        #expect(await f.mock.lastPrompt?.settings.sampling == Sampling.recommended(for: .high))
        _ = try await f.post(#""messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","temperature":0.25,"top_p":0.9,"top_k":32,"presence_penalty":1.25"#)
        #expect(await f.mock.lastPrompt?.settings.sampling == Sampling(temperature: 0.25, topP: 0.9, topK: 32, presencePenalty: 1.25))
        _ = try await f.json(f.req("/missing"), 404); _ = try await f.json(f.req(), 405); _ = try await f.json(f.chat("fail"), 500); _ = try await f.json(f.chat("context_full"), 400)
        let evil = HTTPRequest(method: "GET", path: "/health", host: "evil.example", contentType: nil, body: Data())
        do { try await f.api.handle(evil) { _ in }; Issue.record() }
        catch let error as HTTPError { #expect(error.status == 403) }
        let plain = HTTPRequest(method: "POST", path: "/v1/chat/completions", host: "127.0.0.1:8080", contentType: "text/plain",
                                body: Data(#"{"model":"mock","messages":[{"role":"user","content":"hi"}]}"#.utf8))
        do { try await f.api.handle(plain) { _ in }; Issue.record() }
        catch let error as HTTPError { #expect(error.status == 415) }
        _ = try await f.json(f.req("/v1/chat/completions", "{}"), 400); _ = try await f.json(f.req("/v1/chat/completions", #"{"model":"other","messages":[]}"#), 404)
        for bad in [#""temperature":2.1"#, #""top_p":0"#, #""top_p":1e-50"#, #""top_p":1.1"#, #""top_k":0"#, #""top_k":257"#, #""presence_penalty":2.1"#, #""presence_penalty":-2.1"#, #""max_tokens":0"#, #""stop":[]"#, #""function_call":"auto""#, #""functions":[]"#, #""tool_choice":"required""#,
                    #""tools":[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"a"}}]"#, #""response_format":{"type":"xml"}"#, #""response_format":{"type":"json_object"},"stop":"}""#, #""response_format":{"type":"json_schema","json_schema":{"schema":{"type":"bogus"}}}"#] {
            _ = try await f.post(#""messages":[{"role":"user","content":"q"}],\#(bad)"#, 400)
        }
    }
}

@Test func completionsContinueInPlace() async throws {
    try await live { f in
        func body(_ messages: String) -> String { #"{"model":"mock","messages":[\#(messages)]}"# }
        _ = try await f.json(f.req("/v1/chat/completions", body(#"{"role":"user","content":"clean"}"#)))
        #expect(await f.mock.lastPrompt?.continuation == nil)
        let second = body(#"{"role":"user","content":"clean"},{"role":"assistant","content":"Done"},{"role":"user","content":"next"}"#)
        _ = try await f.json(f.req("/v1/chat/completions", second))
        let (resumed, continued) = (await f.mock.lastPrompt?.continuation, await f.mock.continued)
        #expect(resumed == 1 && continued)
        _ = try await f.json(f.req("/v1/chat/completions", second))
        #expect(await f.mock.lastPrompt?.continuation == nil)
        _ = try await f.json(f.req("/v1/chat/completions", body(#"{"role":"user","content":"clean"}"#)))
        let edited = body(#"{"role":"user","content":"clean"},{"role":"assistant","content":"Different"},{"role":"user","content":"next"}"#)
        _ = try await f.json(f.req("/v1/chat/completions", edited))
        #expect(await f.mock.lastPrompt?.continuation == nil)
        _ = try await f.json(f.req("/v1/chat/completions", body(#"{"role":"user","content":"caf\u00e9"},{"role":"assistant","content":"Hi"},{"role":"user","content":"clean"}"#)))
        let decomposed = body(#"{"role":"user","content":"cafe\u0301"},{"role":"assistant","content":"Hi"},{"role":"user","content":"clean"},{"role":"assistant","content":"Done"},{"role":"user","content":"next"}"#)
        _ = try await f.json(f.req("/v1/chat/completions", decomposed))
        #expect(await f.mock.lastPrompt?.continuation == nil)
        var jsonp = f.req("/v1/chat/completions", body(#"{"role":"user","content":"clean"}"#))
        jsonp.setValue("application/jsonp", forHTTPHeaderField: "Content-Type")
        _ = try await f.json(jsonp, 415)
        var unnamed = f.req("/v1/chat/completions", body(#"{"role":"user","content":"clean"}"#))
        unnamed.setValue(";application/json", forHTTPHeaderField: "Content-Type")
        _ = try await f.json(unnamed, 415)
        var withParams = f.req("/v1/chat/completions", body(#"{"role":"user","content":"clean"}"#))
        withParams.setValue("application/json; charset=utf-8", forHTTPHeaderField: "Content-Type")
        _ = try await f.json(withParams)
    }
}

@Test func continuationsRejectStaleContexts() async throws {
    try await live { f in
        func body(_ messages: String) -> String { #"{"model":"mock","messages":[\#(messages)]}"# }
        let first = body(#"{"role":"user","content":"clean"}"#)
        let followUp = body(#"{"role":"user","content":"clean"},{"role":"assistant","content":"Done"},{"role":"user","content":"next"}"#)
        _ = try await f.json(f.req("/v1/chat/completions", first))
        _ = try await f.json(f.req("/v1/chat/completions", body(#"{"role":"user","content":"other"}"#)))
        _ = try await f.json(f.req("/v1/chat/completions", followUp))
        #expect(await f.mock.lastPrompt?.continuation == nil)

        _ = try await f.json(f.req("/v1/chat/completions", first))
        let (other, _) = try await URLSession.shared.bytes(for: f.chat("wait", stream: true))
        var lines = other.lines.makeAsyncIterator(); _ = try await lines.next()
        let queued = Task { _ = try await f.json(f.req("/v1/chat/completions", followUp)) }
        for _ in 0..<200 where await f.api.queue.counts.1 == 0 { try await Task.sleep(for: .milliseconds(10)) }
        #expect(await f.api.queue.counts.1 == 1)
        other.task.cancel()
        try await queued.value
        let (last, rebuilt) = (await f.mock.lastPrompt, await !f.mock.continued)
        #expect(last?.question == "next" && last?.continuation == nil && rebuilt)
    }
}

@Test func queueAndCancellation() async throws {
    func wait(_ cond: () async -> Bool) async throws {
        for _ in 0..<200 { if await cond() { return }; try await Task.sleep(for: .milliseconds(10)) }
        throw IEXL3Failure("Timed out.")
    }
    try await live { f in
        let (bytes, _) = try await URLSession.shared.bytes(for: f.chat("wait", stream: true))
        var lines = bytes.lines.makeAsyncIterator(); _ = try await lines.next()
        var pending = [Task<Int, Error>](); defer { for t in pending { t.cancel() } }
        for i in 0..<8 {
            pending.append(Task { ((try await URLSession(configuration: .ephemeral).data(for: f.chat("q\(i)")).1) as? HTTPURLResponse)?.statusCode ?? 0 })
            try await wait { await f.api.queue.counts.1 == i + 1 }
        }
        let status = try await f.json(f.req("/health"))
        #expect(status["active"] as? Int == 1 && status["queued"] as? Int == 8)
        _ = try await f.json(f.chat("overflow"), 503)
        pending[2].cancel(); try await wait { await f.api.queue.counts.1 == 7 }
        bytes.task.cancel(); try await wait { await f.mock.cancelled == 1 }
        for i in pending.indices where i != 2 { #expect(try await pending[i].value == 200) }
        #expect(await f.mock.peak == 1)
        #expect(await f.mock.calls == ["wait", "q0", "q1", "q3", "q4", "q5", "q6", "q7"])
        let (hang, _) = try await URLSession.shared.bytes(for: f.chat("wait", stream: true))
        var hangLines = hang.lines.makeAsyncIterator(); _ = try await hangLines.next()
        await f.server.stop(); hang.task.cancel()
        #expect(await f.mock.cancelled == 2)
    }
}
