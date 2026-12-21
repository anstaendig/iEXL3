import Foundation
import Network
import iEXL3Kit

package func writeStderr(_ text: String) { FileHandle.standardError.write(Data(text.utf8)) }

struct HTTPError: Error {
    let status: Int, message: String, allow: String?

    init(_ status: Int, _ message: String, allow: String? = nil) {
        (self.status, self.message, self.allow) = (status, message, allow)
    }

    var json: Data {
        let type = status >= 500 ? "server_error" : "invalid_request_error"
        return jsonData(["error": ["message": message, "type": type, "code": "http_\(status)"]])
    }
}

func jsonData(_ object: [String: Any]) -> Data {
    try! JSONSerialization.data(withJSONObject: object)
}

struct HTTPRequest: Sendable {
    let method, path: String
    let host: String?
    let contentType: String?
    let body: Data
}

struct HTTPParser {
    private var bytes = Data()
    private var head: (method: String, path: String, host: String?, contentType: String?, length: Int)?
    private static let separator = Data("\r\n\r\n".utf8)
    private static let headerLimit = 16384

    mutating func append(_ data: Data) throws -> HTTPRequest? {
        let start = max(0, bytes.count - 3)
        bytes.append(data)
        if head == nil {
            guard let end = bytes.range(of: Self.separator, in: start..<bytes.count) else {
                if bytes.count > Self.headerLimit { throw HTTPError(413, "Headers too large.") }
                return nil
            }
            guard end.upperBound <= Self.headerLimit else { throw HTTPError(413, "Headers too large.") }
            let raw = bytes[..<end.lowerBound]
            guard raw.allSatisfy({ (32...126).contains($0) || [9, 10, 13].contains($0) }) else {
                throw HTTPError(400, "Invalid header bytes.")
            }
            let lines = String(decoding: raw, as: UTF8.self).components(separatedBy: "\r\n")
            let request = lines[0].components(separatedBy: " ")
            guard request.count == 3, request[2] == "HTTP/1.1", request[1].hasPrefix("/"),
                  !request[0].isEmpty, request[0].allSatisfy(\.isUppercase),
                  !request[1].contains(where: \.isWhitespace) else {
                throw HTTPError(400, "Invalid HTTP/1.1 request line.")
            }
            var length: Int?
            var host: String?
            var contentType: String?
            for line in lines.dropFirst() {
                guard let colon = line.firstIndex(of: ":"), colon != line.startIndex,
                      line[..<colon].allSatisfy({ $0.isLetter || $0.isNumber || "!#$%&'*+-.^_`|~".contains($0) }),
                      !line.contains(where: \.isNewline) else { throw HTTPError(400, "Invalid header.") }
                let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                switch line[..<colon].lowercased() {
                case "transfer-encoding", "expect":
                    throw HTTPError(400, "Use Content-Length without Transfer-Encoding or Expect.")
                case "host":
                    guard host == nil else { throw HTTPError(400, "Duplicate Host header.") }
                    host = value
                case "content-type":
                    guard contentType == nil else { throw HTTPError(400, "Duplicate Content-Type header.") }
                    contentType = value
                case "content-length":
                    guard length == nil, !value.isEmpty, value.allSatisfy(\.isNumber) else {
                        throw HTTPError(400, "Invalid or duplicate Content-Length.")
                    }
                    guard let n = Int(value), n <= 1 << 20 else { throw HTTPError(413, "Body exceeds 1 MiB.") }
                    length = n
                default: break
                }
            }
            head = (request[0], String(request[1].prefix { $0 != "?" }), host, contentType, length ?? 0)
            bytes = Data(bytes[end.upperBound...])
        }
        guard let head, bytes.count >= head.length else { return nil }
        guard bytes.count == head.length else { throw HTTPError(400, "Unexpected bytes after request.") }
        return HTTPRequest(method: head.method, path: head.path, host: head.host, contentType: head.contentType, body: bytes)
    }
}

enum Wire {
    static func response(status: Int, body: Data, allow: String? = nil) -> Data {
        let phrase = switch status {
        case 200: "OK"
        case 400: "Bad Request"
        case 403: "Forbidden"
        case 404: "Not Found"
        case 405: "Method Not Allowed"
        case 413: "Content Too Large"
        case 415: "Unsupported Media Type"
        case 500: "Internal Server Error"
        case 503: "Service Unavailable"
        default: "Unknown"
        }
        var head = "HTTP/1.1 \(status) \(phrase)\r\n"
        if let allow { head += "Allow: \(allow)\r\n" }
        head += "Content-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        return Data(head.utf8) + body
    }

    static let streamHead = Data((
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" +
        "Connection: close\r\nTransfer-Encoding: chunked\r\n\r\n"
    ).utf8)

    static func event(_ json: String) -> Data {
        let payload = "data: \(json)\n\n"
        return Data("\(String(payload.utf8.count, radix: 16))\r\n\(payload)\r\n".utf8)
    }

    static let end = Data("0\r\n\r\n".utf8)
}

enum HostPolicy {
    static func acceptable(_ host: String?) -> Bool {
        guard let host, !host.isEmpty else { return false }
        var name = host.lowercased()
        var port: Substring?
        if name.hasPrefix("[") {
            guard let close = name.firstIndex(of: "]") else { return false }
            let tail = name[name.index(after: close)...]
            guard tail.isEmpty || tail.hasPrefix(":") else { return false }
            port = tail.isEmpty ? nil : tail.dropFirst()
            name = String(name[name.index(after: name.startIndex)..<close])
            guard IPv6Address(name) != nil else { return false }
        } else if let colon = name.firstIndex(of: ":") {
            port = name[name.index(after: colon)...]
            guard !port!.contains(":") else { return false }
            name = String(name[..<colon])
        }
        if let port {
            guard !port.isEmpty, port.allSatisfy(\.isASCII), port.allSatisfy(\.isNumber), let number = UInt16(port), number > 0 else {
                return false
            }
        }
        return name == "localhost" || IPv4Address(name) != nil || IPv6Address(name) != nil
    }
}

struct BindAddress {
    let host: NWEndpoint.Host
    let port: NWEndpoint.Port
    let loopback: Bool

    init(_ options: [String]) throws {
        var ip = "127.0.0.1", number: UInt16 = 8080, args = options[...], seen = Set<String>()
        while let flag = args.popFirst() {
            guard seen.insert(flag).inserted, let value = args.popFirst() else { throw IEXL3Failure("Usage: iexl3 --serve MODEL_DIRECTORY [--host IP] [--port PORT]") }
            switch flag {
            case "--host": ip = value
            case "--port":
                guard let n = UInt16(value), n > 0 else { throw IEXL3Failure("Use port 1...65535.") }
                number = n
            default: throw IEXL3Failure("Usage: iexl3 --serve MODEL_DIRECTORY [--host IP] [--port PORT]")
            }
        }
        if let v4 = IPv4Address(ip) {
            (host, loopback) = (.ipv4(v4), v4.rawValue.first == 127)
        } else if let v6 = IPv6Address(ip) {
            (host, loopback) = (.ipv6(v6), v6 == .loopback)
        } else {
            throw IEXL3Failure("Use a numeric IPv4 or IPv6 host.")
        }
        port = NWEndpoint.Port(rawValue: number)!
    }
}

package actor Server {
    private let listener: NWListener
    private let api: OpenAIAPI
    private var clients = [UUID: Task<Void, Never>]()
    private var stopped = false
    private let ready = AsyncThrowingStream<UInt16, Error>.makeStream()
    private let finished = AsyncThrowingStream<Void, Error>.makeStream()
    private var connections = 0

    init(api: OpenAIAPI, host: NWEndpoint.Host = .ipv4(.loopback), port: NWEndpoint.Port = .any) throws {
        self.api = api
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: host, port: port)
        listener = try NWListener(using: parameters)
    }

    func start() async throws -> UInt16 {
        let (port, stop) = (ready.continuation, finished.continuation)
        listener.stateUpdateHandler = { [weak listener] state in
            switch state {
            case .ready:
                if let number = listener?.port { port.yield(number.rawValue) }
                port.finish()
            case .failed(let error): port.finish(throwing: error); stop.finish(throwing: error)
            case .cancelled: port.finish(); stop.finish()
            default: break
            }
        }
        listener.newConnectionHandler = { [weak self] connection in
            Task {
                guard let self else { connection.cancel(); return }
                await self.accept(connection)
            }
        }
        listener.start(queue: .global())
        for try await port in ready.stream { return port }
        throw CancellationError()
    }

    func waitUntilStopped() async throws {
        for try await _ in finished.stream {}
    }

    private func accept(_ connection: NWConnection) {
        guard !stopped, connections < 64 else { connection.cancel(); return }
        connections += 1
        let id = UUID()
        clients[id] = Task {
            await Client(socket: connection).run(api)
            clients[id] = nil
            connections -= 1
        }
    }

    func stop() async {
        stopped = true
        listener.cancel()
        let tasks = Array(clients.values)
        for task in tasks { task.cancel() }
        for task in tasks { await task.value }
    }

    package static func serve(_ args: [String], library: URL, settings: Settings) async throws {
        let bind = try BindAddress(Array(args.dropFirst(2)))
        if !bind.loopback {
            writeStderr("WARNING: Non-loopback HTTP exposes unauthenticated inference and unencrypted prompts.\n")
        }
        let folder = URL(fileURLWithPath: args[1])
        let profile = try? Model.identify(folder: folder)
        let modelID = profile?.id ?? folder.lastPathComponent
        let session = try Session(directory: folder, library: library, settings: settings,
                                  predictorAvailable: profile?.hasPredictor(in: folder) ?? false)
        let metrics = await session.telemetry
        let api = OpenAIAPI(model: modelID, settings: settings, cacheBytes: metrics.cacheBytes,
                            predictionWidth: metrics.predictionWidth, backend: session)
        let server = try Server(api: api, host: bind.host, port: bind.port)
        let sources = [SIGINT, SIGTERM].map { number in
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
            source.setEventHandler { Task { await server.stop() } }
            source.resume()
            return source
        }
        defer { for source in sources { source.cancel() } }
        do {
            let port = try await server.start()
            writeStderr("Serving \(modelID) on \(bind.host) port \(port)\n")
            try await server.waitUntilStopped()
        } catch {
            await server.stop()
            throw error
        }
        await server.stop()
    }
}

private struct Client: Sendable {
    let socket: NWConnection

    func run(_ api: OpenAIAPI) async {
        socket.start(queue: .global())
        defer { socket.cancel() }
        await withTaskCancellationHandler {
            do {
                let request = try await read()
                let work = Task { try await api.handle(request, send: send) }
                socket.receive(minimumIncompleteLength: 1, maximumLength: 1) { _, _, _, _ in work.cancel() }
                try await withTaskCancellationHandler { try await work.value } onCancel: { work.cancel() }
            } catch {
                guard !Task.isCancelled, !(error is CancellationError) else { return }
                let failure = error as? HTTPError ?? HTTPError(500, "Inference failed.")
                try? await send(Wire.response(status: failure.status, body: failure.json, allow: failure.allow))
            }
        } onCancel: { socket.cancel() }
    }

    private func withDeadline<T: Sendable>(_ body: () async throws -> T) async throws -> T {
        let timeout = Task { try await Task.sleep(for: .seconds(30)); socket.cancel() }
        defer { timeout.cancel() }
        return try await body()
    }

    private func read() async throws -> HTTPRequest {
        try await withDeadline {
            var parser = HTTPParser()
            while true {
                try Task.checkCancellation()
                let data: Data = try await withCheckedThrowingContinuation { continuation in
                    socket.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, _, error in
                        if let data, !data.isEmpty { continuation.resume(returning: data) }
                        else { continuation.resume(throwing: error ?? HTTPError(400, "Incomplete request.")) }
                    }
                }
                if let request = try parser.append(data) { return request }
            }
        }
    }

    private func send(_ data: Data) async throws {
        try Task.checkCancellation()
        try await withDeadline {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                socket.send(content: data, completion: .contentProcessed { error in
                    if let error { continuation.resume(throwing: error) } else { continuation.resume() }
                })
            }
        }
    }
}
