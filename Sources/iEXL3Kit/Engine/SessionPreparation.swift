import Foundation
import Observation

@MainActor
public final class SessionPreparation {
    public enum State: Equatable, Sendable {
        case idle, opening(Double), ready
    }

    private struct Configuration: Equatable, Sendable {
        let directory: URL
        let settings: Settings
        let predictor: Bool

        static func == (a: Self, b: Self) -> Bool {
            a.directory == b.directory && a.predictor == b.predictor && a.settings.spelledLike(b.settings)
        }
    }

    private let slot: OpeningSlot<Configuration, Session>

    public init(library: URL? = nil, preloadExperts: Bool = false) {
        slot = OpeningSlot(whileIdle: { session in
            await session.prepareReply()
            if preloadExperts { await session.prepareFirstTurn() }
        }) { request, progress in
            try Session(directory: request.directory, library: library, settings: request.settings,
                        predictorAvailable: request.predictor, cacheLastPrompt: true,
                        progress: progress)
        }
    }

    public var state: State { slot.state }

    public func prepare(directory: URL, settings: Settings, predictorAvailable: Bool) {
        slot.begin(Configuration(directory: directory, settings: settings, predictor: predictorAvailable))
    }

    public func open(directory: URL, settings: Settings, predictorAvailable: Bool) async throws -> Session {
        try await slot.take(Configuration(directory: directory, settings: settings, predictor: predictorAvailable))
    }

    public func prepareReply() {
        slot.whenReady { await $0.prepareReply() }
    }

    func waitForPreload() async { await slot.waitForPreload() }

    public func cancel() { slot.cancel() }
    public func cancelAndWait() async { await slot.cancelAndWait() }
}

@Observable @MainActor
final class OpeningSlot<Key: Sendable & Equatable, Value: Sendable> {
    typealias Update = @Sendable (Double) -> Void
    typealias IdleWork = @Sendable (Value) async -> Void
    typealias Load = @Sendable (Key, @escaping Update) throws -> Value

    private struct Job: Sendable {
        let key: Key
        let id: UUID
        let loader: Task<Value, Error>
        var claimed = false
        var warming: Task<Void, Never>?
    }

    private let load: Load
    private let whileIdle: IdleWork?
    private let lifetime: Duration
    @ObservationIgnored private var current: Job?
    @ObservationIgnored private var retiring: Task<Void, Never>?
    @ObservationIgnored private var expiry: Task<Void, Never>?
    private(set) var state: SessionPreparation.State = .idle

    init(lifetime: Duration = .seconds(90), whileIdle: IdleWork? = nil, load: @escaping Load) {
        self.whileIdle = whileIdle
        self.lifetime = lifetime
        self.load = load
    }

    deinit {
        expiry?.cancel()
        current?.warming?.cancel()
        current?.loader.cancel()
    }

    func begin(_ key: Key) {
        guard current?.claimed != true, current?.key != key else { return }
        cancel()
        let id = UUID(), previous = retiring
        let progress: Update = { [weak self] fraction in
            guard fraction.isFinite else { return }
            Task { @MainActor in
                guard let self, self.current?.id == id,
                      case .opening(let value) = self.state, fraction > value else { return }
                self.state = .opening(min(fraction, 1))
            }
        }
        let loader = Task.detached(priority: .userInitiated) { [weak self, load] in
            await previous?.value
            do {
                try Task.checkCancellation()
                let result = try load(key, progress)
                try Task.checkCancellation()
                await self?.finished(id, result: .some(result))
                return result
            } catch {
                await self?.finished(id, result: nil)
                throw error
            }
        }
        current = Job(key: key, id: id, loader: loader)
        retiring = nil
        state = .opening(0)
    }

    func take(_ key: Key) async throws -> Value {
        try Task.checkCancellation()
        guard current?.claimed != true else { throw IEXL3Failure("The model is already opening.") }
        begin(key)
        guard let job = current else { throw CancellationError() }
        current?.claimed = true
        job.warming?.cancel()
        expiry?.cancel()
        expiry = nil
        defer {
            if current?.id == job.id { clear() }
        }
        let value = try await withTaskCancellationHandler {
            await job.warming?.value
            return try await job.loader.value
        } onCancel: {
            job.loader.cancel()
        }
        try Task.checkCancellation()
        guard current?.id == job.id else { throw CancellationError() }
        return value
    }

    func whenReady(_ work: @escaping IdleWork) {
        guard state == .ready, let job = current, !job.claimed else { return }
        Task { if let value = try? await job.loader.value { await work(value) } }
    }

    func waitForPreload() async { await current?.warming?.value }

    func cancel() {
        guard let job = current else { return }
        job.warming?.cancel()
        job.loader.cancel()
        clear()
        retiring = Task.detached {
            await job.warming?.value
            _ = await job.loader.result
        }
    }

    func cancelAndWait() async {
        cancel()
        await retiring?.value
    }

    private func clear() {
        expiry?.cancel()
        expiry = nil
        current = nil
        state = .idle
    }

    private func finished(_ id: UUID, result: Value?) {
        guard current?.id == id, current?.claimed == false else { return }
        guard let result else {
            clear()
            return
        }
        state = .ready
        if let whileIdle {
            current?.warming = Task.detached(priority: .utility) {
                guard !Task.isCancelled else { return }
                await whileIdle(result)
            }
        }
        expiry = Task { [weak self, lifetime] in
            do { try await Task.sleep(for: lifetime) } catch { return }
            guard let self, self.current?.id == id, self.current?.claimed == false else { return }
            self.cancel()
        }
    }
}
