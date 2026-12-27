import Foundation
import Observation

@Observable @MainActor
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

    private struct Job: Sendable {
        let key: Configuration
        let id: UUID
        let loader: Task<Session, Error>
        var claimed = false
        var warming: Task<Void, Never>?
    }

    private let library: URL?
    private let preloadExperts: Bool
    @ObservationIgnored private var current: Job?
    @ObservationIgnored private var retiring: Task<Void, Never>?
    @ObservationIgnored private var expiry: Task<Void, Never>?
    public private(set) var state: State = .idle

    public init(library: URL? = nil, preloadExperts: Bool = false) {
        self.library = library
        self.preloadExperts = preloadExperts
    }

    deinit {
        expiry?.cancel()
        current?.warming?.cancel()
        current?.loader.cancel()
    }

    public func prepare(directory: URL, settings: Settings, predictorAvailable: Bool) {
        let key = Configuration(directory: directory, settings: settings, predictor: predictorAvailable)
        guard current?.claimed != true, current?.key != key else { return }
        cancel()
        let id = UUID(), previous = retiring
        let progress: @Sendable (Double) -> Void = { [weak self] fraction in
            guard fraction.isFinite else { return }
            Task { @MainActor in
                guard let self, self.current?.id == id,
                      case .opening(let value) = self.state, fraction > value else { return }
                self.state = .opening(min(fraction, 1))
            }
        }
        let loader = Task.detached(priority: .userInitiated) { [weak self, library] in
            await previous?.value
            do {
                try Task.checkCancellation()
                let result = try Session(directory: directory, library: library, settings: settings,
                                         predictorAvailable: predictorAvailable, cacheLastPrompt: true,
                                         progress: progress)
                try Task.checkCancellation()
                await self?.finished(id, result: result)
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

    public func open(directory: URL, settings: Settings, predictorAvailable: Bool) async throws -> Session {
        try Task.checkCancellation()
        guard current?.claimed != true else { throw IEXL3Failure("The model is already opening.") }
        prepare(directory: directory, settings: settings, predictorAvailable: predictorAvailable)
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

    public func prepareReply() {
        guard state == .ready, let job = current, !job.claimed else { return }
        Task { if let value = try? await job.loader.value { await value.prepareReply() } }
    }

    public func cancel() {
        guard let job = current else { return }
        job.warming?.cancel()
        job.loader.cancel()
        clear()
        retiring = Task.detached {
            await job.warming?.value
            _ = await job.loader.result
        }
    }

    public func cancelAndWait() async {
        cancel()
        await retiring?.value
    }

    private func clear() {
        expiry?.cancel()
        expiry = nil
        current = nil
        state = .idle
    }

    private func finished(_ id: UUID, result: Session?) {
        guard current?.id == id, current?.claimed == false else { return }
        guard let result else {
            clear()
            return
        }
        state = .ready
        current?.warming = Task.detached(priority: .utility) { [preloadExperts] in
            guard !Task.isCancelled else { return }
            await result.prepareReply()
            if preloadExperts { await result.prepareFirstTurn() }
        }
        expiry = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(90)) } catch { return }
            guard let self, self.current?.id == id, self.current?.claimed == false else { return }
            self.cancel()
        }
    }
}
