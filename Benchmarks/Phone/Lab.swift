import SwiftUI
import Metal
import CoreML
import iEXL3Kit

@main
struct iEXL3Lab: App {
    var body: some Scene { WindowGroup { LabView() } }
}


@MainActor
private final class LaunchProgress {
    private let files: [URL]
    private var last = ""
    private var paused = false
    var canResume = false
    var coolingTime: Duration = .zero
    var transferRechecks = 0

    init(_ id: UUID, ticket: UUID? = nil) {
        files = [id, ticket].compactMap { $0 }.map { URL.cachesDirectory.appendingPathComponent("Comparison-\($0.uuidString).status") }
    }

    func pause(_ reason: LabWindow.Pause) {
        report(canResume ? "paused" : "restart", reason.rawValue)
        paused = true
    }

    func report(_ state: String, _ value: Int = 0) {
        guard !paused else { return }
        let line = "\(state) \(value)"
        guard line != last else { return }
        let mib = state == "running" ? Session.availableMemory >> 20 : 0
        let data = Data("\(line) \(mib)\n".utf8)
        for file in files { try? data.write(to: file, options: .atomic) }
        last = line
    }
}

@MainActor
private struct LabView: View {
    private static let reference = Trial.documentRoot.appendingPathComponent("reference.bf16")
    private static let cacheSizes = [512, 768, 1024, 1536, 2048, 2304, 2560, 3008, 3072, 4096, 4608, 5120]
    private static let restIntervals = [0, 15, 30, 60, 120]


    @State private var launchMode = ProcessInfo.processInfo.environment["IEXL3_LAB_RUN"]
    @State private var installed = [Profile]()
    @State private var selection = Set<Profile>()
    @State private var referenceReady = false
    @State private var transfer: Transfer?
    @State private var checking = false
    @State private var scanStatus = ""
    @State private var cache = Trial.simulated ? 768 : 2560
    @State private var balancedBits = 8
    @State private var rounds = Trial.simulated ? 1 : 3
    @State private var restSeconds = 0
    @Environment(\.scenePhase) private var scenePhase
    @State private var conversations = false
    @State private var minutes = 10
    @State private var window: LabWindow?
    @State private var activeMonitor: LaunchProgress?
    @State private var pending = [TrialQueue]()
    @State private var sharedBlock = false
    @State private var notice = ""
    @State private var iexl3Prediction = true
    @State private var baselinePrediction = false
    @State private var progress = ""
    @State private var cooling = false
    @State private var task: Task<Void, Never>?
    @State private var finishCurrent = false
    @State private var lines = [String]()
    @State private var log: URL?
    @State private var summary: ComparisonSummary?

    var body: some View {
        NavigationStack {
            List {
                if let summary, let log, task == nil {
                    ResultSection(summary: summary, file: log)
                }
                if task != nil {
                    Section {
                        HStack(spacing: 12) {
                            if cooling {
                                Image(systemName: "thermometer.medium")
                            } else {
                                ProgressView()
                            }
                            Text(progress)
                        }
                        if let window {
                            TimelineView(.periodic(from: .now, by: 1)) { _ in
                                let seconds = window.remaining()
                                LabeledContent("Time left", value: String(format: "%d:%02d", seconds/60, seconds%60))
                                    .monospacedDigit()
                            }
                        }
                        if checking {
                            Button("Stop checking", role: .cancel) { task?.cancel() }
                        } else if window != nil {
                            Button(finishCurrent ? "Pausing…" : sharedBlock ? "Pause after these four replies" : "Pause after this trial") {
                                finishCurrent = true
                            }.disabled(finishCurrent)
                            Button("Pause now", role: .cancel) { pause() }
                        } else if !selection.isEmpty {
                            Button("Stop after this trial") { finishCurrent = true }.disabled(finishCurrent)
                        }
                    }
                }
                if task == nil, !notice.isEmpty {
                    Section { Text(notice) }
                }
                if task == nil, !Trial.simulated, transfer != nil || !pending.isEmpty {
                    Section {
                        Picker("Time available", selection: $minutes) {
                            ForEach(LabWindow.choices, id: \.self) { Text("\($0) min").tag($0) }
                        }
                        ForEach(pending) { queue in
                            Button { resume(queue.id) } label: {
                                VStack(alignment: .leading, spacing: 5) {
                                    Label("Resume \(queue.settings.suite.rawValue) · \(queue.completed)/\(queue.count)",
                                          systemImage: "play.fill")
                                    Text("\(queue.settings.cache) MiB · \(queue.settings.restSeconds) s rest · \(queue.id.uuidString.prefix(8))")
                                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                }
                            }.disabled(transfer == nil)
                        }
                    } header: {
                        Text("Benchmark window")
                    } footer: {
                        Text("Switch apps to pause. Saved trials stay on this iPhone. A shared session saves all four replies together.")
                    }
                }
                Section {
                    ForEach(Profile.checkpoints) { item in
                        Button {
                            if selection.contains(item) { selection.remove(item) } else { selection.insert(item) }
                        } label: {
                            HStack {
                                Image(systemName: selection.contains(item) ? "checkmark.circle.fill" : "circle")
                                Text(item.rawValue)
                                Spacer()
                                Text(item.folder).font(.system(.caption, design: .monospaced))
                            }
                        }.accessibilityAddTraits(selection.contains(item) ? .isSelected : [])
                        .disabled(!installed.contains(item) || task != nil)
                    }
                    Button("Check files again") { scan(refresh: true) }.disabled(task != nil)
                } header: {
                    Text(Trial.simulated ? "Simulator · host Metal" : "Device · local Metal")
                } footer: {
                    VStack(alignment: .leading, spacing: 5) {
                        if !scanStatus.isEmpty { Text(scanStatus) }
                        Text("Copy IEXL3Comparison from your Mac into iEXL3 Lab in Files. Include reference.bf16 for quality runs. Only use a trusted transfer.")
                        if Trial.simulated {
                            Text("Simulator runs use your Mac’s GPU. TensorFold may fail to compile on this runtime and starts deselected.")
                        }
                    }
                }
                Section {
                    Picker("Expert cache", selection: $cache) {
                        ForEach(Self.cacheSizes, id: \.self) { Text("\($0) MiB").tag($0) }
                    }
                    if selection.contains(.balanced) {
                        Picker("Balanced resident weights", selection: $balancedBits) {
                            Text("4-bit").tag(4)
                            Text("6-bit").tag(6)
                            Text("8-bit").tag(8)
                        }
                    }
                    Stepper("Timing rounds · \(rounds)", value: $rounds, in: 1...8)
                }.disabled(task != nil)
                if !Trial.simulated {
                    Section {
                        Toggle("Include prompt and reply tests", isOn: $conversations)
                        Picker("Rest before each trial", selection: $restSeconds) {
                            ForEach(Self.restIntervals, id: \.self) { seconds in
                                Text(seconds == 0 ? "None" : "\(seconds) s").tag(seconds)
                            }
                        }
                        let suite: TrialQueue.Suite = conversations ? .full : .paired
                        let count = (try? settings(suite).schedule(id: UUID()).jobs.count) ?? 0
                        Button { start(suite) } label: {
                            Label("Run comparison · \(count) trials", systemImage: "chart.bar.xaxis")
                        }.disabled(!canCompare)
                    } header: {
                        Text("Matched comparison")
                    } footer: {
                        if canCompare {
                            Text("Warms each model, measures decode and scores KL separately. Waits for normal temperature between trials. Keep the app visible and Low Power Mode off. All results share one export.")
                        } else {
                            Text("Select both engines, verify a transfer with reference.bf16 and choose at least three timing rounds.")
                        }
                    }.disabled(task != nil)
                }
                Section {
                    Button("Measure decode") { start(.decode) }.disabled(selection.isEmpty)
                    Button("Compare with BF16") { start(.quality) }.disabled(selection.isEmpty || !referenceReady)
                } header: {
                    Text("Individual tests")
                } footer: {
                    Text("400 scores · 399 forced steps · 4,096 context. Each run loads its model again. Quality runs save no logits. Keep the app in the foreground.")
                }.disabled(task != nil)
                Section {
                    Button("Measure prompt processing") { start(.prefill) }
                    if selection.contains(where: { !$0.baseline }) {
                        Toggle("Test installed IEXL3 predictors", isOn: $iexl3Prediction)
                    }
                    if selection.contains(where: \.baseline) {
                        Toggle(transfer?.baselinePredictor == nil ? "TensorFold prediction · BF16" :
                               "TensorFold prediction · NVFP4", isOn: $baselinePrediction)
                    }
                    Button("Measure replies") { start(.chat) }
                    if !selection.isEmpty && !selection.contains(where: \.baseline) {
                        Button("Measure replies in six languages") { start(.languages) }
                    }
                } header: {
                    Text("Conversation tests")
                } footer: {
                    Text("Prompt processing uses 627 and 3,652 tokens. Replies use four fixed questions or one prompt per language, with up to 128 tokens per answer. Predictions add runs alongside serial controls.")
                    if selection.contains(where: \.baseline), baselinePrediction {
                        Text(transfer?.baselinePredictor == nil
                             ? "TensorFold keeps 1.5 GiB of BF16 draft experts in memory."
                             : "TensorFold reads the four-bit draft experts into the same cache as the main model.")
                    }
                }.disabled(task != nil || selection.isEmpty)
                if !lines.isEmpty || (log != nil && task == nil && summary == nil) {
                    Section("Trial log") {
                        ForEach(lines.indices.reversed(), id: \.self) { i in
                            Text(lines[i]).textSelection(.enabled).font(.callout.monospacedDigit())
                        }
                        if let log, task == nil, summary == nil {
                            ShareLink(item: log) { Label("Share JSON lines", systemImage: "square.and.arrow.up") }
                        }
                    }
                }
            }
            .navigationTitle("iEXL3 Lab")
        }
        .onAppear { scan() }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active, window != nil { pause(.inactive) }
        }
        .task(id: window?.id) {
            guard let window else { return }
            do { try await Task.sleep(until: window.deadline, clock: .continuous) }
            catch { return }
            if self.window?.id == window.id { pause(.deadline) }
        }
        .tint(.teal)
    }

    private func pause(_ reason: LabWindow.Pause = .requested) {
        task?.cancel()
        UIApplication.shared.isIdleTimerDisabled = false
        activeMonitor?.pause(reason)
    }

    private func saveHardware(_ gpu: MTLDevice, id: UUID, kernels: Bool, monitor: LaunchProgress?) async {
        do {
            let info = ProcessInfo.processInfo
            let root = Trial.documentRoot
            let disk = try root.resourceValues(forKeys: [.volumeAvailableCapacityKey, .volumeTotalCapacityKey])
            var report: [String: Any] = [
                "gpu": gpu.name, "apple10": gpu.supportsFamily(.apple10), "apple11": gpu.supportsFamily(.apple11),
                "memory": info.physicalMemory, "available": Session.availableMemory,
                "workingSet": gpu.recommendedMaxWorkingSetSize, "maxBuffer": gpu.maxBufferLength,
                "cores": info.activeProcessorCount, "thermal": Trial.thermal(), "lowPower": info.isLowPowerModeEnabled,
                "freeStorage": disk.volumeAvailableCapacity ?? 0, "storage": disk.volumeTotalCapacity ?? 0
            ]
            var identifier = utsname()
            uname(&identifier)
            report["hardware"] = withUnsafeBytes(of: &identifier.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
            report["operatingSystem"] = info.operatingSystemVersionString
            report["memoryPage"] = getpagesize()
            report["processorCount"] = info.processorCount
            report["neuralEngineCores"] = MLComputeDevice.allComputeDevices.compactMap { device -> Int? in
                if case let .neuralEngine(engine) = device { return engine.totalCoreCount }
                return nil
            }
            report["unifiedMemory"] = gpu.hasUnifiedMemory
            report["threadgroupBytes"] = gpu.maxThreadgroupMemoryLength
            let size = gpu.maxThreadsPerThreadgroup
            report["maxThreadgroup"] = [size.width, size.height, size.depth]
            report["argumentBufferTier"] = gpu.argumentBuffersSupport == .tier2 ? 2 : 1
            report["perStageCounters"] = gpu.supportsCounterSampling(.atStageBoundary)
            report["perDispatchCounters"] = gpu.supportsCounterSampling(.atDispatchBoundary)
            report["counterSets"] = gpu.counterSets?.map(\.name).sorted() ?? []
            #if !targetEnvironment(simulator)
            if #available(iOS 26, *) {
                report["metal4"] = gpu.supportsFamily(.metal4)
                report["compilationTasks"] = gpu.maximumConcurrentCompilationTaskCount
            }
            if #available(iOS 26.4, *) {
                report["placementSparse"] = gpu.supportsPlacementSparse
            }
            #endif
            if kernels {
                let (tested, build) = try await Self.checkKernels()
                report["simulator"] = Trial.simulated
                report["kernelChecks"] = tested
                report["build"] = try JSONSerialization.jsonObject(with: build)
            }
            let data = try JSONSerialization.data(withJSONObject: report, options: .sortedKeys)
            let file = root.appendingPathComponent("Hardware-\(id.uuidString).json")
            guard !FileManager.default.fileExists(atPath: file.path) else { throw IEXL3Failure("Duplicate report.") }
            try data.write(to: file, options: .atomic)
            scanStatus = kernels ? "GPU checks passed." : "Hardware report saved."
            monitor?.report("complete")
        } catch {
            scanStatus = error.localizedDescription
            monitor?.report("stopped")
        }
    }

    @concurrent private static func checkKernels() async throws -> ([String], Data) {
        let tested = try Session.checkedKernels()
        try Task.checkCancellation()
        return (tested, try JSONEncoder().encode(BenchmarkBuild.current()))
    }

    private func scan(refresh: Bool = false) {
        guard task == nil else { return }
        let requested = refresh || Trial.simulated ? nil : launchMode
        let env = ProcessInfo.processInfo.environment
        let ticket = env["IEXL3_LAB_TICKET"].flatMap(UUID.init(uuidString:))
        let monitor = requested == nil ? nil : env["IEXL3_LAB_SESSION"].flatMap(UUID.init(uuidString:)).map { LaunchProgress($0, ticket: ticket) }
        launchMode = nil
        refreshQueues()
        if requested == "hardware" || requested == "kernels" {
            guard let gpu = MTLCreateSystemDefaultDevice(),
                  let id = UUID(uuidString: ProcessInfo.processInfo.environment["IEXL3_LAB_SESSION"] ?? "") else {
                monitor?.report("stopped")
                return
            }
            let kernels = requested == "kernels"
            progress = kernels ? "Checking GPU kernels…" : "Reading hardware…"
            task = Task {
                defer { task = nil }
                await saveHardware(gpu, id: id, kernels: kernels, monitor: monitor)
            }
            return
        }
        installed = []
        selection = []
        referenceReady = false
        transfer = nil
        scanStatus = ""
        let folder = Trial.documentRoot.appendingPathComponent(Transfer.directory)
        guard FileManager.default.fileExists(atPath: folder.path) else {
            monitor?.report("incomplete")
            installed = Profile.checkpoints.filter { $0.ready(Trial.documentRoot) }
            selection = Set(installed.filter { !Trial.simulated || !$0.baseline })
            referenceReady = FileManager.default.fileExists(atPath: Self.reference.path)
            if !installed.isEmpty { scanStatus = "Loose files · sizes checked only" }
            return
        }
        if requested != nil {
            guard let duration = Int(env["IEXL3_LAB_MINUTES"] ?? "10"), LabWindow.choices.contains(duration) else {
                monitor?.report("settings")
                return
            }
            minutes = duration
            window = LabWindow(minutes: duration)
            monitor?.canResume = env["IEXL3_LAB_SUITE"] == "continue"
            activeMonitor = monitor
        }
        checking = true
        progress = "Checking transfer"
        monitor?.report("checking")
        task = Task {
            UIApplication.shared.isIdleTimerDisabled = true
            defer {
                checking = false
                activeMonitor = nil
                task = nil
                UIApplication.shared.isIdleTimerDisabled = false
                if let requested, !Task.isCancelled, transfer != nil {
                    runFromLaunch(requested == "queue" ? env["IEXL3_LAB_SUITE"] ?? "" : requested, monitor: monitor)
                } else {
                    monitor?.report(Task.isCancelled ? "stopped" : "incomplete")
                }
                if task == nil { window = nil }
            }
            do {
                let result = try await Transfer.verify(folder, refresh: refresh) { fraction in
                    Task { @MainActor in
                        if checking {
                            let percent = Int(fraction * 100)
                            progress = "Checking transfer · \(percent)%"
                            monitor?.report("checking", percent / 5 * 5)
                        }
                    }
                }
                try Task.checkCancellation()
                transfer = result
                installed = result.profiles
                selection = Set(installed.filter { !Trial.simulated || !$0.baseline })
                baselinePrediction = result.baselinePredictor != nil
                referenceReady = result.reference != nil
                scanStatus = "Checksums verified · \(result.hash.prefix(12))"
            } catch {
                scanStatus = Task.isCancelled ? "Verification stopped." : error.localizedDescription
            }
        }
    }

    private var canCompare: Bool {
        referenceReady && transfer != nil && rounds >= 3 &&
        selection.contains(where: \.baseline) && selection.contains { !$0.baseline }
    }

    private func refreshQueues() {
        do { pending = try TrialQueue.pending() }
        catch { notice = "Cannot read the saved queue. " + error.localizedDescription }
    }

    private func settings(_ suite: TrialQueue.Suite) -> TrialQueue.Settings {
        let profiles: [Profile] = (suite == .reuse || suite == .startup) ? [balancedBits == 6 ? .balanced6 : .balanced4] : Profile.allCases.filter {
            selection.contains($0.checkpoint) && ($0.checkpoint != .balanced || $0.residentBits == balancedBits)
        }
        let predictors = profiles.filter { model in
            model.baseline ? baselinePrediction : iexl3Prediction && (transfer?.predictors.contains(model.checkpoint) ?? false)
        }
        return TrialQueue.Settings(suite: suite, profiles: profiles.map(\.rawValue), predictors: predictors.map(\.rawValue),
                                   cache: cache, rounds: rounds, restSeconds: restSeconds)
    }

    private func runFromLaunch(_ mode: String, monitor: LaunchProgress?) {
        let env = ProcessInfo.processInfo.environment
        guard let id = UUID(uuidString: env["IEXL3_LAB_SESSION"] ?? "") else { return }
        if mode == "continue" {
            resume(id, monitor: monitor)
            return
        }
        guard let suite = TrialQueue.Suite(rawValue: mode), suite != .decode, suite != .quality,
              let precision = Int(env["IEXL3_LAB_BALANCED_BITS"] ?? "8"),
              precision == 8 || ([4, 6].contains(precision) && selection.contains(.balanced)),
              let repeats = Int(env["IEXL3_LAB_ROUNDS"] ?? (suite == .reuse ? "4" : "3")), (3...8).contains(repeats),
              let rest = Int(env["IEXL3_LAB_REST"] ?? "0"), Self.restIntervals.contains(rest),
              let size = Int(env["IEXL3_LAB_CACHE"] ?? String(cache)), Self.cacheSizes.contains(size) else {
            monitor?.report("settings")
            return
        }
        cache = size
        balancedBits = precision
        rounds = suite == .cache ? 1 : repeats
        restSeconds = rest
        conversations = suite == .full
        guard suite.combined ? canCompare : !selection.isEmpty && !selection.contains(where: \.baseline),
              suite != .startup || (precision == 6 && size == 4096 && transfer?.predictors.contains(.balanced) == true),
              suite != .reuse || ([4, 6].contains(precision) && transfer?.predictors.contains(.balanced) == true) else {
            monitor?.report("incomplete")
            return
        }
        start(suite, id: id, monitor: monitor)
    }

    private func resume(_ id: UUID, monitor: LaunchProgress? = nil) {
        do {
            let saved = try TrialQueue.load(id)
            start(saved.settings.suite, id: id, monitor: monitor, saved: saved)
        } catch {
            notice = "Cannot open the saved queue. " + error.localizedDescription
            monitor?.report("stopped")
        }
    }

    private var foreground: Bool {
        UIApplication.shared.applicationState == .active &&
            UIApplication.shared.connectedScenes.contains { $0.activationState == .foregroundActive }
    }

    private func recheckTransfer(_ previous: Transfer, monitor: LaunchProgress) async throws {
        progress = "Rechecking transfer"
        monitor.report("checking")
        let current = try await previous.rechecked()
        try Task.checkCancellation()
        transfer = current
        monitor.transferRechecks += 1
    }

    private func waitForDevice(rest: Int, trials: Int = 1, monitor: LaunchProgress) async throws {
        var remaining = rest
        defer { cooling = false }
        let info = ProcessInfo.processInfo
        while !finishCurrent || sharedBlock {
            try Task.checkCancellation()
            guard let window, window.fits(rest: rest, trials: trials, remainingRest: remaining) else {
                monitor.pause(.deadline)
                throw CancellationError()
            }
            let thermal = info.thermalState
            cooling = foreground && !info.isLowPowerModeEnabled && thermal != .nominal
            if !foreground {
                progress = "Waiting for iEXL3 Lab to return to the foreground"
                monitor.report("foreground")
            } else if info.isLowPowerModeEnabled {
                progress = "Turn off Low Power Mode to continue"
                monitor.report("power")
            } else if cooling {
                progress = "Cooling down · \(Trial.thermal())"
                monitor.report("cooling", thermal.rawValue)
            } else if remaining > 0 {
                if remaining == rest { monitor.report("rest", rest) }
                progress = "Resting before the next trial · \(remaining) s"
                try await Task.sleep(for: .seconds(1))
                remaining -= 1
                continue
            } else if !sharedBlock, let previous = transfer, (try? previous.check()) == nil {
                try await recheckTransfer(previous, monitor: monitor)
            } else { return }
            remaining = rest
            let start = ContinuousClock.now
            try await Task.sleep(for: .seconds(1))
            if cooling { monitor.coolingTime += start.duration(to: .now) }
        }
        throw CancellationError()
    }

    private func start(_ suite: TrialQueue.Suite, id: UUID = UUID(), monitor: LaunchProgress? = nil,
                       saved: TrialQueue? = nil) {
        guard task == nil else { return }
        let config = saved?.settings ?? settings(suite)
        let verified = !Trial.simulated && transfer != nil
        let status = monitor ?? LaunchProgress(id)
        let budget = verified ? window ?? LabWindow(minutes: minutes) : nil
        window = budget
        finishCurrent = false
        lines = []
        log = nil
        summary = nil
        notice = ""
        progress = "Preparing trials"
        task = Task {
            UIApplication.shared.isIdleTimerDisabled = true
            defer {
                UIApplication.shared.isIdleTimerDisabled = false
                sharedBlock = false
                activeMonitor = nil
                window = nil
                task = nil
                refreshQueues()
            }
            do {
                guard Self.cacheSizes.contains(config.cache), Self.restIntervals.contains(config.restSeconds),
                      saved == nil || verified else { throw IEXL3Failure("Check the transfer and test settings.") }
                if verified {
                    status.canResume = saved != nil
                    activeMonitor = status
                }
                if verified, let previous = transfer,
                   (saved != nil && monitor == nil) || (try? previous.check()) == nil {
                    try await recheckTransfer(previous, monitor: status)
                }
                let plan = try config.schedule(id: id)
                let build = try BenchmarkBuild.current()
                var identity = ""
                if let transfer, verified {
                    try transfer.check()
                    guard let prompts = Bundle.main.url(forResource: "Workloads", withExtension: "json") else {
                        throw IEXL3Failure("Missing benchmark prompts.")
                    }
                    identity = try TrialQueue.fingerprint(build: build, transfer: transfer.hash, workloads: Data(contentsOf: prompts),
                                                          os: ProcessInfo.processInfo.operatingSystemVersionString, settings: config)
                }
                var queue = saved ?? TrialQueue(id: id, settings: config, count: plan.jobs.count, identity: identity)
                let file = Trial.documentRoot.appendingPathComponent(queue.filename)
                if let saved {
                    try saved.validate(identity: identity, count: plan.jobs.count)
                    try saved.save()
                    if saved.completed > 0 { log = file }
                } else if verified {
                    try queue.create()
                    status.canResume = true
                } else if FileManager.default.fileExists(atPath: file.path) {
                    throw IEXL3Failure("This export already exists.")
                }
                if verified, queue.completed < queue.count {
                    try await warm(plan, queue: queue, monitor: status)
                }
                trials: while queue.completed < queue.count {
                    if finishCurrent { throw CancellationError() }
                    let first = queue.completed
                    let turns = Workload.turns.count
                    let slot = TrialQueue.ReplySlot(sequence: first, turns: turns)
                    let size = suite == .reuse ? slot.blockSize : 1
                    guard size == 1 || (slot.index == 0 && first + size <= queue.count) else {
                        throw IEXL3Failure("Invalid shared session boundary.")
                    }
                    if let budget, size * (LabWindow.trialReserve + config.restSeconds) > budget.minutes * 60 {
                        notice = "Choose a longer window to fit four replies and their rest intervals."
                        status.pause(.deadline)
                        throw CancellationError()
                    }
                    let block = ReplyBlock()
                    var labels = [String]()
                    for offset in 0..<size {
                        let index = first + offset
                        let job = plan.jobs[index]
                        if verified {
                            let prepared = status.transferRechecks
                            try await waitForDevice(rest: config.restSeconds, trials: size-offset, monitor: status)
                            if prepared != status.transferRechecks {
                                try await warm(plan, queue: queue, monitor: status)
                                continue trials
                            }
                        }
                        sharedBlock = size > 1
                        let label = suite == .reuse ? "Session reuse" : job.label
                        progress = "\(label) · \(index+1)/\(queue.count)"
                        status.report("running", index+1)
                        let stamp = budget.map {
                            queue.stamp($0, cooling: status.coolingTime, rechecks: status.transferRechecks)
                        }
                        let result: ComparisonPlan.Reading
                        if suite == .reuse || suite == .startup {
                            guard let transfer else { throw IEXL3Failure("No verified transfer.") }
                            let slot = TrialQueue.ReplySlot(sequence: index, turns: turns)
                            let row = try await block.run(transfer, build: build, job: job, cache: config.cache,
                                                          index: job.startup == nil ? slot.index : index % ComparisonPlan.Startup.allCases.count,
                                                          shared: suite == .reuse && slot.shared, rest: config.restSeconds)
                            result = try row.reading(stamp)
                        } else {
                            result = try await plan.measure(at: index, cache: config.cache,
                                                            reference: transfer?.reference ?? Self.reference, transfer: transfer,
                                                            replayCaches: suite == .cache, window: stamp)
                        }
                        try Task.checkCancellation()
                        if let budget {
                            guard foreground, budget.remaining() > 0 else {
                                status.pause(foreground ? .deadline : .inactive)
                                throw CancellationError()
                            }
                            if let previous = transfer {
                                do { try previous.check() }
                                catch {
                                    guard queue.recordTransferRetry(trials: size, stop: finishCurrent) else { throw error }
                                    try queue.save()
                                    try await recheckTransfer(previous, monitor: status)
                                    try await warm(plan, queue: queue, monitor: status)
                                    continue trials
                                }
                            }
                            guard result.nominal else {
                                let info = ProcessInfo.processInfo
                                if LabWindow.retryAfterCooling(trials: size, stop: finishCurrent,
                                                              lowPower: info.isLowPowerModeEnabled,
                                                              hot: info.thermalState != .nominal) {
                                    queue.recordThermalRetry()
                                    try queue.save()
                                    try await warm(plan, queue: queue, monitor: status)
                                    continue trials
                                }
                                notice = "Power or temperature changed. The interrupted trial was not saved."
                                status.pause(.conditions)
                                throw CancellationError()
                            }
                        }
                        try queue.append(result.json, control: job.control, output: result.output)
                        labels.append(result.text)
                    }
                    sharedBlock = false
                    if verified { try queue.save() }
                    else { try queue.data.write(to: file, options: .atomic) }
                    log = file
                    lines += labels
                }
                status.report("complete")
                if plan.combined && !plan.repliesOnly {
                    do { summary = try ComparisonSummary(plan: plan, data: queue.data) }
                    catch { notice = "No comparison shown. " + error.localizedDescription }
                } else {
                    notice = "All \(queue.count) trials saved. Verify the export on your Mac."
                }
            } catch {
                if Task.isCancelled || error is CancellationError {
                    if notice.isEmpty { notice = verified ? "Paused. Resume when your iPhone is free." : "Test stopped." }
                    status.pause(.requested)
                } else {
                    notice = error.localizedDescription
                    status.report("stopped")
                }
            }
        }
    }

    private func warm(_ plan: ComparisonPlan, queue: TrialQueue, monitor: LaunchProgress) async throws {
        if queue.settings.suite == .cache { return }
        while true {
            let preparing = monitor.transferRechecks
            try await warmProfiles(plan, queue: queue, monitor: monitor)
            if monitor.transferRechecks == preparing { return }
        }
    }

    private func warmProfiles(_ plan: ComparisonPlan, queue: TrialQueue, monitor: LaunchProgress) async throws {
        if plan.combined {
            for (index, job) in plan.jobs.prefix(queue.completed).enumerated() where job.phase == .warmup {
                try await waitForDevice(rest: 0, monitor: monitor)
                guard let transfer else { throw IEXL3Failure("No verified transfer.") }
                progress = "Warming up · \(job.label)"
                monitor.report("warming")
                let warmup = try await plan.measure(at: index, cache: queue.settings.cache, reference: nil, transfer: transfer)
                try queue.check(control: job.control, output: warmup.output)
            }
            if plan.repliesOnly { return }
        }
        let pending = plan.jobs.dropFirst(queue.completed)
        var prepared = Set<Profile>()
        for job in pending where !job.profile.baseline && prepared.insert(job.profile).inserted {
            let prediction = pending.contains { $0.profile == job.profile && $0.prediction }
            if plan.combined && !prediction { continue }
            try await waitForDevice(rest: 0, monitor: monitor)
            guard let transfer else { throw IEXL3Failure("No verified transfer.") }
            progress = "Warming up · \(job.profile.rawValue)"
            monitor.report("warming")
            try await TurnTrial.warm(job.profile, prediction: prediction, cache: queue.settings.cache, transfer: transfer)
        }
    }
}


private struct ResultSection: View {
    private enum Metric: String, CaseIterable {
        case decode = "Forced decode"
        case quality = "KL to BF16"
        case prompt = "Read prompts"
        case chat = "Reply · serial"
        case predicted = "Reply · prediction"

        func value(_ score: ComparisonSummary.Score) -> Double? {
            switch self {
            case .decode: score.decode
            case .quality: score.meanKL
            case .prompt: score.prefill
            case .chat: score.chat
            case .predicted: score.predicted
            }
        }

        var explanation: String {
            switch self {
            case .decode: "399 forced steps per round, with prediction off. Higher is faster."
            case .quality: "Mean divergence across 400 positions. Lower is closer to BF16."
            case .prompt: "Two prompts per round, with 627 and 3,652 input tokens. Higher is faster."
            case .chat: "Four replies per round, with prediction off. Higher is faster."
            case .predicted: "Only profiles measured with prediction appear. Higher is faster."
            }
        }
    }

    let summary: ComparisonSummary
    let file: URL
    @State private var metric = Metric.decode

    var body: some View {
        let peak = summary.scores.compactMap(metric.value).max() ?? 0
        Section {
            Picker("Measurement", selection: $metric) {
                ForEach(Metric.allCases, id: \.self) { item in
                    if summary.scores.contains(where: { item.value($0) != nil }) {
                        Text(item.rawValue).tag(item)
                    }
                }
            }
            ForEach(summary.scores) { score in
                if let value = metric.value(score) {
                    let display = metric == .quality ? String(format: "%.5f nats", value) :
                        String(format: "%.2f tok/s", value)
                    VStack(alignment: .leading, spacing: 8) {
                        LabeledContent(score.profile.rawValue) { Text(display).monospacedDigit() }
                        GeometryReader { bounds in
                            Capsule().fill(.quaternary)
                                .overlay(alignment: .leading) {
                                    Capsule().fill(score.profile.baseline ? Color.indigo : Color.teal)
                                        .frame(width: bounds.size.width * (peak > 0 ? value / peak : 0))
                                }
                        }.frame(height: 5).accessibilityHidden(true)
                    }
                    .padding(.vertical, 3)
                    .accessibilityElement(children: .combine)
                }
            }
            ShareLink(item: file) { Label("Share JSON lines", systemImage: "square.and.arrow.up") }
        } header: {
            Text("Last comparison · \(summary.cacheMiB) MiB")
        } footer: {
            VStack(alignment: .leading, spacing: 6) {
                Text(metric.explanation)
                if metric == .predicted, summary.scores.contains(where: { $0.profile.baseline && $0.predicted != nil }) {
                    Text(summary.packedPredictor ? "TensorFold predictor · NVFP4" : "TensorFold predictor · BF16")
                }
                if metric != .quality {
                    Text("Median of \(summary.rounds) rounds. Excludes model load and warm-up.")
                }
                Text("Verify the exported file on the Mac before publishing results.")
            }
        }
    }
}
