import Combine
import Foundation
import QuartzCore
import SwiftUI

struct Message: Identifiable, Codable, Equatable {
    enum Role: String, Codable { case user, assistant, tool }
    var id = UUID()
    var role: Role
    var text: String
    var detail: String = ""   // tool output (shown collapsed)
    var running = false       // tool still executing
    var tool: String = ""     // tool name (for its icon)
    var stats: WriteStats?    // how this reply was written
    var elapsed: Double?      // whole answer, wall clock (incl. reading + tools)
    var thinking: String?     // the model's reasoning before the answer (thinking mode)
    var thinkingDone: Bool?   // reached </think>
}

/// Numbers for one generate() call (from the bridge's stats dictionary).
struct WriteStats: Equatable, Codable {
    var promptTokens = 0, tokens = 0, drafted = 0, accepted = 0, passes = 0
    var gpuCalls: Int?   // optional: chats saved before this field existed must still decode
    var promptSeconds = 0.0, seconds = 0.0, gb = 0.0
    var joules: Double?  // CPU energy while writing
    var bgSeconds: Double?  // writing time with the app in the background (screen off)
    /// Where the time went (seconds unless named otherwise), summed over agent steps:
    /// flashWait / promptFlashWait (compute blocked on flash while writing / reading the
    /// prompt), attn, gdn and gqa (both inside attn: linear-attention state, full-attention layers), mlp, head, draft, rollback, and the MoE's
    /// expertLookups / expertsInMemory / expertsPredicted
    /// (read ahead from the next layer's guess) / predictionsUsed (counts).
    var profile: [String: Double]?

    static let profileKeys = ["flashWait", "promptFlashWait", "attnSeconds", "gdnSeconds", "gdnLayerSeconds", "gqaSeconds", "mlpSeconds", "headSeconds",
                              "draftSeconds", "rollbackSeconds", "expertLookups", "expertsInMemory",
                              "expertsPredicted", "predictionsUsed", "expertsMissed", "expertsSkipped",
                              "readAheadMore", "keepThreadsReady", "attnKernel", "flashReads", "guessReads", "fastMode", "performanceCoresOnly", "adaptToHeat",
                              "heat0Seconds", "heat1Seconds", "heat2Seconds", "heat3Seconds", "heat0Tokens", "heat1Tokens", "heat2Tokens", "heat3Tokens",
                              "heat0Joules", "heat1Joules", "heat2Joules", "heat3Joules", "nestedInline",
                              "promptAttnSeconds", "promptGqaSeconds", "promptGdnLayerSeconds", "promptMlpSeconds", "promptHeadSeconds", "promptGpuSeconds", "promptGpuCalls", "promptGpuBatches", "promptGpuBusySeconds", "promptGpuMpsCalls", "promptGpuTensorCalls", "promptGpuAttnSeconds", "promptGpuCopySeconds", "mpsMatmul", "prefillLayers", "mappedGB", "mappedResidentGB", "fasterMath", "gpuAttention", "transposedKeys", "gpuMatrixUnits", "draftCut", "gpuTile", "guessesNotVerified", "guessesWidened", "mtpExpertsSkipped", "measureGuessCost", "guessMs", "guessN", "fewerExperts", "expertPairs", "expertPairsCut", "efficiencyCores", "guessListExtra"] + (1...8).flatMap { ["pass\($0)Ms", "pass\($0)N", "pass\($0)Tokens"] }  // settings, not sums: readAheadMore 0/1; attnKernel 0 shared, 1 NEON, 2 SME
    static let profileFlags: Set<String> = ["readAheadMore", "keepThreadsReady", "attnKernel", "flashReads", "guessReads", "fastMode", "performanceCoresOnly", "adaptToHeat", "nestedInline", "prefillLayers", "mappedGB", "mappedResidentGB", "fasterMath", "gpuAttention", "transposedKeys", "gpuMatrixUnits", "mpsMatmul", "draftCut", "gpuTile", "measureGuessCost", "fewerExperts", "smoothText", "efficiencyCores", "guessListExtra"]  // mapped*: the largest over agent steps; flashReads/guessReads: 0 = no limit; others 0/1

    init(_ d: [String: NSNumber]) {
        promptTokens = d["promptTokens"]?.intValue ?? 0
        tokens = d["tokens"]?.intValue ?? 0
        drafted = d["drafted"]?.intValue ?? 0
        accepted = d["accepted"]?.intValue ?? 0
        passes = d["passes"]?.intValue ?? 0
        gpuCalls = d["gpuCalls"]?.intValue
        promptSeconds = d["promptSeconds"]?.doubleValue ?? 0
        seconds = d["seconds"]?.doubleValue ?? 0
        gb = d["gb"]?.doubleValue ?? 0
        joules = d["joules"].map(\.doubleValue).flatMap { $0 >= 0 ? $0 : nil }  // -1: not available
        bgSeconds = d["bgSeconds"]?.doubleValue
        let p = Self.profileKeys.reduce(into: [String: Double]()) { m, k in if let v = d[k] { m[k] = v.doubleValue } }
        profile = p.isEmpty ? nil : p
    }

    /// Adds another agent step's numbers to this one.
    mutating func add(_ r: WriteStats) {
        promptTokens += r.promptTokens; promptSeconds += r.promptSeconds
        tokens += r.tokens; seconds += r.seconds; gb += r.gb
        drafted += r.drafted; accepted += r.accepted; passes += r.passes
        if let g = r.gpuCalls { gpuCalls = (gpuCalls ?? 0) + g }
        if let j = r.joules { joules = (joules ?? 0) + j }
        if let b = r.bgSeconds { bgSeconds = (bgSeconds ?? 0) + b }
        if let p = r.profile {
            var m = profile ?? [:]
            for (k, v) in p { m[k] = Self.profileFlags.contains(k) ? max(m[k] ?? 0, v) : (m[k] ?? 0) + v }
            profile = m
        }
    }
    /// Share of the writing time spent waiting on flash.
    var flashWaitShare: Double? {
        guard seconds > 0, let w = profile?["flashWait"] else { return nil }
        return min(1, w / seconds)
    }
    var joulesPerToken: Double? { tokens > 0 ? joules.map { $0 / Double(tokens) } : nil }
    var tokensPerSecond: Double { seconds > 0 ? Double(tokens) / seconds : 0 }
    var secondsPerToken: Double { tokens > 0 ? seconds / Double(tokens) : 0 }
    var acceptance: Double? { drafted > 0 ? Double(accepted) / Double(drafted) : nil }
    var tokensPerPass: Double? { passes > 0 ? Double(tokens) / Double(passes) : nil }
    var gbPerToken: Double { tokens > 0 ? gb / Double(tokens) : 0 }
    var flashGBps: Double { seconds > 0 ? gb / seconds : 0 }

    var summary: String {
        var s = String(format: "%d tok · %.2f tok/s · %.1f s", tokens, tokensPerSecond, seconds)
        if let a = acceptance { s += String(format: " · %.0f%% guessed", a * 100) }
        s += String(format: " · %.1f GB/tok", gbPerToken)
        return s
    }
}

/// What the engine is doing right now (drives the animation).
enum Phase: Equatable {
    case idle, loading, reading, writing, tool(String)
}

@MainActor
final class ChatModel: ObservableObject {
    @Published var messages: [Message] = []
    @Published var status = "No model loaded"
    @Published var stats = ""
    @Published var modelName: String?
    @Published var modelInfo = ""
    @Published var isBusy = false
    @Published var availableModels: [URL] = []
    @Published var agentMode = true
    @Published var supportsTools = false
    @Published var contextUsed = 0       // tokens the engine holds for this chat
    @Published var contextMax = 0
    @Published var phase: Phase = .idle
    @Published var layerProgress = 0.0   // 0...1 through the current forward pass
    @Published var live: WriteStats?     // updates every step while writing
    @Published var lastStats: WriteStats?
    @Published var loadProgress = 0.0    // 0...1 while opening a model
    @Published var loadingName: String?  // model being opened (drives the galaxy intro)
    @Published var tokenBeat = 0.0       // time of the latest token (orb ripple)
    private var powerWatch: AnyCancellable?
    /// No length limit per reply: the model writes until it ends its turn, and the engine stops
    /// only when the conversation fills the context (32k tokens; reason "context").
    /// (UI tests set GLM_MAX_REPLY: their tiny random models never end a reply.)
    static let replyLimit = Int(ProcessInfo.processInfo.environment["GLM_MAX_REPLY"] ?? "") ?? Int(Int32.max)
    @Published private(set) var chatID = UUID()
    @Published var pinnedGB = 0.0
    // Speed settings with a clear best value are fixed (book 17.31): MTP guesses 3 tokens,
    // the GPU reads prompts (with GPU attention), long prompts are read layer by layer, MoE
    // weights are mapped with 3 GB (leaving iOS 3 GB), no integer-sum math. Launch arguments
    // (-draftLength 1, -useGPU NO, ...) still override them for tests; saved values do not.
    @Published var draftLength: Int = ChatModel.fixed("draftLength", 3)
    @Published var useGPU: Bool = ChatModel.fixed("useGPU", true)
    @Published var gpuAvailable = false
    /// MoE fast mode (lossy): skip weak experts that are not in memory instead of reading
    /// them from flash. ~17% fewer bytes; replies change slightly (book 17.16). Next reply.
    @Published var fastMode: Bool = ChatModel.setting("fastMode", false) {
        didSet {
            UserDefaults.standard.set(fastMode, forKey: "fastMode")
            bridge?.fastMode = fastMode
        }
    }
    /// Test (book 17.32): prompt matmuls in half precision on the GPU's matrix units
    /// (lossy, rounding level). Off by default; shown only where the kernels passed their test.
    @Published var gpuMatrixUnits: Bool = ChatModel.setting("gpuMatrixUnits", false) {
        didSet {
            UserDefaults.standard.set(gpuMatrixUnits, forKey: "gpuMatrixUnits")
            bridge?.gpuMatrixUnits = gpuMatrixUnits
        }
    }
    /// Test (book 17.38, MoE): verify 1..8 tokens in turn to measure each count's cost. Same text, slower.
    @Published var measureGuessCost: Bool = ChatModel.setting("measureGuessCost", false) {
        didSet {
            UserDefaults.standard.set(measureGuessCost, forKey: "measureGuessCost")
            bridge?.measureGuessCost = measureGuessCost
        }
    }
    /// Test (book 17.38, MoE, lossy): keep each token's strongest experts up to 70% of its routing weight.
    @Published var fewerExperts: Bool = ChatModel.setting("fewerExperts", false) {
        didSet {
            UserDefaults.standard.set(fewerExperts, forKey: "fewerExperts")
            bridge?.fewerExperts = fewerExperts
        }
    }
    /// Test (book 17.40): the streaming text's entrance fade at the screen's full rate (120 fps)
    /// instead of 30, to measure what the animation costs. Same text.
    @Published var smoothText: Bool = ChatModel.setting("smoothText", false) {
        didSet { UserDefaults.standard.set(smoothText, forKey: "smoothText") }
    }
    /// Test (book 17.40): write at utility priority (efficiency cores, lower clocks). Same text.
    @Published var efficiencyCores: Bool = ChatModel.setting("efficiencyCores", false) {
        didSet {
            UserDefaults.standard.set(efficiencyCores, forKey: "efficiencyCores")
            bridge?.efficiencyCores = efficiencyCores
        }
    }
    @Published var gpuMatrixAvailable = false
    @Published var prefillLayers: Bool = ChatModel.fixed("prefillLayers", true)
    @Published var fasterMath: Bool = ChatModel.fixed("fasterMath", false)
    @Published var gpuAttention: Bool = ChatModel.fixed("gpuAttention", true)
    /// MoE: weights also kept as file mappings (outside the app's memory limit), up to 3 GB.
    /// Off for one launch after the app died with it on (see init).
    @Published var mappedMemory: Bool = ChatModel.fixed("mappedMemory", true)
    @Published var isMoE = false
    /// Set when the app died while mapped memory was on; this launch opens models unmapped.
    @Published var mappedCrashed = false
    private var lifecycle: [NSObjectProtocol] = []
    private static let mappedLiveKey = "mappedMemoryLive"

    init() {
        // If the app died in the foreground while mapped memory was active (the flag below
        // is cleared whenever the app leaves the foreground), open models unmapped for this
        // launch and say so, instead of dying the same way again; the next launch maps again.
        let d = UserDefaults.standard
        for k in ["draftLength", "useGPU", "prefillLayers", "fasterMath", "gpuAttention", "mappedMemory", "mapMore", "mpsMatmul"] {
            d.removeObject(forKey: k)  // old saved values of settings that are now fixed
        }
        if d.bool(forKey: Self.mappedLiveKey) {
            d.set(false, forKey: Self.mappedLiveKey)
            mappedMemory = false
            mappedCrashed = true
        }
        let nc = NotificationCenter.default
        lifecycle.append(nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { _ in
            UserDefaults.standard.set(false, forKey: Self.mappedLiveKey)
        })
        lifecycle.append(nc.addObserver(forName: UIApplication.willEnterForegroundNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.markMappedLive() }
        })
    }

    /// Mapped memory is in use by the open model, with the app in the foreground.
    private func markMappedLive() {
        UserDefaults.standard.set(mappedGB > 0 && bridge != nil, forKey: Self.mappedLiveKey)
    }
    @Published var lowMemory = false     // most of the model streams: memory was tight at launch
    @Published var mappedGB = 0.0
    @Published var hasMTP = false

    /// Let the model reason (<think>…</think>) before answering. Slower: every thought token is
    /// written at the same speed as the answer.
    @Published var thinking: Bool = ChatModel.setting("thinking", false) {
        didSet { UserDefaults.standard.set(thinking, forKey: "thinking") }
    }

    /// What starts the assistant's turn: an open <think> (thinking) or an empty, closed one.
    private var assistantStart: String {
        thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }

    /// Replies keep going with the screen off / app in the background (on by default).
    @Published var backgroundAllowed: Bool = ChatModel.setting("backgroundAllowed", true) {
        didSet { UserDefaults.standard.set(backgroundAllowed, forKey: "backgroundAllowed") }
    }

    private var transcript = "" { didSet { dirty = true } }  // exact text the model has read in this chat
    private var dirty = false            // engine state changed since the last snapshot
    private var needsReplay = false      // opened a saved chat without a snapshot
    private var chatCreated = Date()
    private var pendingOpen: ChatRecord? // open after the model loads

    private var bridge: GLMBridge?
    private var scopedURL: URL?
    private var modelURL: URL?
    private var started = false        // conversation has a first turn
    private var stopRequested = false
    private var toolTask: Task<String, Never>?
    static let maxToolSteps = 50  // tool calls in a row before the agent must answer
    /// `AGENT_SCRIPT='[["reply", "stop"], ...]'` (UI tests): replies the agent "model" gives, in
    /// order, with the reason each ended ("stop" = at </tool_call>, "eos", "length", "error").
    static var agentScript: [(String, String)] = {
        guard let s = ProcessInfo.processInfo.environment["AGENT_SCRIPT"],
              let a = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [[String]] else { return [] }
        return a.compactMap { $0.count == 2 ? ($0[0], $0[1]) : nil }
    }()

    /// Load timeline for tests (Documents/loadtrace.txt).
    private let traceStart = Date()
    func trace(_ s: String) {
        let line = String(format: "%8.3f %@\n", Date().timeIntervalSince(traceStart), s)
        let url = Self.documents.appendingPathComponent("loadtrace.txt")
        if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close() }
        else { try? line.write(to: url, atomically: true, encoding: .utf8) }
    }

    /// Saved setting with a default. UserDefaults' own readers also accept launch-argument
    /// strings like `-useGPU NO`, which a plain `as? Bool` cast would silently ignore.
    static func setting(_ key: String, _ def: Bool) -> Bool {
        UserDefaults.standard.object(forKey: key) == nil ? def : UserDefaults.standard.bool(forKey: key)
    }
    /// A fixed setting: its best value, unless a launch argument (tests) says otherwise.
    static func fixed(_ key: String, _ def: Bool) -> Bool {
        let a = UserDefaults.standard.volatileDomain(forName: UserDefaults.argumentDomain)[key]
        if let b = a as? Bool { return b }
        if let t = a as? String { return ["YES", "true", "1"].contains(t) }
        return def
    }
    static func fixed(_ key: String, _ def: Int) -> Int {
        let a = UserDefaults.standard.volatileDomain(forName: UserDefaults.argumentDomain)[key]
        if let n = a as? Int { return n }
        if let t = a as? String, let n = Int(t) { return n }
        return def
    }
    static func setting(_ key: String, _ def: Int) -> Int {
        UserDefaults.standard.object(forKey: key) == nil ? def : UserDefaults.standard.integer(forKey: key)
    }

    static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    /// .glms files copied into the app's Documents (Finder / Files app / devicectl).
    func scanDocuments() {
        let files = (try? FileManager.default.contentsOfDirectory(at: Self.documents, includingPropertiesForKeys: nil)) ?? []
        availableModels = files
            .filter { $0.pathExtension == "glms" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// Opens a model in place. The file is never copied.
    func load(_ url: URL) {
        trace("tap \(url.lastPathComponent) busy=\(isBusy)")
        guard !isBusy else { return }
        saveChat()
        // Free the old model's pinned RAM before pinning the new one.
        bridge = nil
        mappedGB = 0
        markMappedLive()
        modelName = nil
        scopedURL?.stopAccessingSecurityScopedResource()
        scopedURL = url.startAccessingSecurityScopedResource() ? url : nil
        status = "Opening \(url.lastPathComponent)…"
        isBusy = true
        phase = .loading
        loadProgress = 0
        loadingName = url.lastPathComponent
        let path = url.path
        let mapped = mappedMemory
        trace("loading started")
        Task.detached {
            await self.trace("bridge init begins")
            do {
                let b = try GLMBridge(path: path, mappedMemory: mapped, progress: { f in
                    MainActor.assumeIsolated {
                        if Int(f * 10) != Int(self.loadProgress * 10) { self.trace(String(format: "pinned %.0f%%", f * 100)) }
                        self.loadProgress = f
                    }
                })
                await MainActor.run {
                    self.trace("bridge ready")
                    self.bridge = b
                    self.modelURL = url
                    self.modelName = url.lastPathComponent
                    StatsStore.shared.noteModel(url.lastPathComponent)
                    self.modelInfo = b.modelInfo
                    self.supportsTools = b.supportsTools
                    self.contextMax = Int(b.contextMax)
                    self.pinnedGB = b.pinnedGB
                    b.draftLength = Int32(self.draftLength)
                    b.useGPU = self.useGPU
                    b.fastMode = self.fastMode
                    b.gpuMatrixUnits = self.gpuMatrixUnits
                    b.measureGuessCost = self.measureGuessCost
                    b.fewerExperts = self.fewerExperts
                    b.efficiencyCores = self.efficiencyCores
                    b.prefillLayers = self.prefillLayers
                    b.fasterMath = self.fasterMath
                    b.gpuAttention = self.gpuAttention
                    self.isMoE = b.isMoE
                    self.lowMemory = b.lowMemory
                    self.trace(String(format: "pinned %.3f GB, mapped %.3f GB, moe %d, low memory %d", b.pinnedGB, b.mappedGB, b.isMoE ? 1 : 0, b.lowMemory ? 1 : 0))
                    self.mappedGB = b.mappedGB
                    self.markMappedLive()
                    self.powerWatch = PowerPolicy.shared.$saving.sink { [weak b] on in b?.powerSaving = on }
                    self.gpuAvailable = b.gpuAvailable
                    self.gpuMatrixAvailable = b.gpuMatrixAvailable
                    self.hasMTP = b.modelInfo.contains("MTP speculative")
                    self.startFreshChat()
                    self.status = "Ready"
                    self.isBusy = false
                    self.phase = .idle
                    self.loadProgress = 1
                    if let c = self.pendingOpen { self.pendingOpen = nil; self.open(c) }
                }
            } catch {
                await MainActor.run {
                    self.status = "Failed: \(error.localizedDescription)"
                    self.loadingName = nil
                    self.pendingOpen = nil
                    self.isBusy = false
                    self.phase = .idle
                }
            }
        }
    }

    // MARK: - speed test (Info)

    @Published var speedTestReport: String?
    @Published var speedTestRunning = false

    /// Times the hot kernels on this phone (GLMBridge.runSpeedTest) and appends the report,
    /// with the heat level and battery saver state, to Documents/speedtest.txt.
    func runSpeedTest() {
        guard !isBusy, !speedTestRunning else { return }
        speedTestRunning = true
        let thermal0 = ProcessInfo.processInfo.thermalState.rawValue
        GLMBridge.runSpeedTest(withModel: modelURL?.path) { [weak self] report in
            guard let self else { return }
            let p = ProcessInfo.processInfo
            let head = "\(Date().formatted(.iso8601)) heat \(thermal0)->\(p.thermalState.rawValue) lowPower \(p.isLowPowerModeEnabled) model \(self.modelName ?? "none")"
            let text = head + "\n" + report
            self.speedTestReport = text
            self.speedTestRunning = false
            let url = Self.documents.appendingPathComponent("speedtest.txt")
            if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(Data((text + "\n").utf8)); try? h.close() }
            else { try? (text + "\n").write(to: url, atomically: true, encoding: .utf8) }
        }
    }

    func send(_ text: String) {
        guard bridge != nil, !isBusy, !text.isEmpty else { return }
        messages.append(Message(role: .user, text: text))
        isBusy = true
        stopRequested = false
        stats = ""
        let t0 = Date()
        let battery0 = StatsStore.shared.battery
        let lowPower0 = ProcessInfo.processInfo.isLowPowerModeEnabled
        let inBackground = backgroundAllowed
        if inBackground { BackgroundWork.shared.requestNotificationPermission() }
        if inBackground { BackgroundWork.shared.begin(prompt: text) { [weak self] in self?.stop() } }
        Task {
            if needsReplay {
                guard await replay() else { isBusy = false; phase = .idle; BackgroundWork.shared.end(success: false); return }
            }
            var runs: [WriteStats] = []
            collected = { runs.append($0) }
            if agentMode && supportsTools { await runAgent(text) } else { await runPlain(text) }
            collected = nil
            let elapsed = Date().timeIntervalSince(t0)
            if let i = messages.lastIndex(where: { $0.role == .assistant && !$0.text.isEmpty }),
               let u = messages.lastIndex(where: { $0.role == .user }), i > u {
                messages[i].elapsed = elapsed
            }
            // One saved run per answer (agent steps summed).
            if !runs.isEmpty, let m = modelName {
                var tot = runs[0]
                for r in runs.dropFirst() { tot.add(r) }  // energy too: it used to keep only the first step's
                tot.profile?["smoothText"] = smoothText ? 1 : 0
                if tot.tokens > 0 {
                    StatsStore.shared.record(tot, elapsed: elapsed, model: m, pinnedGB: pinnedGB, batteryStart: battery0,
                                             lowPower: lowPower0 || ProcessInfo.processInfo.isLowPowerModeEnabled)
                }
            }
            isBusy = false
            phase = .idle
            saveChat()
            snapshot()
            if inBackground {
                BackgroundWork.shared.notifyIfBackground(reply: messages.last(where: { $0.role == .assistant })?.text ?? "")
                BackgroundWork.shared.end(success: !stopRequested)
            }
        }
    }

    /// `-mddemo YES`: streams a Markdown sample reply (tests the renderer while "writing").
    func showMarkdownDemo() {
        modelName = "Demo.glms"
        let sample = """
        # Big Heading
        Here is **bold**, *italic*, `inline code` and a [link](https://example.com).

        ## Steps
        1. First step
        2. Second step with **emphasis**

        - First point
          - Nested point
        - Second point

        > A short quote

        ```swift
        let x = 42
        print(x)
        ```

        | Metric | Value |
        |---|---|
        | Speed | 1.7 tok/s |
        | Tokens | 128 |

        ---
        Done.
        """
        messages = [Message(role: .user, text: "Show me some markdown"), Message(role: .assistant, text: "")]
        isBusy = true
        phase = .writing
        Task {
            var shown = ""
            var rest = Substring(sample)
            while !rest.isEmpty {
                let n = min(rest.count, Int.random(in: 2...6))
                shown += rest.prefix(n); rest = rest.dropFirst(n)
                messages[1].text = shown
                tokenBeat = Date().timeIntervalSinceReferenceDate
                try? await Task.sleep(for: .milliseconds(25))
            }
            isBusy = false
            phase = .idle
        }
    }

    /// `-uidemo YES`: a frozen sample conversation in the "working" state, for screenshots.
    func showDemo() {
        modelName = "Qwen3.8-27B-q4.glms"
        supportsTools = true
        messages = [
            Message(role: .user, text: "How tall is the Eiffel Tower, in feet?"),
            Message(role: .tool, text: "Eiffel Tower height", detail: "1. Eiffel Tower - Wikipedia …", tool: "web_search"),
            Message(role: .tool, text: "330 * 3.28084", detail: "1082.6772", running: true, tool: "run_javascript"),
        ]
        isBusy = true
        phase = .reading
        layerProgress = 0.62
    }

    func stop() {
        stopRequested = true
        toolTask?.cancel()
        bridge?.cancel()
    }

    func newChat() {
        guard !isBusy else { return }
        saveChat()
        snapshot()
        bridge?.resetConversation()
        startFreshChat()
    }

    func refreshContext() {
        guard let bridge else { contextUsed = 0; return }
        contextUsed = Int(bridge.contextUsed)
        contextMax = Int(bridge.contextMax)
    }

    private func startFreshChat() {
        // Tools for new chats: Info → Tools (stored as "plainChat"; `-plainChat YES` in UI tests).
        agentMode = !UserDefaults.standard.bool(forKey: "plainChat")
        contextUsed = 0
        messages = []
        stats = ""
        started = false
        transcript = ""
        needsReplay = false
        chatID = UUID()
        chatCreated = Date()
    }

    // MARK: - saved chats

    private func saveChat() {
        guard let m = modelName, messages.contains(where: { $0.role == .user }) else { return }
        let title = messages.first(where: { $0.role == .user })?.text ?? "Chat"
        ChatStore.shared.save(ChatRecord(id: chatID, title: String(title.prefix(60)), model: m, agent: agentMode,
                                         created: chatCreated, updated: Date(), messages: messages, transcript: transcript))
    }

    /// Snapshot the engine so this chat resumes instantly later.
    private func snapshot() {
        guard let bridge, dirty, !transcript.isEmpty, !needsReplay else { return }
        dirty = false
        let url = ChatStore.shared.stateURL(chatID)
        bridge.saveState(to: url.path) { _ in ChatStore.shared.pruneSnapshots() }
    }

    /// Reopen a saved chat (loading its model first if needed).
    func open(_ c: ChatRecord) {
        guard !isBusy, c.id != chatID || messages.isEmpty else { return }
        if c.model != modelName {
            let url = Self.documents.appendingPathComponent(c.model)
            guard FileManager.default.fileExists(atPath: url.path) else {
                status = "Model \(c.model) is not on this phone"
                return
            }
            pendingOpen = c
            load(url)
            return
        }
        saveChat()
        snapshot()
        bridge?.resetConversation()
        contextUsed = 0
        messages = c.messages
        agentMode = c.agent
        chatID = c.id
        chatCreated = c.created
        transcript = c.transcript
        started = !c.transcript.isEmpty
        stats = ""
        lastStats = c.messages.last(where: { $0.role == .assistant && $0.stats != nil })?.stats  // Info → Last reply
        needsReplay = started
        dirty = false
        guard started, let bridge else { return }
        let id = c.id
        bridge.loadState(from: ChatStore.shared.stateURL(id).path) { [weak self] ok in
            guard let self, self.chatID == id else { return }
            if ok { self.needsReplay = false; bridge.noteContext(c.transcript) }
            self.refreshContext()
        }
    }

    /// No snapshot: have the model re-read the saved chat before continuing.
    private func replay() async -> Bool {
        guard let bridge else { return false }
        bridge.resetConversation()
        messages.append(Message(role: .tool, text: "Re-reading this chat", running: true, tool: "setup"))
        let idx = messages.count - 1
        let r = await generate(transcript, into: idx, maxTokens: 0, record: false)
        messages.remove(at: idx)
        if let e = r.error { status = "Error: \(e)"; return false }
        needsReplay = false
        return true
    }

    /// Info → Tools: remembered for new chats; switching starts a new chat (the tool list
    /// is part of the system prompt), the current one is saved.
    func setTools(_ on: Bool) {
        guard !isBusy else { return }
        UserDefaults.standard.set(!on, forKey: "plainChat")
        setAgentMode(on)
    }

    func setAgentMode(_ on: Bool) {
        guard on != agentMode, !isBusy else { return }
        // The system prompt (tool list) belongs to the start of a conversation.
        saveChat()
        snapshot()
        bridge?.resetConversation()
        startFreshChat()
        agentMode = on  // after startFreshChat, which sets the default for new chats
    }

    // MARK: - generation helpers

    private struct GenResult { let text: String; let reason: String; let stats: WriteStats?; let error: String? }

    /// Streams into messages[idx] (tool-call markup is hidden from the bubble).
    private var collected: ((WriteStats) -> Void)?

    private func generate(_ raw: String, into idx: Int, maxTokens: Int = 512, stops: [String] = [], record: Bool = true,
                          thinks: Bool = false) async -> GenResult {
        guard let bridge else { return GenResult(text: "", reason: "error", stats: nil, error: "no model") }
        // Shows the text so far in messages[idx]: reasoning apart, tool-call markup hidden.
        func beat() {
            tokenBeat = Date().timeIntervalSinceReferenceDate
            BackgroundWork.shared.tick(newTokens: 1)
        }
        func show(_ full: String) {
            guard idx < messages.count else { return }
            var answer = full
            if thinks {  // the reply began inside <think>: reasoning, then the answer
                if let end = full.range(of: "</think>") {
                    messages[idx].thinking = String(full[..<end.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    messages[idx].thinkingDone = true
                    answer = String(full[end.upperBound...])
                } else {
                    messages[idx].thinking = full.trimmingCharacters(in: .whitespacesAndNewlines)
                    messages[idx].thinkingDone = false
                    answer = ""
                }
            }
            let visible = answer.components(separatedBy: "<tool_call>").first ?? answer
            messages[idx].text = visible.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if maxTokens > 0, !Self.agentScript.isEmpty {  // UI tests: scripted model replies
            let (text, reason) = Self.agentScript.removeFirst()
            var full = ""
            for ch in text {
                full.append(ch)
                beat()
                show(full)
                try? await Task.sleep(for: .milliseconds(4))
            }
            phase = .writing
            try? await Task.sleep(for: .milliseconds(300))
            return GenResult(text: text, reason: reason, stats: nil, error: reason == "error" ? "scripted error" : nil)
        }
        // The reply re-renders (markdown and all) at most ~10 times a second, however fast tokens come.
        let textThrottle = Throttle(0.1), statsThrottle = Throttle(0.25)
        var sampled: WriteStats?  // what of this reply is already in the stats windows
        let r: GenResult = await withCheckedContinuation { cont in
            var full = ""
            bridge.generate(raw, maxTokens: Int32(maxTokens), temperature: 0.7, stopTokens: stops,
                            onToken: { piece in
                                full += piece
                                beat()
                                let now = full
                                textThrottle.run { show(now) }
                            },
                            onStatus: { [weak self] s in self?.updateStatus(s) },
                            onStats: { [weak self] d in
                                let w = WriteStats(d)
                                MainActor.assumeIsolated { StatsStore.shared.progress(w, since: sampled) }  // main queue
                                sampled = w
                                statsThrottle.run { self?.live = WriteStats(d); self?.refreshContext() }
                            },
                            completion: { [weak self] d, reason, error in
                                textThrottle.flush()
                                statsThrottle.cancel()
                                let st = d.isEmpty ? nil : WriteStats(d)
                                if let st { MainActor.assumeIsolated { StatsStore.shared.progress(st, since: sampled) } }
                                if let self, let st, idx < self.messages.count, self.messages[idx].role == .assistant, st.tokens > 0 {
                                    self.messages[idx].stats = st
                                }
                                self?.live = nil
                                self?.refreshContext()
                                if let b = self?.bridge { self?.lowMemory = b.lowMemory; self?.pinnedGB = b.pinnedGB }
                                cont.resume(returning: GenResult(text: full, reason: reason, stats: st, error: error))
                            })
        }
        if r.error == nil {
            if record {
                // What the engine actually holds: the input, plus the reply minus a stop marker that was not fed.
                var out = r.text
                if r.reason == "stop", let s = stops.first(where: { out.hasSuffix($0) }) { out.removeLast(s.count) }
                transcript += raw + out
            }
            if let st = r.stats, st.tokens > 0 { collected?(st) }
            if let st = r.stats { trace("reply: prompt \(st.promptTokens) tok in \(String(format: "%.2f", st.promptSeconds)) s, gpu matmuls \(st.gpuCalls ?? 0), drafts \(st.accepted)/\(st.drafted)") }
        }
        return r
    }

    /// Status strings look like "Reading 24 tokens · layer 12/64" or "Token 3 · layer 40/64".
    private func updateStatus(_ s: String) {
        BackgroundWork.shared.tick()
        status = s
        phase = s.hasPrefix("Token") ? .writing : .reading
        if let r = s.range(of: #"layer (\d+)/(\d+)"#, options: .regularExpression) {
            let nums = s[r].dropFirst(6).split(separator: "/").compactMap { Double($0) }
            if nums.count == 2, nums[1] > 0 { layerProgress = nums[0] / nums[1] }
        }
    }

    private func finish(_ r: GenResult) {
        if let st = r.stats, st.tokens > 0 {
            lastStats = st
            stats = st.summary + String(format: "\nread %d prompt tok in %.1f s · %.1f GB from flash while writing (%.2f GB/s)",
                                        st.promptTokens, st.promptSeconds, st.gb, st.flashGBps)
            if let tpp = st.tokensPerPass { stats += String(format: "\n%d/%d drafts accepted · %.2f tok per pass", st.accepted, st.drafted, tpp) }
        }
        status = r.error.map { "Error: \($0)" }
            ?? (r.reason == "length" ? "Stopped at the length limit" : r.reason == "context" ? "This chat is full" : "Ready")
    }

    // MARK: - plain chat

    private func runPlain(_ text: String) async {
        guard let bridge else { return }
        var raw = bridge.chatPrompt(for: text, first: !started)
        let closed = "<think>\n\n</think>\n\n"
        let thinks = thinking && raw.hasSuffix(closed)  // Qwen template: reopen the think block
        if thinks { raw = String(raw.dropLast(closed.count)) + "<think>\n" }
        started = true
        messages.append(Message(role: .assistant, text: ""))
        let idx = messages.count - 1
        let r = await generate(raw, into: idx, maxTokens: Self.replyLimit, thinks: thinks)
        if r.reason != "cancelled", !stopRequested, idx < messages.count, messages[idx].text.isEmpty {
            // Never leave an empty bubble: say why there is no answer.
            if (messages[idx].thinking ?? "").isEmpty { messages.remove(at: idx) }
            note(r.error.map { r.reason == "context" ? "This chat is full. Start a new chat to keep going." : "Something went wrong: \($0)" }
                 ?? (r.reason == "context" ? "This chat is full. Start a new chat to keep going."
                     : r.reason == "length" ? "Stopped at the length limit before writing an answer."
                     : "The model ended its turn without an answer. Try asking again."))
        }
        finish(r)
    }

    // MARK: - agent loop

    /// Snapshot of the engine right after the (long) tool system prompt, so new
    /// agent chats skip re-reading ~900 tokens.
    private var systemStateURL: URL? {
        guard let m = modelURL else { return nil }
        var h: UInt64 = 1469598103934665603  // FNV-1a: stable across launches (unlike hashValue)
        for b in Tools.systemPrompt().utf8 { h = (h ^ UInt64(b)) &* 1099511628211 }
        let key = String(h, radix: 16)
        let dir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        return dir.appendingPathComponent("\(m.deletingPathExtension().lastPathComponent)-agent-\(key).state")
    }

    private func primeSystemPrompt() async -> Bool {
        guard let bridge, let url = systemStateURL else { return false }
        let loaded = await withCheckedContinuation { c in bridge.loadState(from: url.path) { c.resume(returning: $0) } }
        if loaded { transcript = Tools.systemPrompt(); bridge.noteContext(transcript); return true }
        status = "Preparing tools (one-time)…"
        messages.append(Message(role: .tool, text: "Learning tools · one-time", running: true, tool: "setup"))
        let idx = messages.count - 1
        let r = await generate(Tools.systemPrompt(), into: idx, maxTokens: 0, record: false)
        messages.remove(at: idx)
        if let e = r.error { status = "Error: \(e)"; return false }
        transcript = Tools.systemPrompt()
        _ = await withCheckedContinuation { c in bridge.saveState(to: url.path) { c.resume(returning: $0) } }
        return true
    }

    private func runAgent(_ text: String) async {
        let gen = assistantStart
        let thinks = thinking
        var raw: String
        if started {
            raw = "<|im_end|>\n<|im_start|>user\n\(text)<|im_end|>\n" + gen
        } else {
            guard await primeSystemPrompt() else { return }
            started = true
            let df = DateFormatter()
            df.dateFormat = "EEEE, d MMMM yyyy"
            raw = "<|im_start|>user\n(Today is \(df.string(from: Date())).)\n\(text)<|im_end|>\n" + gen
        }
        var toolsRan = 0
        var nudged = false
        for step in 0...Self.maxToolSteps {
            let lastStep = step == Self.maxToolSteps
            messages.append(Message(role: .assistant, text: ""))
            let idx = messages.count - 1
            // Tool calls can be long (write_file with a whole file): give a step room to finish one.
            let r = await generate(raw, into: idx, maxTokens: Self.replyLimit,
                                   stops: lastStep ? [] : ["</tool_call>"], thinks: thinks)
            if messages[idx].text.isEmpty && (messages[idx].thinking ?? "").isEmpty { messages.remove(at: idx) }
            let answered = idx < messages.count && messages[idx].role == .assistant && !messages[idx].text.isEmpty
            if stopRequested || r.reason == "cancelled" { finish(r); return }
            if let e = r.error {
                note(r.reason == "context" ? "This chat is full. Start a new chat to keep going." : "Something went wrong: \(e)")
                finish(r)
                return
            }
            // A tool call counts in the answer, not inside the reasoning, unless the model never
            // closed its reasoning (then the call is all there is).
            let answer = thinks ? (r.text.range(of: "</think>").map { String(r.text[$0.upperBound...]) } ?? "") : r.text
            let callText = thinks && !r.text.contains("</think>") ? r.text : answer
            let hitCallEnd = r.reason == "stop" && !lastStep  // generation stopped at </tool_call>

            if hitCallEnd {
                let output: String
                if let call = Tools.parseCall(callText) {
                    output = await runTool(call)
                    if stopRequested { status = "Stopped"; return }
                    toolsRan += 1
                } else {
                    // Unreadable call: tell the model instead of ending the turn in silence.
                    messages.append(Message(role: .tool, text: "Couldn't read a tool call",
                                            detail: String(callText.suffix(1500)), tool: "error"))
                    output = "Error: the tool call could not be parsed. Use exactly this format:\n<tool_call>\n<function=NAME>\n<parameter=NAME>\nVALUE\n</parameter>\n</function>\n</tool_call>"
                }
                phase = .reading
                raw = "</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n\(output)\n</tool_response><|im_end|>\n" + gen
                continue
            }

            // A tool call cut off by the length limit: keep what was written in the sandbox's
            // /tmp/cutoff and tell the model, so it can carry on in smaller pieces.
            if r.reason == "length" && callText.contains("<tool_call>") && !lastStep {
                let output = await saveTruncatedCall(callText)
                if stopRequested { status = "Stopped"; return }
                phase = .reading
                raw = "\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n\(output)\n</tool_response><|im_end|>\n" + gen
                continue
            }

            // The turn ended (end of turn, length or context limit). Make sure it ended visibly.
            if !answered {
                if r.reason == "context" {
                    note("This chat is full. Start a new chat to keep going.")
                } else if callText.contains("<tool_call>") {
                    note(lastStep ? "Stopped after \(Self.maxToolSteps) tool calls without a final answer. Ask again to continue."
                                  : "Stopped: the tool call was incomplete.")
                } else if r.reason == "eos" && toolsRan > 0 && !nudged && !lastStep {
                    // Ended its turn right after a tool result without answering: ask once for the answer.
                    nudged = true
                    raw = "<|im_end|>\n<|im_start|>user\nUsing the tool results above, answer my previous message.<|im_end|>\n" + gen
                    continue
                } else if r.reason == "context" {
                    note("This chat is full. Start a new chat to keep going.")
                } else if r.reason == "length" {
                    note("Stopped at the length limit before writing an answer.")
                } else {
                    note("The model ended its turn without an answer. Try asking again.")
                }
            }
            finish(r)
            return
        }
        note("Stopped after \(Self.maxToolSteps) tool calls without a final answer. Ask again to continue.")
        status = "Ready"
    }

    /// Runs one tool call as a chip in the chat; shell output streams into it.
    private func runTool(_ call: Tools.Call) async -> String {
        messages.append(Message(role: .tool, text: Tools.label(call), running: true, tool: call.name))
        let t = messages.count - 1
        status = Tools.label(call)
        phase = .tool(call.name)
        let job = Task {
            await Tools.run(call) { [weak self] chunk in
                Task { @MainActor in
                    guard let self, t < self.messages.count, self.messages[t].running else { return }
                    self.messages[t].detail = String((self.messages[t].detail + chunk).suffix(4000))
                }
            }
        }
        toolTask = job
        let output = await job.value
        toolTask = nil
        messages[t].running = false
        messages[t].detail = output
        if output.hasPrefix("Error") { messages[t].tool = "error" }
        return output
    }

    /// Saves a tool call that hit the length limit to /tmp/cutoff in the Linux sandbox (the raw
    /// call, plus the value of the parameter it was in the middle of) and returns the message
    /// for the model. The files are staged in the shared workspace and moved by the sandbox
    /// itself, because its root filesystem keeps metadata a host-side write would not have.
    private func saveTruncatedCall(_ text: String) async -> String {
        let call = text.range(of: "<tool_call>").map { String(text[$0.lowerBound...]) } ?? text
        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd-HHmmss"
        let base = "toolcall-\(df.string(from: Date()))"
        var files: [(String, String)] = [("\(base).txt", call)]
        // The parameter being written when the limit hit (e.g. a file's content), on its own.
        if let p = call.range(of: "<parameter=", options: .backwards),
           let close = call[p.upperBound...].firstIndex(of: ">"),
           !call[close...].contains("</parameter>") {
            let name = call[p.upperBound..<close].trimmingCharacters(in: .whitespaces)
            var value = String(call[call.index(after: close)...])
            if value.hasPrefix("\n") { value.removeFirst() }
            if !name.isEmpty, name.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" }) {
                files.append(("\(base).\(name)", value))
            }
        }
        messages.append(Message(role: .tool, text: "Saving cut-off tool call", running: true, tool: "saved"))
        let t = messages.count - 1
        phase = .tool("saved")
        let stage = Tools.workspace.appendingPathComponent(".cutoff-stage")
        var paths: [String] = []
        var failure = ""
        do {
            try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: true)
            for (n, body) in files { try body.write(to: stage.appendingPathComponent(n), atomically: true, encoding: .utf8) }
            let names = files.map { "'\($0.0)'" }.joined(separator: " ")
            // Copy (not mv: /workspace and / are different filesystems), check, then clean up.
            let checks = files.map { "test -f '/tmp/cutoff/\($0.0)'" }.joined(separator: " && ")
            let cmd = "mkdir -p /tmp/cutoff && cd /workspace/.cutoff-stage && cp \(names) /tmp/cutoff/ && \(checks) && echo CUTOFF-SAVED; "
                + "cd / && rm -rf /workspace/.cutoff-stage"
            let job = Task { () -> String in  // cancellable by Stop, like a tool
                do { return try await Linux.shared.run(cmd, cwd: "/", timeout: 120).text }
                catch { return "Error: \(error.localizedDescription)" }
            }
            toolTask = job
            let out = await job.value
            toolTask = nil
            if out.contains("CUTOFF-SAVED") { paths = files.map { "/tmp/cutoff/\($0.0)" } }
            else { failure = out.trimmingCharacters(in: .whitespacesAndNewlines) }
        } catch { failure = error.localizedDescription }
        // Sandbox unavailable: keep the files in the workspace, which the model can read too.
        if paths.isEmpty {
            let keep = Tools.workspace.appendingPathComponent(".cutoff")
            try? FileManager.default.createDirectory(at: keep, withIntermediateDirectories: true)
            for (n, body) in files { try? body.write(to: keep.appendingPathComponent(n), atomically: true, encoding: .utf8) }
            paths = files.map { "/workspace/.cutoff/\($0.0)" }
        }
        let chars = files.count > 1 ? files[1].1.count : call.count
        var msg = "Error: your tool call was cut off by the length limit before it was complete, so it was NOT run.\n"
        msg += "What you wrote for it is saved in the Linux sandbox: the whole call at \(paths[0])"
        if paths.count > 1 { msg += ", and the unfinished `\(files[1].0.split(separator: ".").last ?? "")` value (\(chars) characters) at \(paths[1])" }
        msg += ".\nDo not repeat it in one call. Continue in smaller pieces with run_shell, e.g. check the end with `tail -c 300 \(paths.last!)`, then append the rest in parts (cat >> FILE <<'EOF' ... EOF)."
        messages[t].running = false
        messages[t].text = "Cut-off tool call saved to \(paths[0].hasPrefix("/tmp/cutoff") ? "/tmp/cutoff" : "workspace")"
        messages[t].detail = msg + (failure.isEmpty ? "" : "\n\n(/tmp/cutoff failed: \(failure.prefix(300)))")
        return msg
    }

    /// A short line from the app (not the model) when a turn ends without an answer.
    private func note(_ s: String) {
        messages.append(Message(role: .assistant, text: "_\(s)_"))
    }
}

/// Runs the latest of a burst of updates at most once per `interval`: the first at once,
/// the last one when the interval ends (so nothing is lost, only coalesced).
@MainActor
final class Throttle {
    private let interval: Double
    private var last = -Double.infinity
    private var pending: (() -> Void)?
    private var scheduled = false

    init(_ interval: Double) { self.interval = interval }

    func run(_ f: @escaping () -> Void) {
        let now = CACurrentMediaTime()
        if !scheduled && now - last >= interval { last = now; f(); return }
        pending = f
        guard !scheduled else { return }
        scheduled = true
        DispatchQueue.main.asyncAfter(deadline: .now() + max(0, interval - (now - last))) {
            MainActor.assumeIsolated {
                self.scheduled = false
                self.flush()
            }
        }
    }

    func flush() {
        guard let p = pending else { return }
        pending = nil
        last = CACurrentMediaTime()
        p()
    }

    func cancel() { pending = nil }
}
