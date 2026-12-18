// Engine.swift: drives the in-process llama.cpp server (Engine/flash_engine.cpp) and samples the stats
// the panel shows: engine state, tok/s, memory, heat, SSD reads.
import AppKit
import Combine
import Darwin
import Foundation

enum EngineState: Equatable {
    case stopped, loading(Double, Int), idle, prompting, writing, stopping, failed(String)

    var title: String {
        switch self {
        case .stopped:            return "Stopped"
        case .loading(let p, let s): return String(format: "Loading model… %d%% · %d s", Int(p * 100), s)
        case .idle:               return "Ready"
        case .prompting:          return "Reading prompt"
        case .writing:            return "Writing"
        case .stopping:           return "Stopping…"
        case .failed:             return "Error"
        }
    }
    /// short form for the panel's header badge
    var badge: String {
        if case .loading(let p, _) = self { return String(format: "Loading %d%%", Int(p * 100)) }
        return title
    }
    /// title plus the error message, for the menu
    var detail: String {
        if case .failed(let e) = self { return "Error: \(e)" }
        return title
    }
    var isRunning: Bool {
        switch self {
        case .loading, .idle, .prompting, .writing: return true
        default: return false
        }
    }
}

final class Engine: ObservableObject {
    static let port = 8095
    /// set at build time by metal/mac/build-app.sh (MODEL=..., default: models/dsv41/... in the repo)
    static var defaultModel: String { Bundle.main.object(forInfoDictionaryKey: "FlashEngineDefaultModel") as? String ?? "" }
    static var apiURL: String { "http://127.0.0.1:\(port)/v1" }
    static var chatURL: URL { URL(string: "http://127.0.0.1:\(port)/")! }
    static var logURL: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/FlashEngine/server.log")
    }

    // settings (UserDefaults)
    @Published var contextSize: Int = UserDefaults.standard.object(forKey: "contextSize") as? Int ?? 32768 {
        didSet { UserDefaults.standard.set(contextSize, forKey: "contextSize"); settingsChanged() }
    }
    @Published var exact: Bool = UserDefaults.standard.bool(forKey: "exact") {
        didSet { UserDefaults.standard.set(exact, forKey: "exact"); settingsChanged() }
    }
    var modelPath: String {
        get { UserDefaults.standard.string(forKey: "modelPath") ?? Engine.defaultModel }
        set { UserDefaults.standard.set(newValue, forKey: "modelPath") }
    }

    // live state
    @Published private(set) var state: EngineState = .stopped
    @Published private(set) var writeTps: Double = 0          // now (3 s window)
    @Published private(set) var lastWriteTps: Double = 0     // latest finished request
    @Published private(set) var avgWriteTps: Double = 0      // since start, time spent writing only
    @Published private(set) var lastPromptTps: Double = 0
    @Published private(set) var promptTokens: UInt64 = 0     // tokens of the prompt being read
    @Published private(set) var history: [Double] = []       // writing tok/s, one per second, last 2 min
    @Published private(set) var system = SystemStats()
    @Published private(set) var thermal: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState

    var onChange: (() -> Void)?

    private var timer: Timer?
    private var restartPending = false
    private var genSamples: [(t: Double, n: UInt64)] = []
    private var writingSeconds = 0.0
    private var writingTokens: UInt64 = 0
    private var lastGen: UInt64 = 0
    private var promptStart: UInt64 = 0
    private var lastTick = Date()
    private let sampler = SystemSampler()

    init() {
        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in self?.tick() }
        NotificationCenter.default.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main) { [weak self] _ in
            self?.thermalChanged()
        }
    }

    // MARK: control

    func start() {
        guard !state.isRunning, state != .stopping else { return }
        guard FileManager.default.fileExists(atPath: modelPath) else {
            appError = "model not found at \(modelPath). Right-click the icon → Choose Model File…"; tick(); return
        }
        if Engine.portInUse(Engine.port) {
            appError = "port \(Engine.port) is already in use (another server running?)"; tick(); return
        }
        appError = nil
        prepareLog()
        writingSeconds = 0; writingTokens = 0; lastGen = 0; genSamples = []; history = []
        writeTps = 0; lastWriteTps = 0; avgWriteTps = 0; lastPromptTps = 0
        let rc = flash_engine_start(modelPath, Int32(contextSize), exact ? 1 : 0, Int32(Engine.port), Engine.logURL.path)
        if rc != 0 { appError = "the engine is still running" }
        tick()
    }

    func stop() {
        restartPending = false
        flash_engine_stop()
        tick()
    }

    func restart() {
        if state.isRunning {
            restartPending = true
            flash_engine_stop()
            tick()
        } else {
            start()
        }
    }

    /// Stops the engine and waits (up to `timeout`) for it to let go of the model.
    func stopAndWait(timeout: TimeInterval) {
        flash_engine_stop()
        let end = Date().addingTimeInterval(timeout)
        var s = flash_engine_status()
        repeat {
            flash_engine_get_status(&s)
            if s.state == FLASH_ENGINE_STOPPED || s.state == FLASH_ENGINE_FAILED { return }
            Thread.sleep(forTimeInterval: 0.1)
        } while Date() < end
    }

    private func settingsChanged() {
        if state.isRunning { restart() }
    }

    // MARK: sampling

    private func tick() {
        var s = flash_engine_status()
        flash_engine_get_status(&s)
        let now = Date()
        let dt = now.timeIntervalSince(lastTick)
        lastTick = now

        let newState: EngineState
        switch s.state {
        case FLASH_ENGINE_LOADING:
            // most of a load is one long read-ahead call (madvise) that reports nothing: until the real
            // progress moves, estimate it from how long the last load took
            let start = loadStart ?? now
            loadStart = start
            let secs = now.timeIntervalSince(start)
            let last = UserDefaults.standard.double(forKey: "lastLoadSeconds")
            let estimate = min(0.95, secs / (last > 0 ? last : 45) * 0.95)
            newState = .loading(max(Double(s.load_progress), estimate), Int(secs))
        case FLASH_ENGINE_STOPPING: newState = .stopping
        case FLASH_ENGINE_FAILED:
            newState = .failed(withUnsafeBytes(of: s.error) { String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self) })
        case FLASH_ENGINE_READY:
            if s.n_prompting > 0 { newState = .prompting }
            else if s.n_active > 0 { newState = .writing }
            else { newState = .idle }
        default:
            // errors found before the engine started (port busy, model missing) stay until the next Start
            newState = appError.map { .failed($0) } ?? .stopped
        }

        // writing speed: tokens over the last 3 s
        let t = now.timeIntervalSinceReferenceDate
        genSamples.append((t, s.n_gen))
        genSamples.removeAll { t - $0.t > 3.05 }
        if let first = genSamples.first, t - first.t > 0.5, newState == .writing || s.n_gen != first.n {
            writeTps = Double(s.n_gen - first.n) / (t - first.t)
        } else if newState != .writing {
            writeTps = 0
        }
        if newState == .writing {
            writingSeconds += dt
            writingTokens += s.n_gen &- lastGen
            if writingSeconds > 1 { avgWriteTps = Double(writingTokens) / writingSeconds }
        }
        if newState == .prompting, state != .prompting { promptStart = lastPromptTotal }
        promptTokens = s.n_prompt &- promptStart
        lastPromptTotal = s.n_prompt
        lastGen = s.n_gen
        lastWriteTps = s.last_gen_tps
        lastPromptTps = s.last_prompt_tps

        if newState.isRunning || !history.isEmpty {
            history.append(newState.isRunning ? writeTps : 0)
            if history.count > 120 { history.removeFirst(history.count - 120) }
        }

        system = sampler.sample()
        thermal = ProcessInfo.processInfo.thermalState

        if newState == .idle, let start = loadStart {
            UserDefaults.standard.set(now.timeIntervalSince(start), forKey: "lastLoadSeconds")
        }
        if case .loading = newState {} else { loadStart = nil }

        let changed = newState != state
        state = newState
        if restartPending, newState == .stopped || {
            if case .failed = newState { return true } else { return false }
        }() {
            restartPending = false
            start()
            return
        }
        if changed { onChange?() }
    }
    private var lastPromptTotal: UInt64 = 0
    private var appError: String?
    private var loadStart: Date?

    private func thermalChanged() {
        DispatchQueue.main.async {
            self.thermal = ProcessInfo.processInfo.thermalState
            self.onChange?()
        }
    }

    private func prepareLog() {
        let url = Engine.logURL
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        // keep one old log, start a fresh one each run
        let old = url.deletingPathExtension().appendingPathExtension("old.log")
        try? FileManager.default.removeItem(at: old)
        try? FileManager.default.moveItem(at: url, to: old)
    }

    static func portInUse(_ port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port).bigEndian)
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let r = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        return r == 0 // something answered on the port
    }
}

// MARK: - system stats

struct SystemStats {
    var ramUsed: UInt64 = 0        // bytes, whole Mac (active + wired + compressed)
    var ramTotal: UInt64 = ProcessInfo.processInfo.physicalMemory
    var swapUsed: UInt64 = 0
    var appFootprint: UInt64 = 0   // this app incl. the engine
    var ssdReadRate: Double = 0    // bytes/s read by this app
}

final class SystemSampler {
    private var lastRead: UInt64 = 0
    private var lastTime = Date()

    func sample() -> SystemStats {
        var st = SystemStats()

        var vm = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count) }
        }
        if kr == KERN_SUCCESS {
            let page = UInt64(vm_kernel_page_size)
            st.ramUsed = (UInt64(vm.active_count) + UInt64(vm.wire_count) + UInt64(vm.compressor_page_count)) * page
        }

        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        if sysctlbyname("vm.swapusage", &swap, &size, nil, 0) == 0 { st.swapUsed = swap.xsu_used }

        var info = task_vm_info_data_t()
        var icount = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr2 = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(icount)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &icount) }
        }
        if kr2 == KERN_SUCCESS { st.appFootprint = info.phys_footprint }

        var ru = rusage_info_v4()
        let ok = withUnsafeMutablePointer(to: &ru) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
        }
        let now = Date()
        if ok == 0 {
            let dt = now.timeIntervalSince(lastTime)
            if lastRead > 0, dt > 0, ru.ri_diskio_bytesread >= lastRead {
                st.ssdReadRate = Double(ru.ri_diskio_bytesread - lastRead) / dt
            }
            lastRead = ru.ri_diskio_bytesread
        }
        lastTime = now
        return st
    }
}
