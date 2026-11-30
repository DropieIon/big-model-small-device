import Foundation
import SwiftUI
import UIKit

/// One finished reply, saved to disk so the history can be charted.
struct RunRecord: Codable, Identifiable, Equatable {
    var id = UUID()
    var date: Date
    var model: String
    var promptTokens: Int
    var promptSeconds: Double
    var tokens: Int
    var seconds: Double
    var gb: Double
    var drafted: Int
    var accepted: Int
    var passes: Int
    var elapsed: Double        // whole answer, wall clock
    var thermal: Int           // ProcessInfo.ThermalState raw value at the end
    var battery: Double?       // 0...1
    var pinnedGB: Double?
    var joules: Double?        // CPU energy while writing (optional: older runs lack it)
    var bgSeconds: Double?     // writing time with the screen off / app in the background
    var batteryStart: Double?  // 0...1 when the question was sent (`battery` is at the end)
    var lowPower: Bool?        // Low Power Mode was on at some point
    var profile: [String: Double]?  // where the time went (WriteStats.profile)
}

/// What happened during one 10-second window of a session: sums over that window.
struct SessionSample: Codable, Equatable {
    var date: Date                 // end of the window
    var tokens = 0, promptTokens = 0, drafted = 0, accepted = 0
    var seconds = 0.0              // time spent writing tokens
    var promptSeconds = 0.0        // time spent reading prompts
    var gb = 0.0                   // flash read while writing
    var joules = 0.0               // CPU energy while writing
    var thermal = 0
    var battery: Double?           // 0...1
    var charging: Bool?
}

/// One run of the app, from launch until it is closed, sampled every 10 seconds.
struct Session: Codable, Identifiable, Equatable {
    var id = UUID()
    var start: Date
    var model: String?
    var samples: [SessionSample] = []
    var tokens: Int { samples.reduce(0) { $0 + $1.tokens } }

    /// Battery used per 1,000 tokens written, whole phone (screen, flash, everything), over
    /// the parts of the session spent on battery. iOS reports the level in 5% steps, so this
    /// needs at least one full step and a few hundred tokens; nil until then.
    var batteryPer1kTokens: Double? {
        var drop = 0.0, tokens = 0
        for (a, b) in zip(samples, samples.dropFirst()) where a.charging != true && b.charging != true {
            guard let x = a.battery, let y = b.battery else { continue }
            drop += max(0, x - y)
            tokens += b.tokens
        }
        return drop >= 0.05 && tokens >= 200 ? 100 * drop / Double(tokens) * 1000 : nil
    }
}

enum Thermal {
    static var level: Int {
        if let t = ProcessInfo.processInfo.environment["GLM_THERMAL"], let l = Int(t) { return max(0, min(3, l)) }  // UI tests
        return ProcessInfo.processInfo.thermalState.rawValue
    }
    static func name(_ l: Int) -> String { ["Cool", "Warm", "Hot", "Critical"][max(0, min(3, l))] }
    static func color(_ l: Int) -> Color { [Color.green, .yellow, .orange, .red][max(0, min(3, l))] }
    static func icon(_ l: Int) -> String {
        ["thermometer.low", "thermometer.medium", "thermometer.high", "thermometer.sun.fill"][max(0, min(3, l))]
    }
    static func advice(_ l: Int) -> String {
        switch l {
        case 0: return "Normal temperature."
        case 1: return "Slightly warm. Fine to keep going."
        case 2: return "Hot. iOS is slowing the chip down. Consider pausing for a few minutes."
        default: return "Very hot. Stop and let the phone cool down."
        }
    }
}

/// Everything you can chart.
enum Metric: String, CaseIterable, Identifiable {
    case speed, secondsPerToken, promptSpeed, guessRate, gbPerToken, flashSpeed, energy, temperature, battery
    var id: String { rawValue }

    var title: String {
        switch self {
        case .speed: return "Speed"
        case .secondsPerToken: return "Time per token"
        case .promptSpeed: return "Reading speed"
        case .guessRate: return "Guesses right"
        case .gbPerToken: return "Flash per token"
        case .flashSpeed: return "Flash speed"
        case .energy: return "Energy per token"
        case .temperature: return "Temperature"
        case .battery: return "Battery"
        }
    }
    var unit: String {
        switch self {
        case .speed, .promptSpeed: return "tok/s"
        case .secondsPerToken: return "s"
        case .guessRate, .battery: return "%"
        case .gbPerToken: return "GB"
        case .flashSpeed: return "GB/s"
        case .energy: return "J"
        case .temperature: return ""
        }
    }
    var icon: String {
        switch self {
        case .speed: return "bolt.fill"
        case .secondsPerToken: return "hourglass"
        case .promptSpeed: return "book"
        case .guessRate: return "wand.and.stars"
        case .gbPerToken: return "internaldrive"
        case .flashSpeed: return "speedometer"
        case .energy: return "leaf"
        case .temperature: return "thermometer.medium"
        case .battery: return "battery.75percent"
        }
    }
    var colors: [Color] {
        switch self {
        case .speed, .secondsPerToken: return [Color(red: 0.6, green: 0.35, blue: 1), Color(red: 1, green: 0.45, blue: 0.75)]
        case .promptSpeed: return [Color(red: 0.25, green: 0.55, blue: 1), Color(red: 0.35, green: 0.9, blue: 0.95)]
        case .guessRate: return [Color(red: 1, green: 0.45, blue: 0.75), Color(red: 1, green: 0.75, blue: 0.3)]
        case .gbPerToken, .flashSpeed: return [Color(red: 0.2, green: 0.75, blue: 0.85), Color(red: 0.3, green: 0.9, blue: 0.6)]
        case .energy: return [Color(red: 0.3, green: 0.85, blue: 0.45), Color(red: 0.75, green: 0.9, blue: 0.3)]
        case .temperature: return [.orange, .red]
        case .battery: return [.green, Color(red: 0.6, green: 0.9, blue: 0.3)]
        }
    }

    /// The metric over one 10-second window; nil when the window had nothing to measure
    /// (no tokens written, no prompt read), so idle time doesn't drag averages to zero.
    func value(_ w: SessionSample) -> Double? {
        let wrote = w.tokens > 0 && w.seconds > 0
        switch self {
        case .speed: return wrote ? Double(w.tokens) / w.seconds : nil
        case .secondsPerToken: return wrote ? w.seconds / Double(w.tokens) : nil
        case .promptSpeed: return w.promptTokens > 0 && w.promptSeconds > 0 ? Double(w.promptTokens) / w.promptSeconds : nil
        case .guessRate: return w.drafted > 0 ? 100 * Double(w.accepted) / Double(w.drafted) : nil
        case .gbPerToken: return wrote ? w.gb / Double(w.tokens) : nil
        case .flashSpeed: return wrote ? w.gb / w.seconds : nil
        case .energy: return wrote && w.joules > 0 ? w.joules / Double(w.tokens) : nil
        case .temperature: return Double(w.thermal)
        case .battery: return w.battery.map { $0 * 100 }
        }
    }

    /// Average over a session's windows that have a value.
    func average(in s: Session) -> Double? {
        let v = s.samples.compactMap(value)
        return v.isEmpty ? nil : v.reduce(0, +) / Double(v.count)
    }

    func format(_ v: Double) -> String {
        switch self {
        case .temperature: return Thermal.name(Int(v.rounded()))
        case .guessRate, .battery: return "\(Int(v.rounded()))%"
        case .speed, .promptSpeed: return String(format: "%.2f tok/s", v)
        case .secondsPerToken: return String(format: "%.2f s", v)
        case .gbPerToken: return String(format: "%.1f GB", v)
        case .flashSpeed: return String(format: "%.2f GB/s", v)
        case .energy: return fmtJoules(v)
        }
    }
}

/// Energy with sensible precision: "1.4 J", "0.23 J", "12 mJ", "0.4 mJ".
func fmtJoules(_ j: Double) -> String {
    if j >= 1 { return String(format: "%.1f J", j) }
    if j >= 0.1 { return String(format: "%.2f J", j) }
    let mj = j * 1000
    return String(format: mj >= 1 ? "%.0f mJ" : "%.1f mJ", mj)
}

/// "4.3 GB", or "30 MB" below 1 GB.
func fmtGB(_ gb: Double) -> String {
    gb >= 1 ? String(format: "%.1f GB", gb) : String(format: "%.0f MB", gb * 1000)
}

func fmtTime(_ s: Double) -> String {
    if s < 60 { return String(format: s < 10 ? "%.1f s" : "%.0f s", s) }
    let m = Int(s) / 60, r = Int(s) % 60
    return r == 0 ? "\(m) min" : "\(m) min \(r) s"
}

/// Saves every finished reply (runs.json, for export) and the sessions the charts show:
/// each app launch starts a session, sampled every 10 seconds (sessions.json).
@MainActor
final class StatsStore: ObservableObject {
    static let shared = StatsStore()
    static let interval = 10.0
    static let keepSessions = 20

    @Published private(set) var runs: [RunRecord] = []
    @Published private(set) var sessions: [Session] = []   // oldest first; the last one is this launch
    @Published private(set) var thermal = Thermal.level

    private let dir: URL
    private var timer: Timer?
    private var window = SessionSample(date: Date())       // sums since the last sample
    private var unsaved = 0

    private init() {
        dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        if let d = try? Data(contentsOf: dir.appendingPathComponent("runs.json")),
           let r = try? dec.decode([RunRecord].self, from: d) { runs = r }
        if let d = try? Data(contentsOf: dir.appendingPathComponent("sessions.json")),
           let s = try? dec.decode([Session].self, from: d) { sessions = s.filter { $0.tokens > 0 } }
        sessions.append(Session(start: Date()))
        if sessions.count > Self.keepSessions { sessions.removeFirst(sessions.count - Self.keepSessions) }
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("thermal.json"))  // old 2-day trace
        UIDevice.current.isBatteryMonitoringEnabled = true
        NotificationCenter.default.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { self.thermal = Thermal.level }
        }
        NotificationCenter.default.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { self.saveSessions() }
        }
        timer = Timer.scheduledTimer(withTimeInterval: Self.interval, repeats: true) { _ in
            MainActor.assumeIsolated { self.sample() }
        }
        timer?.tolerance = 1
    }

    var current: Session { sessions[sessions.count - 1] }

    var battery: Double? {
        let b = UIDevice.current.batteryLevel
        return b < 0 ? nil : Double(b)
    }

    func noteModel(_ name: String) { sessions[sessions.count - 1].model = name }

    /// "This session · model", or its start time for earlier ones.
    func title(of s: Session) -> String {
        let when = s.start.formatted(date: Calendar.current.isDateInToday(s.start) ? .omitted : .abbreviated, time: .shortened)
        return (s.id == current.id ? "This session" : when) + (s.model.map { " · \($0)" } ?? "")
    }

    /// Deletes a session's samples. Deleting this session starts it over from now.
    func delete(_ id: UUID) {
        if id == current.id {
            sessions[sessions.count - 1] = Session(start: Date(), model: current.model)
            window = SessionSample(date: Date())
        } else {
            sessions.removeAll { $0.id == id }
        }
        saveSessions()
    }

    /// Progress of a reply in flight: `new` and `old` are its cumulative stats now and at
    /// the previous call (nil at its first), so each bit of work lands in one window.
    func progress(_ new: WriteStats, since old: WriteStats?) {
        window.tokens += new.tokens - (old?.tokens ?? 0)
        window.promptTokens += new.promptTokens - (old?.promptTokens ?? 0)
        window.drafted += new.drafted - (old?.drafted ?? 0)
        window.accepted += new.accepted - (old?.accepted ?? 0)
        window.seconds += new.seconds - (old?.seconds ?? 0)
        window.promptSeconds += new.promptSeconds - (old?.promptSeconds ?? 0)
        window.gb += new.gb - (old?.gb ?? 0)
        window.joules += (new.joules ?? 0) - (old?.joules ?? 0)
    }

    func sample() {
        thermal = Thermal.level
        var w = window
        w.date = Date()
        w.thermal = thermal
        w.battery = battery
        w.charging = [.charging, .full].contains(UIDevice.current.batteryState)
        window = SessionSample(date: w.date)
        // A reply's last moments (under 2 s of writing right after a window that was writing)
        // go into that previous window: alone they are a few tokens over a fraction of a second
        // (3 tokens in 0.5 s read "5.9 tok/s" as the latest value after a 12.5 tok/s reply).
        let last = sessions.count - 1
        if w.seconds > 0 && w.seconds < 2, let i = sessions[last].samples.indices.last, sessions[last].samples[i].seconds > 0 {
            var p = sessions[last].samples[i]
            p.tokens += w.tokens; p.promptTokens += w.promptTokens; p.drafted += w.drafted; p.accepted += w.accepted
            p.seconds += w.seconds; p.promptSeconds += w.promptSeconds; p.gb += w.gb; p.joules += w.joules
            sessions[last].samples[i] = p
            w.tokens = 0; w.promptTokens = 0; w.drafted = 0; w.accepted = 0
            w.seconds = 0; w.promptSeconds = 0; w.gb = 0; w.joules = 0
        }
        sessions[sessions.count - 1].samples.append(w)
        if current.samples.count > 8640 { sessions[sessions.count - 1].samples.removeFirst() }  // a day
        unsaved += 1
        if unsaved >= 6 || w.tokens > 0 { saveSessions() }  // at least once a minute
    }

    func record(_ s: WriteStats, elapsed: Double, model: String, pinnedGB: Double?, batteryStart: Double? = nil,
                lowPower: Bool? = nil) {
        runs.append(RunRecord(date: Date(), model: model, promptTokens: s.promptTokens, promptSeconds: s.promptSeconds,
                              tokens: s.tokens, seconds: s.seconds, gb: s.gb, drafted: s.drafted, accepted: s.accepted,
                              passes: s.passes, elapsed: elapsed, thermal: Thermal.level, battery: battery, pinnedGB: pinnedGB,
                              joules: s.joules, bgSeconds: s.bgSeconds, batteryStart: batteryStart, lowPower: lowPower,
                              profile: s.profile))
        if runs.count > 2000 { runs.removeFirst(runs.count - 2000) }
        save(runs, "runs.json")
    }

    func clear() {
        runs = []
        sessions = [Session(start: Date(), model: current.model)]
        save(runs, "runs.json")
        saveSessions()
    }

    /// Data points of a metric in a session (default: this one).
    func points(_ m: Metric, in session: Session? = nil) -> [(Date, Double)] {
        (session ?? current).samples.compactMap { w in m.value(w).map { (w.date, $0) } }
    }

    var exportURL: URL { dir.appendingPathComponent("runs.json") }

    private func saveSessions() {
        unsaved = 0
        save(sessions, "sessions.json")
    }

    private func save<T: Encodable>(_ v: T, _ name: String) {
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        if let d = try? enc.encode(v) { try? d.write(to: dir.appendingPathComponent(name), options: .atomic) }
    }
}

/// Battery saver: on in Low Power Mode or once the phone runs hot. The engine then drafts
/// only confident guesses (less work thrown away).
@MainActor
final class PowerPolicy: ObservableObject {
    static let shared = PowerPolicy()
    @Published private(set) var saving = false
    @Published private(set) var reason = ""

    private init() {
        let nc = NotificationCenter.default
        for name in [Notification.Name.NSProcessInfoPowerStateDidChange, ProcessInfo.thermalStateDidChangeNotification] {
            nc.addObserver(forName: name, object: nil, queue: .main) { _ in MainActor.assumeIsolated { self.update() } }
        }
        update()
    }

    func update() {
        let p = ProcessInfo.processInfo
        let forced = p.environment["GLM_POWER_SAVER"] == "1"  // UI tests
        let low = p.isLowPowerModeEnabled, hot = p.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
        let r = forced || low ? "Low Power Mode is on" : hot ? "The phone is hot" : ""
        if r != reason { reason = r }
        if saving != !r.isEmpty { saving = !r.isEmpty }
    }
}
