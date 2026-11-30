import BackgroundTasks
import UIKit
import UserNotifications

/// Keeps a reply running after the user leaves the app.
///
/// iOS 26+: a BGContinuedProcessingTask (system progress UI, runs until done or
/// the system expires it). Always: a short UIKit background task to bridge the
/// moment between leaving the app and the processing task starting.
@MainActor
final class BackgroundWork {
    static let shared = BackgroundWork()
    // follows the bundle ID, which setup-iphone.sh makes unique per developer team
    static let idPrefix = (Bundle.main.bundleIdentifier ?? "dev.bigllmsmallphone.app") + ".reply."

    private var legacy: UIBackgroundTaskIdentifier = .invalid
    private var task: AnyObject?          // BGContinuedProcessingTask (iOS 26+)
    private var active = false
    private var onExpire: (() -> Void)?
    private var tokens = 0, ticks = 0
    private var startedAt = Date()

    /// Call when a reply starts. `onExpire` must stop generation.
    func begin(prompt: String, onExpire: @escaping () -> Void) {
        end(success: false)
        active = true
        self.onExpire = onExpire
        tokens = 0; ticks = 0
        startedAt = Date()
        legacy = UIApplication.shared.beginBackgroundTask(withName: "reply") { [weak self] in
            MainActor.assumeIsolated { self?.endLegacy() }
        }
        if #available(iOS 26.0, *) {
            // One identifier per reply: a single wildcard handler is rejected at runtime.
            let id = Self.idPrefix + UUID().uuidString
            let ok = BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: .main) { [weak self] t in
                MainActor.assumeIsolated {
                    guard let self, let t = t as? BGContinuedProcessingTask else { t.setTaskCompleted(success: false); return }
                    self.attach(t)
                }
            }
            Self.log("register \(ok)")
            guard ok else { return }
            let req = BGContinuedProcessingTaskRequest(identifier: id, title: "Writing a reply",
                                                       subtitle: String(prompt.prefix(60)))
            req.strategy = .fail  // start now or not at all
            do { try BGTaskScheduler.shared.submit(req); Self.log("submitted") } catch { Self.log("submit failed: \(error)") }
        }
    }

    @available(iOS 26.0, *)
    private func attach(_ t: BGContinuedProcessingTask) {
        Self.log("continued-processing task started")
        guard active else { t.setTaskCompleted(success: true); return }
        task = t
        t.progress.totalUnitCount = 10_000
        t.expirationHandler = { [weak self] in
            Task { @MainActor in
                Self.log("expired by the system")
                self?.onExpire?()
                self?.end(success: false)
            }
        }
        report()
    }

    /// Progress from the engine: every layer and every token moves the bar, so
    /// the system sees steady progress even during a long prompt read.
    func tick(newTokens: Int = 0) {
        guard active else { return }
        tokens += newTokens
        ticks += 1
        if newTokens > 0 || ticks % 16 == 0 { report() }
        // Don't cook the phone while nobody is watching.
        if UIApplication.shared.applicationState != .active && Thermal.level >= 3 {
            onExpire?()
        }
    }

    private func report() {
        guard #available(iOS 26.0, *), let t = task as? BGContinuedProcessingTask else { return }
        let done = min(9_990, Int64(tokens) * 15 + Int64(ticks / 10))
        if done > t.progress.completedUnitCount { t.progress.completedUnitCount = done }
        t.updateTitle("Writing a reply", subtitle: tokens > 0 ? "\(tokens) tokens · \(fmtTime(Date().timeIntervalSince(startedAt)))" : "Reading…")
    }

    /// Call when the reply is finished (or stopped).
    func end(success: Bool) {
        if active { Self.log("end success=\(success) tokens=\(tokens) state=\(UIApplication.shared.applicationState.rawValue)") }
        active = false
        onExpire = nil
        if #available(iOS 26.0, *), let t = task as? BGContinuedProcessingTask {
            t.progress.completedUnitCount = t.progress.totalUnitCount
            t.setTaskCompleted(success: success)
        }
        task = nil
        endLegacy()
    }

    private func endLegacy() {
        if legacy != .invalid { UIApplication.shared.endBackgroundTask(legacy); legacy = .invalid }
    }

    /// Appends to Documents/loadtrace.txt (read by tests and when debugging on the phone).
    static func log(_ line: String) {
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("loadtrace.txt")
        let text = "\(Date().formatted(.iso8601.time(includingFractionalSeconds: true))) bg: \(line)\n"
        if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(Data(text.utf8)); try? h.close() }
        else { try? text.write(to: url, atomically: true, encoding: .utf8) }
    }

    // MARK: notifications

    func requestNotificationPermission() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert]) { _, _ in }
    }

    /// Tell the user a reply finished while the app was in the background.
    func notifyIfBackground(reply: String) {
        guard UIApplication.shared.applicationState != .active, !reply.isEmpty else { return }
        let c = UNMutableNotificationContent()
        c.title = "Reply ready"
        c.body = String(reply.prefix(180))
        c.sound = nil  // silent: a finished reply shows a banner, no sound
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: c, trigger: nil))
    }
}
