import Foundation

/// The on-phone Linux sandbox: Alpine Linux (aarch64) run by ios-linuxkit's userspace
/// kernel and interpreter inside this app (see ios/Linux). The agent workspace
/// (Documents/Workspace) is mounted at /workspace, so uploads and the agent's files are
/// the same files on both sides.
final class Linux: @unchecked Sendable {
    static let shared = Linux()

    struct Output { var text: String; var code: Int32; var timedOut: Bool; var cancelled: Bool }
    enum Failure: LocalizedError {
        case boot(String), missingRoot
        var errorDescription: String? {
            switch self {
            case .boot(let m): return "Linux failed to start: \(m)"
            case .missingRoot: return "The Linux filesystem is missing from the app bundle"
            }
        }
    }

    private let lock = NSLock()
    private var bootError: String?
    private var booting: Task<Void, Error>?

    static var support: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Linux")
    }
    static var root: URL { support.appendingPathComponent("root") }
    private static var scripts: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("linux-run")
    }

    var isReady: Bool { lsb_booted() != 0 }

    /// Boots once (first launch also unpacks the bundled filesystem, ~10 MB).
    func boot() async throws {
        let task: Task<Void, Error> = lock.withLock {
            if let t = booting { return t }
            let t = Task.detached(priority: .userInitiated) { try Self.bootNow() }
            booting = t
            return t
        }
        do { try await task.value } catch {
            lock.withLock { booting = nil }  // allow a retry
            throw error
        }
    }

    private static func bootNow() throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: root.appendingPathComponent("meta.db").path) {
            guard let bundled = Bundle.main.url(forResource: "rootfs", withExtension: nil) else { throw Failure.missingRoot }
            try fm.createDirectory(at: support, withIntermediateDirectories: true)
            let tmp = support.appendingPathComponent("root.unpacking")
            try? fm.removeItem(at: tmp)
            try fm.copyItem(at: bundled, to: tmp)
            try fm.moveItem(at: tmp, to: root)
            var rv = URLResourceValues()
            rv.isExcludedFromBackup = true  // re-creatable; packages can be large
            var r = root
            try? r.setResourceValues(rv)
        }
        try? fm.removeItem(at: scripts)
        try fm.createDirectory(at: scripts, withIntermediateDirectories: true)
        let ws = Tools.workspace
        #if targetEnvironment(simulator)
        let tmp = "/tmp"  // unix-socket paths must stay short; the simulator's temp dir is long
        #else
        let tmp = NSTemporaryDirectory().hasSuffix("/") ? String(NSTemporaryDirectory().dropLast()) : NSTemporaryDirectory()
        #endif
        var err = [CChar](repeating: 0, count: 256)
        let rc = lsb_boot(root.path, ws.path, scripts.path, tmp, &err, err.count)
        if rc != 0 { throw Failure.boot(String(cString: err)) }
        // DNS: the phone's resolvers, else public ones.
        var dns = [CChar](repeating: 0, count: 1024)
        let n = lsb_host_dns(&dns, dns.count)
        let conf = n > 0 ? String(cString: dns) : "nameserver 1.1.1.1\nnameserver 8.8.8.8\n"
        _ = runNow("printf '%s' '\(conf)' > /etc/resolv.conf", cwd: "/", timeout: 10, onOutput: nil, cancel: nil)
    }

    /// Runs `command` with /bin/sh in /workspace (or `cwd`). Output is stdout and stderr interleaved.
    func run(_ command: String, cwd: String = "/workspace", timeout: TimeInterval = 300,
             onOutput: ((String) -> Void)? = nil) async throws -> Output {
        try await boot()
        let cancel = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
        cancel.initialize(to: 0)
        defer { cancel.deallocate() }
        return await withTaskCancellationHandler {
            await Task.detached(priority: .userInitiated) {
                Self.runNow(command, cwd: cwd, timeout: timeout, onOutput: onOutput, cancel: cancel)
            }.value
        } onCancel: {
            cancel.pointee = 1
        }
    }

    private final class Sink {
        var data = Data()
        let onOutput: ((String) -> Void)?
        init(_ f: ((String) -> Void)?) { onOutput = f }
    }

    private static func runNow(_ command: String, cwd: String, timeout: TimeInterval,
                               onOutput: ((String) -> Void)?, cancel: UnsafeMutablePointer<Int32>?) -> Output {
        let name = UUID().uuidString + ".sh"
        let host = scripts.appendingPathComponent(name)
        do { try command.write(to: host, atomically: true, encoding: .utf8) } catch {
            return Output(text: "cannot write script: \(error.localizedDescription)", code: -1, timedOut: false, cancelled: false)
        }
        defer { try? FileManager.default.removeItem(at: host) }
        let sink = Sink(onOutput)
        let ctx = Unmanaged.passUnretained(sink).toOpaque()
        var timedOut: Int32 = 0
        let code: Int32 = withExtendedLifetime(sink) {
            lsb_run("/run/host/" + name, cwd, nil, Int32(timeout * 1000), { ctx, buf, len in
                guard let ctx, let buf else { return }
                let s = Unmanaged<Sink>.fromOpaque(ctx).takeUnretainedValue()
                let chunk = Data(bytes: buf, count: len)
                s.data.append(chunk)
                s.onOutput?(String(decoding: chunk, as: UTF8.self))
            }, ctx, cancel, &timedOut)
        }
        return Output(text: String(decoding: sink.data, as: UTF8.self), code: code,
                      timedOut: timedOut != 0, cancelled: (cancel?.pointee ?? 0) != 0)
    }
}
