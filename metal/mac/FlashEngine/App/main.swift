// Flash Engine: a menu bar app that runs DeepSeek-V4.1 Flash (1-bit) in-process and serves the
// OpenAI API and the llama.cpp browser chat on http://127.0.0.1:8095.
// Left click: stats panel. Right click: Stop / Start, Restart, Open chat, Copy API URL, Quit.
import AppKit
import SwiftUI
import UniformTypeIdentifiers
import UserNotifications

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let engine = Engine()
    private var item: NSStatusItem!
    private let popover = NSPopover()
    private var lastThermal = ProcessInfo.processInfo.thermalState
    private var iconTimer: Timer?

    func applicationDidFinishLaunching(_ note: Notification) {
        item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        item.button?.target = self
        item.button?.action = #selector(clicked(_:))
        item.button?.sendAction(on: [.leftMouseUp, .rightMouseUp])

        popover.behavior = .transient
        let host = NSHostingController(rootView: PanelView(engine: engine))
        host.sizingOptions = [.preferredContentSize] // the popover follows the panel's height as rows come and go
        popover.contentViewController = host

        engine.onChange = { [weak self] in self?.refresh() }
        // the loading glyph fills up as the model loads; refresh it once a second
        iconTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.refresh() }
        refresh()
        engine.start()
    }

    func applicationWillTerminate(_ note: Notification) {
        engine.stopAndWait(timeout: 5)
    }

    // MARK: status item

    @objc private func clicked(_ sender: NSStatusBarButton) {
        let event = NSApp.currentEvent
        if event?.type == .rightMouseUp || event?.modifierFlags.contains(.control) == true {
            popover.performClose(nil)
            let menu = makeMenu()
            item.menu = menu
            item.button?.performClick(nil) // shows the menu
            item.menu = nil                 // so the next left click opens the panel again
        } else if popover.isShown {
            popover.performClose(nil)
        } else {
            // size it before showing: a popover that grows after it opens can end up above the menu bar
            if let v = popover.contentViewController?.view {
                v.layoutSubtreeIfNeeded()
                popover.contentSize = v.fittingSize
            }
            popover.show(relativeTo: sender.bounds, of: sender, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
            NSApp.activate()
        }
    }

    private func makeMenu() -> NSMenu {
        let m = NSMenu()
        // menus don't wrap: keep the status line short (the panel shows the whole message)
        let detail = engine.state.detail
        let status = NSMenuItem(title: detail.count > 70 ? String(detail.prefix(69)) + "…" : detail, action: nil, keyEquivalent: "")
        status.toolTip = detail
        status.isEnabled = false
        m.addItem(status)
        m.addItem(.separator())
        if engine.state.isRunning {
            m.addItem(withTitle: "Stop", action: #selector(stopEngine), keyEquivalent: "").target = self
        } else {
            let start = m.addItem(withTitle: "Start", action: #selector(startEngine), keyEquivalent: "")
            start.target = self
            start.isEnabled = engine.state != .stopping
        }
        m.addItem(withTitle: "Restart", action: #selector(restartEngine), keyEquivalent: "").target = self
        m.addItem(.separator())
        let chat = m.addItem(withTitle: "Open Chat in Browser", action: #selector(openChat), keyEquivalent: "")
        chat.target = self
        m.addItem(withTitle: "Copy API URL (\(Engine.apiURL))", action: #selector(copyURL), keyEquivalent: "").target = self
        m.addItem(withTitle: "Show Server Log", action: #selector(showLog), keyEquivalent: "").target = self
        m.addItem(withTitle: "Choose Model File…", action: #selector(chooseModel), keyEquivalent: "").target = self
        m.addItem(.separator())
        m.addItem(withTitle: "Quit Flash Engine", action: #selector(quit), keyEquivalent: "q").target = self
        m.autoenablesItems = false
        return m
    }

    @objc private func stopEngine() { engine.stop() }
    @objc private func startEngine() { engine.start() }
    @objc private func restartEngine() { engine.restart() }
    @objc private func openChat() { NSWorkspace.shared.open(Engine.chatURL) }
    @objc private func copyURL() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(Engine.apiURL, forType: .string)
    }
    @objc private func showLog() { NSWorkspace.shared.open(Engine.logURL) }
    @objc private func chooseModel() {
        let panel = NSOpenPanel()
        panel.title = "Choose the model (for split GGUFs, the first file: …-00001-of-0000N.gguf)"
        panel.allowedContentTypes = [UTType(filenameExtension: "gguf") ?? .data]
        panel.directoryURL = URL(fileURLWithPath: engine.modelPath).deletingLastPathComponent()
        NSApp.activate()
        guard panel.runModal() == .OK, let url = panel.url else { return }
        engine.modelPath = url.path
        engine.restart()
    }
    @objc private func quit() { NSApp.terminate(nil) }

    // MARK: icon + heat

    private func refresh() {
        let t = engine.thermal
        var fill: CGFloat = 1
        var dimmed = false
        switch engine.state {
        case .loading(let p, _): fill = CGFloat(p)
        case .stopped, .stopping, .failed: dimmed = true
        default: break
        }
        if case .failed = engine.state {
            item.button?.image = Mark.glyph(color: .systemRed, fill: 1, dimmed: false)
        } else {
            item.button?.image = Mark.glyph(color: heatColor(t), fill: fill, dimmed: dimmed)
        }
        item.button?.toolTip = "Flash Engine: \(engine.state.detail) · \(heatName(t))"

        if t == .critical && lastThermal != .critical {
            notifyCritical()
        }
        lastThermal = t
    }

    private func notifyCritical() {
        let center = UNUserNotificationCenter.current()
        center.requestAuthorization(options: [.alert, .sound]) { granted, _ in
            guard granted else { return }
            let c = UNMutableNotificationContent()
            c.title = "Flash Engine: Mac is critically hot"
            c.body = "macOS is throttling, so writing is much slower. Consider stopping the model until it cools down."
            c.sound = .default
            center.add(UNNotificationRequest(identifier: "thermal-critical", content: c, trigger: nil))
        }
    }
}

// `FlashEngine --make-icon DIR`: writes the app icon .iconset (used by metal/mac/build-app.sh)
let args = CommandLine.arguments
if args.count >= 3, args[1] == "--make-icon" {
    do { try Mark.writeIconset(to: URL(fileURLWithPath: args[2])); exit(0) }
    catch { fputs("make-icon: \(error)\n", stderr); exit(1) }
}
// `FlashEngine --make-glyphs DIR`: menu bar glyph states at 8x, to check the drawing
if args.count >= 3, args[1] == "--make-glyphs" {
    let states: [(String, NSImage)] = [
        ("normal", Mark.glyph(color: .black)), ("loading40", Mark.glyph(color: .black, fill: 0.4)),
        ("stopped", Mark.glyph(color: .black, dimmed: true)), ("fair", Mark.glyph(color: .systemYellow)),
        ("serious", Mark.glyph(color: .systemOrange)), ("critical", Mark.glyph(color: .systemRed)),
    ]
    try? FileManager.default.createDirectory(atPath: args[2], withIntermediateDirectories: true)
    for (name, img) in states {
        let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 144, pixelsHigh: 144, bitsPerSample: 8, samplesPerPixel: 4,
                                   hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        NSColor.white.setFill(); NSRect(x: 0, y: 0, width: 144, height: 144).fill()
        img.draw(in: NSRect(x: 0, y: 0, width: 144, height: 144))
        NSGraphicsContext.restoreGraphicsState()
        try? rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(args[2])/\(name).png"))
    }
    exit(0)
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory) // menu bar only, no Dock icon
app.run()
