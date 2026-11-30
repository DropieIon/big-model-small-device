// PanelView.swift: the panel under the menu bar icon (left click): state, speed, memory, heat, settings.
import ServiceManagement
import SwiftUI

struct PanelView: View {
    @ObservedObject var engine: Engine
    @State private var launchAtLogin = SMAppService.mainApp.status == .enabled
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            if case .failed(let e) = engine.state {
                Text(e).font(.callout).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            if case .loading(let p, _) = engine.state {
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: p).progressViewStyle(.linear)
                    Text(engine.state.title).font(.caption).foregroundStyle(.secondary)
                }
            }
            Divider()
            speed
            Divider()
            memory
            Divider()
            heat
            Divider()
            settings
            Divider()
            buttons
        }
        .padding(14)
        .frame(width: 320)
    }

    // MARK: sections

    private var header: some View {
        HStack(spacing: 10) {
            Image(nsImage: Mark.glyph(color: .labelColor)).resizable().frame(width: 22, height: 22)
            VStack(alignment: .leading, spacing: 2) {
                Text("Flash Engine").font(.headline)
                Text("DeepSeek-V4.1 Flash · 1-bit").font(.caption).foregroundStyle(.secondary).fixedSize()
            }
            Spacer(minLength: 8)
            HStack(spacing: 5) {
                Circle().fill(stateColor).frame(width: 8, height: 8)
                Text(engine.state.badge).font(.caption).lineLimit(1).fixedSize()
            }
        }
    }

    private var speed: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(String(format: "%.1f", engine.writeTps)).font(.system(size: 28, weight: .semibold, design: .rounded)).monospacedDigit()
                Text("tok/s writing now").foregroundStyle(.secondary)
                Spacer()
            }
            Sparkline(values: engine.history).frame(height: 44)
            row("Last answer", tps(engine.lastWriteTps))
            row("Average writing", tps(engine.avgWriteTps))
            row("Prompt reading", engine.state == .prompting
                ? "\(engine.promptTokens) tokens…" : tps(engine.lastPromptTps))
        }
    }

    private var memory: some View {
        let s = engine.system
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Memory").font(.subheadline.weight(.semibold))
                Spacer()
                Text("\(gb(s.ramUsed)) of \(gb(s.ramTotal))").foregroundStyle(.secondary).monospacedDigit()
            }
            ProgressView(value: Double(s.ramUsed), total: Double(max(s.ramTotal, 1))).tint(s.ramUsed > s.ramTotal * 9 / 10 ? .orange : .accentColor)
            row("Swap used", gb(s.swapUsed))
            row("Engine (without model file cache)", gb(s.appFootprint))
        }
    }

    private var heat: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Heat").font(.subheadline.weight(.semibold))
                Spacer()
                Circle().fill(Color(nsColor: heatColor(engine.thermal) ?? .systemGreen)).frame(width: 8, height: 8)
                Text(heatName(engine.thermal)).foregroundStyle(.secondary)
            }
            row("SSD reads", String(format: "%.0f MB/s", engine.system.ssdReadRate / 1e6))
        }
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 8) {
            Picker("Context", selection: $engine.contextSize) {
                Text("8K").tag(8192); Text("16K").tag(16384); Text("32K").tag(32768); Text("64K").tag(65536)
            }
            .pickerStyle(.segmented)
            Toggle("Exact model (no expert skipping, ~20% slower)", isOn: $engine.exact)
            Toggle("Launch at login", isOn: $launchAtLogin)
                .onChange(of: launchAtLogin) { _, on in
                    do { if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() } }
                    catch { launchAtLogin = SMAppService.mainApp.status == .enabled }
                }
            if engine.state.isRunning {
                Text("Changing context or exact mode reloads the model.").font(.caption2).foregroundStyle(.secondary)
            }
        }
        .font(.callout)
    }

    private var buttons: some View {
        HStack {
            if engine.state.isRunning {
                Button("Stop") { engine.stop() }
            } else {
                Button("Start") { engine.start() }.disabled(engine.state == .stopping)
            }
            Button("Open chat") { NSWorkspace.shared.open(Engine.chatURL) }.disabled(!isReady)
            Spacer()
            Button(copied ? "Copied" : "Copy API URL") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(Engine.apiURL, forType: .string)
                copied = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
            }
        }
    }

    // MARK: helpers

    private var isReady: Bool {
        switch engine.state { case .idle, .prompting, .writing: return true; default: return false }
    }

    private var stateColor: Color {
        switch engine.state {
        case .idle: return .green
        case .writing, .prompting: return .blue
        case .loading, .stopping: return .yellow
        case .failed: return .red
        case .stopped: return .gray
        }
    }

    private func row(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label).foregroundStyle(.secondary)
            Spacer()
            Text(value).monospacedDigit()
        }
        .font(.callout)
    }

    private func tps(_ v: Double) -> String { v > 0 ? String(format: "%.1f tok/s", v) : "–" }
    private func gb(_ b: UInt64) -> String { String(format: "%.1f GB", Double(b) / 1_073_741_824) }
}

func heatName(_ t: ProcessInfo.ThermalState) -> String {
    switch t {
    case .nominal: return "Cool"
    case .fair: return "Warm"
    case .serious: return "Hot (slower)"
    case .critical: return "Critical (throttling)"
    @unknown default: return "Unknown"
    }
}

/// nil = normal (the menu bar glyph stays a template image)
func heatColor(_ t: ProcessInfo.ThermalState) -> NSColor? {
    switch t {
    case .fair: return .systemYellow
    case .serious: return .systemOrange
    case .critical: return .systemRed
    default: return nil
    }
}

struct Sparkline: View {
    let values: [Double]

    var body: some View {
        GeometryReader { geo in
            let maxV = max(values.max() ?? 0, 1)
            let n = 120
            let step = geo.size.width / CGFloat(n - 1)
            let pts: [CGPoint] = values.enumerated().map { i, v in
                CGPoint(x: CGFloat(n - values.count + i) * step,
                        y: geo.size.height - CGFloat(v / maxV) * (geo.size.height - 4) - 2)
            }
            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.05))
                if pts.count > 1 {
                    Path { p in
                        p.move(to: CGPoint(x: pts[0].x, y: geo.size.height))
                        pts.forEach { p.addLine(to: $0) }
                        p.addLine(to: CGPoint(x: pts.last!.x, y: geo.size.height))
                        p.closeSubpath()
                    }
                    .fill(Color.accentColor.opacity(0.18))
                    Path { p in p.addLines(pts) }.stroke(Color.accentColor, lineWidth: 1.5)
                }
                Text(String(format: "max %.1f · last 2 min", values.max() ?? 0))
                    .font(.caption2).foregroundStyle(.secondary).padding(4)
            }
        }
    }
}
