import Charts
import SwiftUI

/// Every screen in the stats flow is a value on one navigation path, so pushes
/// always stack in the order they were tapped.
enum StatsRoute: Hashable {
    case dashboard
    case metric(Metric)
    case sessions

    @ViewBuilder var view: some View {
        switch self {
        case .dashboard: StatsDashboard()
        case .metric(let m): MetricDetail(metric: m)
        case .sessions: SessionsList()
        }
    }
}

/// Grid of every stat, each with a live sparkline. Tap one for its full chart.
struct StatsDashboard: View {
    @ObservedObject var store = StatsStore.shared
    @State private var confirmClear = false

    var body: some View {
        ScrollView {
            ThermalCard(level: store.thermal)
                .padding(.horizontal)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                ForEach(Metric.allCases.filter { $0 != .temperature }) { m in
                    NavigationLink(value: StatsRoute.metric(m)) { MetricCard(metric: m, points: store.points(m)) }
                        .buttonStyle(BouncyButtonStyle())
                        .accessibilityIdentifier("metric-\(m.rawValue)")
                }
            }
            .padding()
            Text("This session: since \(store.current.start.formatted(date: .omitted, time: .shortened)) · a sample every \(Int(StatsStore.interval)) s"
                 + (store.current.batteryPer1kTokens.map { String(format: " · %.1f%% battery per 1k tokens", $0) } ?? ""))
                .font(.caption).foregroundStyle(.secondary)
                .accessibilityIdentifier("session-caption")
            NavigationLink(value: StatsRoute.sessions) {
                Label("Sessions (\(store.sessions.count))", systemImage: "clock.arrow.circlepath")
                    .font(.footnote.weight(.medium))
                    .padding(.horizontal, 14).padding(.vertical, 8)
                    .glass(Capsule(), interactive: true)
            }
            .buttonStyle(BouncyButtonStyle())
            .accessibilityIdentifier("sessions")
            .padding(.vertical, 6)
            HStack(spacing: 16) {
                ShareLink(item: store.exportURL) { Label("Export", systemImage: "square.and.arrow.up") }
                Button("Clear", systemImage: "trash", role: .destructive) { confirmClear = true }
            }
            .font(.footnote)
            .padding(.bottom, 24)
        }
        .navigationTitle("Stats")
        .accessibilityIdentifier("stats-dashboard")
        .confirmationDialog("Delete all saved stats?", isPresented: $confirmClear) {
            Button("Delete", role: .destructive) { store.clear() }
        }
    }
}

/// Live temperature: big animated gauge plus a tap-through to the trace.
struct ThermalCard: View {
    var level: Int

    var body: some View {
        NavigationLink(value: StatsRoute.metric(.temperature)) {
            HStack(spacing: 14) {
                ZStack {
                    Circle().stroke(Color.secondary.opacity(0.15), lineWidth: 7)
                    Circle()
                        .trim(from: 0, to: 0.25 + 0.25 * Double(level))
                        .stroke(AngularGradient(colors: [.green, .yellow, .orange, .red], center: .center,
                                                startAngle: .degrees(0), endAngle: .degrees(360)),
                                style: StrokeStyle(lineWidth: 7, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                    Image(systemName: Thermal.icon(level))
                        .font(.title3)
                        .foregroundStyle(Thermal.color(level))
                        .symbolEffect(.pulse, isActive: level >= 2)
                }
                .frame(width: 54, height: 54)
                VStack(alignment: .leading, spacing: 3) {
                    Text(Thermal.name(level)).font(.headline).contentTransition(.interpolate)
                    Text(Thermal.advice(level)).font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.leading)
                }
                Spacer()
                Image(systemName: "chevron.right").font(.caption).foregroundStyle(.tertiary)
            }
            .padding(14)
            .glass(RoundedRectangle(cornerRadius: 18))
            .animation(.spring(duration: 0.6), value: level)
        }
        .buttonStyle(BouncyButtonStyle())
    }
}

/// Small card: icon, latest value, sparkline that draws itself in.
struct MetricCard: View {
    let metric: Metric
    let points: [(Date, Double)]
    @State private var reveal = 0.0

    var body: some View {
        let recent = Array(points.suffix(30))
        VStack(alignment: .leading, spacing: 6) {
            Label(metric.title, systemImage: metric.icon)
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Text(recent.last.map { metric.format($0.1) } ?? "–")
                .font(.system(.title3, design: .rounded).weight(.semibold).monospacedDigit())
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
            Chart(Array(recent.enumerated()), id: \.offset) { i, p in
                AreaMark(x: .value("i", i), y: .value("v", p.1 * reveal))
                    .foregroundStyle(LinearGradient(colors: [metric.colors[0].opacity(0.35), .clear], startPoint: .top, endPoint: .bottom))
                    .interpolationMethod(.catmullRom)
                LineMark(x: .value("i", i), y: .value("v", p.1 * reveal))
                    .foregroundStyle(LinearGradient(colors: metric.colors, startPoint: .leading, endPoint: .trailing))
                    .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round))
                    .interpolationMethod(.catmullRom)
            }
            .chartXAxis(.hidden)
            .chartYAxis(.hidden)
            .chartYScale(domain: 0...max(0.0001, (recent.map(\.1).max() ?? 1) * 1.1))
            .frame(height: 44)
            .overlay { if recent.count < 2 { Text("No data yet").font(.caption2).foregroundStyle(.tertiary) } }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glass(RoundedRectangle(cornerRadius: 16))
        .onAppear { withAnimation(.spring(duration: 1.0, bounce: 0.25).delay(0.05)) { reveal = 1 } }
        .animation(.smooth, value: points.count)
    }
}

/// Full chart for one metric over one session (10-second samples): animated reveal,
/// session picker, scrubbing, summary.
struct MetricDetail: View {
    let metric: Metric
    @ObservedObject var store = StatsStore.shared
    @State private var sessionID: UUID?   // nil = this session
    @State private var reveal = 0.0
    @State private var selected: Date?
    @State private var confirmDelete = false

    private var session: Session { store.sessions.first { $0.id == sessionID } ?? store.current }
    private var data: [(Date, Double)] { store.points(metric, in: session) }
    private func name(_ s: Session) -> String { store.title(of: s) }

    var body: some View {
        let d = data
        let vals = d.map(\.1)
        let sel = selected.flatMap { s in d.min(by: { abs($0.0.timeIntervalSince(s)) < abs($1.0.timeIntervalSince(s)) }) }
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(sel.map { metric.format($0.1) } ?? vals.last.map(metric.format) ?? "–")
                        .font(.system(size: 40, weight: .semibold, design: .rounded).monospacedDigit())
                        .foregroundStyle(.primary)
                        .contentTransition(.numericText())
                        .animation(.snappy, value: sel?.1)
                    Text(sel.map { $0.0.formatted(date: .omitted, time: .standard) } ?? (vals.isEmpty ? "No data in this session yet" : "Latest 10 s"))
                        .font(.caption).foregroundStyle(.secondary)
                }
                Menu {
                    Picker("Session", selection: $sessionID) {
                        ForEach(store.sessions.reversed()) { s in
                            Text(name(s)).tag(s.id == store.current.id ? UUID?.none : UUID?.some(s.id))
                        }
                    }
                    Divider()
                    Button("Delete this session", systemImage: "trash", role: .destructive) { confirmDelete = true }
                } label: {
                    Label(name(session), systemImage: "clock.arrow.circlepath")
                        .font(.footnote.weight(.medium))
                        .padding(.horizontal, 12).padding(.vertical, 7)
                        .glass(Capsule(), interactive: true)
                }
                .accessibilityIdentifier("session-picker")
                .confirmationDialog("Delete \(name(session))?", isPresented: $confirmDelete, titleVisibility: .visible) {
                    Button("Delete", role: .destructive) {
                        store.delete(session.id)
                        sessionID = nil
                    }
                } message: {
                    Text("Its samples are removed from every graph.")
                }

                Chart {
                    ForEach(Array(d.enumerated()), id: \.offset) { _, p in
                        if metric == .temperature {
                            LineMark(x: .value("Time", p.0), y: .value(metric.title, p.1 * reveal))
                                .interpolationMethod(.stepEnd)
                                .foregroundStyle(LinearGradient(colors: [.green, .yellow, .orange, .red], startPoint: .bottom, endPoint: .top))
                                .lineStyle(StrokeStyle(lineWidth: 3, lineCap: .round))
                        } else {
                            AreaMark(x: .value("Time", p.0), y: .value(metric.title, p.1 * reveal))
                                .interpolationMethod(.monotone)
                                .foregroundStyle(LinearGradient(colors: [metric.colors[0].opacity(0.4), metric.colors[1].opacity(0.02)],
                                                                startPoint: .top, endPoint: .bottom))
                            LineMark(x: .value("Time", p.0), y: .value(metric.title, p.1 * reveal))
                                .interpolationMethod(.monotone)
                                .foregroundStyle(LinearGradient(colors: metric.colors, startPoint: .leading, endPoint: .trailing))
                                .lineStyle(StrokeStyle(lineWidth: 3, lineCap: .round))
                            PointMark(x: .value("Time", p.0), y: .value(metric.title, p.1 * reveal))
                                .symbolSize(d.count > 40 ? 0 : 30)
                                .foregroundStyle(metric.colors[1])
                        }
                    }
                    if let s = sel {
                        RuleMark(x: .value("Selected", s.0))
                            .foregroundStyle(Color.secondary.opacity(0.4))
                            .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                        PointMark(x: .value("Selected", s.0), y: .value(metric.title, s.1))
                            .symbolSize(140)
                            .foregroundStyle(metric.colors[1])
                    }
                    if metric != .temperature, let avg = vals.isEmpty ? nil : vals.reduce(0, +) / Double(vals.count) {
                        RuleMark(y: .value("Average", avg * reveal))
                            .foregroundStyle(Color.secondary.opacity(0.5))
                            .lineStyle(StrokeStyle(lineWidth: 1, dash: [2, 4]))
                            .annotation(position: .top, alignment: .leading) {
                                Text("avg \(metric.format(avg))").font(.caption2).foregroundStyle(.secondary)
                            }
                    }
                }
                .chartXSelection(value: $selected)
                .chartYScale(domain: metric == .temperature ? 0...3 : 0...max(0.0001, (vals.max() ?? 1) * 1.15))
                .chartYAxis {
                    if metric == .temperature {
                        AxisMarks(values: [0, 1, 2, 3]) { v in
                            AxisGridLine()
                            AxisValueLabel { Text(Thermal.name(v.as(Int.self) ?? 0)) }
                        }
                    } else {
                        AxisMarks()
                    }
                }
                .frame(height: 280)
                .animation(.spring(duration: 0.5), value: sessionID)
                .sensoryFeedback(.selection, trigger: sel?.0)

                if !vals.isEmpty && metric != .temperature {
                    HStack {
                        summary("Min", vals.min()!)
                        summary("Average", vals.reduce(0, +) / Double(vals.count))
                        summary("Max", vals.max()!)
                    }
                }
                if metric == .temperature {
                    Text("iOS gives apps four heat levels, not degrees. Hot means the chip is being slowed down to cool off.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            }
            .padding()
        }
        .navigationTitle(metric.title)
        .navigationBarTitleDisplayMode(.inline)
        .accessibilityIdentifier("detail-\(metric.rawValue)")
        .onAppear {
            reveal = 0
            withAnimation(.spring(duration: 1.1, bounce: 0.3)) { reveal = 1 }
        }
        .onChange(of: sessionID) {
            reveal = 0.3
            withAnimation(.spring(duration: 0.8, bounce: 0.3)) { reveal = 1 }
        }
    }

    private func summary(_ label: String, _ v: Double) -> some View {
        VStack(spacing: 2) {
            Text(metric.format(v)).font(.subheadline.weight(.semibold).monospacedDigit())
            Text(label).font(.caption2).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 10)
        .glass(RoundedRectangle(cornerRadius: 12))
    }
}

/// Every saved session, newest first: swipe one (or use Edit) to delete it.
struct SessionsList: View {
    @ObservedObject var store = StatsStore.shared

    var body: some View {
        List {
            Section {
                ForEach(store.sessions.reversed()) { s in
                    let speed = Metric.speed.average(in: s)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(store.title(of: s)).font(.subheadline.weight(.semibold))
                        Text(details(s, speed: speed)).font(.caption).foregroundStyle(.secondary)
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("session-row")
                    .swipeActions {
                        Button("Delete", systemImage: "trash", role: .destructive) { withAnimation { store.delete(s.id) } }
                    }
                }
                .onDelete { idx in
                    let ids = idx.map { Array(store.sessions.reversed())[$0].id }
                    withAnimation { ids.forEach(store.delete) }
                }
            } footer: {
                Text("A session runs from opening the app until it closes, sampled every \(Int(StatsStore.interval)) seconds. Deleting this session starts it over.")
            }
        }
        .navigationTitle("Sessions")
        .toolbar { EditButton() }
        .accessibilityIdentifier("sessions-list")
    }

    private func details(_ s: Session, speed: Double?) -> String {
        let span = (s.samples.last?.date ?? s.start).timeIntervalSince(s.start)
        var parts = [fmtTime(max(0, span)), "\(s.tokens) tokens"]  // the title already says when
        if s.id == store.current.id { parts.insert("since \(s.start.formatted(date: .omitted, time: .shortened))", at: 0) }
        if let v = speed { parts.append(Metric.speed.format(v)) }
        if let b = s.batteryPer1kTokens { parts.append(String(format: "%.1f%% battery per 1k tokens", b)) }
        return parts.joined(separator: " · ")
    }
}
