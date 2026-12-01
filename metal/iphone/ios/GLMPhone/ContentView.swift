import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var chat = ChatModel()
    @State private var input = ""
    @State private var followBottom = true  // keep the newest text in view (off while reading above)
    @State private var showImporter = false
    @State private var showInfo = false
    @State private var showHistory = false
    @State private var showFiles = false
    @State private var attaching = false
    @State private var attached: [String] = []
    @State private var chartMetric: Metric?
    @State private var infoPath: [StatsRoute] = []
    @ObservedObject private var statsStore = StatsStore.shared
    @ObservedObject private var power = PowerPolicy.shared
    @State private var lowMemoryDismissed = false
    @ObservedObject private var chatStore = ChatStore.shared
    @State private var didAuto = false
    @FocusState private var focused: Bool

    var body: some View {
        NavigationStack {
            ZStack {
                StarfieldBackground(phase: chat.phase)
                if chat.modelName == nil { picker } else { conversation }
            }
            .navigationTitle(chat.modelName.map(shortName) ?? "")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data]) { result in
                if case .success(let url) = result { chat.load(url) }
            }
            .sheet(isPresented: $showInfo) { info }
            .sheet(isPresented: $showHistory) { HistoryView(chat: chat) }
            .sheet(isPresented: $showFiles) { WorkspaceView() }
            .sheet(item: $chartMetric) { m in
                NavigationStack {
                    MetricDetail(metric: m)
                        .toolbar { Button("Done") { chartMetric = nil } }
                }
                .presentationDetents([.medium, .large])
            }
        }
        .environment(\.openMetric, { chartMetric = $0 })
        .overlay {
            if let n = chat.loadingName {
                GalaxyIntro(name: shortName(n), progress: chat.loadProgress,
                            finished: !chat.isBusy && chat.phase != .loading) {
                    withAnimation(.easeOut(duration: 0.6)) { chat.loadingName = nil }
                }
                .transition(.opacity)
                // Only block touches while the model is still loading; the dive and fade-out
                // that follow must not swallow the first tap on the chat.
                .allowsHitTesting(chat.isBusy)
                .onAppear { chat.trace("galaxy visible") }
            }
        }
        .sensoryFeedback(.impact(weight: .light), trigger: chat.messages.count)
        .sensoryFeedback(.impact(flexibility: .soft, intensity: 0.4), trigger: chat.loadingName == nil)
        .onAppear(perform: autoRun)
    }

    private func shortName(_ file: String) -> String {
        file.replacingOccurrences(of: ".glms", with: "").replacingOccurrences(of: "-q4", with: "")
    }

    // MARK: toolbar

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        if chat.modelName != nil {
            // Two quiet groups: where things are on the left, what's happening on the right.
            ToolbarItem(placement: .topBarLeading) {
                Button("Chats", systemImage: "list.bullet") { showHistory = true }
            }
            ToolbarItem(placement: .topBarLeading) {
                Button("Files", systemImage: "folder") { showFiles = true }
            }
            ToolbarItem(placement: .topBarTrailing) {
                Button { showInfo = true } label: {
                    ContextRing(fraction: contextFraction, heat: statsStore.thermal)
                }
                .accessibilityLabel("Info")
                .accessibilityValue("context \(contextLevel.spoken)"
                                    + (statsStore.thermal > 0 ? ", phone \(Thermal.name(statsStore.thermal).lowercased())" : ""))
            }
            ToolbarItem(placement: .topBarTrailing) {
                Button("New chat", systemImage: "square.and.pencil") { chat.newChat() }
                    .disabled(chat.isBusy)
            }
        }
    }

    // MARK: model picker

    private var picker: some View {
        VStack(spacing: 28) {
            Spacer()
            ThinkingOrb(phase: chat.isBusy ? .loading : .idle, showsProgress: false)
                .frame(width: 200, height: 200)
            Text("Big Model Small Phone").font(.title3.weight(.semibold))
            VStack(spacing: 10) {
                ForEach(chat.availableModels, id: \.self) { url in
                    Button {
                        chat.load(url)
                    } label: {
                        HStack {
                            Image(systemName: "cpu")
                            Text(shortName(url.lastPathComponent)).fontWeight(.medium)
                            Spacer()
                            Image(systemName: "arrow.right")
                        }
                        .padding()
                        .glass(RoundedRectangle(cornerRadius: 18), interactive: true)
                    }
                    .buttonStyle(BouncyButtonStyle())
                    .disabled(chat.isBusy)
                    .accessibilityIdentifier("model-\(url.lastPathComponent)")
                }
                Button { showImporter = true } label: {
                    Label("Open file", systemImage: "folder").font(.subheadline)
                }
                .padding(.top, 4)
                if !chatStore.chats.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Recent chats").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        ForEach(chatStore.chats.prefix(3)) { c in
                            Button { chat.open(c) } label: {
                                HStack {
                                    Image(systemName: c.agent ? "wrench.and.screwdriver" : "bubble.left")
                                        .foregroundStyle(.secondary)
                                    Text(c.title).lineLimit(1)
                                    Spacer()
                                    Text(c.updated, format: .relative(presentation: .named))
                                        .font(.caption2).foregroundStyle(.tertiary)
                                }
                                .font(.subheadline)
                                .padding(.horizontal, 14).padding(.vertical, 10)
                                .glass(RoundedRectangle(cornerRadius: 14), interactive: true)
                            }
                            .buttonStyle(BouncyButtonStyle())
                            .disabled(chat.isBusy)
                            .accessibilityIdentifier("recent-chat")
                        }
                    }
                    .padding(.top, 12)
                }
            }
            .padding(.horizontal, 24)
            if chat.status.hasPrefix("Failed") {
                Text(chat.status).font(.caption).foregroundStyle(.red).padding(.horizontal)
            }
            Spacer()
        }
        .onAppear { chat.scanDocuments() }
    }

    // MARK: conversation

    private var conversation: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    if chat.messages.isEmpty {
                        VStack(spacing: 18) {
                            ThinkingOrb(phase: .idle, showsProgress: false).frame(width: 170, height: 170)
                            Text("Ask anything").font(.headline).foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.top, 120)
                    }
                    LazyVStack(alignment: .leading, spacing: 14) {
                        ForEach(chat.messages) { m in
                            Row(message: m, streaming: chat.isBusy && m.id == chat.messages.last?.id).id(m.id)
                                .transition(.asymmetric(insertion: .move(edge: .bottom).combined(with: .opacity), removal: .opacity))
                        }
                        if chat.isBusy && chat.phase != .idle {
                            WorkingRow(phase: chat.phase, progress: chat.layerProgress, beat: chat.tokenBeat, live: chat.live).id("working")
                                .transition(.opacity.combined(with: .scale(scale: 0.9)))
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .animation(.spring(duration: 0.35), value: chat.messages.count)
                    .animation(.easeInOut(duration: 0.25), value: chat.isBusy)
                    // iOS 17 fallback for "is the bottom on screen" (iOS 18+ reads the scroll geometry).
                    Color.clear.frame(height: 1)
                        .onAppear { if #unavailable(iOS 18) { followBottom = true } }
                }
                .scrollDismissesKeyboard(.interactively)
                .modifier(FollowBottom(follow: $followBottom))
                .onChange(of: chat.messages.count) {
                    if chat.messages.last?.role == .user { followBottom = true }  // just sent: jump down
                    scroll(proxy)
                }
                .onChange(of: chat.messages.last?.text) { scroll(proxy) }
                .onChange(of: chat.isBusy) { scroll(proxy) }
                .onChange(of: followBottom) { if followBottom { scroll(proxy) } }
            }
            inputBar
        }
    }

    /// Follow the reply as it is written only while the bottom is on screen: scrolling up
    /// stops following (so you can read), scrolling back to the bottom resumes it.
    private func scroll(_ proxy: ScrollViewProxy) {
        guard followBottom else { return }
        withAnimation(.easeOut(duration: 0.2)) {
            if chat.isBusy { proxy.scrollTo("working", anchor: .bottom) }
            else if let id = chat.messages.last?.id { proxy.scrollTo(id, anchor: .bottom) }
        }
    }

    private var contextFraction: Double {
        chat.contextMax > 0 ? min(1, Double(chat.contextUsed) / Double(chat.contextMax)) : 0
    }
    private var contextLevel: ContextLevel { ContextLevel(fraction: contextFraction, used: chat.contextUsed) }

    private var canSend: Bool { !input.trimmingCharacters(in: .whitespaces).isEmpty }

    /// The user's text, prefixed with what was just uploaded so the agent knows to look.
    private func outgoing() -> String {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !attached.isEmpty else { return text }
        return "[Uploaded to /workspace: \(attached.joined(separator: ", "))]\n" + text
    }

    private var inputBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !attached.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(attached, id: \.self) { n in
                            Label(n, systemImage: n.hasSuffix("/") ? "folder.fill" : "doc.fill")
                                .font(.caption).lineLimit(1)
                                .padding(.horizontal, 10).padding(.vertical, 6)
                                .glass(Capsule())
                        }
                        Button { withAnimation { attached.removeAll() } } label: {
                            Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                        }
                        .accessibilityLabel("Clear attachments")
                    }
                    .padding(.horizontal, 14)
                }
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }
            if chat.mappedCrashed { mappedCrashBanner.transition(.move(edge: .bottom).combined(with: .opacity)) }
            if chat.lowMemory && !lowMemoryDismissed { lowMemoryBanner.transition(.move(edge: .bottom).combined(with: .opacity)) }
            if contextLevel >= .nearlyFull { contextBanner.transition(.move(edge: .bottom).combined(with: .opacity)) }
            inputRow
        }
        .animation(.spring(duration: 0.4), value: contextLevel)
        .fileImporter(isPresented: $attaching, allowedContentTypes: [.item, .folder], allowsMultipleSelection: true) { result in
            if case .success(let urls) = result {
                let names = Uploads.importItems(urls)
                withAnimation(.spring(duration: 0.35)) { attached += names }
            }
        }
    }

    /// The app died with mapped memory in use: this launch keeps the model in app memory.
    private var mappedCrashBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            VStack(alignment: .leading, spacing: 1) {
                Text("Mapped memory off for now").font(.subheadline.weight(.semibold))
                Text("The app closed unexpectedly while it was on, so this time the model is kept in the app's own memory.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 8)
            Button { chat.mappedCrashed = false } label: { Image(systemName: "xmark").font(.caption.weight(.bold)) }
                .buttonStyle(.plain)
                .accessibilityLabel("Dismiss")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .glass(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .padding(.horizontal, 12)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("mapped-crash-banner")
    }

    /// Shown when the model opened with little free memory: most of it streams from flash.
    private var lowMemoryBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "memorychip").foregroundStyle(.orange).symbolRenderingMode(.hierarchical)
            VStack(alignment: .leading, spacing: 1) {
                Text("Memory is tight, replies will be slow").font(.subheadline.weight(.semibold))
                Text("Only \(fmtGB(chat.pinnedGB)) of the model fits in memory right now. Close other apps; more is kept before the next reply once memory frees up.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 8)
            Button { lowMemoryDismissed = true } label: { Image(systemName: "xmark").font(.caption.weight(.bold)) }
                .buttonStyle(.plain)
                .accessibilityLabel("Dismiss")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .glass(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .padding(.horizontal, 12)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("low-memory-banner")
    }

    /// Shown above the composer once the chat nears the end of what the model can hold.
    private var contextBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: contextLevel.icon)
                .foregroundStyle(contextLevel.tint)
                .symbolRenderingMode(.hierarchical)
            VStack(alignment: .leading, spacing: 1) {
                Text(contextLevel == .full ? "This chat is full" : "This chat is almost full")
                    .font(.subheadline.weight(.semibold))
                Text(contextLevel == .full ? "Start a new one to keep going." : "Start a new one soon to keep replies coming.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 8)
            Button("New chat") { chat.newChat() }
                .font(.subheadline.weight(.semibold))
                .buttonStyle(.borderedProminent)
                .buttonBorderShape(.capsule)
                .tint(contextLevel.tint)
                .disabled(chat.isBusy)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .glass(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .padding(.horizontal, 12)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("context-banner")
    }

    private var inputRow: some View {
        HStack(alignment: .bottom, spacing: 10) {
            if chat.supportsTools {
                Button { attaching = true } label: {
                    Image(systemName: "paperclip")
                        .font(.system(size: 17, weight: .semibold))
                        .frame(width: 40, height: 40)
                        .glass(Circle(), interactive: true)
                }
                .buttonStyle(BouncyButtonStyle())
                .disabled(chat.isBusy)
                .accessibilityLabel("Attach files")
                .transition(.scale.combined(with: .opacity))
                Button { withAnimation(.spring(duration: 0.35)) { chat.thinking.toggle() } } label: {
                    Image(systemName: chat.thinking ? "brain.fill" : "brain")
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(chat.thinking ? AnyShapeStyle(LinearGradient(colors: [.purple, .pink], startPoint: .top, endPoint: .bottom))
                                                       : AnyShapeStyle(.secondary))
                        .contentTransition(.symbolEffect(.replace))
                        .frame(width: 40, height: 40)
                        .glass(Circle(), tint: chat.thinking ? .purple.opacity(0.25) : nil, interactive: true)
                }
                .buttonStyle(BouncyButtonStyle())
                .sensoryFeedback(.selection, trigger: chat.thinking)
                .disabled(chat.isBusy)
                .accessibilityLabel(chat.thinking ? "Thinking on" : "Thinking off")
                .accessibilityIdentifier("thinking-toggle")
            }
            TextField("Message", text: $input, axis: .vertical)
                .lineLimit(1...5)
                .focused($focused)
                .padding(.horizontal, 16)
                .padding(.vertical, 11)
                .glass(RoundedRectangle(cornerRadius: 22))
                .disabled(chat.isBusy)
            Button {
                if chat.isBusy { chat.stop() } else {
                    chat.send(outgoing())
                    input = ""
                    withAnimation { attached.removeAll() }
                }
            } label: {
                Image(systemName: chat.isBusy ? "stop.fill" : "arrow.up")
                    .font(.system(size: 17, weight: .bold))
                    .foregroundStyle(.white)
                    .frame(width: 42, height: 42)
                    .background(Circle().fill(chat.isBusy
                        ? AnyShapeStyle(Color.red.opacity(0.85))
                        : AnyShapeStyle(LinearGradient(colors: [chat.phase.colors.0, Phase.writing.colors.1],
                                                       startPoint: .topLeading, endPoint: .bottomTrailing))))
                    .overlay { if chat.isBusy { SpinRing(colors: [chat.phase.colors.0, chat.phase.colors.1]) } }
                    .contentTransition(.symbolEffect(.replace))
            }
            .buttonStyle(BouncyButtonStyle())
            .sensoryFeedback(.impact(weight: .medium), trigger: chat.isBusy)
            .disabled(!chat.isBusy && !canSend)
            .opacity(!chat.isBusy && !canSend ? 0.4 : 1)
            .accessibilityLabel(chat.isBusy ? "Stop" : "Send")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var info: some View {
        NavigationStack(path: $infoPath) {
            List {
                Section("Memory") {
                    HStack(spacing: 12) {
                        ContextRing(fraction: contextFraction, size: 28, glyph: false)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(contextLevel.title).font(.body.weight(.semibold))
                                .contentTransition(.interpolate)
                            Text(contextLevel.detail).font(.footnote).foregroundStyle(.secondary)
                        }
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("context-info")
                    if contextLevel >= .nearlyFull {
                        Button("Start a new chat", systemImage: "square.and.pencil") {
                            chat.newChat()
                            showInfo = false
                        }
                        .disabled(chat.isBusy)
                    }
                }
                if chat.supportsTools {
                    Section("Chat") {
                        Toggle(isOn: Binding(get: { chat.agentMode }, set: { chat.setTools($0) })) {
                            Label {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Tools")
                                    Text("Web search, files and code. Off: plain chat, faster replies. Switching starts a new chat.")
                                        .font(.caption2).foregroundStyle(.secondary)
                                }
                            } icon: { Image(systemName: "wrench.and.screwdriver") }
                        }
                        .font(.footnote)
                        .disabled(chat.isBusy)
                        .accessibilityIdentifier("tools-toggle")
                    }
                }
                Section("Phone") {
                    HStack {
                        Label("Temperature", systemImage: Thermal.icon(statsStore.thermal))
                            .symbolRenderingMode(.multicolor)
                        Spacer()
                        Text(Thermal.name(statsStore.thermal))
                            .fontWeight(.semibold)
                            .foregroundStyle(Thermal.color(statsStore.thermal))
                            .contentTransition(.interpolate)
                    }
                    .font(.footnote)
                    .contentShape(Rectangle())
                    .onTapGesture { infoPath.append(.metric(.temperature)) }
                    if power.saving {
                        Label {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Battery saver on").fontWeight(.semibold)
                                Text("\(power.reason). Guessing ahead only when sure; long thinking stops sooner.")
                                    .foregroundStyle(.secondary)
                            }
                        } icon: {
                            Image(systemName: "leaf.fill").foregroundStyle(.green)
                        }
                        .font(.footnote)
                        .accessibilityElement(children: .combine)
                        .accessibilityIdentifier("power-saver")
                    }
                    Toggle(isOn: $chat.backgroundAllowed) {
                        Label("Keep writing with screen off", systemImage: "moon.zzz")
                    }
                    .font(.footnote)
                    .accessibilityIdentifier("background-toggle")
                    if let b = statsStore.battery {
                        StatLine(icon: "battery.75percent", label: "Battery", value: "\(Int(b * 100))%", metric: .battery)
                    }
                    NavigationLink(value: StatsRoute.dashboard) {
                        Label("All stats & graphs", systemImage: "chart.xyaxis.line").font(.footnote.weight(.medium))
                    }
                    .accessibilityIdentifier("all-stats")
                }
                if chat.isMoE {
                    Section("Speed") {
                        Toggle(isOn: $chat.fastMode) {
                            Label {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Fast mode")
                                    Text("Skips weak experts not in memory: about 17% less read from flash. Replies change slightly.")
                                        .font(.caption2).foregroundStyle(.secondary)
                                }
                            } icon: { Image(systemName: "hare") }
                        }
                        .font(.footnote)
                        .disabled(chat.isBusy)
                        .accessibilityIdentifier("fast-mode-toggle")
                        if chat.isMoE {
                            Toggle(isOn: $chat.fewerExperts) {
                                Label {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("Fewer experts (test)")
                                        Text("Each word uses only its strongest experts. Less heat and flash; replies change slightly.")
                                            .font(.caption2).foregroundStyle(.secondary)
                                    }
                                } icon: { Image(systemName: "leaf") }
                            }
                            .font(.footnote)
                            .disabled(chat.isBusy)
                            .accessibilityIdentifier("fewer-experts-toggle")
                            Toggle(isOn: $chat.measureGuessCost) {
                                Label {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("Measure guess cost (test)")
                                        Text("Checks 1 to 8 guessed tokens in turn to time each. Same replies, slower.")
                                            .font(.caption2).foregroundStyle(.secondary)
                                    }
                                } icon: { Image(systemName: "stopwatch") }
                            }
                            .font(.footnote)
                            .disabled(chat.isBusy)
                            .accessibilityIdentifier("guess-cost-toggle")
                        }
                        Toggle(isOn: $chat.smoothText) {
                            Label {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Smooth text (test)")
                                    Text("New words fade in at 120 frames a second instead of 30. Same text; to measure its energy.")
                                        .font(.caption2).foregroundStyle(.secondary)
                                }
                            } icon: { Image(systemName: "sparkles") }
                        }
                        .font(.footnote)
                        .accessibilityIdentifier("smooth-text-toggle")
                        Toggle(isOn: $chat.efficiencyCores) {
                            Label {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Efficiency cores (test)")
                                    Text("Writes at a lower priority: slower, less energy per word. Same text.")
                                        .font(.caption2).foregroundStyle(.secondary)
                                }
                            } icon: { Image(systemName: "battery.100percent.bolt") }
                        }
                        .font(.footnote)
                        .disabled(chat.isBusy)
                        .accessibilityIdentifier("efficiency-cores-toggle")
                        if chat.gpuMatrixAvailable {
                            Toggle(isOn: $chat.gpuMatrixUnits) {
                                Label {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("GPU matrix units (test)")
                                        Text("Reads prompts in half precision on the GPU's matrix units. Replies change slightly.")
                                            .font(.caption2).foregroundStyle(.secondary)
                                    }
                                } icon: { Image(systemName: "square.grid.3x3") }
                            }
                            .font(.footnote)
                            .disabled(chat.isBusy)
                            .accessibilityIdentifier("gpu-matrix-toggle")
                        }
                        if chat.mappedGB > 0 {
                            StatLine(icon: "square.stack.3d.up", label: "Mapped", value: fmtGB(chat.mappedGB), metric: nil)
                                .accessibilityIdentifier("mapped-info")
                        }
                    }
                }
                Section("Model") { Text(chat.modelInfo).font(.footnote) }
                Section {
                    Button {
                        chat.runSpeedTest()
                    } label: {
                        HStack {
                            Label(chat.speedTestRunning ? "Testing… (about 30 s)" : "Run speed test", systemImage: "gauge.with.dots.needle.67percent")
                            if chat.speedTestRunning { Spacer(); ProgressView() }
                        }
                    }
                    .disabled(chat.isBusy || chat.speedTestRunning)
                    .accessibilityIdentifier("speed-test")
                    if let r = chat.speedTestReport {
                        Text(r).font(.caption2.monospaced()).textSelection(.enabled)
                            .accessibilityIdentifier("speed-test-report")
                    }
                } header: { Text("Speed test") } footer: {
                    Text("Times this phone's matrix kernels, memory and flash. Saved to speedtest.txt for export.")
                }
                if let st = chat.lastStats {
                    Section("Last reply") {
                        StatLine(icon: "bolt.fill", label: "Speed", value: String(format: "%.2f tok/s", st.tokensPerSecond), metric: .speed)
                        StatLine(icon: "hourglass", label: "Time per token", value: String(format: "%.2f s", st.secondsPerToken), metric: .secondsPerToken)
                        StatLine(icon: "text.word.spacing", label: "Written", value: "\(st.tokens) tokens in \(fmtTime(st.seconds))")
                        StatLine(icon: "book", label: "Read prompt", value: "\(st.promptTokens) tokens in \(fmtTime(st.promptSeconds))", metric: .promptSpeed)
                        if let a = st.acceptance {
                            StatLine(icon: "wand.and.stars", label: "Guesses right", value: String(format: "%.0f%% · %.2f tok/pass", a * 100, st.tokensPerPass ?? 1), metric: .guessRate)
                        }
                        StatLine(icon: "internaldrive", label: "Flash per token", value: String(format: "%.1f GB", st.gbPerToken), metric: .gbPerToken)
                        StatLine(icon: "speedometer", label: "Flash speed", value: String(format: "%.2f GB/s", st.flashGBps), metric: .flashSpeed)
                        if let w = st.flashWaitShare {
                            StatLine(icon: "clock.arrow.circlepath", label: "Waiting on flash",
                                     value: String(format: "%.0f%% of writing time", w * 100))
                        }
                        if let p = st.profile, let n = p["expertLookups"], n > 0, let c = p["expertsInMemory"] {
                            StatLine(icon: "square.stack.3d.up", label: "Experts already in memory",
                                     value: String(format: "%.0f%%", c / n * 100))
                        }
                        if let j = st.joulesPerToken {
                            StatLine(icon: "leaf", label: "Energy per token", value: "\(fmtJoules(j)) (processor)", metric: .energy)
                        }
                    }
                }
                if chat.supportsTools {
                    Section("Tools (always on)") {
                        Label("Web search", systemImage: "magnifyingglass")
                        Label("Read pages", systemImage: "globe")
                        Label("Linux shell (Alpine)", systemImage: "terminal")
                        Label("JavaScript sandbox", systemImage: "curlybraces")
                        Label("Workspace files", systemImage: "folder")
                    }
                    .font(.footnote)
                }
            }
            .navigationTitle("Info")
            .navigationDestination(for: StatsRoute.self) { $0.view }
            .environment(\.openMetric, { infoPath.append(.metric($0)) })
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { showInfo = false } }
        }
        .presentationDetents([.medium, .large])
    }

    // MARK: automation hooks

    /// `-autoload model.glms -autoprompt "text" [-agent NO]`, `-tooltest YES` (launch arguments).
    private func autoRun() {
        guard !didAuto else { return }
        didAuto = true
        let d = UserDefaults.standard
        // `-seedModel /path/x.glms` (simulator UI tests): copy a model into Documents.
        if let src = d.string(forKey: "seedModel") {
            let dst = ChatModel.documents.appendingPathComponent((src as NSString).lastPathComponent)
            if !FileManager.default.fileExists(atPath: dst.path) {
                try? FileManager.default.createSymbolicLink(at: dst, withDestinationURL: URL(fileURLWithPath: src))
            }
            chat.scanDocuments()
        }
        if d.bool(forKey: "tooltest") { Task { await ToolSelfTest.run() } }
        if d.bool(forKey: "uidemo") { chat.showDemo(); return }
        if d.bool(forKey: "mddemo") { chat.showMarkdownDemo(); return }
        guard let name = d.string(forKey: "autoload") else { return }
        chat.load(ChatModel.documents.appendingPathComponent(name))
        if let prompt = d.string(forKey: "autoprompt") {
            Task {
                while chat.modelName == nil { try? await Task.sleep(for: .milliseconds(100)) }
                chat.setAgentMode(d.object(forKey: "agent") == nil ? true : d.bool(forKey: "agent"))
                let t0 = Date()
                chat.send(prompt)
                try? await Task.sleep(for: .milliseconds(300))
                while chat.isBusy { try? await Task.sleep(for: .milliseconds(500)) }
                var out = "elapsed: \(Int(Date().timeIntervalSince(t0)))s\nstatus: \(chat.status)\nstats: \(chat.stats)\n\n"
                for m in chat.messages {
                    out += "[\(m.role)] \(m.text)\n" + (m.detail.isEmpty ? "" : "    -> \(m.detail.prefix(400))\n")
                }
                try? out.write(to: ChatModel.documents.appendingPathComponent("autorun.txt"), atomically: true, encoding: .utf8)
            }
        }
    }
}

// MARK: - pieces

/// The live "working" row: animated orb + one word.
private struct WorkingRow: View {
    var phase: Phase
    var progress: Double
    var beat: Double
    var live: WriteStats?

    var body: some View {
        HStack(spacing: 12) {
            ThinkingOrb(phase: phase, progress: progress, beat: beat).frame(width: 58, height: 58)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.subheadline.weight(.semibold))
                    .contentTransition(.interpolate)
                Group {
                    if case .reading = phase {
                        Text("\(Int(progress * 100))%")
                    } else if case .writing = phase, let s = live, s.tokens > 0 {
                        HStack(spacing: 10) {
                            Label(String(format: "%.2f/s", s.tokensPerSecond), systemImage: "bolt.fill")
                            Label("\(s.tokens)", systemImage: "text.word.spacing")
                            if let a = s.acceptance { Label("\(Int(a * 100))%", systemImage: "wand.and.stars") }
                        }
                        .labelStyle(TightLabel())
                    }
                }
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .contentTransition(.numericText())
                .animation(.snappy, value: live?.tokens)
            }
            Spacer()
        }
        .padding(.vertical, 2)
        .animation(.smooth, value: phase)
    }

    private var title: String {
        switch phase {
        case .idle: return ""
        case .loading: return "Loading"
        case .reading: return "Reading"
        case .writing: return "Writing"
        case .tool(let name): return name == "web_search" ? "Searching" : name == "fetch_url" ? "Browsing" : "Working"
        }
    }
}

private struct Row: View {
    let message: Message
    var streaming = false
    @State private var expanded = false

    var body: some View {
        switch message.role {
        case .user:
            HStack {
                Spacer(minLength: 48)
                Text(message.text)
                    .foregroundStyle(.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(LinearGradient(colors: [Phase.idle.colors.0, Phase.writing.colors.0],
                                               startPoint: .topLeading, endPoint: .bottomTrailing),
                                in: RoundedRectangle(cornerRadius: 20))
                    .textSelection(.enabled)
            }
        case .assistant:
            VStack(alignment: .leading, spacing: 8) {
                if let th = message.thinking, !th.isEmpty {
                    ThinkingSection(text: th, done: message.thinkingDone ?? true, streaming: streaming)
                }
                if message.text.isEmpty {
                    // Only the reply being written shows typing dots. An earlier agent step that ended
                    // in a tool call keeps its reasoning but must not look like it is still loading.
                    if streaming && ((message.thinking ?? "").isEmpty || message.thinkingDone == true) {
                        TypingDots().padding(.vertical, 8).accessibilityIdentifier("typing-dots")
                    }
                }
                else { MarkdownView(text: message.text, streaming: streaming, tint: Phase.writing.colors.1) }
                if let st = message.stats, let el = message.elapsed {
                    AnswerFooter(stats: st, elapsed: el)
                        .transition(.asymmetric(insertion: .scale(scale: 0.6, anchor: .leading).combined(with: .opacity), removal: .opacity))
                }
            }
            .padding(.trailing, 32)
            .animation(.spring(response: 0.45, dampingFraction: 0.65), value: message.elapsed)
        case .tool:
            toolChip
        }
    }

    private var toolChip: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button { withAnimation(.spring(duration: 0.3)) { expanded.toggle() } } label: {
                HStack(spacing: 8) {
                    Image(systemName: message.tool == "setup" ? "sparkles" : Tools.icon(message.tool))
                        .symbolEffect(.pulse, isActive: message.running)
                    Text(message.text).lineLimit(1)
                    if message.running { ProgressView().controlSize(.mini) }
                    else if message.tool == "error" { Image(systemName: "xmark").font(.caption2.bold()).foregroundStyle(.orange) }
                    else { Image(systemName: "checkmark").font(.caption2.bold()).foregroundStyle(.green) }
                }
                .font(.footnote)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .glass(Capsule(), interactive: true)
            }
            .buttonStyle(BouncyButtonStyle())
            .disabled(message.detail.isEmpty)
            .accessibilityIdentifier(message.running ? "tool-chip-running" : "tool-chip")
            if expanded {
                Text(message.detail)
                    .font(.caption2.monospaced())
                    .textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
    }
}

// MARK: - stats pieces

/// Under each finished reply: how long the whole answer took, then a few chips.
private struct AnswerFooter: View {
    let stats: WriteStats
    let elapsed: Double
    @State private var burst = true
    @Environment(\.openMetric) private var openMetric

    var body: some View {
        HStack(spacing: 6) {
            HStack(spacing: 4) {
                Image(systemName: "timer")
                Text("Answered in \(fmtTime(elapsed))")
                .accessibilityIdentifier("answered-in")
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(.primary.opacity(0.75))
            .overlay { if burst { SparkleBurst(colors: [Phase.writing.colors.0, Phase.writing.colors.1, Phase.reading.colors.1]).frame(width: 90, height: 60) } }
            chip("bolt.fill", String(format: "%.2f/s", stats.tokensPerSecond), .speed)
            Label("\(stats.tokens)", systemImage: "text.word.spacing").labelStyle(TightLabel())
            if let a = stats.acceptance { chip("wand.and.stars", "\(Int(a * 100))%", .guessRate) }
        }
        .font(.caption2.monospacedDigit())
        .foregroundStyle(.secondary)
        .task { try? await Task.sleep(for: .seconds(1)); burst = false }
    }

    private func chip(_ icon: String, _ text: String, _ m: Metric) -> some View {
        Button { openMetric(m) } label: {
            Label(text, systemImage: icon)
                .labelStyle(TightLabel())
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .glass(Capsule(), interactive: true)
        }
        .buttonStyle(BouncyButtonStyle())
        .accessibilityIdentifier("chip-\(m.rawValue)")
    }
}

private struct TightLabel: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 3) { configuration.icon.imageScale(.small); configuration.title }
    }
}

/// A stat row; tapping it opens that stat's graph.
private struct StatLine: View {
    let icon: String, label: String, value: String
    var metric: Metric? = nil
    @Environment(\.openMetric) private var openMetric
    var body: some View {
        HStack {
            Label(label, systemImage: icon)
            Spacer()
            Text(value).foregroundStyle(.secondary).monospacedDigit()
            if metric != nil { Image(systemName: "chart.xyaxis.line").font(.caption2).foregroundStyle(.tertiary) }
        }
        .font(.footnote)
        .contentShape(Rectangle())
        .onTapGesture { if let m = metric { openMetric(m) } }
    }
}

private struct OpenMetricKey: EnvironmentKey {
    static let defaultValue: (Metric) -> Void = { _ in }
}
extension EnvironmentValues {
    var openMetric: (Metric) -> Void {
        get { self[OpenMetricKey.self] }
        set { self[OpenMetricKey.self] = newValue }
    }
}

/// A gradient ring that spins around the stop button while the model works.
private struct SpinRing: View {
    var colors: [Color]
    @State private var spin = false
    var body: some View {
        Circle()
            .stroke(AngularGradient(colors: colors + [colors[0].opacity(0)], center: .center), lineWidth: 3)
            .padding(-4)
            .rotationEffect(.degrees(spin ? 360 : 0))
            .onAppear { withAnimation(.linear(duration: 1.2).repeatForever(autoreverses: false)) { spin = true } }
    }
}

/// How much of the model's memory (context window) the chat uses, in words rather than
/// token counts: quiet while there is room, warm colours only near the end.
enum ContextLevel: Int, Comparable {
    case empty, roomy, long, nearlyFull, full

    init(fraction f: Double, used: Int) {
        self = used == 0 ? .empty : f < 0.5 ? .roomy : f < 0.75 ? .long : f < 0.92 ? .nearlyFull : .full
    }
    static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }

    var title: String {
        switch self {
        case .empty: "Fresh chat"
        case .roomy: "Plenty of room"
        case .long: "Getting long"
        case .nearlyFull: "Almost full"
        case .full: "Full"
        }
    }
    var detail: String {
        switch self {
        case .empty: "Nothing to remember yet."
        case .roomy: "The model remembers this whole conversation."
        case .long: "Still remembered in full. Long chats leave less room in memory, so replies slow a little."
        case .nearlyFull: "Start a new chat soon. When it fills up, replies stop."
        case .full: "The model can't take in more of this chat. Start a new one to keep going."
        }
    }
    var spoken: String {
        switch self {
        case .empty: "empty"
        case .roomy: "plenty of room"
        case .long: "getting long"
        case .nearlyFull: "almost full"
        case .full: "full"
        }
    }
    var icon: String { self >= .nearlyFull ? "exclamationmark.bubble.fill" : "bubble.left.and.text.bubble.right" }
    var tint: Color { self == .full ? .red : self == .nearlyFull ? .orange : .accentColor }
}

/// A thin ring that fills clockwise as the chat grows; in the toolbar it wraps the info glyph.
struct ContextRing: View {
    let fraction: Double
    var size: CGFloat = 22
    var glyph = true
    /// Thermal level (0 cool ... 3 critical). Once the phone warms up, the "i" takes the
    /// temperature colour (yellow, orange, red) and pulses when hot. The ring stays the context.
    var heat = 0

    private var level: ContextLevel { ContextLevel(fraction: fraction, used: fraction > 0 ? 1 : 0) }
    private var stroke: Color { level >= .nearlyFull ? level.tint : glyph ? .secondary : .accentColor }

    var body: some View {
        ZStack {
            Circle().stroke(.secondary.opacity(0.22), lineWidth: size / 9)
            Circle()
                .trim(from: 0, to: fraction > 0 ? max(0.04, fraction) : 0)
                .stroke(stroke, style: StrokeStyle(lineWidth: size / 9, lineCap: .round))
                .rotationEffect(.degrees(-90))
            if glyph {
                Image(systemName: "info")
                    .font(.system(size: size * 0.45, weight: .bold))
                    .foregroundStyle(heat > 0 ? AnyShapeStyle(Thermal.color(heat))
                                     : level >= .nearlyFull ? AnyShapeStyle(level.tint) : AnyShapeStyle(.secondary))
                    .symbolEffect(.bounce, value: level >= .nearlyFull)
                    .symbolEffect(.pulse, isActive: heat >= 2)
            }
        }
        .frame(width: size, height: size)
        .padding(glyph ? 4 : 0)
        .contentShape(Rectangle())
        .animation(.spring(duration: 0.6), value: fraction)
        .animation(.easeInOut(duration: 0.3), value: level)
        .animation(.easeInOut(duration: 0.4), value: heat)
    }
}

/// The model's reasoning above its answer: collapsed to one line (with a live two-line
/// preview while it thinks); tap to read it all.
private struct ThinkingSection: View {
    let text: String
    let done: Bool
    let streaming: Bool
    @State private var expanded = false

    private var words: Int { text.split(whereSeparator: \.isWhitespace).count }
    private var thinkingNow: Bool { !done && streaming }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button { withAnimation(.spring(duration: 0.35)) { expanded.toggle() } } label: {
                HStack(spacing: 7) {
                    Image(systemName: "brain")
                        .symbolEffect(.pulse, isActive: thinkingNow)
                        .foregroundStyle(LinearGradient(colors: [.purple, .pink], startPoint: .top, endPoint: .bottom))
                    Text(thinkingNow ? "Thinking…" : "Thought · \(words) words")
                        .contentTransition(.numericText())
                    Image(systemName: "chevron.right")
                        .font(.caption2.weight(.bold))
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                        .foregroundStyle(.tertiary)
                }
                .font(.footnote.weight(.medium))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 12).padding(.vertical, 7)
                .glass(Capsule(), interactive: true)
            }
            .buttonStyle(BouncyButtonStyle())
            .accessibilityIdentifier("thinking-header")
            .accessibilityValue(expanded ? "expanded" : "collapsed")

            if expanded {
                Text(text)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .padding(.leading, 12)
                    .overlay(alignment: .leading) {
                        Capsule().fill(LinearGradient(colors: [.purple.opacity(0.6), .pink.opacity(0.3)], startPoint: .top, endPoint: .bottom))
                            .frame(width: 3)
                    }
                    .transition(.opacity.combined(with: .move(edge: .top)))
                    .accessibilityIdentifier("thinking-text")
            } else if thinkingNow {
                // Live tail of the reasoning, fading out at the top.
                Text(text.suffix(220))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2, reservesSpace: true)
                    .truncationMode(.head)
                    .mask(LinearGradient(colors: [.black.opacity(0.25), .black], startPoint: .top, endPoint: .bottom))
                    .padding(.leading, 12)
                    .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.25), value: done)
    }
}

/// Turns `follow` off when you scroll away from the bottom and back on when you scroll to it.
/// Only your own scrolling changes it: text growing below the screen while you read does not.
private struct FollowBottom: ViewModifier {
    @Binding var follow: Bool
    @State private var below: CGFloat = 0  // content below the visible part, in points
    @State private var coasting = false

    /// While a flick settles: on when it lands at the bottom, off once it is well above it.
    /// The gap between the two keeps new lines arriving mid-flick from turning it off.
    private func settle() {
        if below < 60 { follow = true } else if below > 240 { follow = false }
    }

    func body(content: Content) -> some View {
        if #available(iOS 18, *) {
            content
                .onScrollGeometryChange(for: CGFloat.self) { g in
                    g.contentSize.height - (g.contentOffset.y + g.containerSize.height)
                } action: { _, b in
                    below = b
                    if coasting { settle() }
                }
                .onScrollPhaseChange { _, phase in
                    coasting = phase == .decelerating
                    switch phase {
                    case .interacting: follow = false  // finger down: never pull the text away
                    case .decelerating: settle()
                    case .idle: if below < 60 { follow = true }
                    default: break
                    }
                }
        } else {
            content.simultaneousGesture(DragGesture(minimumDistance: 12).onChanged { _ in follow = false })
        }
    }
}
