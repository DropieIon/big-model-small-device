import SwiftUI

/// A saved conversation. `transcript` is the exact text the model has read,
/// so a chat without a state snapshot can be rebuilt by re-reading it.
struct ChatRecord: Codable, Identifiable, Equatable {
    var id: UUID
    var title: String
    var model: String
    var agent: Bool
    var created: Date
    var updated: Date
    var messages: [Message]
    var transcript: String
}

/// Chats live in Application Support/chats/<id>.json. The most recent few also
/// keep an engine snapshot in Caches/chats/<id>.state so they resume instantly.
@MainActor
final class ChatStore: ObservableObject {
    static let shared = ChatStore()
    static let snapshotsKept = 3

    @Published private(set) var chats: [ChatRecord] = []
    private let dir: URL
    let stateDir: URL

    private init() {
        let fm = FileManager.default
        dir = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("chats")
        stateDir = fm.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("chats")
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        try? fm.createDirectory(at: stateDir, withIntermediateDirectories: true)
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        let files = (try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
        chats = files.filter { $0.pathExtension == "json" }
            .compactMap { try? dec.decode(ChatRecord.self, from: Data(contentsOf: $0)) }
            .sorted { $0.updated > $1.updated }
    }

    func stateURL(_ id: UUID) -> URL { stateDir.appendingPathComponent("\(id.uuidString).state") }
    func hasSnapshot(_ id: UUID) -> Bool { FileManager.default.fileExists(atPath: stateURL(id).path) }

    func save(_ c: ChatRecord) {
        chats.removeAll { $0.id == c.id }
        chats.insert(c, at: 0)
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        if let d = try? enc.encode(c) { try? d.write(to: dir.appendingPathComponent("\(c.id.uuidString).json"), options: .atomic) }
    }

    /// Snapshots are ~100–400 MB each; keep only the most recent few.
    func pruneSnapshots() {
        for c in chats.dropFirst(Self.snapshotsKept) { try? FileManager.default.removeItem(at: stateURL(c.id)) }
    }

    func delete(_ id: UUID) {
        chats.removeAll { $0.id == id }
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("\(id.uuidString).json"))
        try? FileManager.default.removeItem(at: stateURL(id))
    }
}

/// Previous chats + model switcher.
struct HistoryView: View {
    @ObservedObject var chat: ChatModel
    @ObservedObject var store = ChatStore.shared
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Button {
                        chat.newChat(); dismiss()
                    } label: {
                        Label("New chat", systemImage: "square.and.pencil").fontWeight(.medium)
                    }
                    .disabled(chat.isBusy)
                }
                if !store.chats.isEmpty {
                    Section("Chats") {
                        ForEach(store.chats) { c in
                            Button {
                                chat.open(c); dismiss()
                            } label: { row(c) }
                            .buttonStyle(.plain)
                            .disabled(chat.isBusy)
                            .swipeActions {
                                Button("Delete", systemImage: "trash", role: .destructive) {
                                    withAnimation { store.delete(c.id) }
                                    if c.id == chat.chatID { chat.newChat() }
                                }
                            }
                        }
                    }
                }
                Section("Models") {
                    ForEach(chat.availableModels, id: \.self) { url in
                        Button {
                            dismiss()
                            chat.load(url)
                        } label: {
                            HStack {
                                Image(systemName: "cpu")
                                Text(url.deletingPathExtension().lastPathComponent)
                                Spacer()
                                if url.lastPathComponent == chat.modelName {
                                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Color.accentColor)
                                }
                            }
                        }
                        .disabled(chat.isBusy || url.lastPathComponent == chat.modelName)
                    }
                }
            }
            .navigationTitle("Chats")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
            .onAppear { chat.scanDocuments() }
            .animation(.smooth, value: store.chats)
        }
    }

    private func row(_ c: ChatRecord) -> some View {
        HStack(spacing: 12) {
            ZStack {
                Circle().fill(LinearGradient(colors: [Phase.idle.colors.0, Phase.writing.colors.1],
                                             startPoint: .topLeading, endPoint: .bottomTrailing))
                Image(systemName: c.agent ? "wrench.and.screwdriver.fill" : "bubble.left.fill")
                    .font(.caption).foregroundStyle(.white)
            }
            .frame(width: 34, height: 34)
            VStack(alignment: .leading, spacing: 2) {
                Text(c.title).lineLimit(1).fontWeight(c.id == chat.chatID ? .semibold : .regular)
                HStack(spacing: 4) {
                    Text(c.updated, format: .relative(presentation: .named))
                    Text("·")
                    Text("\(c.messages.filter { $0.role != .tool }.count) messages")
                    if store.hasSnapshot(c.id) { Image(systemName: "bolt.fill").foregroundStyle(.yellow) }
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
        }
        .contentShape(Rectangle())
    }
}
