import QuickLook
import SwiftUI
import UniformTypeIdentifiers

/// Copies picked files or folders into the workspace (Linux sees them at /workspace).
enum Uploads {
    /// Returns the names given in the workspace (renamed "x 2.txt" on a clash).
    @discardableResult
    static func importItems(_ urls: [URL], into dir: URL = Tools.workspace) -> [String] {
        let fm = FileManager.default
        var names: [String] = []
        for url in urls {
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            let dest = unique(dir.appendingPathComponent(url.lastPathComponent))
            do {
                try fm.copyItem(at: url, to: dest)
                names.append(dest.lastPathComponent + (dest.hasDirectoryPath || isDir(dest) ? "/" : ""))
            } catch {
                NSLog("upload failed for \(url.lastPathComponent): \(error)")
            }
        }
        return names
    }

    static func isDir(_ u: URL) -> Bool {
        var d: ObjCBool = false
        return FileManager.default.fileExists(atPath: u.path, isDirectory: &d) && d.boolValue
    }

    static func unique(_ u: URL) -> URL {
        let fm = FileManager.default
        guard fm.fileExists(atPath: u.path) else { return u }
        let base = u.deletingPathExtension().lastPathComponent, ext = u.pathExtension
        for i in 2... {
            let c = u.deletingLastPathComponent().appendingPathComponent(ext.isEmpty ? "\(base) \(i)" : "\(base) \(i).\(ext)")
            if !fm.fileExists(atPath: c.path) { return c }
        }
        return u
    }
}

/// Browse, upload and manage the workspace, plus a terminal into the Linux sandbox.
struct WorkspaceView: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            FolderView(dir: Tools.workspace, title: "Workspace")
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) { Button("Done") { dismiss() } }
                }
        }
    }
}

private struct Entry: Identifiable, Hashable {
    let url: URL
    let isDir: Bool
    let size: Int64
    let modified: Date
    var id: URL { url }
}

private struct FolderView: View {
    let dir: URL
    let title: String
    @State private var entries: [Entry] = []
    @State private var importing: UTType?
    @State private var preview: URL?
    @State private var newFolder = false
    @State private var folderName = ""
    @State private var flash: String?

    var body: some View {
        List {
            if entries.isEmpty {
                ContentUnavailableView("No files yet", systemImage: "tray",
                                       description: Text("Upload files or folders. The agent and the terminal see them in /workspace."))
                    .listRowBackground(Color.clear)
            }
            ForEach(entries) { e in
                if e.isDir {
                    NavigationLink(value: e.url) { row(e) }
                } else {
                    Button { preview = e.url } label: { row(e) }
                        .tint(.primary)
                }
            }
            .onDelete { idx in
                for i in idx { try? FileManager.default.removeItem(at: entries[i].url) }
                reload()
            }
        }
        .navigationTitle(title)
        .navigationDestination(for: URL.self) { FolderView(dir: $0, title: $0.lastPathComponent) }
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                NavigationLink { TerminalView(cwd: linuxPath(dir)) } label: {
                    Image(systemName: "terminal")
                }
                .accessibilityLabel("Terminal")
                Menu {
                    Button("Upload files", systemImage: "doc.badge.plus") { importing = .item }
                    Button("Upload a folder", systemImage: "folder.badge.plus") { importing = .folder }
                    Button("New folder", systemImage: "folder") { folderName = ""; newFolder = true }
                } label: {
                    Image(systemName: "plus")
                }
                .accessibilityLabel("Add")
            }
        }
        .fileImporter(isPresented: Binding(get: { importing != nil }, set: { if !$0 { importing = nil } }),
                      allowedContentTypes: [importing ?? .item],
                      allowsMultipleSelection: true) { result in
            if case .success(let urls) = result {
                let names = Uploads.importItems(urls, into: dir)
                flash = names.isEmpty ? "Nothing uploaded" : "Uploaded " + names.joined(separator: ", ")
                reload()
            }
        }
        .alert("New folder", isPresented: $newFolder) {
            TextField("Name", text: $folderName)
            Button("Create") {
                let n = folderName.trimmingCharacters(in: .whitespaces)
                if !n.isEmpty, !n.contains("/") {
                    try? FileManager.default.createDirectory(at: dir.appendingPathComponent(n), withIntermediateDirectories: true)
                    reload()
                }
            }
            Button("Cancel", role: .cancel) {}
        }
        .quickLookPreview($preview, in: entries.filter { !$0.isDir }.map(\.url))
        .overlay(alignment: .bottom) {
            if let f = flash {
                Text(f).font(.footnote).lineLimit(2)
                    .padding(.horizontal, 14).padding(.vertical, 10)
                    .glass(Capsule())
                    .padding(.bottom, 12).padding(.horizontal)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                    .task {
                        try? await Task.sleep(for: .seconds(2.5))
                        withAnimation { flash = nil }
                    }
            }
        }
        .animation(.spring(duration: 0.35), value: flash)
        .refreshable { reload() }
        .onAppear(perform: reload)
    }

    private func row(_ e: Entry) -> some View {
        HStack(spacing: 12) {
            Image(systemName: e.isDir ? "folder.fill" : icon(e.url))
                .foregroundStyle(e.isDir ? Color.accentColor : .secondary)
                .frame(width: 26)
            VStack(alignment: .leading, spacing: 2) {
                Text(e.url.lastPathComponent).lineLimit(1)
                Text(e.isDir ? "Folder" : ByteCountFormatter.string(fromByteCount: e.size, countStyle: .file)
                     + " · " + e.modified.formatted(.relative(presentation: .named)))
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !e.isDir {
                ShareLink(item: e.url) { Image(systemName: "square.and.arrow.up") }
                    .buttonStyle(.borderless)
            }
        }
        .contextMenu {
            ShareLink(item: e.url)
            Button("Delete", systemImage: "trash", role: .destructive) {
                try? FileManager.default.removeItem(at: e.url)
                reload()
            }
        }
    }

    private func icon(_ u: URL) -> String {
        let t = UTType(filenameExtension: u.pathExtension)
        if t?.conforms(to: .image) == true { return "photo" }
        if t?.conforms(to: .pdf) == true { return "doc.richtext" }
        if t?.conforms(to: .sourceCode) == true || t?.conforms(to: .script) == true { return "chevron.left.forwardslash.chevron.right" }
        if t?.conforms(to: .text) == true { return "doc.text" }
        if t?.conforms(to: .archive) == true { return "archivebox" }
        return "doc"
    }

    private func linuxPath(_ u: URL) -> String {
        let base = Tools.workspace.standardizedFileURL.path, p = u.standardizedFileURL.path
        return p.hasPrefix(base) ? "/workspace" + p.dropFirst(base.count) : "/workspace"
    }

    private func reload() {
        let fm = FileManager.default
        let keys: [URLResourceKey] = [.isDirectoryKey, .fileSizeKey, .contentModificationDateKey]
        let urls = (try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: keys, options: [])) ?? []
        entries = urls.compactMap { u in
            let v = try? u.resourceValues(forKeys: Set(keys))
            return Entry(url: u, isDir: v?.isDirectory ?? false, size: Int64(v?.fileSize ?? 0),
                         modified: v?.contentModificationDate ?? .distantPast)
        }
        .sorted { $0.isDir != $1.isDir ? $0.isDir : $0.url.lastPathComponent.localizedStandardCompare($1.url.lastPathComponent) == .orderedAscending }
    }
}

/// A line-at-a-time terminal: each command runs in its own shell; `cd` carries over.
struct TerminalView: View {
    @State var cwd: String
    @State private var log: [Line] = []
    @State private var input = ""
    @State private var running: Task<Void, Never>?
    @State private var booting = false
    @FocusState private var focused: Bool

    struct Line: Identifiable { let id = UUID(); var text: String; var kind: Kind }
    enum Kind { case prompt, output, info }

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(log) { l in
                            Text(l.text)
                                .font(.system(.footnote, design: .monospaced))
                                .foregroundStyle(l.kind == .prompt ? Color.accentColor : l.kind == .info ? .secondary : .primary)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .id(l.id)
                        }
                    }
                    .padding(12)
                }
                .defaultScrollAnchor(.bottom)
                .onChange(of: log.last?.text) {
                    if let id = log.last?.id { proxy.scrollTo(id, anchor: .bottom) }
                }
            }
            HStack(spacing: 8) {
                Text(shortCwd + " $").font(.system(.footnote, design: .monospaced)).foregroundStyle(.secondary)
                TextField("command", text: $input)
                    .font(.system(.body, design: .monospaced))
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .focused($focused)
                    .submitLabel(.go)
                    .onSubmit(submit)
                    .accessibilityIdentifier("terminal-input")
                if running != nil {
                    Button { running?.cancel() } label: { Image(systemName: "stop.circle.fill").font(.title2) }
                        .tint(.red)
                        .accessibilityLabel("Stop command")
                }
            }
            .padding(.horizontal, 12).padding(.vertical, 10)
            .glass(RoundedRectangle(cornerRadius: 18))
            .padding(10)
        }
        .navigationTitle("Terminal")
        .navigationBarTitleDisplayMode(.inline)
        .task {
            guard log.isEmpty else { return }
            log.append(Line(text: Linux.shared.isReady ? "Alpine Linux · aarch64 · workspace at /workspace"
                                                        : "Starting Linux…", kind: .info))
            do {
                try await Linux.shared.boot()
                if log.count == 1, log[0].text.hasPrefix("Starting") {
                    log[0].text = "Alpine Linux · aarch64 · workspace at /workspace"
                }
                log.append(Line(text: "Try: ls -la, apk add python3, python3 -c 'print(6*7)'", kind: .info))
            } catch {
                log.append(Line(text: error.localizedDescription, kind: .info))
            }
            focused = true
        }
    }

    private var shortCwd: String {
        cwd == "/workspace" ? "~" : cwd.hasPrefix("/workspace/") ? "~/" + cwd.dropFirst(11) : cwd
    }

    private func submit() {
        let cmd = input.trimmingCharacters(in: .whitespaces)
        guard !cmd.isEmpty, running == nil else { return }
        input = ""
        if cmd == "clear" { log.removeAll(); return }
        log.append(Line(text: "\(shortCwd) $ \(cmd)", kind: .prompt))
        let out = Line(text: "", kind: .output)
        log.append(out)
        let id = out.id
        let marker = "\u{1e}CWD:"
        // Each command is a fresh shell: run it in the current directory, then report where it ended up.
        let script = "cd '\(cwd.replacingOccurrences(of: "'", with: "'\\''"))' 2>/dev/null\n\(cmd)\n__rc=$?\nprintf '\\n\(marker)%s' \"$PWD\"\nexit $__rc\n"
        running = Task {
            do {
                let r = try await Linux.shared.run(script, cwd: cwd, timeout: 600) { chunk in
                    Task { @MainActor in
                        if let i = log.firstIndex(where: { $0.id == id }) {
                            log[i].text += chunk
                            if let m = log[i].text.range(of: "\n" + marker) { log[i].text = String(log[i].text[..<m.lowerBound]) }
                        }
                    }
                }
                if let m = r.text.range(of: marker, options: .backwards) {
                    cwd = String(r.text[m.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                }
                if let i = log.firstIndex(where: { $0.id == id }) {
                    var t = r.text
                    if let m = t.range(of: "\n" + marker, options: .backwards) ?? t.range(of: marker, options: .backwards) {
                        t = String(t[..<m.lowerBound])
                    }
                    log[i].text = t.hasSuffix("\n") ? String(t.dropLast()) : t
                    if log[i].text.isEmpty { log.remove(at: i) }
                }
                if r.timedOut { log.append(Line(text: "(stopped after 10 minutes)", kind: .info)) }
                else if r.cancelled { log.append(Line(text: "^C", kind: .info)) }
                else if r.code != 0 { log.append(Line(text: "exit \(r.code)", kind: .info)) }
            } catch {
                log.append(Line(text: error.localizedDescription, kind: .info))
            }
            running = nil
            focused = true
        }
    }
}
