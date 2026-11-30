import SwiftUI
import UIKit

/// A block of a Markdown document.
enum MDBlock: Equatable {
    case heading(Int, String)
    case paragraph(String)
    case bullet(indent: Int, String)
    case numbered(indent: Int, Int, String)
    case quote(String)
    case code(lang: String, String, closed: Bool)
    case table([[String]])
    case rule
}

/// Splits Markdown into blocks. Tolerates half-written input (an unclosed code
/// fence becomes an open code block) so it can render while the model types.
enum Markdown {
    static func parse(_ text: String) -> [MDBlock] {
        var out: [MDBlock] = []
        var para: [String] = []
        let lines = text.components(separatedBy: "\n")
        var i = 0
        func flush() {
            if !para.isEmpty { out.append(.paragraph(para.joined(separator: "\n"))); para = [] }
        }
        while i < lines.count {
            let line = lines[i]
            let t = line.trimmingCharacters(in: .whitespaces)
            let indent = (line.prefix { $0 == " " }.count) / 2

            if t.hasPrefix("```") {
                flush()
                let lang = String(t.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var body: [String] = []
                i += 1
                var closed = false
                while i < lines.count {
                    if lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("```") { closed = true; break }
                    body.append(lines[i]); i += 1
                }
                out.append(.code(lang: lang, body.joined(separator: "\n"), closed: closed))
                i += 1
                continue
            }
            if t.isEmpty { flush(); i += 1; continue }
            if let h = heading(t) { flush(); out.append(h); i += 1; continue }
            if t == "---" || t == "***" || t == "___" { flush(); out.append(.rule); i += 1; continue }
            if t.hasPrefix(">") {
                flush()
                var q: [String] = []
                while i < lines.count, lines[i].trimmingCharacters(in: .whitespaces).hasPrefix(">") {
                    q.append(String(lines[i].trimmingCharacters(in: .whitespaces).dropFirst()).trimmingCharacters(in: .whitespaces))
                    i += 1
                }
                out.append(.quote(q.joined(separator: "\n")))
                continue
            }
            if (t.hasPrefix("- ") || t.hasPrefix("* ") || t.hasPrefix("+ ")) {
                flush(); out.append(.bullet(indent: indent, String(t.dropFirst(2)))); i += 1; continue
            }
            if let (n, rest) = numbered(t) { flush(); out.append(.numbered(indent: indent, n, rest)); i += 1; continue }
            if t.hasPrefix("|"), i + 1 < lines.count, isTableRule(lines[i + 1]) {
                flush()
                var rows = [cells(t)]
                i += 2
                while i < lines.count, lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("|") {
                    rows.append(cells(lines[i])); i += 1
                }
                out.append(.table(rows))
                continue
            }
            para.append(line)
            i += 1
        }
        flush()
        return out
    }

    private static func heading(_ t: String) -> MDBlock? {
        let hashes = t.prefix { $0 == "#" }.count
        guard (1...6).contains(hashes), t.dropFirst(hashes).first == " " else { return nil }
        return .heading(hashes, String(t.dropFirst(hashes + 1)))
    }

    private static func numbered(_ t: String) -> (Int, String)? {
        let digits = t.prefix { $0.isNumber }
        guard !digits.isEmpty, digits.count < 4 else { return nil }
        let rest = t.dropFirst(digits.count)
        guard rest.hasPrefix(". ") || rest.hasPrefix(") ") else { return nil }
        return (Int(digits) ?? 1, String(rest.dropFirst(2)))
    }

    private static func isTableRule(_ l: String) -> Bool {
        let t = l.trimmingCharacters(in: .whitespaces)
        return t.hasPrefix("|") && t.contains("-") && t.allSatisfy { "|-: ".contains($0) }
    }

    private static func cells(_ l: String) -> [String] {
        var t = l.trimmingCharacters(in: .whitespaces)
        if t.hasPrefix("|") { t.removeFirst() }
        if t.hasSuffix("|") { t.removeLast() }
        return t.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }

    /// Bold, italic, `code`, ~~strike~~ and links inside one block.
    static func inline(_ s: String) -> AttributedString {
        (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace,
                                                           failurePolicy: .returnPartiallyParsedIfPossible)))
            ?? AttributedString(s)
    }
}

/// Renders a reply as Markdown. While `streaming`, the last block animates its
/// newest tokens (see StreamingText); finished blocks are static and selectable.
struct MarkdownView: View {
    let text: String
    var streaming = false
    var tint: Color = .purple

    var body: some View {
        let blocks = Markdown.parse(text)
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { i, b in
                // Finished blocks are equatable: while a reply streams, SwiftUI skips them
                // instead of parsing their inline Markdown again at every update (book 17.40).
                MDBlockView(block: b, live: streaming && i == blocks.count - 1, tint: tint)
                    .equatable()
                    .padding(.top, i == 0 ? 0 : gap(blocks[i - 1], b))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// Tight spacing inside a list, roomier between other blocks.
    private func gap(_ a: MDBlock, _ b: MDBlock) -> CGFloat {
        func isItem(_ x: MDBlock) -> Bool {
            if case .bullet = x { return true }
            if case .numbered = x { return true }
            return false
        }
        return isItem(a) && isItem(b) ? 4 : 10
    }

}

/// One block of a reply. Equatable on its content, so an unchanged block is not rendered again.
private struct MDBlockView: View, Equatable {
    let block: MDBlock
    let live: Bool
    let tint: Color

    var body: some View { self.block(block, live: live) }

    @ViewBuilder
    private func inlineText(_ s: String, live: Bool) -> some View {
        if live { StreamingText(attributed: Markdown.inline(s), tint: tint) }
        else { Text(Markdown.inline(s)).textSelection(.enabled) }
    }

    @ViewBuilder
    private func block(_ b: MDBlock, live: Bool) -> some View {
        switch b {
        case .heading(let level, let s):
            inlineText(s, live: live)
                .font(level == 1 ? .title2.weight(.bold) : level == 2 ? .title3.weight(.semibold) : .headline)
                .padding(.top, level <= 2 ? 6 : 2)
        case .paragraph(let s):
            inlineText(s, live: live)
        case .bullet(let indent, let s):
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(indent == 0 ? "•" : "◦").foregroundStyle(.secondary)
                inlineText(s, live: live)
            }
            .padding(.leading, CGFloat(indent) * 18)
        case .numbered(let indent, let n, let s):
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text("\(n).").monospacedDigit().foregroundStyle(.secondary)
                inlineText(s, live: live)
            }
            .padding(.leading, CGFloat(indent) * 18)
        case .quote(let s):
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 2).fill(tint.opacity(0.5)).frame(width: 3)
                inlineText(s, live: live).foregroundStyle(.secondary)
            }
            .fixedSize(horizontal: false, vertical: true)
        case .code(let lang, let s, _):
            CodeBlock(lang: lang, code: s)
        case .table(let rows):
            TableBlock(rows: rows)
        case .rule:
            Divider().padding(.vertical, 4)
        }
    }
}

private struct CodeBlock: View {
    let lang: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(lang.isEmpty ? "code" : lang).font(.caption2.weight(.medium)).foregroundStyle(.secondary)
                Spacer()
                Button {
                    UIPasteboard.general.string = code
                    withAnimation(.snappy) { copied = true }
                    Task { try? await Task.sleep(for: .seconds(1.5)); withAnimation { copied = false } }
                } label: {
                    Image(systemName: copied ? "checkmark" : "doc.on.doc")
                        .font(.caption)
                        .contentTransition(.symbolEffect(.replace))
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .accessibilityLabel("Copy code")
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            ScrollView(.horizontal, showsIndicators: false) {
                Text(code)
                    .font(.system(.footnote, design: .monospaced))
                    .textSelection(.enabled)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 10)
            }
        }
        .background(Color(.secondarySystemBackground).opacity(0.85), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.06)))
    }
}

private struct TableBlock: View {
    let rows: [[String]]

    var body: some View {
        let cols = rows.map(\.count).max() ?? 0
        ScrollView(.horizontal, showsIndicators: false) {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                ForEach(Array(rows.enumerated()), id: \.offset) { r, row in
                    GridRow {
                        ForEach(0..<cols, id: \.self) { c in
                            Text(Markdown.inline(c < row.count ? row[c] : ""))
                                .font(r == 0 ? .subheadline.weight(.semibold) : .subheadline)
                        }
                    }
                    if r == 0 { Divider().gridCellUnsizedAxes(.horizontal) }
                }
            }
            .padding(12)
        }
        .background(Color(.secondarySystemBackground).opacity(0.6), in: RoundedRectangle(cornerRadius: 12))
    }
}
