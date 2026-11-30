import Foundation

/// The agent's tools. Everything runs on the phone; the only network access is
/// web_search / fetch_url (plain HTTPS GETs, no accounts or API keys).
enum Tools {
    struct Param { let name, type, description: String; let required: Bool }
    struct Spec { let name, description: String; let params: [Param] }

    static let specs: [Spec] = [
        Spec(name: "web_search", description: "Search the web. Returns the top results with title, URL and snippet.",
             params: [Param(name: "query", type: "string", description: "Search query", required: true)]),
        Spec(name: "fetch_url", description: "Download a web page and return its main text (truncated).",
             params: [Param(name: "url", type: "string", description: "http(s) URL", required: true)]),
        Spec(name: "run_shell",
             description: "Run a shell command in a Linux sandbox on the phone (Alpine Linux, aarch64, BusyBox sh). The working directory is /workspace: the user's uploaded files and folders. Install tools with apk (e.g. apk add python3 git curl). Programs run emulated, so keep work small; commands stop after 5 minutes.",
             params: [Param(name: "command", type: "string", description: "Shell command or script", required: true)]),
        Spec(name: "run_javascript",
             description: "Run JavaScript in a sandbox (no network, 5 s limit). Print with console.log. fs.read(path), fs.write(path, text) and fs.list() access the workspace.",
             params: [Param(name: "code", type: "string", description: "JavaScript source", required: true)]),
        Spec(name: "list_files", description: "List files in the workspace.", params: []),
        Spec(name: "read_file", description: "Read a text file from the workspace.",
             params: [Param(name: "path", type: "string", description: "Relative path", required: true)]),
        Spec(name: "write_file", description: "Create or overwrite a text file in the workspace.",
             params: [Param(name: "path", type: "string", description: "Relative path", required: true),
                      Param(name: "content", type: "string", description: "File contents", required: true)]),
    ]

    /// Agent workspace: the only folder the sandbox can touch.
    static var workspace: URL {
        let u = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Workspace")
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    // MARK: prompt

    /// JSON for one tool, formatted like Python's json.dumps (", " / ": "), as in Qwen's chat template.
    static func json(_ s: Spec) -> String {
        func q(_ x: String) -> String {
            var o = "\""
            for c in x.unicodeScalars {
                switch c {
                case "\"": o += "\\\""
                case "\\": o += "\\\\"
                case "\n": o += "\\n"
                case "\t": o += "\\t"
                default: o += c.value < 0x20 ? String(format: "\\u%04x", c.value) : String(c)
                }
            }
            return o + "\""
        }
        let props = s.params.map { "\(q($0.name)): {\"type\": \(q($0.type)), \"description\": \(q($0.description))}" }
            .joined(separator: ", ")
        let req = s.params.filter(\.required).map { q($0.name) }.joined(separator: ", ")
        return "{\"type\": \"function\", \"function\": {\"name\": \(q(s.name)), \"description\": \(q(s.description)), "
            + "\"parameters\": {\"type\": \"object\", \"properties\": {\(props)}, \"required\": [\(req)]}}}"
    }

    /// System message in Qwen3.5/3.8's native tool format (mirrors its chat template).
    /// Constant text (no date etc.) so its processed state can be cached once per model.
    static func systemPrompt() -> String {
        return """
        <|im_start|>system
        # Tools

        You have access to the following functions:

        <tools>
        \(specs.map(json).joined(separator: "\n"))
        </tools>

        If you choose to call a function ONLY reply in the following format with NO suffix:

        <tool_call>
        <function=example_function_name>
        <parameter=example_parameter_1>
        value_1
        </parameter>
        <parameter=example_parameter_2>
        This is the value for the second parameter
        that can span
        multiple lines
        </parameter>
        </function>
        </tool_call>

        <IMPORTANT>
        Reminder:
        - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
        - Required parameters MUST be specified
        - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
        - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
        </IMPORTANT>

        You are a helpful assistant running entirely on the user's iPhone. \
        Use web_search for anything current or factual you are unsure of, fetch_url to read a page, and \
        run_javascript for quick calculations. The user's files are in /workspace; use run_shell to look at, \
        process or create files there. Call one tool at a time. Answer concisely.<|im_end|>

        """
    }

    // MARK: parsing

    struct Call { let name: String; let args: [String: String] }

    /// Parses `<function=name><parameter=p>value</parameter>...</function>` from generated text.
    static func parseCall(_ text: String) -> Call? {
        guard let start = text.range(of: "<tool_call>") else { return nil }
        let body = String(text[start.upperBound...])
        guard let fn = body.range(of: #"<function=([^>\n]+)>"#, options: .regularExpression) else { return parseJSONCall(body) }
        let name = String(body[fn]).dropFirst("<function=".count).dropLast().trimmingCharacters(in: .whitespaces)
        var args: [String: String] = [:]
        let re = try! NSRegularExpression(pattern: #"<parameter=([^>\n]+)>\n?([\s\S]*?)\n?</parameter>"#)
        let ns = body as NSString
        for m in re.matches(in: body, range: NSRange(location: 0, length: ns.length)) {
            args[ns.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespaces)] = ns.substring(with: m.range(at: 2))
        }
        return Call(name: name, args: args)
    }

    /// Older Qwen chat templates put JSON inside <tool_call>: {"name": ..., "arguments": {...}}.
    /// Models sometimes fall back to it; accept it rather than dropping the call.
    private static func parseJSONCall(_ body: String) -> Call? {
        let inner = body.components(separatedBy: "</tool_call>")[0]
        guard let a = inner.firstIndex(of: "{"), let b = inner.lastIndex(of: "}"), a < b,
              let obj = try? JSONSerialization.jsonObject(with: Data(inner[a...b].utf8)) as? [String: Any],
              let name = obj["name"] as? String, !name.isEmpty else { return nil }
        var args: [String: String] = [:]
        var raw = obj["arguments"] ?? obj["parameters"]
        if let s = raw as? String, let d = try? JSONSerialization.jsonObject(with: Data(s.utf8)) { raw = d }
        for (k, v) in raw as? [String: Any] ?? [:] {
            if let s = v as? String { args[k] = s }
            else if let d = try? JSONSerialization.data(withJSONObject: v, options: [.fragmentsAllowed]) { args[k] = String(decoding: d, as: UTF8.self) }
        }
        return Call(name: name, args: args)
    }

    // MARK: execution

    static func icon(_ name: String) -> String {
        switch name {
        case "web_search": return "magnifyingglass"
        case "fetch_url": return "globe"
        case "run_javascript": return "curlybraces"
        case "run_shell": return "terminal"
        case "list_files": return "folder"
        case "read_file": return "doc.text"
        case "write_file": return "square.and.pencil"
        case "error": return "exclamationmark.triangle"
        case "saved": return "tray.and.arrow.down"
        default: return "wrench.and.screwdriver"
        }
    }

    /// Short human-readable label for the UI.
    static func label(_ c: Call) -> String {
        switch c.name {
        case "web_search": return c.args["query"] ?? ""
        case "fetch_url": return URL(string: c.args["url"] ?? "")?.host ?? c.args["url"] ?? ""
        case "run_javascript": return "JavaScript"
        case "run_shell":
            let first = (c.args["command"] ?? "").split(separator: "\n").first.map(String.init) ?? ""
            return "$ " + (first.count > 48 ? String(first.prefix(48)) + "…" : first)
        case "list_files": return "Files"
        case "read_file", "write_file": return c.args["path"] ?? ""
        default: return c.name
        }
    }

    static func run(_ c: Call, progress: (@Sendable (String) -> Void)? = nil) async -> String {
        let out: String
        do {
            switch c.name {
            case "web_search": out = try await webSearch(c.args["query"] ?? "")
            case "fetch_url": out = try await fetchURL(c.args["url"] ?? "")
            case "run_javascript":
                let code = c.args["code"] ?? ""
                let dir = workspace.path
                out = await Task.detached { GLMJSSandbox.run(code, inDirectory: dir, timeLimit: 5) }.value
            case "run_shell":
                let r = try await Linux.shared.run(c.args["command"] ?? "", timeout: 300, onOutput: progress)
                var tail = r.timedOut ? "\n(stopped after 5 minutes)" : r.cancelled ? "\n(stopped)" : ""
                if r.code != 0 && !r.timedOut && !r.cancelled { tail += "\n(exit code \(r.code))" }
                let body = r.text.trimmingCharacters(in: .newlines)
                // Long output: keep the start and the end (errors and results tend to be there).
                return (body.count > 1500 ? String(body.prefix(500)) + "\n…(\(body.count - 1300) characters cut)…\n" + String(body.suffix(800)) : body.isEmpty ? "(no output)" : body) + tail
            case "list_files":
                let files = (try? FileManager.default.subpathsOfDirectory(atPath: workspace.path)) ?? []
                out = files.isEmpty ? "(workspace is empty)" : files.sorted().joined(separator: "\n")
            case "read_file":
                guard let u = sandboxURL(c.args["path"]) else { return "Error: invalid path" }
                out = (try? String(contentsOf: u, encoding: .utf8)) ?? "Error: cannot read \(c.args["path"] ?? "")"
            case "write_file":
                guard let u = sandboxURL(c.args["path"]) else { return "Error: invalid path" }
                try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
                try (c.args["content"] ?? "").write(to: u, atomically: true, encoding: .utf8)
                out = "Wrote \((c.args["content"] ?? "").utf8.count) bytes to \(c.args["path"] ?? "")"
            default: out = "Error: unknown function \(c.name)"
            }
        } catch {
            out = "Error: \(error.localizedDescription)"
        }
        // Every token of a tool result must be read by the model on the phone: keep them short.
        return clip(out, 1500)
    }

    static func clip(_ s: String, _ n: Int) -> String {
        s.count <= n ? s : String(s.prefix(n)) + "\n…(truncated)"
    }

    static func sandboxURL(_ rel: String?) -> URL? {
        guard let rel, !rel.isEmpty, !rel.hasPrefix("/"), !rel.contains("..") else { return nil }
        let u = workspace.appendingPathComponent(rel).standardizedFileURL
        return u.path.hasPrefix(workspace.standardizedFileURL.path + "/") ? u : nil
    }

    // MARK: web

    private static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral  // no cookies / cache kept between searches
        c.timeoutIntervalForRequest = 20
        c.httpAdditionalHeaders = ["User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148"]
        return URLSession(configuration: c)
    }()

    /// Brave Search API key: the `braveKey` setting, else BraveKey.txt in the app bundle
    /// (git-ignored, copied in locally). Empty: Brave is skipped.
    static var braveKey: String {
        if let k = UserDefaults.standard.string(forKey: "braveKey"), !k.isEmpty { return k }
        guard let u = Bundle.main.url(forResource: "BraveKey", withExtension: "txt"),
              let k = try? String(contentsOf: u, encoding: .utf8) else { return "" }
        return k.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Brave Search API (api.search.brave.com). On 429 (rate limit) or a 5xx it waits and
    /// tries again: Retry-After if given, else 1 s, 2 s, 4 s. nil: no key, or it kept failing.
    static func braveSearch(_ query: String, count: Int = 5) async -> [String]? {
        let key = braveKey
        guard !key.isEmpty else { return nil }
        var c = URLComponents(string: "https://api.search.brave.com/res/v1/web/search")!
        c.queryItems = [.init(name: "q", value: query), .init(name: "count", value: String(count)),
                        .init(name: "text_decorations", value: "false")]
        var req = URLRequest(url: c.url!)
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        req.setValue(key, forHTTPHeaderField: "X-Subscription-Token")
        var delay = 1.0
        for attempt in 0..<4 {
            guard let (data, resp) = try? await session.data(for: req), let http = resp as? HTTPURLResponse else {
                if attempt == 3 { return nil }
                try? await Task.sleep(for: .seconds(delay)); delay *= 2; continue
            }
            if http.statusCode == 429 || http.statusCode >= 500 {
                if attempt == 3 { return nil }
                let wait = Double(http.value(forHTTPHeaderField: "Retry-After") ?? "").map { min($0, 10) } ?? delay
                try? await Task.sleep(for: .seconds(wait)); delay *= 2; continue
            }
            guard http.statusCode == 200,
                  let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let results = (j["web"] as? [String: Any])?["results"] as? [[String: Any]] else { return nil }
            return results.prefix(count).enumerated().map { i, r in
                let extra = (r["extra_snippets"] as? [String])?.first.map { " " + htmlToText($0) } ?? ""
                return "\(i + 1). \(htmlToText(r["title"] as? String ?? ""))\n   \(r["url"] as? String ?? "")\n   \(htmlToText(r["description"] as? String ?? ""))\(extra)"
            }
        }
        return nil
    }

    static func webSearch(_ query: String) async throws -> String {
        guard !query.isEmpty else { return "Error: empty query" }
        if let lines = await braveSearch(query), !lines.isEmpty { return lines.joined(separator: "\n") }
        var req = URLRequest(url: URL(string: "https://html.duckduckgo.com/html/")!)
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        var comps = URLComponents()
        comps.queryItems = [URLQueryItem(name: "q", value: query)]
        req.httpBody = comps.percentEncodedQuery?.data(using: .utf8)
        var lines: [String] = []
        if let (data, _) = try? await session.data(for: req), let html = String(data: data, encoding: .utf8) {
            let links = matches(html, #"class="result__a" href="([^"]+)"[^>]*>([\s\S]*?)</a>"#)
            let snippets = matches(html, #"class="result__snippet"[^>]*>([\s\S]*?)</a>"#)
            for (i, l) in links.prefix(4).enumerated() {
                let url = resolveDDG(l[0])
                let snip = i < snippets.count ? htmlToText(snippets[i][0]) : ""
                lines.append("\(i + 1). \(htmlToText(l[1]))\n   \(url)\n   \(snip)")
            }
        }
        if lines.isEmpty {  // fallback: Wikipedia search API
            var c = URLComponents(string: "https://en.wikipedia.org/w/api.php")!
            c.queryItems = [.init(name: "action", value: "query"), .init(name: "list", value: "search"),
                            .init(name: "srsearch", value: query), .init(name: "format", value: "json"),
                            .init(name: "srlimit", value: "5")]
            let (data, _) = try await session.data(from: c.url!)
            if let j = try JSONSerialization.jsonObject(with: data) as? [String: Any],
               let results = (j["query"] as? [String: Any])?["search"] as? [[String: Any]] {
                for (i, r) in results.enumerated() {
                    let title = r["title"] as? String ?? ""
                    let url = "https://en.wikipedia.org/wiki/" + title.replacingOccurrences(of: " ", with: "_")
                    lines.append("\(i + 1). \(title) (Wikipedia)\n   \(url)\n   \(htmlToText(r["snippet"] as? String ?? ""))")
                }
            }
        }
        return lines.isEmpty ? "No results." : lines.joined(separator: "\n")
    }

    static func fetchURL(_ s: String) async throws -> String {
        guard let url = URL(string: s), ["http", "https"].contains(url.scheme?.lowercased() ?? "") else {
            return "Error: only http(s) URLs are allowed"
        }
        let (data, resp) = try await session.data(from: url)
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else { return "Error: HTTP \(code)" }
        let raw = String(data: data, encoding: .utf8) ?? String(decoding: data, as: UTF8.self)
        let type = (resp as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Type") ?? ""
        if !type.contains("html") { return raw }
        let title = matches(raw, #"<title[^>]*>([\s\S]*?)</title>"#).first.map { htmlToText($0[0]) } ?? ""
        return (title.isEmpty ? "" : "Title: \(title)\n\n") + htmlToText(raw)
    }

    private static func resolveDDG(_ href: String) -> String {
        // Older result links are redirects: //duckduckgo.com/l/?uddg=<encoded target>
        if let c = URLComponents(string: href.hasPrefix("//") ? "https:" + href : href),
           let u = c.queryItems?.first(where: { $0.name == "uddg" })?.value { return u }
        return href
    }

    static func matches(_ s: String, _ pattern: String) -> [[String]] {
        guard let re = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { return [] }
        let ns = s as NSString
        return re.matches(in: s, range: NSRange(location: 0, length: ns.length)).map { m in
            (1..<m.numberOfRanges).map { m.range(at: $0).location == NSNotFound ? "" : ns.substring(with: m.range(at: $0)) }
        }
    }

    static func htmlToText(_ html: String) -> String {
        var s = html
        for tag in ["script", "style", "noscript", "svg", "head", "nav", "footer", "form"] {
            s = s.replacingOccurrences(of: "<\(tag)[\\s\\S]*?</\(tag)>", with: " ", options: [.regularExpression, .caseInsensitive])
        }
        s = s.replacingOccurrences(of: "<!--[\\s\\S]*?-->", with: " ", options: .regularExpression)
        s = s.replacingOccurrences(of: "<(br|/p|/div|/li|/h[1-6]|/tr)[^>]*>", with: "\n", options: [.regularExpression, .caseInsensitive])
        s = s.replacingOccurrences(of: "<[^>]+>", with: " ", options: .regularExpression)
        let entities = ["&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": "\"", "&#39;": "'", "&#x27;": "'", "&apos;": "'"]
        for (k, v) in entities { s = s.replacingOccurrences(of: k, with: v) }
        for m in matches(s, #"&#(\d+);"#) {
            if let n = UInt32(m[0]), let u = Unicode.Scalar(n) { s = s.replacingOccurrences(of: "&#\(m[0]);", with: String(Character(u))) }
        }
        s = s.replacingOccurrences(of: "[ \\t\\r]+", with: " ", options: .regularExpression)
        s = s.replacingOccurrences(of: "\\s*\\n\\s*(\\n\\s*)+", with: "\n", options: .regularExpression)
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
