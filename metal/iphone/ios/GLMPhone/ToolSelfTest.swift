import Foundation

/// `-tooltest YES` launch argument: exercises every agent tool once and writes
/// the results to Documents/tooltest.txt (used for automated checks).
@MainActor
enum ToolSelfTest {
    static func run() async {
        var log = ""
        func check(_ name: String, _ ok: Bool, _ detail: String) {
            log += "\(ok ? "PASS" : "FAIL") \(name)\n    \(detail.replacingOccurrences(of: "\n", with: "\n    ").prefix(600))\n"
        }
        let sample = "Let me compute.\n<tool_call>\n<function=run_javascript>\n<parameter=code>\nconsole.log(6*7)\n</parameter>\n</function>\n</tool_call>"
        let call = Tools.parseCall(sample)
        check("parse tool call", call?.name == "run_javascript" && call?.args["code"] == "console.log(6*7)", "\(String(describing: call))")

        let js = await Tools.run(.init(name: "run_javascript", args: ["code": "fs.write('notes/a.txt', 'hello'); console.log(fs.read('notes/a.txt'), 1234567 * 7654321, fs.list())"]))
        check("run_javascript + fs", js.contains("hello") && js.contains("9449772114007"), js)
        let loop = await Tools.run(.init(name: "run_javascript", args: ["code": "while (true) {}"]))
        check("run_javascript time limit", loop.contains("time limit"), loop)
        let escape = await Tools.run(.init(name: "run_javascript", args: ["code": "console.log(fs.read('../../Library/x'))"]))
        check("run_javascript sandbox escape blocked", escape.contains("Error"), escape)
        let net = await Tools.run(.init(name: "run_javascript", args: ["code": "console.log(typeof fetch, typeof XMLHttpRequest)"]))
        check("run_javascript has no network", net.contains("undefined undefined"), net)

        let w = await Tools.run(.init(name: "write_file", args: ["path": "plan.md", "content": "# Plan\n- step 1"]))
        let r = await Tools.run(.init(name: "read_file", args: ["path": "plan.md"]))
        check("write_file/read_file", r == "# Plan\n- step 1", w + " | " + r)
        let bad = await Tools.run(.init(name: "read_file", args: ["path": "../Qwen.glms"]))
        check("read_file escape blocked", bad.hasPrefix("Error"), bad)
        let ls = await Tools.run(.init(name: "list_files", args: [:]))
        check("list_files", ls.contains("plan.md") && ls.contains("notes/a.txt"), ls)

        let search = await Tools.run(.init(name: "web_search", args: ["query": "Eiffel Tower height"]))
        check("web_search", search.contains("1.") && search.lowercased().contains("eiffel"), search)
        if !Tools.braveKey.isEmpty {  // the key is bundled: results must come from Brave, not a fallback
            let brave = await Tools.braveSearch("Eiffel Tower height", count: 3)
            check("brave_search", (brave?.count ?? 0) > 0, brave?.joined(separator: "\n") ?? "no Brave results")
        }
        let page = await Tools.run(.init(name: "fetch_url", args: ["url": "https://example.com"]))
        check("fetch_url", page.contains("Example Domain"), page)
        let file = await Tools.run(.init(name: "fetch_url", args: ["url": "file:///etc/passwd"]))
        check("fetch_url rejects non-http", file.hasPrefix("Error"), file)

        // Linux sandbox (run_shell) and the shared workspace.
        let t0 = Date()
        let sh = await Tools.run(.init(name: "run_shell", args: ["command": "uname -m; cat /etc/alpine-release; pwd"]))
        check("run_shell boots Alpine (\(String(format: "%.1f", Date().timeIntervalSince(t0))) s)", sh.contains("aarch64") && sh.contains("/workspace"), sh)
        let shared = await Tools.run(.init(name: "run_shell", args: ["command": "cat plan.md && echo from-linux > linux.txt"]))
        let back = await Tools.run(.init(name: "read_file", args: ["path": "linux.txt"]))
        check("run_shell shares the workspace", shared.contains("step 1") && back.contains("from-linux"), shared + " | " + back)
        let code = await Tools.run(.init(name: "run_shell", args: ["command": "echo oops >&2; exit 4"]))
        check("run_shell exit code + stderr", code.contains("oops") && code.contains("exit code 4"), code)
        let up = FileManager.default.temporaryDirectory.appendingPathComponent("upload-test/photos")
        try? FileManager.default.createDirectory(at: up, withIntermediateDirectories: true)
        try? "a,b\n1,2\n".write(to: up.deletingLastPathComponent().appendingPathComponent("data.csv"), atomically: true, encoding: .utf8)
        try? "img".write(to: up.appendingPathComponent("cat.jpg"), atomically: true, encoding: .utf8)
        let names = Uploads.importItems([up, up.deletingLastPathComponent().appendingPathComponent("data.csv")])
        let seen = await Tools.run(.init(name: "run_shell", args: ["command": "ls photos; wc -l < data.csv"]))
        check("uploads visible in Linux \(names)", seen.contains("cat.jpg") && seen.contains("2"), seen)
        let t1 = Date()
        let apk = await Tools.run(.init(name: "run_shell", args: ["command": "apk add -q jq >/dev/null 2>&1; echo '{\"x\":[1,2,3]}' | jq '.x|length'"]))
        check("apk add + run a package (\(String(format: "%.1f", Date().timeIntervalSince(t1))) s)", apk.hasPrefix("3"), apk)
        let slow = await Tools.run(.init(name: "run_shell", args: ["command": "time sh -c 'i=0; while [ $i -lt 20000 ]; do i=$((i+1)); done; echo $i'; time wget -q -O /dev/null https://dl-cdn.alpinelinux.org/alpine/v3.24/main/aarch64/APKINDEX.tar.gz; time apk update -q"]))
        check("shell loop + download timings", slow.contains("20000"), slow)

        check("system prompt", Tools.systemPrompt().contains("<tools>") && Tools.systemPrompt().hasSuffix("<|im_end|>\n"),
              String(Tools.systemPrompt().suffix(120)))
        try? log.write(to: ChatModel.documents.appendingPathComponent("tooltest.txt"), atomically: true, encoding: .utf8)
    }
}
