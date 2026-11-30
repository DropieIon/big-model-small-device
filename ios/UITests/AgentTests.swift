import XCTest

/// The agent loop with scripted model replies (`AGENT_SCRIPT`): every way a turn can end
/// must end visibly, and finished steps must not keep a loading indicator.
final class AgentTests: XCTestCase {
    var app: XCUIApplication!

    private func launch(script: [[String]], thinking: Bool) throws {
        // The agent loop runs only for Qwen-architecture models: the tiny Qwen model next to
        // TEST_MODEL (the GLM tiny model would answer as a plain chat and ignore the script).
        let model = EndToEndTests.qwenSibling()
        try XCTSkipIf(model.isEmpty || !FileManager.default.fileExists(atPath: model), "no tiny Qwen model")
        app = XCUIApplication.forTests()
        let json = String(data: try JSONSerialization.data(withJSONObject: script), encoding: .utf8)!
        app.launchArguments += ["-seedModel", model, "-thinking", thinking ? "YES" : "NO", "-backgroundAllowed", "NO"]
        app.launchEnvironment["AGENT_SCRIPT"] = json
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        let galaxy = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Loading '")).firstMatch
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: galaxy)
        waitForExpectations(timeout: 10)
    }

    private func ask(_ text: String) {
        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        field.tap()
        field.typeText(text)
        expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 5)
        app.buttons["Send"].tap()
        // Done = the Send button is back (Stop gone).
        expectation(for: NSPredicate(format: "exists == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 120)
    }

    private func text(containing s: String) -> XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS %@", s)).firstMatch
    }

    /// Finished tool chips whose label contains `s`.
    private func chips(_ s: String) -> XCUIElementQuery {
        app.buttons.matching(NSPredicate(format: "identifier == 'tool-chip' AND label CONTAINS %@", s))
    }

    private func shot(_ name: String) {
        let a = XCTAttachment(screenshot: app.screenshot()); a.name = name; a.lifetime = .keepAlways; add(a)
    }

    /// Thinking on, two tool calls, then an answer: no typing dots left behind on the steps
    /// that ended in a tool call.
    func testThinkingToolStepsDoNotKeepLoading() throws {
        let call = "\n</think>\n\n<tool_call>\n<function=list_files>\n</function>\n"
        try launch(script: [["First I list the files." + call, "stop"],
                            ["Let me check once more." + call, "stop"],
                            ["I have what I need.\n</think>\n\nThe workspace is ready.", "eos"]], thinking: true)
        ask("What is in my workspace?")
        XCTAssertTrue(text(containing: "The workspace is ready.").waitForExistence(timeout: 10), "no final answer")
        XCTAssertEqual(chips("Files").count, 2, "expected two finished tool chips")
        XCTAssertEqual(app.buttons.matching(identifier: "tool-chip-running").count, 0, "a tool chip still spins")
        XCTAssertEqual(app.descendants(matching: .any).matching(identifier: "typing-dots").count, 0,
                       "finished steps still show a loading indicator")
        shot("thinking-two-tools")
    }

    /// A JSON-style call still runs, an unreadable call is reported back to the model, and an
    /// empty reply after a tool result gets one nudge before the answer.
    func testBadCallsAndEmptyReplyStillAnswer() throws {
        try launch(script: [["<tool_call>\n{\"name\": \"list_files\", \"arguments\": {}}\n", "stop"],
                            ["<tool_call>\nplease list the files\n", "stop"],
                            ["", "eos"],
                            ["Here is the answer after the tools.", "eos"]], thinking: false)
        ask("List my files and tell me.")
        XCTAssertTrue(text(containing: "Here is the answer after the tools.").waitForExistence(timeout: 10), "agent stopped without an answer")
        XCTAssertTrue(text(containing: "Couldn't read a tool call").exists, "unreadable call not shown")
        XCTAssertEqual(chips("Files").count, 1, "JSON tool call did not run")
        XCTAssertEqual(chips("Couldn't read").count, 1, "unreadable call has no chip")
        shot("bad-calls-answer")
    }

    /// Long tool chains keep going (the limit is 50 in a row, not 6).
    func testManyToolCallsInARow() throws {
        let call = ["<tool_call>\n<function=list_files>\n</function>\n", "stop"]
        try launch(script: Array(repeating: call, count: 8) + [["Done after eight tool calls.", "eos"]], thinking: false)
        ask("Check my files eight times.")
        XCTAssertTrue(text(containing: "Done after eight tool calls.").waitForExistence(timeout: 60), "agent stopped early")
        XCTAssertEqual(chips("Files").count, 8, "expected eight tool calls")
    }

    /// A tool call cut off by the length limit is saved to /tmp/cutoff in the Linux sandbox and
    /// the model is told, so it can continue; the saved files really are there.
    func testTruncatedToolCallIsSavedToTmpCutoff() throws {
        try launch(script: [["<tool_call>\n<function=write_file>\n<parameter=path>\nstory.md\n</parameter>\n<parameter=content>\nOnce upon a time, far too long", "length"],
                            ["<tool_call>\n<function=run_shell>\n<parameter=command>\nls /tmp/cutoff; cat /tmp/cutoff/*.content\n</parameter>\n</function>\n", "stop"],
                            ["I will write the story in smaller parts.", "eos"]], thinking: false)
        ask("Write a long story to story.md.")
        XCTAssertTrue(text(containing: "I will write the story in smaller parts.").waitForExistence(timeout: 120), "agent did not continue")
        let saved = chips("saved to /tmp/cutoff")
        XCTAssertEqual(saved.count, 1, "cut-off call not saved to /tmp/cutoff")
        // The model was told where: the chip's detail is what it read.
        saved.firstMatch.tap()
        XCTAssertTrue(text(containing: "cut off by the length limit").waitForExistence(timeout: 5), "model not told")
        // The shell step sees both files and the unfinished content.
        let shell = chips("ls /tmp/cutoff")
        XCTAssertEqual(shell.count, 1)
        shell.firstMatch.tap()
        XCTAssertTrue(text(containing: ".content").waitForExistence(timeout: 5), "no saved parameter file in /tmp/cutoff")
        XCTAssertTrue(text(containing: "Once upon a time, far too long").exists, "saved content missing")
        shot("truncated-saved")
    }

    /// Ending the turn twice after a tool result without an answer: explained, not silent.
    func testNoAnswerAfterToolIsExplained() throws {
        try launch(script: [["<tool_call>\n<function=list_files>\n</function>\n", "stop"], ["", "eos"], ["", "eos"]], thinking: false)
        ask("What files do I have?")
        XCTAssertTrue(text(containing: "ended its turn without an answer").waitForExistence(timeout: 10), "silent stop after a tool")
        XCTAssertEqual(app.descendants(matching: .any).matching(identifier: "typing-dots").count, 0)
        shot("no-answer-note")
    }
}
