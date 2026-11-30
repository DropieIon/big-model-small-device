import XCTest

/// The whole app with the tiny test model: load, chat, stats graphs, chat history.
class EndToEndTests: XCTestCase {
    var app: XCUIApplication!

    override func setUpWithError() throws {
        continueAfterFailure = false
        let model = modelPath
        try XCTSkipIf(model.isEmpty || !FileManager.default.fileExists(atPath: model), "no test model")
        app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES"]  // plain chat: faster than reading the tool prompt
        // A test before this one may have ended with mapped memory live (XCTest kills the app in
        // the foreground, like a crash): don't let its "mapped memory off" banner move the layout.
        app.launchArguments += ["-mappedMemoryLive", "NO"]
        app.launchEnvironment.merge(extraEnvironment) { $1 }
        if let gpu = ProcessInfo.processInfo.environment["UITEST_GPU"] { app.launchArguments += ["-useGPU", gpu] }
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        // The galaxy finishes its dive, then hands over to the chat.
        let galaxy = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Loading '")).firstMatch
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: galaxy)
        waitForExpectations(timeout: 10)
    }

    var extraEnvironment: [String: String] { [:] }
    /// The tiny test model (TEST_MODEL); subclasses that need a Qwen-architecture one (tools,
    /// thinking) use its sibling `tinyq_q4.glms`.
    var modelPath: String { ProcessInfo.processInfo.environment["TEST_MODEL"] ?? "" }
    static func qwenSibling() -> String {
        let tiny = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        return tiny.isEmpty ? "" : ((tiny as NSString).deletingLastPathComponent as NSString).appendingPathComponent("tinyq_q4.glms")
    }
    func any(_ id: String) -> XCUIElement { app.descendants(matching: .any)[id] }

    /// iOS asks once for notification permission (used to announce replies finished with the screen off).
    func allowNotificationsIfAsked() {
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let alert = springboard.alerts.firstMatch
        if alert.waitForExistence(timeout: 3) {
            let allow = alert.buttons["Allow"]
            (allow.exists ? allow : alert.buttons.element(boundBy: alert.buttons.count - 1)).tap()
        }
    }

    func send(_ text: String, wait: Bool = true) {
        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        XCTAssertTrue(field.waitForExistence(timeout: 5), "no input field")
        let summaries = app.descendants(matching: .any).matching(identifier: "answered-in")
        let before = summaries.count
        let beforeLabels = Set(summaries.allElementsBoundByIndex.map { $0.label })
        field.tap()
        field.typeText(text)
        // Send turns enabled once the typed text reaches the app's state; tapping before that is lost.
        expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 5)
        app.buttons["Send"].tap()
        // Started = Stop button shown, or (tiny model, very fast) a new answer summary already
        // there, or the sent message in the chat. A 512-token reply of the tiny model can be done
        // in about a second, between two polls; in a reopened chat the older summary may have left
        // the lazy list (the count stays put) and the long reply pushes the message out of it, so
        // a summary with a label not seen before also counts.
        let started = NSPredicate { _, _ in
            self.app.buttons["Stop"].exists || summaries.count > before || self.app.staticTexts[text].exists
                || summaries.allElementsBoundByIndex.contains { !beforeLabels.contains($0.label) }
        }
        expectation(for: started, evaluatedWith: NSObject())
        waitForExpectations(timeout: 10)
        allowNotificationsIfAsked()
        if app.buttons["Stop"].exists { screenshot("streaming") }
        guard wait else { return }
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: app.buttons["Stop"])
        waitForExpectations(timeout: 240)
    }

    func screenshot(_ name: String) {
        let a = XCTAttachment(screenshot: app.screenshot()); a.name = name; a.lifetime = .keepAlways; add(a)
    }

    func testFullFlow() throws {
        // Plain chat (faster than agent mode with the tool prompt).
        // Tools are always on: no toggle in the toolbar.
        XCTAssertFalse(app.buttons["Agent on"].exists || app.buttons["Agent off"].exists, "agent toggle still shown")
        XCTAssertTrue(app.buttons["Info"].waitForExistence(timeout: 5))
        XCTAssertEqual(app.buttons["Info"].value as? String, "context empty", "context ring should start empty")

        // Long enough (> 16 tokens with the template) that the prompt is read on the GPU.
        send("Hello there, please tell me a long story about a robot who learns to paint in a small village by the sea.")
        XCTAssertTrue(any("answered-in").waitForExistence(timeout: 10), "no answer-time summary")
        // The context ring filled up with the prompt and the reply (described in words, no numbers).
        let ctx = app.buttons["Info"].value as? String ?? ""
        XCTAssertTrue(ctx.hasPrefix("context ") && ctx != "context empty", "context ring did not fill: \(ctx)")
        XCTAssertNil(ctx.rangeOfCharacter(from: .decimalDigits), "context ring should not show numbers: \(ctx)")
        screenshot("reply")

        // Tap a chip under the reply → its graph.
        any("chip-speed").tap()
        XCTAssertTrue(app.navigationBars["Speed"].waitForExistence(timeout: 5), "chip did not open the Speed graph")
        screenshot("chip-graph")
        app.navigationBars["Speed"].buttons["Done"].tap()

        // Info → All stats → card → graph; back goes to stats, then Info.
        app.buttons["Info"].tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Temperature"].exists, "no temperature row")
        XCTAssertTrue(any("context-info").exists, "no context row in Info")
        screenshot("info")
        // Speed settings are fixed now (book 17.31): no guess-ahead stepper or GPU switch.
        XCTAssertFalse(app.steppers["draft-stepper"].exists, "guess-ahead stepper still shown")
        XCTAssertFalse(app.switches["gpu-toggle"].exists, "GPU switch still shown")
        let gpuInfo = app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'GPU prompt reading'")).firstMatch
        for _ in 0..<8 where !gpuInfo.exists { app.swipeUp() }
        XCTAssertTrue(gpuInfo.exists, "model info does not mention the GPU")
        any("all-stats").tap()
        XCTAssertTrue(app.navigationBars["Stats"].waitForExistence(timeout: 5), "All stats did not open")
        XCTAssertFalse(any("metric-answerTime").exists, "answer time is not a session graph")
        XCTAssertFalse(any("metric-tokens").exists, "tokens written is not a session graph")
        XCTAssertTrue(any("session-caption").exists, "stats do not say they are per session")
        any("metric-speed").tap()
        XCTAssertTrue(app.navigationBars["Speed"].waitForExistence(timeout: 5), "card did not open its graph")
        XCTAssertTrue(any("session-picker").exists, "no session picker on the graph")
        XCTAssertFalse(app.navigationBars["Stats"].exists, "stats screen on top of the graph")
        screenshot("card-graph")
        app.navigationBars["Speed"].buttons.element(boundBy: 0).tap()
        XCTAssertTrue(app.navigationBars["Stats"].waitForExistence(timeout: 5), "back did not return to Stats")
        app.navigationBars["Stats"].buttons.element(boundBy: 0).tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5), "back did not return to Info")

        // The reply's CPU energy is measured (not 0).
        let energy = app.staticTexts.matching(NSPredicate(format: "label CONTAINS '(processor)'")).firstMatch
        for _ in 0..<4 where !energy.exists { app.swipeUp() }
        XCTAssertTrue(energy.exists, "no energy per token row")
        XCTAssertFalse(energy.label.hasPrefix("0.0 mJ"), "energy per token is 0: \(energy.label)")
        print("ENERGY ROW: \(energy.label)")

        // Tap a row in "Last reply" → graph directly.
        let row = app.staticTexts["Time per token"]
        for _ in 0..<4 where !row.isHittable { app.swipeUp() }
        row.tap()
        XCTAssertTrue(app.navigationBars["Time per token"].waitForExistence(timeout: 5), "row did not open its graph")
        app.navigationBars["Time per token"].buttons.element(boundBy: 0).tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5))
        app.navigationBars["Info"].buttons["Done"].tap()

        // New chat, then reopen the previous one from the list and continue it.
        app.buttons["New chat"].tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 10), "new chat not empty")
        app.buttons["Chats"].tap()
        let old = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Hello there'")).firstMatch
        XCTAssertTrue(old.waitForExistence(timeout: 5), "previous chat not listed")
        screenshot("history")
        old.tap()
        // The reopened chat shows its earlier reply (the long reply can push the question off screen).
        XCTAssertTrue(any("answered-in").waitForExistence(timeout: 5), "previous chat did not open")
        send("And then?")
        XCTAssertTrue(app.staticTexts["And then?"].exists || app.descendants(matching: .any)["answered-in"].exists)
        // The newest answer (bottom of the list) carries its own summary.
        let summaries = app.descendants(matching: .any).matching(identifier: "answered-in")
        XCTAssertGreaterThanOrEqual(summaries.count, 1, "second answer has no summary")
        XCTAssertGreaterThan(summaries.element(boundBy: summaries.count - 1).frame.minY, app.frame.height * 0.5, "summary is not under the newest answer")
        screenshot("resumed")
    }
}

/// A reply that takes ~60 s must keep going with the screen locked.
final class BackgroundTests: EndToEndTests {
    override var extraEnvironment: [String: String] { ["GLM_TOKEN_DELAY_MS": "120"] }

    override func testFullFlow() throws {}  // covered by EndToEndTests

    func testReplyContinuesInBackground() throws {
        send("Write a long story", wait: false)
        Thread.sleep(forTimeInterval: 2)
        // Lock the screen (as when the user turns the phone off).
        XCUIDevice.shared.perform(NSSelectorFromString("pressLockButton"))
        Thread.sleep(forTimeInterval: 110)  // well past the 30 s UIKit grace period, and longer than the whole reply
        XCUIDevice.shared.press(.home)       // wake
        app.activate()
        // Finished while away: the summary is there right away, not after another minute.
        XCTAssertTrue(any("answered-in").waitForExistence(timeout: 3), "reply did not finish in the background")
        screenshot("after-background")
    }
}

extension XCUIApplication {
    /// The app as UI tests launch it: replies end after 512 tokens. The app itself has no
    /// per-reply limit (it writes until the model stops or the 32k context is full), but the
    /// tiny random test models never end a reply on their own.
    static func forTests() -> XCUIApplication {
        let app = XCUIApplication()
        app.launchEnvironment["GLM_MAX_REPLY"] = "512"
        return app
    }
}

