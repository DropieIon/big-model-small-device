import XCTest

/// The memory (context) indicator speaks in words, never token counts, and offers a new
/// chat once the conversation fills the model's memory. A tiny context makes it fill fast.
final class ContextTests: XCTestCase {
    func testChatFillsUpAndStartsFresh() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(model.isEmpty)
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES"]
        app.launchEnvironment["GLM_MAX_CONTEXT"] = "160"
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        let galaxy = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Loading '")).firstMatch
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: galaxy)
        waitForExpectations(timeout: 10)

        let info = app.buttons["Info"]
        XCTAssertEqual(info.value as? String, "context empty")
        let banner = app.descendants(matching: .any)["context-banner"]
        XCTAssertFalse(banner.exists, "banner shown on an empty chat")

        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        field.tap()
        field.typeText("Tell me a very long story about a lighthouse keeper and the sea.")
        expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 5)
        app.buttons["Send"].tap()
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        if springboard.alerts.firstMatch.waitForExistence(timeout: 3) {
            let a = springboard.alerts.firstMatch
            (a.buttons["Allow"].exists ? a.buttons["Allow"] : a.buttons.element(boundBy: a.buttons.count - 1)).tap()
        }
        // The reply runs into the end of the (tiny) memory.
        XCTAssertTrue(banner.waitForExistence(timeout: 120), "no 'almost full' banner")
        let value = info.value as? String ?? ""
        XCTAssertTrue(value == "context full" || value == "context almost full", "unexpected value: \(value)")
        XCTAssertNil(value.rangeOfCharacter(from: .decimalDigits), "numbers in the indicator: \(value)")
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: app.buttons["Stop"])
        waitForExpectations(timeout: 60)
        shot(app, "context-full")

        // Info explains it in words and offers a fresh chat too.
        info.tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.descendants(matching: .any)["context-info"].exists)
        XCTAssertTrue(app.buttons["Start a new chat"].exists, "no new-chat button in Info")
        shot(app, "context-info-full")
        app.navigationBars["Info"].buttons["Done"].tap()

        // The banner's button starts over: empty again, banner gone.
        banner.buttons["New chat"].tap()
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: banner)
        waitForExpectations(timeout: 5)
        XCTAssertEqual(info.value as? String, "context empty")
    }

    /// Battery saver (forced here; on a phone: Low Power Mode or heat) is explained in Info,
    /// and a reply still comes through with it on.
    func testBatterySaverShowsInInfo() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(model.isEmpty)
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES"]
        app.launchEnvironment["GLM_POWER_SAVER"] = "1"
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")

        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        field.tap()
        field.typeText("Say hello.")
        expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 5)
        let summaries = app.descendants(matching: .any).matching(identifier: "answered-in")
        app.buttons["Send"].tap()
        // Started = Stop shown, or (tiny model, very fast) the answer is already finished.
        let started = NSPredicate { _, _ in app.buttons["Stop"].exists || summaries.count > 0 }
        expectation(for: started, evaluatedWith: NSObject())
        waitForExpectations(timeout: 10)
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        if springboard.alerts.firstMatch.waitForExistence(timeout: 3) {
            let a = springboard.alerts.firstMatch
            (a.buttons["Allow"].exists ? a.buttons["Allow"] : a.buttons.element(boundBy: a.buttons.count - 1)).tap()
        }
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: app.buttons["Stop"])
        waitForExpectations(timeout: 120)
        XCTAssertTrue(summaries.firstMatch.waitForExistence(timeout: 10), "no finished reply")

        app.buttons["Info"].tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5))
        let saver = app.descendants(matching: .any)["power-saver"]
        XCTAssertTrue(saver.waitForExistence(timeout: 5), "no battery saver row")
        XCTAssertTrue(saver.label.contains("Battery saver on"), "unexpected label: \(saver.label)")
        shot(app, "battery-saver")
    }

    /// A hot phone colours the Info button (and says so to VoiceOver); a session can be
    /// deleted from Stats → Sessions, which starts this one over.
    func testHeatOnInfoButtonAndDeleteSession() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(model.isEmpty)
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES"]
        app.launchEnvironment["GLM_THERMAL"] = "2"
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        let info = app.buttons["Info"]
        XCTAssertEqual(info.value as? String, "context empty, phone hot")
        shot(app, "hot-info-button")

        // Write something so this session has samples (one every 10 s).
        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        field.tap()
        field.typeText("Say hello.")
        expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 5)
        app.buttons["Send"].tap()
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        if springboard.alerts.firstMatch.waitForExistence(timeout: 3) {
            let a = springboard.alerts.firstMatch
            (a.buttons["Allow"].exists ? a.buttons["Allow"] : a.buttons.element(boundBy: a.buttons.count - 1)).tap()
        }
        let summaries = app.descendants(matching: .any).matching(identifier: "answered-in")
        XCTAssertTrue(summaries.firstMatch.waitForExistence(timeout: 120), "no finished reply")
        Thread.sleep(forTimeInterval: 11)  // past one sample

        info.tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5))
        let allStats = app.descendants(matching: .any)["all-stats"]
        for _ in 0..<4 where !allStats.isHittable { app.swipeUp() }
        allStats.tap()
        let sessions = app.descendants(matching: .any)["sessions"]
        for _ in 0..<4 where !sessions.isHittable { app.swipeUp() }
        sessions.tap()
        XCTAssertTrue(app.navigationBars["Sessions"].waitForExistence(timeout: 5), "sessions list did not open")
        let row = app.descendants(matching: .any).matching(identifier: "session-row").firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        XCTAssertTrue(row.label.hasPrefix("This session"), "unexpected first row: \(row.label)")
        XCTAssertFalse(row.label.contains(" 0 tokens"), "this session has no samples yet: \(row.label)")
        shot(app, "sessions")
        row.swipeLeft()
        app.buttons["Delete"].firstMatch.tap()
        let fresh = NSPredicate(format: "label CONTAINS ' 0 tokens'")
        expectation(for: fresh, evaluatedWith: app.descendants(matching: .any).matching(identifier: "session-row").firstMatch)
        waitForExpectations(timeout: 5)
    }

    /// MoE with little memory: the low-memory banner shows (and can be dismissed), Info has
    /// fast mode and says how much is mapped (mapped memory is always on now, book 17.31).
    func testMoELowMemoryAndMappedMemory() throws {
        let tiny = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(tiny.isEmpty)
        let model = ((tiny as NSString).deletingLastPathComponent as NSString).appendingPathComponent("moe_bf.glms")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model), "no tiny MoE model")
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES"]
        app.launchEnvironment["GLM_PIN_GB"] = "0.02"   // 20 MB of a 70 MB model: tight
        app.launchEnvironment["GLM_MAP_GB"] = "0.03"
        app.launch()
        let card = app.buttons["model-moe_bf.glms"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        let banner = app.descendants(matching: .any)["low-memory-banner"]
        XCTAssertTrue(banner.waitForExistence(timeout: 10), "no low-memory banner")
        shot(app, "low-memory")
        banner.buttons["Dismiss"].tap()
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: banner)
        waitForExpectations(timeout: 5)

        app.buttons["Info"].tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5))
        let fast = app.switches["fast-mode-toggle"], mapped = app.descendants(matching: .any)["mapped-info"]
        // The list is lazy: rows scrolled off the top disappear, so check each one on the way.
        for _ in 0..<4 where !(fast.exists && fast.isHittable) { app.swipeUp() }
        XCTAssertTrue(fast.exists, "no fast mode switch for a MoE model")
        for _ in 0..<4 where !mapped.exists { app.swipeUp() }
        XCTAssertTrue(mapped.exists, "Info does not show mapped memory")
        XCTAssertFalse(app.switches["mapped-toggle"].exists, "mapped-memory switch still shown")
        shot(app, "moe-settings")
        app.navigationBars["Info"].buttons["Done"].tap()

        // Replies still work.
        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        XCTAssertTrue(field.waitForExistence(timeout: 30))
        field.tap()
        field.typeText("Say hello.")
        expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 10)
        app.buttons["Send"].tap()
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        if springboard.alerts.firstMatch.waitForExistence(timeout: 3) {
            let a = springboard.alerts.firstMatch
            (a.buttons["Allow"].exists ? a.buttons["Allow"] : a.buttons.element(boundBy: a.buttons.count - 1)).tap()
        }
        XCTAssertTrue(app.descendants(matching: .any)["answered-in"].waitForExistence(timeout: 120), "no reply with mapped memory")
    }

    /// If the app dies while mapped memory is on, the next launch opens the model unmapped
    /// and says so.
    func testMappedMemoryTurnsOffAfterACrash() throws {
        let tiny = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(tiny.isEmpty)
        let model = ((tiny as NSString).deletingLastPathComponent as NSString).appendingPathComponent("moe_bf.glms")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model), "no tiny MoE model")
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES"]
        app.launchEnvironment["GLM_PIN_GB"] = "0.02"
        app.launchEnvironment["GLM_MAP_GB"] = "0.03"
        app.launch()
        app.buttons["model-moe_bf.glms"].tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        app.terminate()   // dies in the foreground with mapped memory on, like a crash

        let again = XCUIApplication.forTests()
        again.launchArguments += ["-seedModel", model, "-plainChat", "YES"]
        again.launchEnvironment["GLM_PIN_GB"] = "0.02"
        again.launchEnvironment["GLM_MAP_GB"] = "0.03"
        again.launch()
        again.buttons["model-moe_bf.glms"].tap()
        XCTAssertTrue(again.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        let banner = again.descendants(matching: .any)["mapped-crash-banner"]
        XCTAssertTrue(banner.waitForExistence(timeout: 10), "no notice that mapped memory was turned off")
        shot(again, "mapped-crash")
        again.buttons["Info"].tap()
        let fast = again.switches["fast-mode-toggle"]
        for _ in 0..<6 where !(fast.exists && fast.isHittable) { again.swipeUp() }
        XCTAssertTrue(fast.exists, "no fast mode switch")
        XCTAssertFalse(again.descendants(matching: .any)["mapped-info"].exists, "mapped memory still in use after a crash")
    }

    private func shot(_ app: XCUIApplication, _ name: String) {
        let a = XCTAttachment(screenshot: app.screenshot()); a.name = name; a.lifetime = .keepAlways; add(a)
    }
}

/// While a reply is being written, scrolling up lets you read (the view stays where you put
/// it) and scrolling back to the bottom follows the new text again.
final class ScrollFollowTests: XCTestCase {
    func testScrollingUpStopsFollowingUntilBottom() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(model.isEmpty)
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES", "-backgroundAllowed", "NO"]
        app.launchEnvironment["GLM_TOKEN_DELAY_MS"] = "120"  // a slow reply, so it is still writing while we scroll
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")

        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        field.tap()
        field.typeText("Tell me a very long story about a lighthouse keeper and the sea.")
        expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: app.buttons["Send"])
        waitForExpectations(timeout: 5)
        app.buttons["Send"].tap()

        // Following: the question scrolls off the top as the reply grows.
        let question = app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'lighthouse keeper'")).firstMatch
        let scroll = app.scrollViews.firstMatch
        expectation(for: NSPredicate(format: "isHittable == false"), evaluatedWith: question)
        waitForExpectations(timeout: 90)
        XCTAssertTrue(app.buttons["Stop"].exists, "reply finished before the test could scroll")

        // Scroll up to read: the view stays put while the reply keeps growing.
        for _ in 0..<6 where !question.isHittable { scroll.swipeDown(velocity: .slow) }
        XCTAssertTrue(question.isHittable, "could not scroll back to the question")
        sleep(4)
        XCTAssertTrue(app.buttons["Stop"].exists, "reply finished during the reading check")
        XCTAssertTrue(question.isHittable, "the view jumped back to the bottom while reading")
        let a = XCTAttachment(screenshot: app.screenshot()); a.name = "scroll-reading"; a.lifetime = .keepAlways; add(a)

        // Back at the bottom it follows again: the newest text stays at the bottom edge.
        for _ in 0..<12 { scroll.swipeUp(velocity: .fast) }
        sleep(4)
        XCTAssertTrue(app.buttons["Stop"].exists, "reply finished before the follow check")
        let bottom = scroll.staticTexts.allElementsBoundByIndex.map(\.frame.maxY).max() ?? 0
        XCTAssertFalse(question.isHittable, "not at the bottom")
        XCTAssertLessThan(bottom, scroll.frame.maxY + 120, "newest text ran below the screen: not following")
        app.buttons["Stop"].tap()
    }
}

/// A reply's numbers (the footer under it and Info → Last reply) are still there after
/// the app is closed and the chat is opened again.
final class StatsSurviveRestartTests: XCTestCase {
    func testReplyStatsSurviveRestart() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(model.isEmpty)
        let card = "model-\((model as NSString).lastPathComponent)"
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES", "-backgroundAllowed", "NO"]
        app.launch()
        XCTAssertTrue(app.buttons[card].waitForExistence(timeout: 15), "model card missing")
        app.buttons[card].tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        XCTAssertTrue(field.waitForExistence(timeout: 30))
        field.tap()
        field.typeText("Say hello.")
        app.buttons["Send"].tap()
        XCTAssertTrue(app.descendants(matching: .any)["answered-in"].waitForExistence(timeout: 120), "no reply")
        XCTAssertTrue(lastReplyShown(app), "no Last reply in Info before the restart")
        sleep(2)  // let the chat save
        app.terminate()

        let again = XCUIApplication.forTests()
        again.launchArguments += ["-seedModel", model, "-plainChat", "YES", "-backgroundAllowed", "NO"]
        again.launch()
        let recent = again.buttons.matching(identifier: "recent-chat").firstMatch
        XCTAssertTrue(recent.waitForExistence(timeout: 15), "the chat is not in Recent chats")
        recent.tap()
        XCTAssertTrue(again.descendants(matching: .any)["answered-in"].waitForExistence(timeout: 60),
                      "the reply lost its numbers after the restart")
        let a = XCTAttachment(screenshot: again.screenshot()); a.name = "reopened"; a.lifetime = .keepAlways; add(a)
        XCTAssertTrue(lastReplyShown(again), "Info lost Last reply after the restart")
    }

    private func lastReplyShown(_ app: XCUIApplication) -> Bool {
        app.buttons["Info"].tap()
        guard app.navigationBars["Info"].waitForExistence(timeout: 5) else { return false }
        let label = app.staticTexts["Last reply"].exists ? app.staticTexts["Last reply"] : app.staticTexts["LAST REPLY"]
        var found = label.exists
        for _ in 0..<4 where !found { app.swipeUp(); found = app.staticTexts["Last reply"].exists || app.staticTexts["LAST REPLY"].exists }
        app.navigationBars["Info"].buttons["Done"].tap()
        return found
    }
}

/// Info → Speed test runs and shows a report for every thread count.
final class SpeedTestTests: XCTestCase {
    func testSpeedTestReports() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(model.isEmpty)
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model, "-plainChat", "YES"]
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        app.buttons["Info"].tap()
        XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 5))
        let button = app.buttons["speed-test"]
        for _ in 0..<8 where !(button.exists && button.isHittable) { app.swipeUp() }
        button.tap()
        let report = app.staticTexts["speed-test-report"]
        XCTAssertTrue(report.waitForExistence(timeout: 120), "no speed test report")
        XCTAssertTrue(report.label.contains("threads all"), "report incomplete: \(report.label)")
        XCTAssertTrue(report.label.contains("flash, 16 in flight"), "no flash test: \(report.label)")
        let a = XCTAttachment(screenshot: app.screenshot()); a.name = "speed-test"; a.lifetime = .keepAlways; add(a)
    }
}
