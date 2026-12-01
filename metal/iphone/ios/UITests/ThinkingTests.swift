import XCTest

/// Thinking toggle + the expandable reasoning above a reply (tiny test model).
final class ThinkingTests: EndToEndTests {
    override func testFullFlow() throws {}  // covered by EndToEndTests
    // The thinking toggle is shown only for Qwen-architecture models (the GLM tiny model has none).
    override var modelPath: String { EndToEndTests.qwenSibling() }

    func testThinkingToggleAndExpand() throws {
        let toggle = app.buttons["thinking-toggle"]
        XCTAssertTrue(toggle.waitForExistence(timeout: 5), "no thinking toggle")
        if toggle.label == "Thinking off" { toggle.tap() }
        XCTAssertEqual(toggle.label, "Thinking on")

        send("Why is the sky blue?", wait: false)
        let header = any("thinking-header")
        XCTAssertTrue(header.waitForExistence(timeout: 30), "no thinking section while the model reasons")
        screenshot("thinking-live")
        Thread.sleep(forTimeInterval: 2)
        if app.buttons["Stop"].exists { app.buttons["Stop"].tap() }
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: app.buttons["Stop"])
        waitForExpectations(timeout: 60)

        XCTAssertFalse(any("thinking-text").exists, "reasoning should start collapsed")
        header.tap()
        XCTAssertTrue(any("thinking-text").waitForExistence(timeout: 5), "tapping did not expand the reasoning")
        screenshot("thinking-expanded")
        header.tap()
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: any("thinking-text"))
        waitForExpectations(timeout: 5)

        toggle.tap()  // leave it off for other tests (the setting persists)
        XCTAssertEqual(toggle.label, "Thinking off")
    }
}
