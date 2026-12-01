import XCTest

/// A streamed Markdown reply renders as formatted blocks with no raw markup left.
final class MarkdownTests: XCTestCase {
    func testMarkdownReply() throws {
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-mddemo", "YES"]
        app.launch()
        // Mid-stream screenshot, then wait for the stream to finish.
        Thread.sleep(forTimeInterval: 1.0)
        let mid = XCTAttachment(screenshot: app.screenshot()); mid.name = "md-streaming"; mid.lifetime = .keepAlways; add(mid)
        XCTAssertTrue(app.staticTexts["Done."].waitForExistence(timeout: 30), "stream did not finish")
        Thread.sleep(forTimeInterval: 1.0)
        let shot = XCTAttachment(screenshot: app.screenshot()); shot.name = "md-final"; shot.lifetime = .keepAlways; add(shot)

        XCTAssertTrue(app.staticTexts["Big Heading"].exists, "heading")
        XCTAssertTrue(app.staticTexts["First step"].exists, "numbered item")
        XCTAssertTrue(app.staticTexts["Nested point"].exists, "nested bullet")
        XCTAssertTrue(app.staticTexts["A short quote"].exists, "quote")
        XCTAssertTrue(app.buttons["Copy code"].exists, "code block")
        XCTAssertTrue(app.staticTexts["Speed"].exists && app.staticTexts["1.7 tok/s"].exists, "table")
        let raw = app.staticTexts.allElementsBoundByIndex.map(\.label).filter {
            $0.contains("**") || $0.hasPrefix("#") || $0.contains("```") || $0.hasPrefix("|")
        }
        XCTAssertTrue(raw.isEmpty, "raw markdown left: \(raw)")
    }
}
