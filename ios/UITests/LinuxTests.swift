import XCTest

/// Files screen + terminal into the Linux sandbox, with the tiny test model loaded.
final class LinuxTests: XCTestCase {
    var app: XCUIApplication!

    override func setUpWithError() throws {
        continueAfterFailure = false
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        try XCTSkipIf(model.isEmpty)
        app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model]
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 60), "model did not open")
        let galaxy = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Loading '")).firstMatch
        expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: galaxy)
        waitForExpectations(timeout: 10)
    }

    func screenshot(_ name: String) {
        let a = XCTAttachment(screenshot: app.screenshot()); a.name = name; a.lifetime = .keepAlways; add(a)
    }

    func text(containing s: String) -> XCUIElement {
        app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", s)).firstMatch
    }

    func run(_ command: String, expect: String, timeout: TimeInterval = 30) {
        let field = app.textFields["terminal-input"]
        XCTAssertTrue(field.waitForExistence(timeout: 10))
        field.tap()
        field.typeText(command + "\n")
        XCTAssertTrue(text(containing: expect).waitForExistence(timeout: timeout), "no '\(expect)' after: \(command)")
    }

    func testFilesAndTerminal() throws {
        app.buttons["Files"].tap()
        XCTAssertTrue(app.navigationBars["Workspace"].waitForExistence(timeout: 5), "Files did not open")
        screenshot("workspace")
        app.buttons["Terminal"].tap()
        XCTAssertTrue(text(containing: "Alpine Linux").waitForExistence(timeout: 30), "Linux did not start")
        run("cat /etc/alpine-release; uname -m", expect: "aarch64")
        run("mkdir -p proj && cd proj && echo made-in-linux > note.txt && pwd", expect: "/workspace/proj")
        run("cat note.txt", expect: "made-in-linux")
        run("cd .. && apk add -q python3 >/dev/null 2>&1; python3 -c 'print(6*7, \"py\")'", expect: "42 py", timeout: 240)
        screenshot("terminal")
        app.navigationBars.buttons.element(boundBy: 0).tap()  // back to the workspace
        let folder = app.staticTexts["proj"]
        XCTAssertTrue(folder.waitForExistence(timeout: 5), "folder made in Linux not listed")
        folder.tap()
        XCTAssertTrue(app.staticTexts["note.txt"].waitForExistence(timeout: 5), "file made in Linux not listed")
        screenshot("folder")
    }
}
