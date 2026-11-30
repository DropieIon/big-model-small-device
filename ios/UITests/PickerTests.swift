import XCTest

/// Taps the model card on the start screen and expects the model to open.
final class PickerTests: XCTestCase {
    func testTapModelCardOpensModel() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        if ProcessInfo.processInfo.environment["DEVICE_MODEL"] != nil { throw XCTSkip("device run") }
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model]
        app.launch()
        let name = (model as NSString).lastPathComponent
        let card = app.buttons["model-\(name)"]
        XCTAssertTrue(card.waitForExistence(timeout: 10), "model card not shown")
        card.tap()
        // The chat screen's empty state appears once the model is open.
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 30), "tapping the model card did not open it")
    }

    func testTapModelCardEdgeOpensModel() throws {
        let model = ProcessInfo.processInfo.environment["TEST_MODEL"] ?? ""
        if ProcessInfo.processInfo.environment["DEVICE_MODEL"] != nil { throw XCTSkip("device run") }
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", model]
        app.launch()
        let card = app.buttons["model-\((model as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 10))
        // Tap the empty middle of the card (between the name and the arrow).
        card.coordinate(withNormalizedOffset: CGVector(dx: 0.6, dy: 0.5)).tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 30), "tapping the card's middle did not open it")
    }
}

/// Phone conditions in the simulator: the real 15 GB model with 7 GB pinned.
final class RealModelTests: XCTestCase {
    func testTapRealModelShowsGalaxyAndOpens() throws {
        guard let path = ProcessInfo.processInfo.environment["REAL_MODEL"], !path.isEmpty else { throw XCTSkip("no REAL_MODEL") }
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", path]
        app.launchEnvironment["GLM_PIN_GB"] = ProcessInfo.processInfo.environment["PIN_GB"] ?? "7"
        app.launch()
        let card = app.buttons["model-\((path as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "model card not shown")
        card.tap()
        let galaxy = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Loading '")).firstMatch
        XCTAssertTrue(galaxy.waitForExistence(timeout: 1.5), "no feedback within 1.5 s of tapping")
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 240), "model did not open")
    }
}
