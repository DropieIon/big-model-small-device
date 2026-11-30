import XCTest

/// The real Qwen3.6-35B-A3B MoE file in the simulator, pinned like the phone (4.7 GB):
/// it opens, says so in Info, and answers a factual question correctly.
final class MoETests: XCTestCase {
    func testRealMoEAnswers() throws { try answerParis() }

    /// GPU prompt attention (book 17.28, always on): rounding-level changes only; the answer
    /// is still right. GLM_GPU_ATTN_MIN=8: the short question is enough tokens for the GPU path.
    func testRealMoEAnswersWithGPUAttention() throws {
        try answerParis(env: ["GLM_GPU_ATTN_MIN": "8"])
    }

    /// Info → Tools: off for a plain chat; switching it on starts a new chat with tools.
    func testToolsSwitch() throws {
        let app = try answerParis()
        app.buttons["Info"].tap()
        let toggle = app.switches["tools-toggle"]
        XCTAssertTrue(toggle.waitForExistence(timeout: 5), "no Tools switch")
        XCTAssertEqual(toggle.value as? String, "0", "plain chat but Tools shows on")
        toggle.switches.firstMatch.tap()
        expectation(for: NSPredicate(format: "value == '1'"), evaluatedWith: toggle)
        waitForExpectations(timeout: 10)
        let shot = XCTAttachment(screenshot: app.screenshot()); shot.name = "tools-switch"; shot.lifetime = .keepAlways; add(shot)
    }

    /// Fast mode (book 17.16) skips weak experts not in memory; the answer is still right.
    func testRealMoEAnswersInFastMode() throws {
        let app = try answerParis(["-fastMode", "YES"])
        app.buttons["Info"].tap()
        let toggle = app.descendants(matching: .any)["fast-mode-toggle"]
        for _ in 0..<6 where !toggle.exists { app.swipeUp() }
        XCTAssertTrue(toggle.exists, "no fast mode setting")
        XCTAssertEqual(toggle.value as? String, "1", "fast mode not on")
        let shot = XCTAttachment(screenshot: app.screenshot()); shot.name = "fast-mode"; shot.lifetime = .keepAlways; add(shot)
    }

    /// Fewer experts (book 17.38, test): each token keeps its strongest experts up to 70% of
    /// its routing weight; the answer is still right and the switch shows on.
    func testRealMoEAnswersWithFewerExperts() throws {
        let app = try answerParis(["-fewerExperts", "YES"])
        app.buttons["Info"].tap()
        let toggle = app.descendants(matching: .any)["fewer-experts-toggle"]
        for _ in 0..<6 where !toggle.exists { app.swipeUp() }
        XCTAssertTrue(toggle.exists, "no fewer experts setting")
        XCTAssertEqual(toggle.value as? String, "1", "fewer experts not on")
        let shot = XCTAttachment(screenshot: app.screenshot()); shot.name = "fewer-experts"; shot.lifetime = .keepAlways; add(shot)
    }

    /// Measure guess cost (book 17.38, test): verify passes cycle through 1..8 tokens; the
    /// text is the same as without it, so the answer is still right.
    func testRealMoEAnswersMeasuringGuessCost() throws {
        let app = try answerParis(["-measureGuessCost", "YES"])
        app.buttons["Info"].tap()
        let toggle = app.descendants(matching: .any)["guess-cost-toggle"]
        for _ in 0..<6 where !toggle.exists { app.swipeUp() }
        XCTAssertTrue(toggle.exists, "no guess cost setting")
        XCTAssertEqual(toggle.value as? String, "1", "guess cost measuring not on")
    }

    /// Layer-by-layer prompt reading (book 17.20), with 16-token chunks so even this short
    /// prompt spans several: the answer is still right.
    func testRealMoEAnswersReadingLayerByLayer() throws {
        try answerParis(env: ["GLM_PREFILL_CHUNK": "16"])
    }

    /// The prompt path of book 17.32 (GPU-owned buffers, CPU/GPU overlap) with tiny pieces so
    /// the short question spans several, and the half-precision test switch on: the answer is
    /// still right; the switch shows in Info only where its kernels passed (not in the simulator).
    func testRealMoEAnswersWithGPUMatrixUnits() throws {
        let app = try answerParis(["-gpuMatrixUnits", "YES"],
                                  env: ["GLM_PREFILL_CHUNK": "16", "GLM_GPU_HOST_MIN": "4096", "GLM_GPU_ATTN_MIN": "8"])
        app.buttons["Info"].tap()
        let toggle = app.descendants(matching: .any)["gpu-matrix-toggle"]
        for _ in 0..<6 where !toggle.exists { app.swipeUp() }
        let shot = XCTAttachment(screenshot: app.screenshot()); shot.name = "gpu-matrix"; shot.lifetime = .keepAlways; add(shot)
        if toggle.exists { XCTAssertEqual(toggle.value as? String, "1", "GPU matrix units not on") }
    }

    @discardableResult
    private func answerParis(_ args: [String] = [], env: [String: String] = [:]) throws -> XCUIApplication {
        guard let path = ProcessInfo.processInfo.environment["MOE_MODEL"], !path.isEmpty,
              FileManager.default.fileExists(atPath: path) else { throw XCTSkip("no MOE_MODEL") }
        let app = XCUIApplication.forTests()
        app.launchArguments += ["-seedModel", path, "-plainChat", "YES"] + args
        app.launchEnvironment["GLM_PIN_GB"] = "4.7"
        for (k, v) in env { app.launchEnvironment[k] = v }
        app.launch()
        let card = app.buttons["model-\((path as NSString).lastPathComponent)"]
        XCTAssertTrue(card.waitForExistence(timeout: 15), "MoE model card missing")
        card.tap()
        XCTAssertTrue(app.staticTexts["Ask anything"].waitForExistence(timeout: 240), "MoE model did not open")

        app.buttons["Info"].tap()
        let info = app.staticTexts.matching(NSPredicate(format: "label CONTAINS '256 experts, 8 per token'")).firstMatch
        for _ in 0..<3 where !info.exists { app.swipeUp() }
        XCTAssertTrue(info.exists, "Info does not describe the MoE")
        app.navigationBars["Info"].buttons["Done"].tap()

        let field = app.textFields["Message"].exists ? app.textFields["Message"] : app.textViews["Message"]
        field.tap()
        field.typeText("What is the capital of France? Answer in one short sentence.")
        app.buttons["Send"].tap()
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        if springboard.alerts.firstMatch.waitForExistence(timeout: 3) { springboard.alerts.firstMatch.buttons.element(boundBy: 1).tap() }
        let answer = app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Paris'")).firstMatch
        XCTAssertTrue(answer.waitForExistence(timeout: 300), "no answer mentioning Paris")
        XCTAssertTrue(app.descendants(matching: .any)["answered-in"].waitForExistence(timeout: 120), "reply did not finish")
        let shot = XCTAttachment(screenshot: app.screenshot()); shot.name = "moe-answer"; shot.lifetime = .keepAlways; add(shot)
        return app
    }
}
