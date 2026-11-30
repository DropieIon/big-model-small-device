import SwiftUI

@main
struct BigModelSmallPhoneApp: App {
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
        // The screen stays on while the app is open (long replies take minutes); iOS
        // restores the normal auto-lock as soon as the app leaves the foreground.
        .onChange(of: phase, initial: true) { _, p in
            UIApplication.shared.isIdleTimerDisabled = p == .active
        }
    }
}
