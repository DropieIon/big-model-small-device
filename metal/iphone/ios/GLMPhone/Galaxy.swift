import SwiftUI

/// Deterministic pseudo-random numbers so the galaxy looks the same every frame.
private struct Rand {
    var state: UInt64
    mutating func next() -> Double {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Double(state >> 11) / Double(1 << 53)
    }
}

private struct Star {
    var r: Double        // 0 (core) ... 1 (rim)
    var angle: Double    // position along the disc at t = 0
    var size: Double
    var hue: Double      // 0 = warm core, 1 = blue arm
    var twinkle: Double
}

private let galaxyStars: [Star] = {
    var g = Rand(state: 42)
    var out: [Star] = []
    let arms = 3
    for i in 0..<900 {
        let r = pow(g.next(), 1.6)
        let arm = Double(i % arms) / Double(arms) * 2 * .pi
        let spread = (g.next() - 0.5) * (0.35 + 0.9 * (1 - r))   // fuzzier near the core
        let angle = arm + log(r + 0.05) * 2.1 + spread
        out.append(Star(r: r, angle: angle, size: 0.4 + 1.6 * pow(g.next(), 3),
                        hue: min(1, r * 1.4 + (g.next() - 0.5) * 0.3), twinkle: g.next() * 6.28))
    }
    return out
}()

private let skyStars: [(x: Double, y: Double, z: Double, tw: Double)] = {
    var g = Rand(state: 7)
    return (0..<160).map { _ in (g.next() * 2 - 1, g.next() * 2 - 1, 0.2 + g.next() * 0.8, g.next() * 6.28) }
}()

/// Mutable animation state that the Canvas updates once per frame.
private final class IntroClock {
    var shown = 0.0              // smoothed load progress
    var finishedAt: Double?      // time the model finished loading
    var reported = false
}

/// Full-screen intro while a model opens: a spiral galaxy turns, the model (a
/// comet) spirals in from the rim as its weights load into RAM, then the camera
/// dives into the core and the chat appears.
struct GalaxyIntro: View {
    var name: String
    var progress: Double     // 0...1 bytes loaded into RAM
    var finished: Bool       // the model is ready
    var onDone: () -> Void

    @State private var clock = IntroClock()
    @State private var start = Date().timeIntervalSinceReferenceDate
    static let diveSeconds = 1.6

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0)) { tl in  // not 120 Hz: it runs for the whole load
            let t = tl.date.timeIntervalSinceReferenceDate
            ZStack {
                Canvas { ctx, size in draw(&ctx, size, t) }
                VStack(spacing: 6) {
                    Spacer()
                    Text(name).font(.headline).foregroundStyle(.white.opacity(0.9))
                    Text("\(Int(clock.shown * 100))%")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.white.opacity(0.55))
                        .contentTransition(.numericText())
                }
                .padding(.bottom, 60)
                .opacity(1 - dive(t) * 1.5)
            }
        }
        .background(Color.black)
        .ignoresSafeArea()
        .accessibilityLabel(Text("Loading \(name)"))
    }

    /// 0 until loading is done and the comet arrived, then 0 → 1 over the dive.
    private func dive(_ t: Double) -> Double {
        guard let f = clock.finishedAt else { return 0 }
        return min(1, max(0, (t - f) / Self.diveSeconds))
    }

    private func draw(_ ctx: inout GraphicsContext, _ size: CGSize, _ t: Double) {
        // Smooth progress so the comet glides instead of jumping group by group.
        let target = finished ? 1.0 : progress
        clock.shown += (target - clock.shown) * (finished ? 0.12 : 0.05)
        if finished && clock.finishedAt == nil && clock.shown > 0.985 && t - start > 1.2 { clock.finishedAt = t }
        let d = dive(t)
        if d >= 1 && !clock.reported {
            clock.reported = true
            DispatchQueue.main.async(execute: onDone)
        }

        let W = size.width, H = size.height
        let c = CGPoint(x: W / 2, y: H * 0.45)
        let age = t - start
        let ease = d * d * (3 - 2 * d)
        // Camera: approach the galaxy while loading, then dive through the core.
        let zoom = (0.55 + 0.45 * clock.shown) * (1 + 7 * ease * ease) * min(1, 0.6 + age * 0.4)
        let R = min(W, H) * 0.46 * zoom
        let tilt = 0.52 + 0.25 * ease          // flatten into a disc, open up during the dive
        let spin = t * 0.12

        ctx.blendMode = .plusLighter

        // Background sky with warp streaks during the dive.
        for s in skyStars {
            let x = c.x + s.x * W * 0.6 * (1 + ease * 3 * s.z), y = c.y + s.y * H * 0.6 * (1 + ease * 3 * s.z)
            let tw = 0.5 + 0.5 * sin(t * 2 + s.tw)
            let a = (0.15 + 0.5 * tw) * s.z
            if ease > 0.02 {
                var p = Path()
                let k = 1 - 0.25 * ease * s.z
                p.move(to: CGPoint(x: c.x + (x - c.x) * k, y: c.y + (y - c.y) * k))
                p.addLine(to: CGPoint(x: x, y: y))
                ctx.stroke(p, with: .color(.white.opacity(a)), lineWidth: 1.2 * s.z)
            } else {
                let r = 0.9 * s.z
                ctx.fill(Path(ellipseIn: CGRect(x: x - r, y: y - r, width: r * 2, height: r * 2)), with: .color(.white.opacity(a)))
            }
        }

        // Diffuse disc glow.
        let glowR = R * 1.1
        ctx.fill(Path(ellipseIn: CGRect(x: c.x - glowR, y: c.y - glowR * tilt, width: glowR * 2, height: glowR * 2 * tilt)),
                 with: .radialGradient(Gradient(colors: [Color(red: 0.55, green: 0.4, blue: 1).opacity(0.35), .clear]),
                                       center: c, startRadius: 0, endRadius: glowR))

        // Spiral arms: inner stars orbit faster (differential rotation).
        let warm = (r: 1.0, g: 0.82, b: 0.62), cool = (r: 0.45, g: 0.6, b: 1.0), pink = (r: 0.95, g: 0.45, b: 0.85)
        for s in galaxyStars {
            let a = s.angle + spin / (0.25 + s.r)
            let rr = s.r * R
            let x = c.x + cos(a) * rr, y = c.y + sin(a) * rr * tilt
            if x < -10 || x > W + 10 || y < -10 || y > H + 10 { continue }
            let h = s.hue
            let col = h < 0.5
                ? (r: warm.r + (pink.r - warm.r) * h * 2, g: warm.g + (pink.g - warm.g) * h * 2, b: warm.b + (pink.b - warm.b) * h * 2)
                : (r: pink.r + (cool.r - pink.r) * (h - 0.5) * 2, g: pink.g + (cool.g - pink.g) * (h - 0.5) * 2, b: pink.b + (cool.b - pink.b) * (h - 0.5) * 2)
            let tw = 0.65 + 0.35 * sin(t * 3 + s.twinkle)
            let sz = s.size * (0.8 + zoom * 0.35)
            ctx.fill(Path(ellipseIn: CGRect(x: x - sz, y: y - sz, width: sz * 2, height: sz * 2)),
                     with: .color(Color(red: col.r, green: col.g, blue: col.b).opacity(0.75 * tw)))
        }

        // Bright core.
        let coreR = R * (0.22 + 0.03 * sin(t * 2))
        ctx.fill(Path(ellipseIn: CGRect(x: c.x - coreR, y: c.y - coreR, width: coreR * 2, height: coreR * 2)),
                 with: .radialGradient(Gradient(colors: [.white.opacity(0.95), Color(red: 1, green: 0.8, blue: 0.6).opacity(0.5), .clear]),
                                       center: c, startRadius: 0, endRadius: coreR))

        // The model: a comet spiralling from the rim into the core as it loads.
        func cometPos(_ p: Double) -> CGPoint {
            let r = 1.15 * (1 - p)
            let a = -1.2 + p * 5.5 + spin * 0.5
            return CGPoint(x: c.x + cos(a) * r * R, y: c.y + sin(a) * r * R * tilt)
        }
        let p = min(1, clock.shown)
        for k in stride(from: 24, through: 1, by: -1) {
            let q = max(0, p - Double(k) * 0.006)
            let pt = cometPos(q)
            let f = 1 - Double(k) / 25
            let r = 1.5 + 4 * f
            ctx.fill(Path(ellipseIn: CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2)),
                     with: .color(Color(red: 0.55, green: 0.85, blue: 1).opacity(0.5 * f)))
        }
        let head = cometPos(p)
        let hr = 14.0 * (1 - 0.5 * ease)
        ctx.fill(Path(ellipseIn: CGRect(x: head.x - hr, y: head.y - hr, width: hr * 2, height: hr * 2)),
                 with: .radialGradient(Gradient(colors: [.white, Color(red: 0.5, green: 0.85, blue: 1).opacity(0.7), .clear]),
                                       center: head, startRadius: 0, endRadius: hr))
        // Sparks shed by the comet.
        for i in 0..<10 {
            let ph = (t * 1.3 + Double(i) * 0.1).truncatingRemainder(dividingBy: 1)
            let ang = Double(i) * 2.4 + t
            let pt = CGPoint(x: head.x + cos(ang) * ph * 22, y: head.y + sin(ang) * ph * 22)
            let r = 1.6 * (1 - ph)
            ctx.fill(Path(ellipseIn: CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2)),
                     with: .color(.white.opacity(0.8 * (1 - ph))))
        }

        // The dive ends in a flash that hands over to the chat.
        if d > 0.55 {
            let f = (d - 0.55) / 0.45
            ctx.blendMode = .normal
            ctx.fill(Path(CGRect(origin: .zero, size: size)),
                     with: .radialGradient(Gradient(colors: [.white.opacity(f), Color(red: 0.7, green: 0.6, blue: 1).opacity(f * 0.9)]),
                                           center: c, startRadius: 0, endRadius: max(W, H)))
        }
    }
}

/// Slowly drifting, twinkling stars behind the chat; they brighten and stream
/// toward the centre while the model is working.
struct StarfieldBackground: View {
    var phase: Phase

    var body: some View {
        let (c1, c2) = phase.colors
        ZStack {
            LinearGradient(colors: [c1.opacity(0.12), c2.opacity(0.05), Color(.systemBackground)],
                           startPoint: .topLeading, endPoint: .bottom)
                .animation(.easeInOut(duration: 0.8), value: phase)
            TimelineView(.animation(minimumInterval: 1.0 / 24.0)) { tl in
                let t = tl.date.timeIntervalSinceReferenceDate
                Canvas { ctx, size in
                    let busy = phase != .idle
                    let c = CGPoint(x: size.width / 2, y: size.height / 2)
                    for (i, s) in skyStars.enumerated() {
                        // Drift; while busy, stars flow inward like weights streaming in.
                        let flow = busy ? (t * 0.05 * phase.speed * s.z + Double(i) * 0.013).truncatingRemainder(dividingBy: 1) : 0
                        let k = 1 - flow
                        let x = c.x + (s.x * size.width * 0.55 + sin(t * 0.05 + s.tw) * 12) * k
                        let y = c.y + (s.y * size.height * 0.55 + cos(t * 0.04 + s.tw) * 12) * k
                        let tw = 0.5 + 0.5 * sin(t * 1.5 + s.tw)
                        let r = (0.8 + 1.2 * s.z) * (busy ? 1 : 0.8)
                        let col = i % 3 == 0 ? c2 : c1
                        ctx.fill(Path(ellipseIn: CGRect(x: x - r, y: y - r, width: r * 2, height: r * 2)),
                                 with: .color(col.opacity((busy ? 0.35 : 0.18) * tw * s.z * (busy ? min(1, flow * 4) * (1 - flow * 0.5) + 0.2 : 1))))
                    }
                }
            }
        }
        .ignoresSafeArea()
    }
}
