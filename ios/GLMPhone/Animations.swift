import SwiftUI
import UIKit

/// Palette per phase.
extension Phase {
    var colors: (Color, Color) {
        switch self {
        case .idle: return (Color(red: 0.45, green: 0.50, blue: 0.95), Color(red: 0.65, green: 0.45, blue: 0.95))
        case .loading: return (Color(red: 0.40, green: 0.60, blue: 1.00), Color(red: 0.55, green: 0.85, blue: 1.00))
        case .reading: return (Color(red: 0.25, green: 0.55, blue: 1.00), Color(red: 0.35, green: 0.90, blue: 0.95))
        case .writing: return (Color(red: 0.60, green: 0.35, blue: 1.00), Color(red: 1.00, green: 0.45, blue: 0.75))
        case .tool: return (Color(red: 1.00, green: 0.60, blue: 0.20), Color(red: 1.00, green: 0.85, blue: 0.30))
        }
    }
    var speed: Double {
        switch self {
        case .idle: return 0.25
        case .loading: return 0.8
        case .reading: return 1.6
        case .writing: return 1.1
        case .tool: return 1.3
        }
    }
}

/// Per-orb state that persists between frames (smoothed values, so changes ease
/// in instead of snapping).
private final class OrbState {
    var level = 0.0          // liquid level, eases toward the layer progress
    var slosh = 0.0          // wave amplitude, kicked by every token
    var lastBeat = 0.0
    var beatStyle = 0
    var beatAngle = 0.0
    var lastT = 0.0
    var c1 = (0.45, 0.50, 0.95), c2 = (0.65, 0.45, 0.95)
}

/// 2D "streaming brain": particles fly in from the edge (weights streaming from
/// flash), rings of dots rotate (layers), comets orbit, and the core is a glass
/// bubble that fills with sloshing liquid as the pass goes through the layers.
/// Every new token sends a ripple out and makes the liquid slosh.
struct ThinkingOrb: View {
    var phase: Phase
    var progress: Double = 0      // 0...1 through the current pass (liquid level + arc)
    var showsProgress = true
    var beat: Double = 0          // time of the latest token

    @State private var st = OrbState()
    @ObservedObject private var power = PowerPolicy.shared

    var body: some View {
        // Shown for the whole reply, so it is drawn at 60 fps (not ProMotion's 120), 30 on battery saver.
        TimelineView(.animation(minimumInterval: power.saving ? 1.0 / 30.0 : 1.0 / 60.0)) { tl in
            let t = tl.date.timeIntervalSinceReferenceDate
            Canvas { ctx, size in draw(ctx: &ctx, size: size, t: t) }
        }
        .accessibilityLabel(Text("Working"))
    }

    private static func rgb(_ c: Color) -> (Double, Double, Double) {
        let u = UIColor(c)
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
        u.getRed(&r, green: &g, blue: &b, alpha: &a)
        return (Double(r), Double(g), Double(b))
    }

    private func draw(ctx: inout GraphicsContext, size: CGSize, t: Double) {
        // Frame-rate independent easing of everything that changes.
        let dt = st.lastT == 0 ? 1 / 60 : min(0.1, t - st.lastT)
        st.lastT = t
        let k = 1 - exp(-dt * 4)
        let (tc1, tc2) = (Self.rgb(phase.colors.0), Self.rgb(phase.colors.1))
        func mix(_ a: (Double, Double, Double), _ b: (Double, Double, Double)) -> (Double, Double, Double) {
            (a.0 + (b.0 - a.0) * k, a.1 + (b.1 - a.1) * k, a.2 + (b.2 - a.2) * k)
        }
        st.c1 = mix(st.c1, tc1)
        st.c2 = mix(st.c2, tc2)
        let c1 = Color(red: st.c1.0, green: st.c1.1, blue: st.c1.2)
        let c2 = Color(red: st.c2.0, green: st.c2.1, blue: st.c2.2)
        let targetLevel = phase == .idle ? 0.35 : (progress > 0 ? progress : 0.5)
        // A new pass starts at layer 1: let the liquid drain quickly, fill smoothly.
        st.level += (targetLevel - st.level) * (targetLevel < st.level - 0.3 ? 1 - exp(-dt * 12) : k)
        if beat > st.lastBeat {
            st.lastBeat = beat
            st.slosh = min(1.4, st.slosh + 0.8)
            st.beatStyle = (st.beatStyle + Int.random(in: 1...3)) % 4   // never the same twice in a row
            st.beatAngle = Double.random(in: 0..<(2 * .pi))
        }
        st.slosh *= exp(-dt * 1.6)

        let s = phase.speed
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        let R = min(size.width, size.height) / 2
        let breathe = 1 + 0.03 * sin(t * 1.3)

        // Glow
        let gR = R * 0.92 * breathe
        ctx.fill(Path(ellipseIn: CGRect(x: center.x - gR, y: center.y - gR, width: gR * 2, height: gR * 2)),
                 with: .radialGradient(Gradient(colors: [c1.opacity(0.38), c2.opacity(0.0)]),
                                       center: center, startRadius: 0, endRadius: gR))

        // A different burst for each new token
        let since = t - st.lastBeat
        if st.lastBeat > 0 && since < 1.2 {
            let f = min(1, since / 0.9)
            let fe = 1 - pow(1 - f, 2)
            switch st.beatStyle {
            case 0:  // double ripple
                for j in 0..<2 {
                    let g = (since - Double(j) * 0.15) / 1.0
                    guard g > 0, g < 1 else { continue }
                    let rr = R * (0.28 + 0.7 * g)
                    ctx.stroke(Path(ellipseIn: CGRect(x: center.x - rr, y: center.y - rr, width: rr * 2, height: rr * 2)),
                               with: .color(c2.opacity(0.55 * (1 - g))), lineWidth: max(1, R * 0.03 * (1 - g)))
                }
            case 1:  // spark burst
                for k in 0..<12 {
                    let a = st.beatAngle + Double(k) / 12 * 2 * .pi
                    let r0 = R * (0.3 + 0.55 * fe), r1 = R * (0.3 + 0.65 * fe)
                    var p = Path()
                    p.move(to: CGPoint(x: center.x + cos(a) * r0, y: center.y + sin(a) * r0))
                    p.addLine(to: CGPoint(x: center.x + cos(a) * r1, y: center.y + sin(a) * r1))
                    ctx.stroke(p, with: .color((k % 2 == 0 ? c1 : c2).opacity(0.9 * (1 - f))),
                               style: StrokeStyle(lineWidth: max(1, R * 0.03 * (1 - f)), lineCap: .round))
                }
            case 2:  // spiral of dots unwinding
                for k in 0..<16 {
                    let a = st.beatAngle + Double(k) * 0.55 + fe * 1.5
                    let r = R * (0.3 + 0.04 * Double(k) * fe * 1.2)
                    let d = R * 0.028 * (1 - f)
                    let p = CGPoint(x: center.x + cos(a) * r, y: center.y + sin(a) * r)
                    ctx.fill(Path(ellipseIn: CGRect(x: p.x - d, y: p.y - d, width: d * 2, height: d * 2)),
                             with: .color(c2.opacity(0.85 * (1 - f))))
                }
            default:  // comet shot out in a random direction
                let a = st.beatAngle
                for k in 0..<8 {
                    let r = R * (0.3 + 0.62 * max(0, fe - Double(k) * 0.04))
                    let d = R * 0.04 * (1 - Double(k) / 8) * (1 - f * 0.7)
                    let p = CGPoint(x: center.x + cos(a) * r, y: center.y + sin(a) * r)
                    ctx.fill(Path(ellipseIn: CGRect(x: p.x - d, y: p.y - d, width: d * 2, height: d * 2)),
                             with: .color(.white.opacity(0.9 * (1 - f) * (1 - Double(k) / 8))))
                }
            }
        }

        // Inbound particles (flash -> compute) with short trails
        for i in 0..<26 {
            let seed = Double(i) * 1.618
            let f = (t * s * 0.35 + seed).truncatingRemainder(dividingBy: 1.0)
            let ang = seed * 2.4 + sin(t * 0.3 + seed) * 0.3 + f * 0.6
            let r = R * (0.97 - 0.66 * f)
            let p = CGPoint(x: center.x + cos(ang) * r, y: center.y + sin(ang) * r)
            let q = CGPoint(x: center.x + cos(ang - 0.08) * (r + R * 0.06), y: center.y + sin(ang - 0.08) * (r + R * 0.06))
            let col = (i % 2 == 0 ? c1 : c2).opacity(0.2 + 0.6 * f)
            var trail = Path(); trail.move(to: q); trail.addLine(to: p)
            ctx.stroke(trail, with: .color(col.opacity(0.5)), style: StrokeStyle(lineWidth: R * 0.02 * (0.6 + f), lineCap: .round))
            let d = R * 0.03 * (0.6 + f)
            ctx.fill(Path(ellipseIn: CGRect(x: p.x - d, y: p.y - d, width: d * 2, height: d * 2)), with: .color(col))
        }

        // Rotating rings of dots (layers), with a travelling highlight
        for ring in 0..<3 {
            let rr = R * (0.44 + 0.14 * Double(ring)) * breathe
            let n = 9 + ring * 5
            let dir: Double = ring % 2 == 0 ? 1 : -1
            let rot = dir * t * s * (0.6 - 0.12 * Double(ring))
            for i in 0..<n {
                let a = Double(i) / Double(n) * 2 * .pi + rot
                let wave = 0.5 + 0.5 * sin(t * s * 3 + Double(i) * 0.9 + Double(ring))
                let hi = max(0, cos(a - t * s * 1.7 - Double(ring))) // sweeping spotlight
                let d = R * (0.02 + 0.016 * wave + 0.012 * hi * hi)
                let p = CGPoint(x: center.x + cos(a) * rr, y: center.y + sin(a) * rr)
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - d, y: p.y - d, width: d * 2, height: d * 2)),
                         with: .color((ring == 1 ? c2 : c1).opacity(0.3 + 0.45 * wave + 0.25 * hi)))
            }
        }

        // Orbiting comets
        for j in 0..<2 {
            let base = t * s * (1.1 + 0.4 * Double(j)) + Double(j) * .pi
            for tail in 0..<10 {
                let a = base - Double(tail) * 0.07
                let rr = R * (0.8 + 0.05 * sin(t + Double(j)))
                let p = CGPoint(x: center.x + cos(a) * rr, y: center.y + sin(a) * rr * (j == 0 ? 1 : 0.85))
                let d = R * 0.032 * (1 - Double(tail) / 10)
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - d, y: p.y - d, width: d * 2, height: d * 2)),
                         with: .color((j == 0 ? c2 : c1).opacity(0.9 * (1 - Double(tail) / 10))))
            }
        }

        // Glass bubble filled with sloshing liquid
        let cr = R * 0.27 * (1 + 0.05 * sin(t * s * 4) + 0.06 * st.slosh * max(0, 1 - since * 3))
        let bubble = Path(ellipseIn: CGRect(x: center.x - cr, y: center.y - cr, width: cr * 2, height: cr * 2))
        ctx.fill(bubble, with: .color(c1.opacity(0.22)))
        var inside = ctx
        inside.clip(to: bubble)
        let lvl = 0.12 + 0.82 * min(1, st.level)
        let surfaceY = center.y + cr - 2 * cr * lvl
        let amp = cr * (0.06 + 0.16 * st.slosh)
        for layer in 0..<2 {
            var w = Path()
            let ph = t * (2.4 + Double(layer) * 0.9) * (layer == 0 ? 1 : -1)
            let tilt = sin(t * 1.7) * st.slosh * 0.25
            w.move(to: CGPoint(x: center.x - cr, y: center.y + cr))
            for x in stride(from: -1.0, through: 1.0, by: 0.1) {
                let y = surfaceY + sin(x * 3.2 + ph) * amp * (layer == 0 ? 1 : 0.7) + x * cr * tilt + Double(layer) * cr * 0.06
                w.addLine(to: CGPoint(x: center.x + x * cr, y: y))
            }
            w.addLine(to: CGPoint(x: center.x + cr, y: center.y + cr))
            w.closeSubpath()
            inside.fill(w, with: .linearGradient(Gradient(colors: layer == 0 ? [c2.opacity(0.75), c1.opacity(0.75)] : [c1, c2]),
                                                 startPoint: CGPoint(x: center.x, y: surfaceY - amp),
                                                 endPoint: CGPoint(x: center.x, y: center.y + cr)))
        }
        // Bubbles rising through the liquid
        for b in 0..<5 {
            let f = (t * (0.4 + 0.1 * Double(b)) + Double(b) * 0.37).truncatingRemainder(dividingBy: 1)
            let y = center.y + cr - f * (center.y + cr - surfaceY)
            let x = center.x + sin(Double(b) * 2.1 + t * 2) * cr * 0.5
            let d = cr * 0.06 * (0.5 + f)
            inside.fill(Path(ellipseIn: CGRect(x: x - d, y: y - d, width: d * 2, height: d * 2)), with: .color(.white.opacity(0.45 * (1 - f))))
        }
        // Glass rim and highlight
        ctx.stroke(bubble, with: .color(.white.opacity(0.55)), lineWidth: max(1, R * 0.015))
        var shine = Path()
        shine.addArc(center: center, radius: cr * 0.78, startAngle: .degrees(200), endAngle: .degrees(245), clockwise: false)
        ctx.stroke(shine, with: .color(.white.opacity(0.75)), style: StrokeStyle(lineWidth: max(1.5, cr * 0.1), lineCap: .round))

        // Progress arc with a glowing head
        if showsProgress && progress > 0 {
            let end = -90 + 360 * min(1, st.level)
            var arc = Path()
            arc.addArc(center: center, radius: R * 0.96, startAngle: .degrees(-90), endAngle: .degrees(end), clockwise: false)
            ctx.stroke(arc, with: .linearGradient(Gradient(colors: [c1, c2]), startPoint: .zero,
                                                  endPoint: CGPoint(x: size.width, y: size.height)),
                       style: StrokeStyle(lineWidth: max(2, R * 0.05), lineCap: .round))
            let a = end * .pi / 180
            let hp = CGPoint(x: center.x + cos(a) * R * 0.96, y: center.y + sin(a) * R * 0.96)
            let hr = R * 0.09
            ctx.fill(Path(ellipseIn: CGRect(x: hp.x - hr, y: hp.y - hr, width: hr * 2, height: hr * 2)),
                     with: .radialGradient(Gradient(colors: [.white, c2.opacity(0)]), center: hp, startRadius: 0, endRadius: hr))
        }
    }
}

/// Three bouncing dots for an empty reply bubble.
struct TypingDots: View {
    var color: Color = .secondary
    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { tl in  // small and soft: 30 fps is plenty
            let t = tl.date.timeIntervalSinceReferenceDate
            HStack(spacing: 5) {
                ForEach(0..<3) { i in
                    let v = max(0, sin(t * 6 - Double(i) * 0.7))
                    Circle()
                        .fill(color)
                        .frame(width: 7, height: 7)
                        .scaleEffect(1 + 0.25 * v)
                        .offset(y: -5 * v)
                        .opacity(0.4 + 0.6 * v)
                }
            }
        }
    }
}

/// A one-shot burst of sparkles (plays once, when it appears).
struct SparkleBurst: View {
    var colors: [Color]
    @State private var start = Date().timeIntervalSinceReferenceDate

    var body: some View {
        TimelineView(.animation) { tl in
            let f = (tl.date.timeIntervalSinceReferenceDate - start) / 0.9
            Canvas { ctx, size in
                guard f < 1 else { return }
                let c = CGPoint(x: size.width / 2, y: size.height / 2)
                let e = 1 - pow(1 - f, 3)
                for i in 0..<14 {
                    let a = Double(i) / 14 * 2 * .pi + Double(i % 3) * 0.2
                    let d = (18 + Double(i % 4) * 7) * e
                    let p = CGPoint(x: c.x + cos(a) * d, y: c.y + sin(a) * d - 6 * f)
                    let r = 2.6 * (1 - f)
                    ctx.fill(Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2)),
                             with: .color(colors[i % colors.count].opacity(1 - f)))
                }
            }
        }
        .allowsHitTesting(false)
    }
}

/// Buttons that squish and spring back.
struct BouncyButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.88 : 1)
            .animation(.spring(response: 0.25, dampingFraction: 0.5), value: configuration.isPressed)
    }
}

extension View {
    /// Liquid Glass on iOS 26+, material elsewhere.
    @ViewBuilder func glass<S: Shape>(_ shape: S, tint: Color? = nil, interactive: Bool = false) -> some View {
        if #available(iOS 26.0, *) {
            self.glassEffect(interactive ? .regular.tint(tint).interactive() : .regular.tint(tint), in: shape)
        } else {
            self.background(.thinMaterial, in: shape)
        }
    }
}

// MARK: - streaming text

/// Seconds a new token takes to arrive on screen.
let streamEntrance = 0.55

/// Marks a freshly arrived piece of text: when it arrived and which entrance it gets.
@available(iOS 18.0, *)
struct ChunkAttr: TextAttribute {
    var born: Double
    var style: Int
}

/// Draws new tokens with one of five entrances (rise, blur, pop, wave, glow),
/// so consecutive tokens don't all arrive the same way.
@available(iOS 18.0, *)
struct StreamRenderer: TextRenderer {
    var now: Double
    var tint: Color

    func draw(layout: Text.Layout, in ctx: inout GraphicsContext) {
        for line in layout {
            for run in line {
                guard let a = run[ChunkAttr.self] else { ctx.draw(run); continue }
                let p = min(1, max(0, (now - a.born) / streamEntrance))
                if p >= 1 { ctx.draw(run); continue }
                let e = 1 - pow(1 - p, 3)
                var c = ctx
                switch a.style % 5 {
                case 0:  // rise
                    c.opacity = e
                    c.translateBy(x: 0, y: (1 - e) * 9)
                    c.draw(run)
                case 1:  // blur in
                    c.opacity = e
                    c.addFilter(.blur(radius: (1 - e) * 6))
                    c.draw(run)
                case 2:  // pop with a little overshoot
                    let b = run.typographicBounds.rect
                    let s = 0.55 + 0.45 * e + 0.18 * sin(e * .pi)
                    c.opacity = min(1, e * 1.6)
                    c.translateBy(x: b.midX, y: b.midY)
                    c.scaleBy(x: s, y: s)
                    c.translateBy(x: -b.midX, y: -b.midY)
                    c.draw(run)
                case 3:  // letters drop in one after another
                    for (i, g) in run.enumerated() {
                        let q = min(1, max(0, (now - a.born - Double(i) * 0.035) / 0.35))
                        let qe = 1 - pow(1 - q, 3)
                        var gc = ctx
                        gc.opacity = qe
                        gc.translateBy(x: 0, y: (1 - qe) * -8)
                        gc.draw(g)
                    }
                default:  // glow that fades into plain text
                    c.opacity = e
                    c.draw(run)
                    var g = ctx
                    g.opacity = 1 - e
                    g.addFilter(.shadow(color: tint, radius: 7))
                    g.draw(run)
                }
            }
        }
    }
}

/// Text that animates each newly appended piece (plain or inline-Markdown
/// attributed). Falls back to static text before iOS 18.
struct StreamingText: View {
    let attributed: AttributedString
    var tint: Color = .purple

    init(text: String, tint: Color = .purple) { self.attributed = AttributedString(text); self.tint = tint }
    init(attributed: AttributedString, tint: Color = .purple) { self.attributed = attributed; self.tint = tint }

    @State private var shown = AttributedString()   // text already split into chunks
    @State private var settled = 0                  // characters past their entrance
    @State private var chunks: [(start: Int, born: Double, style: Int)] = []
    @State private var counter = 0

    var body: some View {
        if #available(iOS 18.0, *) {
            // Book 17.40: the entrance fade redraws at 30 fps, not the screen's 120: tokens keep
            // arriving, so this timeline runs for the whole reply. "Smooth text (test)": 120 fps.
            TimelineView(.animation(minimumInterval: UserDefaults.standard.bool(forKey: "smoothText") ? nil : 1.0 / 30,
                                    paused: chunks.isEmpty)) { tl in
                let now = tl.date.timeIntervalSinceReferenceDate
                composed()
                    .textRenderer(StreamRenderer(now: now, tint: tint))
            }
            .onChange(of: attributed, initial: true) { _, new in ingest(new) }
            .task(id: counter) {
                try? await Task.sleep(for: .seconds(streamEntrance + 0.3))
                prune()
            }
        } else {
            Text(attributed)
        }
    }

    private func slice(_ a: Int, _ b: Int) -> AttributedString {
        let c = shown.characters
        let lo = c.index(c.startIndex, offsetBy: a), hi = c.index(c.startIndex, offsetBy: b)
        return AttributedString(shown[lo..<hi])
    }

    @available(iOS 18.0, *)
    private func composed() -> Text {
        let n = shown.characters.count
        var t = Text(slice(0, min(settled, n)))
        for (i, c) in chunks.enumerated() {
            let end = i + 1 < chunks.count ? chunks[i + 1].start : n
            guard c.start < end, end <= n else { continue }
            t = t + Text(slice(c.start, end)).customAttribute(ChunkAttr(born: c.born, style: c.style))
        }
        return t
    }

    private func ingest(_ new: AttributedString) {
        let old = String(shown.characters), now = String(new.characters)
        // Rewritten (e.g. "**bo" became bold "bo"): show it as is.
        guard now.hasPrefix(old), new.characters.count >= shown.characters.count else {
            shown = new; settled = new.characters.count; chunks = []
            return
        }
        guard now.count > old.count else { shown = new; return }
        chunks.append((old.count, Date().timeIntervalSinceReferenceDate, counter))
        counter += 1
        shown = new
        prune()
    }

    private func prune() {
        let now = Date().timeIntervalSinceReferenceDate
        while let f = chunks.first, now - f.born > streamEntrance + 0.2 {
            chunks.removeFirst()
            settled = chunks.first?.start ?? shown.characters.count
        }
    }
}
