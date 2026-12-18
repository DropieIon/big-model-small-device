// Icons.swift: the brain-in-a-chip mark, drawn in code. The same shapes make the 18 pt menu bar
// glyph (one colour, tinted by heat) and the full-colour app icon (`FlashEngine --make-icon DIR`).
import AppKit

enum Mark {
    // all shapes on an 18 x 18 grid, origin bottom-left
    static let brainCircles: [(x: CGFloat, y: CGFloat, r: CGFloat)] = [
        (7.0, 10.4, 2.0), (6.5, 7.8, 1.9), (8.1, 6.6, 1.6),
        (11.0, 10.4, 2.0), (11.5, 7.8, 1.9), (9.9, 6.6, 1.6),
        (9.0, 11.3, 1.6), (9.0, 8.6, 2.0),
    ]

    static func chipBody(_ s: CGFloat) -> NSBezierPath {
        NSBezierPath(roundedRect: NSRect(x: 3 * s, y: 3 * s, width: 12 * s, height: 12 * s), xRadius: 2.2 * s, yRadius: 2.2 * s)
    }

    static func pins(_ s: CGFloat) -> NSBezierPath {
        let p = NSBezierPath()
        for c in [6.0, 9.0, 12.0] as [CGFloat] {
            p.move(to: NSPoint(x: c * s, y: 15 * s)); p.line(to: NSPoint(x: c * s, y: 17.2 * s))
            p.move(to: NSPoint(x: c * s, y: 3 * s));  p.line(to: NSPoint(x: c * s, y: 0.8 * s))
            p.move(to: NSPoint(x: 3 * s, y: c * s));  p.line(to: NSPoint(x: 0.8 * s, y: c * s))
            p.move(to: NSPoint(x: 15 * s, y: c * s)); p.line(to: NSPoint(x: 17.2 * s, y: c * s))
        }
        p.lineCapStyle = .round
        return p
    }

    static func brain(_ s: CGFloat) -> NSBezierPath {
        let p = NSBezierPath()
        for c in brainCircles {
            p.appendOval(in: NSRect(x: (c.x - c.r) * s, y: (c.y - c.r) * s, width: 2 * c.r * s, height: 2 * c.r * s))
        }
        p.windingRule = .nonZero
        return p
    }

    /// The grooves cut out of the brain: the middle split and one fold per side.
    static func grooves(_ s: CGFloat) -> NSBezierPath {
        let p = NSBezierPath()
        p.move(to: NSPoint(x: 9 * s, y: 5.2 * s)); p.line(to: NSPoint(x: 9 * s, y: 12.6 * s))
        // uneven wavy folds (symmetric arcs read as a face)
        p.move(to: NSPoint(x: 9.0 * s, y: 9.9 * s))
        p.curve(to: NSPoint(x: 5.3 * s, y: 10.2 * s), controlPoint1: NSPoint(x: 7.8 * s, y: 11.0 * s), controlPoint2: NSPoint(x: 6.6 * s, y: 9.2 * s))
        p.move(to: NSPoint(x: 9.0 * s, y: 7.6 * s))
        p.curve(to: NSPoint(x: 12.8 * s, y: 7.9 * s), controlPoint1: NSPoint(x: 10.2 * s, y: 6.6 * s), controlPoint2: NSPoint(x: 11.4 * s, y: 8.8 * s))
        p.lineCapStyle = .round
        return p
    }

    /// Menu bar glyph. `fill` < 1 draws the brain partly faded (model loading). `color == nil` → template image.
    static func glyph(color: NSColor?, fill: CGFloat = 1, dimmed: Bool = false) -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let img = NSImage(size: size, flipped: false) { _ in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            let ink = color ?? .black
            // dimmed: draw at full strength in a layer, then fade the layer once (no darker overlaps)
            ctx.setAlpha(dimmed ? 0.45 : 1)
            ctx.beginTransparencyLayer(auxiliaryInfo: nil)
            ink.setStroke()
            let body = chipBody(1); body.lineWidth = 1.3; body.stroke()
            let pins = pins(1); pins.lineWidth = 1.1; pins.stroke()

            // brain: full ink up to `fill`, faint above it
            ctx.saveGState()
            ink.withAlphaComponent(0.3).setFill()
            brain(1).fill()
            let level = 5.0 + 7.4 * min(max(fill, 0), 1)
            NSRect(x: 0, y: 0, width: 18, height: level).clip()
            ink.setFill()
            brain(1).fill()
            ctx.restoreGState()

            ctx.setBlendMode(.destinationOut)
            NSColor.black.setStroke()
            let g = grooves(1); g.lineWidth = 0.8; g.stroke()
            ctx.setBlendMode(.normal)
            ctx.endTransparencyLayer()
            return true
        }
        img.isTemplate = (color == nil)
        return img
    }

    /// Full-colour app icon at `px` pixels (macOS grid: 824 px rounded square inside 1024).
    static func appIcon(px: Int) -> NSBitmapImageRep {
        let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4,
                                   hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        let k = CGFloat(px) / 1024
        let ctx = NSGraphicsContext.current!.cgContext

        // background tile
        let tile = NSRect(x: 100 * k, y: 100 * k, width: 824 * k, height: 824 * k)
        let tilePath = NSBezierPath(roundedRect: tile, xRadius: 185 * k, yRadius: 185 * k)
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: -10 * k), blur: 28 * k, color: NSColor.black.withAlphaComponent(0.35).cgColor)
        NSColor(calibratedRed: 0.07, green: 0.08, blue: 0.16, alpha: 1).setFill()
        tilePath.fill()
        ctx.restoreGState()
        NSGradient(colors: [NSColor(calibratedRed: 0.10, green: 0.12, blue: 0.27, alpha: 1),
                            NSColor(calibratedRed: 0.04, green: 0.05, blue: 0.11, alpha: 1)])!.draw(in: tilePath, angle: -90)

        // the mark: 18-grid scaled to ~620 px, centred
        let s = 620 * k / 18
        ctx.saveGState()
        ctx.translateBy(x: 512 * k - 9 * s, y: 512 * k - 9 * s)

        // soft glow behind the chip
        ctx.saveGState()
        ctx.setShadow(offset: .zero, blur: 60 * k, color: NSColor(calibratedRed: 0.2, green: 0.9, blue: 1, alpha: 0.55).cgColor)
        let body = chipBody(s)
        NSColor(calibratedRed: 0.06, green: 0.10, blue: 0.20, alpha: 1).setFill()
        body.fill()
        ctx.restoreGState()

        let cyan = NSColor(calibratedRed: 0.25, green: 0.92, blue: 1.0, alpha: 1)
        let teal = NSColor(calibratedRed: 0.10, green: 0.62, blue: 0.95, alpha: 1)
        // pins and chip outline in a cyan gradient
        let pinsP = pins(s); pinsP.lineWidth = 1.1 * s
        let outline = chipBody(s); outline.lineWidth = 1.2 * s
        ctx.saveGState()
        let strokes = CGMutablePath()
        strokes.addPath(pinsP.cgPath.copy(strokingWithWidth: 1.1 * s, lineCap: .round, lineJoin: .round, miterLimit: 4))
        strokes.addPath(outline.cgPath.copy(strokingWithWidth: 1.2 * s, lineCap: .round, lineJoin: .round, miterLimit: 4))
        ctx.addPath(strokes); ctx.clip()
        NSGradient(starting: cyan, ending: teal)!.draw(in: NSRect(x: 0, y: 0, width: 18 * s, height: 18 * s), angle: -90)
        ctx.restoreGState()

        // brain in a pink-violet gradient, grooves cut out
        ctx.saveGState()
        ctx.beginTransparencyLayer(auxiliaryInfo: nil)
        let b = brain(s)
        ctx.saveGState()
        b.addClip()
        NSGradient(starting: NSColor(calibratedRed: 1.0, green: 0.45, blue: 0.75, alpha: 1),
                   ending: NSColor(calibratedRed: 0.55, green: 0.35, blue: 1.0, alpha: 1))!
            .draw(in: NSRect(x: 4 * s, y: 4.5 * s, width: 10 * s, height: 9 * s), angle: -90)
        ctx.restoreGState()
        ctx.setBlendMode(.destinationOut)
        NSColor.black.setStroke()
        let g = grooves(s); g.lineWidth = 0.75 * s; g.stroke()
        ctx.endTransparencyLayer()
        ctx.restoreGState()

        ctx.restoreGState()
        NSGraphicsContext.restoreGraphicsState()
        return rep
    }

    /// Writes an .iconset folder (for iconutil).
    static func writeIconset(to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for base in [16, 32, 128, 256, 512] {
            for scale in [1, 2] {
                let rep = appIcon(px: base * scale)
                let name = scale == 1 ? "icon_\(base)x\(base).png" : "icon_\(base)x\(base)@2x.png"
                try rep.representation(using: .png, properties: [:])!.write(to: dir.appendingPathComponent(name))
            }
        }
    }
}
