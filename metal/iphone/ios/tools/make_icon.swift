// Renders the app icon (1024×1024 PNG): a glass orb filling with glowing
// liquid at the heart of a spiral galaxy.   swift tools/make_icon.swift OUT.png
import AppKit
import CoreGraphics

let S = 1024.0
let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "icon.png"
let cs = CGColorSpace(name: CGColorSpace.displayP3)!
let ctx = CGContext(data: nil, width: Int(S), height: Int(S), bitsPerComponent: 8, bytesPerRow: 0,
                    space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
ctx.translateBy(x: 0, y: S); ctx.scaleBy(x: 1, y: -1)   // y down
let C = CGPoint(x: S / 2, y: S / 2)

func col(_ r: Double, _ g: Double, _ b: Double, _ a: Double = 1) -> CGColor { CGColor(colorSpace: cs, components: [r, g, b, a])! }
func radial(_ c: CGPoint, _ r: Double, _ stops: [(Double, CGColor)]) {
    let g = CGGradient(colorsSpace: cs, colors: stops.map { $0.1 } as CFArray, locations: stops.map { CGFloat($0.0) })!
    ctx.drawRadialGradient(g, startCenter: c, startRadius: 0, endCenter: c, endRadius: r, options: [.drawsAfterEndLocation])
}
func dot(_ p: CGPoint, _ r: Double, _ c: CGColor) { ctx.setFillColor(c); ctx.fillEllipse(in: CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r)) }

struct Rng { var s: UInt64; mutating func next() -> Double { s = s &* 6364136223846793005 &+ 1442695040888963407; return Double(s >> 11) / Double(1 << 53) } }
var rng = Rng(s: 2024)

// Deep space
radial(C, S * 0.75, [(0, col(0.20, 0.11, 0.48)), (0.55, col(0.07, 0.05, 0.20)), (1, col(0.02, 0.02, 0.07))])

ctx.setBlendMode(.plusLighter)
// Background stars
for _ in 0..<260 {
    let p = CGPoint(x: rng.next() * S, y: rng.next() * S)
    dot(p, 0.8 + 2.2 * pow(rng.next(), 4), col(1, 1, 1, 0.25 + 0.6 * rng.next()))
}

// Spiral galaxy, tilted
let tilt = 0.62, rot = -0.45
func place(_ r: Double, _ a: Double) -> CGPoint {
    let x = cos(a) * r, y = sin(a) * r * tilt
    return CGPoint(x: C.x + x * cos(rot) - y * sin(rot), y: C.y + x * sin(rot) + y * cos(rot))
}
radial(C, S * 0.5, [(0, col(0.75, 0.45, 1.0, 0.45)), (0.5, col(0.45, 0.30, 0.95, 0.18)), (1, col(0, 0, 0, 0))])
let warm = (1.0, 0.80, 0.55), pink = (1.0, 0.42, 0.80), blue = (0.40, 0.62, 1.0)
for i in 0..<9000 {
    let r = pow(rng.next(), 1.35)
    let arm = Double(i % 3) / 3 * 2 * .pi
    let spread = (rng.next() - 0.5) * (0.30 + 0.9 * (1 - r)) + (rng.next() - 0.5) * 0.25
    let a = arm + log(r + 0.04) * 2.3 + spread
    let p = place(r * S * 0.50, a)
    let h = min(1, r * 1.3 + (rng.next() - 0.5) * 0.25)
    let c = h < 0.5 ? (warm.0 + (pink.0 - warm.0) * h * 2, warm.1 + (pink.1 - warm.1) * h * 2, warm.2 + (pink.2 - warm.2) * h * 2)
                    : (pink.0 + (blue.0 - pink.0) * (h - 0.5) * 2, pink.1 + (blue.1 - pink.1) * (h - 0.5) * 2, pink.2 + (blue.2 - pink.2) * (h - 0.5) * 2)
    let sz = 0.9 + 3.2 * pow(rng.next(), 5)
    dot(p, sz, col(c.0, c.1, c.2, 0.45 + 0.5 * rng.next()))
}

// The orb
let R = S * 0.205
radial(C, R * 1.9, [(0, col(0.85, 0.55, 1.0, 0.55)), (0.5, col(0.60, 0.35, 1.0, 0.25)), (1, col(0, 0, 0, 0))])
ctx.setBlendMode(.normal)
// Ring of dots around the orb
for k in 0..<18 {
    let a = Double(k) / 18 * 2 * .pi
    let w = 0.5 + 0.5 * sin(Double(k) * 0.9)
    let p = CGPoint(x: C.x + cos(a) * R * 1.32, y: C.y + sin(a) * R * 1.32)
    dot(p, S * (0.006 + 0.006 * w), col(0.80, 0.70, 1.0, 0.45 + 0.5 * w))
}
// Glass body
let orb = CGRect(x: C.x - R, y: C.y - R, width: 2 * R, height: 2 * R)
ctx.saveGState()
ctx.addEllipse(in: orb); ctx.clip()
radial(CGPoint(x: C.x - R * 0.3, y: C.y - R * 0.35), R * 1.5, [(0, col(0.55, 0.45, 0.95, 0.55)), (1, col(0.18, 0.12, 0.42, 0.85))])
// Liquid (two wave layers)
let level = C.y + R * 0.02
for layer in 0..<2 {
    let path = CGMutablePath()
    path.move(to: CGPoint(x: C.x - R, y: C.y + R))
    var x = -1.0
    while x <= 1.0001 {
        let y = level + sin(x * 3.4 + (layer == 0 ? 0.6 : 2.4)) * R * (layer == 0 ? 0.09 : 0.06) + Double(layer) * R * 0.07 - x * R * 0.08
        path.addLine(to: CGPoint(x: C.x + x * R, y: y))
        x += 0.02
    }
    path.addLine(to: CGPoint(x: C.x + R, y: C.y + R)); path.closeSubpath()
    ctx.saveGState()
    ctx.addPath(path); ctx.clip()
    let g = CGGradient(colorsSpace: cs, colors: (layer == 0
        ? [col(1.0, 0.50, 0.82, 0.85), col(0.62, 0.36, 1.0, 0.85)]
        : [col(0.70, 0.42, 1.0), col(0.36, 0.30, 0.95)]) as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(g, start: CGPoint(x: C.x, y: level - R * 0.1), end: CGPoint(x: C.x, y: C.y + R), options: [])
    ctx.restoreGState()
}
// Glowing surface line
ctx.setBlendMode(.plusLighter)
let surf = CGMutablePath()
var sx = -1.0
while sx <= 1.0001 {
    let y = level + sin(sx * 3.4 + 0.6) * R * 0.09 - sx * R * 0.08
    if sx == -1.0 { surf.move(to: CGPoint(x: C.x + sx * R, y: y)) } else { surf.addLine(to: CGPoint(x: C.x + sx * R, y: y)) }
    sx += 0.02
}
ctx.addPath(surf); ctx.setStrokeColor(col(1, 0.75, 0.95, 0.9)); ctx.setLineWidth(R * 0.035); ctx.strokePath()
radial(CGPoint(x: C.x, y: C.y + R * 0.55), R * 0.9, [(0, col(1.0, 0.55, 0.9, 0.35)), (1, col(0, 0, 0, 0))])
ctx.setBlendMode(.normal)
// Bubbles
for (bx, by, br) in [(-0.35, 0.55, 0.05), (0.2, 0.35, 0.035), (0.42, 0.62, 0.045), (-0.08, 0.75, 0.03), (0.05, 0.2, 0.025)] {
    dot(CGPoint(x: C.x + bx * R, y: C.y + by * R), br * R, col(1, 1, 1, 0.55))
}
ctx.restoreGState()
// Rim + shine
ctx.setStrokeColor(col(1, 1, 1, 0.75)); ctx.setLineWidth(S * 0.007); ctx.strokeEllipse(in: orb)
ctx.setLineCap(.round)
ctx.setStrokeColor(col(1, 1, 1, 0.9)); ctx.setLineWidth(R * 0.11)
ctx.addArc(center: C, radius: R * 0.76, startAngle: .pi * 1.12, endAngle: .pi * 1.38, clockwise: false); ctx.strokePath()
dot(CGPoint(x: C.x + cos(.pi * 1.48) * R * 0.76, y: C.y + sin(.pi * 1.48) * R * 0.76), R * 0.055, col(1, 1, 1, 0.9))

// A comet streaking into the galaxy
ctx.setBlendMode(.plusLighter)
for k in 0..<40 {
    let f = Double(k) / 40
    let p = place(S * (0.36 + 0.10 * f), 0.55 + f * 0.75)
    dot(p, S * 0.012 * (1 - f) + 1, col(0.6, 0.88, 1.0, 0.75 * (1 - f)))
}
let head = place(S * 0.36, 0.55)
radial(head, S * 0.035, [(0, col(1, 1, 1, 1)), (0.35, col(0.6, 0.88, 1, 0.8)), (1, col(0, 0, 0, 0))])

let img = ctx.makeImage()!
let rep = NSBitmapImageRep(cgImage: img)
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: out))
print("wrote", out)
