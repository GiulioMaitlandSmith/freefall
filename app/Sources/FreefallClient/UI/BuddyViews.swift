import AppKit
import SwiftUI

/// The Drop: a circle (r 9, centre 16,16 in a 28 pt box) with a tangent point
/// at (3, 3), which is the hotspot.
public struct DropShape: Shape {
    public init() {}
    public func path(in rect: CGRect) -> Path {
        let k = rect.width / 28
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * k, y: rect.minY + y * k) }
        var path = Path()
        path.move(to: p(3, 3))
        path.addLine(to: p(18.43, 7.34))
        let c = p(16, 16)
        let a0 = atan2(7.34 - 16, 18.43 - 16)
        let a1 = atan2(18.43 - 16, 7.34 - 16)
        path.addArc(center: c, radius: 9 * k, startAngle: .radians(a0), endAngle: .radians(a1), clockwise: false)
        path.closeSubpath()
        return path
    }
}

/// Inner glyph: pause bars, check or "!".
struct BuddyGlyph: View {
    let state: BuddyState
    var body: some View {
        Group {
            switch state {
            case .paused, .waiting:
                HStack(spacing: 2.2) {
                    RoundedRectangle(cornerRadius: 0.8).frame(width: 2.2, height: 7)
                    RoundedRectangle(cornerRadius: 0.8).frame(width: 2.2, height: 7)
                }
            case .error:
                Text("!").font(.system(size: 10, weight: .heavy))
            case .done:
                Image(systemName: "checkmark").font(.system(size: 7.5, weight: .heavy))
            default:
                EmptyView()
            }
        }
        .foregroundStyle(.white)
        .position(x: 16, y: 16)
        .transition(.scale.combined(with: .opacity))
    }
}

/// The companion body with its state effects. 28 x 28, tip at (3, 3).
public struct BuddyView: View {
    public let state: BuddyState
    public var micLevel: Double = 0
    public var time: Double = 0
    public var breath: Double = 0
    public var burst: Double? = nil  // seconds since a done burst started

    public init(state: BuddyState, micLevel: Double = 0, time: Double = 0, breath: Double = 0, burst: Double? = nil) {
        self.state = state
        self.micLevel = micLevel
        self.time = time
        self.breath = breath
        self.burst = burst
    }

    var glow: (Color, CGFloat, CGFloat) {
        switch state {
        case .waiting, .paused: return (Theme.Palette.hold.opacity(0.45), 7, 4)
        case .error: return (Theme.Palette.cutaway.opacity(0.4), 6, 4)
        case .working: return (Theme.Palette.canopy.opacity(0.55), 10, 6)
        default: return (Theme.Palette.canopy.opacity(0.40), 6, 4)
        }
    }

    public var body: some View {
        let reduce = Theme.Motion.reduce
        ZStack {
            if state == .listening {
                let lv = micLevel
                Circle().stroke(Theme.Palette.canopy, lineWidth: 1.6)
                    .frame(width: 22, height: 22)
                    .scaleEffect(reduce ? 1.3 : 1 + lv * 0.9)
                    .opacity(reduce ? 0.2 + lv * 0.5 : 0.55)
                    .position(x: 16, y: 16)
                if !reduce {
                    Circle().stroke(Theme.Palette.canopy, lineWidth: 1.2)
                        .frame(width: 22, height: 22)
                        .scaleEffect(1.3 + lv * 1.3)
                        .opacity(0.22)
                        .position(x: 16, y: 16)
                }
            }
            if let b = burst, b < 0.6 {
                Circle().stroke(Theme.Palette.landed, lineWidth: 2)
                    .frame(width: 22, height: 22)
                    .scaleEffect(0.6 + 1.6 * (b / 0.6))
                    .opacity(0.5 * (1 - b / 0.6))
                    .position(x: 16, y: 16)
            }
            // Two stacked fills so state colour crossfades instead of interpolating gradients.
            DropShape().fill(Theme.Gradient.body(for: .idle)).opacity(state.usesCanopy ? 1 : 0)
            DropShape().fill(Theme.Gradient.body(for: state)).opacity(state.usesCanopy ? 0 : 1)
            if state == .thinking {
                ShimmerBand(time: time).frame(width: 28, height: 28).clipped().mask(DropShape())
            }
            Ellipse().fill(.white.opacity(0.35)).frame(width: 9, height: 6)
                .rotationEffect(.degrees(-45)).position(x: 12.5, y: 12.5)
            if Theme.Accessibility.increaseContrast {
                DropShape().stroke(Theme.Palette.ink.opacity(0.6), lineWidth: 2.6)
            }
            DropShape().stroke(.white.opacity(0.95), lineWidth: 1.6)
            BuddyGlyph(state: state)
        }
        .frame(width: 28, height: 28)
        .compositingGroup()
        .shadow(color: glow.0, radius: glow.1, y: glow.2)
        .scaleEffect(1 + 0.035 * breath, anchor: UnitPoint(x: 16 / 28, y: 16 / 28))
        .offset(y: -1.5 * breath)
        .animation(.easeInOut(duration: Theme.Duration.fast), value: state)
        .accessibilityHidden(true)
    }
}

extension BuddyState {
    var usesCanopy: Bool { !(self == .waiting || self == .paused || self == .error) }
}

/// The look of the user's own pointer: the system cursor's silhouette and
/// hotspot (top-left origin, points). Equal when size, hotspot and pixels
/// match, so the model republishes only when the cursor really changed.
public struct PointerShape: Equatable {
    public let size: CGSize
    public let hotSpot: CGPoint
    let fingerprint: Int
    /// Opaque where the cursor is, 2 px per point. Alpha below ~40% (its soft
    /// shadow) drops out; a short ramp above keeps the edge anti-aliased.
    let mask: CGImage
    /// Middle of the cursor's opaque part, as a fraction of the image: the
    /// running light turns round this.
    let body: UnitPoint

    public static func == (a: Self, b: Self) -> Bool {
        a.size == b.size && a.hotSpot == b.hotSpot && a.fingerprint == b.fingerprint
    }

    /// Centre of the image relative to the hotspot.
    public var hotSpotToCenter: CGSize { CGSize(width: size.width / 2 - hotSpot.x, height: size.height / 2 - hotSpot.y) }

    /// Fallback until the system names the cursor: macOS's standard arrow
    /// with its white rim, drawn with a 2 pt margin like the system's own
    /// cursor images (an edge-touching image outlines badly), tip at (2, 2).
    public static let arrow: PointerShape = {
        let image = NSImage(size: NSSize(width: 18, height: 25), flipped: true) { _ in
            let p = NSBezierPath()
            p.move(to: NSPoint(x: 2, y: 2))
            for (x, y) in [(0, 17.5), (4.2, 13.6), (7, 20.5), (10.3, 19), (7.6, 12.6), (13.2, 12.6)] { p.line(to: NSPoint(x: x + 2, y: y + 2)) }
            p.close()
            NSColor.black.setFill()
            p.fill()
            return true
        }
        return PointerShape(image: image, hotSpot: CGPoint(x: 2, y: 2))!
    }()

    init(size: CGSize, hotSpot: CGPoint, fingerprint: Int, mask: CGImage, body: UnitPoint) {
        self.size = size
        self.hotSpot = hotSpot
        self.fingerprint = fingerprint
        self.mask = mask
        self.body = body
    }

    /// The cursor image rendered at 2 px per point; `scale` enlarges it (the
    /// accessibility cursor size). Hashes the rendered bytes, not
    /// tiffRepresentation: that costs ~5 ms a call, this well under 1 ms.
    public init?(image: NSImage, hotSpot: CGPoint, scale: CGFloat = 1) {
        let w = Int((image.size.width * 2).rounded()), h = Int((image.size.height * 2).rounded())
        guard w > 0, h > 0, w * h < 1 << 20,
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: false)
        image.draw(in: NSRect(x: 0, y: 0, width: w, height: h))
        NSGraphicsContext.restoreGraphicsState()
        guard let data = ctx.data else { return nil }
        let px = UnsafeMutableRawBufferPointer(start: data, count: w * h * 4)
        var hasher = Hasher()
        hasher.combine(bytes: UnsafeRawBufferPointer(px))
        var lo = CGPoint(x: w, y: h), hi = CGPoint.zero  // opaque bounds, rows top down
        for i in stride(from: 0, to: px.count, by: 4) {
            let v = UInt8(min(255, max(0, (Int(px[i + 3]) - 100) * 4)))
            px[i] = v; px[i + 1] = v; px[i + 2] = v; px[i + 3] = v
            if v > 0 {
                let x = CGFloat(i / 4 % w), y = CGFloat(i / 4 / w)
                lo = CGPoint(x: min(lo.x, x), y: min(lo.y, y)); hi = CGPoint(x: max(hi.x, x), y: max(hi.y, y))
            }
        }
        let body = lo.x <= hi.x ? UnitPoint(x: (lo.x + hi.x + 1) / 2 / CGFloat(w), y: (lo.y + hi.y + 1) / 2 / CGFloat(h)) : .center
        guard let cg = ctx.makeImage() else { return nil }
        let s = max(1, scale)
        self.init(size: CGSize(width: image.size.width * s, height: image.size.height * s),
                  hotSpot: CGPoint(x: hotSpot.x * s, y: hotSpot.y * s), fingerprint: hasher.finalize(), mask: cg, body: body)
    }

    /// The cursor on screen now, or nil when the system will not say.
    public static func current() -> PointerShape? {
        guard let c = NSCursor.currentSystem else { return nil }
        // shortcut: assumes NSCursor's image ignores the Accessibility cursor size (unverified: size was 1 here); check once with the slider up.
        let size = UserDefaults(suiteName: "com.apple.universalaccess")?.double(forKey: "mouseDriverCursorSize") ?? 1
        return PointerShape(image: c.image, hotSpot: c.hotSpot, scale: size > 1 ? size : 1)
    }
}

private let outlinePad: CGFloat = 8  // room for the widest outline: 5 pt, +1 with Increase Contrast
private let runPeriod = 1.1  // seconds per turn of the running light
private let doneFlash = 0.7  // the model clears burstStart after 0.7 s

/// The companion resting on the user's pointer: a thin outline traced round
/// their own cursor. The real cursor is drawn above the overlay, so only a
/// rim `width` wide shows. Brand colour at rest, red and moving with the voice
/// while listening, a light running round it while busy, a green flash when
/// done. Place it with its centre at the pointer + `shape.hotSpotToCenter`.
public struct CursorOutline: View {
    public let state: BuddyState
    public var shape: PointerShape = .arrow
    public var micLevel: Double = 0
    public var time: Double = 0
    public var burst: Double? = nil  // seconds since a done burst started

    public init(state: BuddyState, shape: PointerShape = .arrow, micLevel: Double = 0, time: Double = 0, burst: Double? = nil) {
        self.state = state
        self.shape = shape
        self.micLevel = micLevel
        self.time = time
        self.burst = burst
    }

    /// Colour, rim width (points) and whether the running light shows.
    static func style(state: BuddyState, micLevel: Double, burstAge: Double?, reduceMotion: Bool = false,
                      increaseContrast: Bool = false) -> (color: Color, width: CGFloat, running: Bool)
    {
        let extra: CGFloat = increaseContrast ? 1 : 0
        if let b = burstAge, b < doneFlash {
            return (Theme.Palette.landed, (reduceMotion ? 4 : 5 - 3 * CGFloat(b / doneFlash)) + extra, false)
        }
        switch state {
        case .listening:
            return (Theme.Palette.listen, (reduceMotion ? 3 : 2 + 3 * CGFloat(min(1, max(0, micLevel)))) + extra, false)
        case .thinking, .working: return (Theme.Palette.pointer, 2 + extra, true)
        case .waiting, .paused: return (Theme.Palette.hold, 2 + extra, false)
        case .error: return (Theme.Palette.cutaway, 2 + extra, false)
        case .idle, .done: return (Theme.Palette.pointer, 2 + extra, false)
        }
    }

    /// The cursor silhouette grown by `w` in every direction: copies on a
    /// circle, about one per 1.25 pt of its rim so the edge stays smooth.
    func dilated(_ w: CGFloat) -> some View {
        let n = max(12, Int((w * 5).rounded()))
        return ZStack {
            ForEach(0..<n, id: \.self) { i in
                let a = Double(i) / Double(n) * 2 * .pi
                silhouette.offset(x: w * cos(a), y: w * sin(a))
            }
            silhouette
        }
        .frame(width: shape.size.width + 2 * outlinePad, height: shape.size.height + 2 * outlinePad)
    }

    var silhouette: some View {
        Image(decorative: shape.mask, scale: 2).resizable().frame(width: shape.size.width, height: shape.size.height)
    }

    public var body: some View {
        let reduce = Theme.Motion.reduce
        let s = Self.style(state: state, micLevel: micLevel, burstAge: burst, reduceMotion: reduce,
                           increaseContrast: Theme.Accessibility.increaseContrast)
        let rim = dilated(s.width)
        let box = CGSize(width: shape.size.width + 2 * outlinePad, height: shape.size.height + 2 * outlinePad)
        let center = UnitPoint(x: (outlinePad + shape.body.x * shape.size.width) / box.width,
                               y: (outlinePad + shape.body.y * shape.size.height) / box.height)
        ZStack {
            if s.running && !reduce {
                s.color.opacity(0.35).mask(rim)
                // A ~60 degree comet: fades in, full colour, a white-hot head.
                AngularGradient(stops: [.init(color: .clear, location: 0), .init(color: .clear, location: 0.82),
                                        .init(color: s.color, location: 0.9), .init(color: s.color, location: 0.97),
                                        .init(color: .white.opacity(0.9), location: 1)],
                                center: center, angle: .degrees(360 * time / runPeriod))
                    .mask(rim)
            } else if s.running {  // Reduce Motion: no travelling light, a slow pulse
                s.color.opacity(0.6 + 0.3 * sin(2 * .pi * time / 1.6)).mask(rim)
            } else {
                s.color.mask(rim)
            }
        }
        .frame(width: box.width, height: box.height)
        .drawingGroup()
        .animation(.easeInOut(duration: Theme.Duration.fast), value: state)
        .accessibilityHidden(true)
    }
}

/// A light band sweeping across at 115 degrees every 1.1 s.
struct ShimmerBand: View {
    let time: Double
    var body: some View {
        let phase: Double = time.truncatingRemainder(dividingBy: 1.1) / 1.1
        let colors: [Color] = [Color.clear, Color.white.opacity(0.8), Theme.Palette.sky.opacity(0.5), Color.clear]
        let x: CGFloat = -24 + 48 * CGFloat(phase)
        return LinearGradient(colors: colors, startPoint: .leading, endPoint: .trailing)
            .frame(width: 14, height: 48)
            .rotationEffect(.degrees(25))
            .offset(x: x)
            .frame(width: 28, height: 28)
    }
}

/// Capsule under the buddy: state dot, word, stop button.
public struct LabelPill: View {
    public let state: BuddyState
    public let text: String
    public var time: Double = 0
    public var onStop: () -> Void

    public init(state: BuddyState, text: String, time: Double = 0, onStop: @escaping () -> Void) {
        self.state = state
        self.text = text
        self.time = time
        self.onStop = onStop
    }

    public var body: some View {
        HStack(spacing: 7) {
            Circle().fill(state.dot).frame(width: 6, height: 6)
                .opacity(state == .listening ? 0.55 + 0.45 * cos(2 * .pi * time / 1.2) : 1)
            labelText
            Button(action: onStop) {
                ZStack {
                    Circle().fill(Theme.Palette.ink.opacity(0.10))
                    RoundedRectangle(cornerRadius: 1.5).fill(Theme.Palette.ink).frame(width: 7, height: 7)
                }
                .frame(width: 18, height: 18)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Stop task")
        }
        .padding(.leading, 10)
        .padding(.trailing, 4)
        .frame(height: 26)
        .floatingSurface(Capsule(), material: .ultraThinMaterial)
        .fixedSize()
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Freefall, \(text)")
    }

    @ViewBuilder var labelText: some View {
        let t = Text(text).font(Theme.Typography.label).foregroundStyle(Theme.Palette.ink)
        if state == .thinking && !Theme.Motion.reduce {
            let phase = time.truncatingRemainder(dividingBy: 1.1) / 1.1
            t.overlay(
                LinearGradient(stops: [.init(color: .clear, location: max(0, phase - 0.25)),
                                       .init(color: Theme.Palette.sky, location: phase),
                                       .init(color: .clear, location: min(1, phase + 0.25))],
                               startPoint: .leading, endPoint: .trailing)
                    .mask(t)
            )
        } else {
            t.contentTransition(.interpolate)
        }
    }
}

/// Countdown ring + summary + Cancel / Now. Replaces the label pill.
public struct ConfirmPill: View {
    public let summary: String
    public let remaining: Double
    public let total: Double
    public var hovering = false
    public var onApprove: (BuddyModel.ConfirmSource) -> Void
    public var onCancel: () -> Void

    public init(summary: String, remaining: Double, total: Double, hovering: Bool = false,
                onApprove: @escaping (BuddyModel.ConfirmSource) -> Void, onCancel: @escaping () -> Void)
    {
        self.summary = summary
        self.remaining = remaining
        self.total = total
        self.hovering = hovering
        self.onApprove = onApprove
        self.onCancel = onCancel
    }

    public var body: some View {
        let secs = Int(remaining.rounded(.up))
        HStack(spacing: 8) {
            ZStack {
                Circle().stroke(hovering ? Theme.Palette.hold.opacity(0.2) : Theme.Palette.ink.opacity(0.12), lineWidth: 2.2)
                Circle().trim(from: 0, to: total > 0 ? remaining / total : 0)
                    .stroke(Theme.Palette.hold, style: StrokeStyle(lineWidth: 2.2, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                Text("\(secs)").font(Theme.Typography.monoStrong).foregroundStyle(Theme.Palette.ink)
            }
            .frame(width: 22, height: 22)
            Text(summary).font(Theme.Typography.label).foregroundStyle(Theme.Palette.ink).lineLimit(1)
            Text("in \(secs) s").font(Theme.Typography.callout.monospacedDigit()).foregroundStyle(Theme.Palette.ink2)
            Rectangle().fill(Theme.Palette.hairlineStrong).frame(width: 0.5, height: 18)
            Button("Cancel", action: onCancel)
                .buttonStyle(PillTextButton(color: Theme.Palette.ink, filled: true))
                .keyboardShortcut(.cancelAction)
            // No Return shortcut: a Return still on its way from the agent's
            // own typed line must never approve. Esc still cancels.
            Button("Now") { onApprove(Self.buttonSource()) }
                .buttonStyle(PillTextButton(color: Theme.Palette.canopy, filled: false))
        }
        .padding(.leading, 6)
        .padding(.trailing, 6)
        .frame(height: 34)
        .floatingSurface(Capsule(), material: .ultraThinMaterial)
        .fixedSize()
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Freefall wants to \(summary.lowercased()) in \(secs) seconds")
        .accessibilityAction(named: "Cancel", onCancel)
        .accessibilityAction(named: "Do it now") { onApprove(.accessibility) }
    }

    /// A click, or a key on the focused button (full keyboard access).
    static func buttonSource() -> BuddyModel.ConfirmSource {
        switch (NSApp as NSApplication?)?.currentEvent?.type {
        case .keyDown?, .keyUp?: return .key
        default: return .click
        }
    }
}

struct PillTextButton: ButtonStyle {
    let color: Color
    let filled: Bool
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Theme.Typography.label)
            .foregroundStyle(color)
            .padding(.horizontal, 9)
            .frame(height: 22)
            .background(Capsule().fill(filled ? Theme.Palette.ink.opacity(configuration.isPressed ? 0.14 : 0.07) : .clear))
            .contentShape(Capsule())
    }
}

/// Rounded bubble with a tail toward the buddy.
public struct BubbleShape: Shape {
    public var tailOnLeft: Bool
    public func path(in r: CGRect) -> Path {
        let tail: CGFloat = 8
        let rect = CGRect(x: tailOnLeft ? r.minX + tail : r.minX, y: r.minY, width: r.width - tail, height: r.height)
        var p = Path(roundedRect: rect, cornerRadius: min(Theme.Radius.bubble, rect.height / 2), style: .continuous)
        let cy = r.midY
        if tailOnLeft {
            p.move(to: CGPoint(x: rect.minX + 1, y: cy - 5))
            p.addQuadCurve(to: CGPoint(x: r.minX, y: cy), control: CGPoint(x: rect.minX - 2, y: cy - 1))
            p.addQuadCurve(to: CGPoint(x: rect.minX + 1, y: cy + 5), control: CGPoint(x: rect.minX - 2, y: cy + 1))
        } else {
            p.move(to: CGPoint(x: rect.maxX - 1, y: cy - 5))
            p.addQuadCurve(to: CGPoint(x: r.maxX, y: cy), control: CGPoint(x: rect.maxX + 2, y: cy - 1))
            p.addQuadCurve(to: CGPoint(x: rect.maxX - 1, y: cy + 5), control: CGPoint(x: rect.maxX + 2, y: cy + 1))
        }
        return p
    }
}

public struct SpeechBubble: View {
    public let bubble: BuddyModel.Bubble
    public let time: Double
    public let tailOnLeft: Bool

    public var body: some View {
        let shown = String(bubble.text.prefix(bubble.visible(at: time)))
        HStack(spacing: 1) {
            Text(shown)
                .font(Theme.Typography.bubble)
                .foregroundStyle(bubble.style == .transcript ? Theme.Palette.ink2 : Theme.Palette.ink)
            if bubble.style == .transcript {
                Rectangle().fill(Theme.Palette.canopy).frame(width: 1.5, height: 15)
                    .opacity(time.truncatingRemainder(dividingBy: 1) < 0.5 ? 1 : 0)
            }
        }
        .lineLimit(4)
        .frame(maxWidth: 240 - 24, alignment: .leading)
        .fixedSize(horizontal: false, vertical: true)
        .padding(.vertical, 9)
        .padding(.leading, 12 + (tailOnLeft ? 8 : 0))
        .padding(.trailing, 12 + (tailOnLeft ? 0 : 8))
        .floatingSurface(BubbleShape(tailOnLeft: tailOnLeft), material: .regularMaterial)
        .opacity(bubble.opacity(at: time))
        .offset(y: -4 * (1 - bubble.opacity(at: time)))
        .accessibilityHidden(true)
    }
}
