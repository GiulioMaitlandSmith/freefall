import Foundation

/// "Hey Freefall": finds the wake phrase in a running transcript and the
/// command said after it. Apple's recognizer writes the name several ways
/// ("Freefall", "free fall", "Free-fall"), and "hi" or "OK" may stand for "hey".
public enum WakePhrase {
    static let pattern = try! NSRegularExpression(
        pattern: #"\b(?:hey|hi|ok|okay)[,\s]+free[\s-]?fall\b[\s,.!?:;]*"#, options: [.caseInsensitive])

    /// The words after the last wake phrase ("" when nothing followed yet),
    /// or nil when the phrase was not said.
    public static func command(in transcript: String) -> String? {
        let ns = transcript as NSString
        guard let last = pattern.matches(in: transcript, range: NSRange(location: 0, length: ns.length)).last else {
            return nil
        }
        return ns.substring(from: last.range.upperBound).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
