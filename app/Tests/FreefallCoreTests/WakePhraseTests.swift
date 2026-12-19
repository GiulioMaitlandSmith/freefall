import FreefallCore
import XCTest

final class WakePhraseTests: XCTestCase {
    func testFindsTheCommandAfterThePhrase() {
        XCTAssertEqual(WakePhrase.command(in: "Hey Freefall open Safari"), "open Safari")
        XCTAssertEqual(WakePhrase.command(in: "hey, free fall. Mute the volume"), "Mute the volume")
        XCTAssertEqual(WakePhrase.command(in: "OK Free-fall close this tab"), "close this tab")
    }

    func testPhraseAloneIsAnEmptyCommand() {
        XCTAssertEqual(WakePhrase.command(in: "Hey Freefall"), "")
    }

    func testUsesTheLastPhrase() {
        XCTAssertEqual(WakePhrase.command(in: "hey freefall never mind hey freefall open Mail"), "open Mail")
    }

    func testIgnoresSpeechWithoutThePhrase() {
        XCTAssertNil(WakePhrase.command(in: "I watched a freefall video"))
        XCTAssertNil(WakePhrase.command(in: "they freefall"))
        XCTAssertNil(WakePhrase.command(in: ""))
    }
}
