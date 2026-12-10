import Foundation
import XCTest
@testable import WhisperASRCore

final class OpenAIAudioWireTests: XCTestCase {
    private func decoded(_ frame: String) throws -> [String: Any] {
        XCTAssertTrue(frame.hasPrefix("data: "))
        XCTAssertTrue(frame.hasSuffix("\n\n"))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(frame.dropFirst(6).utf8)) as? [String: Any])
    }

    func testStandardDeltaAndAuthoritativeDone() throws {
        let delta = try decoded(OpenAIAudioWire.Event.delta(" bonjour").frame())
        XCTAssertEqual(delta["type"] as? String, "transcript.text.delta")
        XCTAssertEqual(delta["delta"] as? String, " bonjour")
        XCTAssertNil(delta["text"])

        let done = try decoded(OpenAIAudioWire.Event.done("").frame())
        XCTAssertEqual(done["type"] as? String, "transcript.text.done")
        XCTAssertEqual(done["text"] as? String, "")
    }

    func testTypedErrorDoesNotLookLikeAnEmptySuccessfulTranscript() throws {
        let message = try decoded(OpenAIAudioWire.Event.error(.recognition).frame())
        XCTAssertEqual(message["type"] as? String, "error")
        XCTAssertNil(message["text"])
        let detail = try XCTUnwrap(message["error"] as? [String: Any])
        XCTAssertEqual(detail["code"] as? String, "recognition_failed")
        XCTAssertEqual(detail["message"] as? String, "Transcription failed")
        XCTAssertTrue(detail["param"] is NSNull)
    }

    func testDiarizedSegmentsHaveStableIDsAndSpeakerLabels() throws {
        let diarized = OpenAIAudioWire.diarized(
            text: "Bonjour. Salut. Oui.", duration: 3, segments: [
                .init(speakerID: "9", start: 0, end: 1, text: "Bonjour."),
                .init(speakerID: "2", start: 1, end: 2, text: "Salut."),
                .init(speakerID: "9", start: 2, end: 3, text: "Oui.")
            ]
        )
        XCTAssertEqual(diarized.segments.map(\.speaker), ["A", "B", "A"])
        XCTAssertEqual(diarized.segments.map(\.id), ["seg_0", "seg_1", "seg_2"])
        let item = try decoded(OpenAIAudioWire.Event.segment(diarized.segments[0]).frame())
        XCTAssertEqual(item["type"] as? String, "transcript.text.segment")
        XCTAssertEqual(item["id"] as? String, "seg_0")
    }
}
