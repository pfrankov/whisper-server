import XCTest
@testable import WhisperASRCore

final class SubtitleFormatterTests: XCTestCase {
    func testStandardSubtitleFormatsKeepTimestampSeparatorsAndUnicode() {
        let segments: [WhisperSubtitleFormatter.TranscriptionSegment] = [
            .init(startTime: 0.125, endTime: 61.5, text: " Привет "),
        ]
        XCTAssertEqual(
            WhisperSubtitleFormatter.formatAsSRT(segments: segments),
            "1\n00:00:00,125 --> 00:01:01,500\nПривет\n\n"
        )
        XCTAssertEqual(
            WhisperSubtitleFormatter.formatAsVTT(segments: segments),
            "WEBVTT\n\n00:00:00.125 --> 00:01:01.500\nПривет\n\n"
        )
    }

    func testWhisperTimesStayInEachWindow() throws {
        typealias Segment = WhisperSubtitleFormatter.TranscriptionSegment
        let first = try XCTUnwrap(Segment.whisper("One", t0: 2300, t1: 2700, start: 0, end: 25.5))
        let second = try XCTUnwrap(Segment.whisper("Two", t0: -4, t1: 125, start: 25.5, end: 30))
        XCTAssertEqual(first.startTime, 23)
        XCTAssertEqual(first.endTime, 25.5)
        XCTAssertEqual(second.startTime, first.endTime)
        XCTAssertEqual(second.endTime, 26.75)
        XCTAssertNil(Segment.whisper("Outside", t0: 460, t1: 500, start: 25.5, end: 30))
        XCTAssertNil(Segment.whisper("Reversed", t0: 120, t1: 90, start: 25.5, end: 30))
    }
}
