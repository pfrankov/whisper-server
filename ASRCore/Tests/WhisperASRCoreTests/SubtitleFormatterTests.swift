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
}
