import XCTest
@testable import WhisperASRCore

final class AudioFileLimitsTests: XCTestCase {
    func testBoundsDecodedFramesBeforeAllocating() {
        let maxFrames: Int64 = 48_000 * 7_200
        XCTAssertEqual(AudioFileLimits.outputFrames(inputFrames: maxFrames, rate: 48_000, channels: 2), 115_200_000)
        XCTAssertNil(AudioFileLimits.outputFrames(inputFrames: maxFrames + 1, rate: 48_000, channels: 2))
        XCTAssertNil(AudioFileLimits.outputFrames(inputFrames: 0, rate: 16_000, channels: 1))
        XCTAssertNil(AudioFileLimits.outputFrames(inputFrames: 16_000, rate: .nan, channels: 1))
        XCTAssertNil(AudioFileLimits.outputFrames(inputFrames: 16_000, rate: 16_000, channels: 0))
        XCTAssertEqual(AudioFileLimits.outputFrames(inputFrames: 1, rate: 48_000, channels: 1), 1)
    }
}
