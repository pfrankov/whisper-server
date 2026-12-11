import XCTest
@testable import WhisperASRCore

final class LiveSessionLimitTests: XCTestCase {
    func testNativeAndRealtimeShareOneHeavySlotAndFourConnections() {
        let limit = LiveSessionLimit()
        XCTAssertTrue(limit.enter(heavy: true))
        for _ in 0 ..< 3 { XCTAssertTrue(limit.enter(heavy: false)) }
        XCTAssertFalse(limit.enter(heavy: false))
        XCTAssertFalse(limit.promote())
        limit.leave(heavy: true)
        XCTAssertTrue(limit.promote())
        XCTAssertFalse(limit.enter(heavy: true))
        XCTAssertTrue(limit.enter(heavy: false))
        limit.leave(heavy: false)
        XCTAssertFalse(limit.promote())
        limit.leave(heavy: true)
        XCTAssertTrue(limit.promote())
        limit.leave(heavy: true)
        limit.leave(heavy: false)
    }
}
