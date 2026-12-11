import XCTest
@testable import WhisperASRCore

final class FileTranscriptionSlotTests: XCTestCase {
    func testBusySlotRejectsInsteadOfQueuingAndIsReleasedOnDiscard() {
        let slot = FileTranscriptionSlot()
        var pending: FileTranscriptionSlot.Lease? = slot.acquire()
        var cleaned = false
        XCTAssertNotNil(pending)
        pending?.addCleanup { cleaned = true }
        XCTAssertNil(slot.acquire())
        pending = nil
        XCTAssertTrue(cleaned)
        XCTAssertNotNil(slot.acquire())
    }

    func testExplicitStreamCleanupDoesNotReleaseAnotherRequestsSlot() throws {
        let slot = FileTranscriptionSlot()
        let first = try XCTUnwrap(slot.acquire())
        first.release()
        let second = try XCTUnwrap(slot.acquire())
        first.release()
        XCTAssertNil(slot.acquire())
        second.release()
        XCTAssertNotNil(slot.acquire())
    }
}
