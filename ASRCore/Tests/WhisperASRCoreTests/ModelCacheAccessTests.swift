import Foundation
import XCTest
@testable import WhisperASRCore

final class ModelCacheAccessTests: XCTestCase {
    private actor Signal {
        private var fired = false
        private var listeners: [CheckedContinuation<Void, Never>] = []

        func wait() async {
            if fired { return }
            await withCheckedContinuation { listeners.append($0) }
        }

        func fire() {
            fired = true
            for listener in listeners { listener.resume() }
            listeners.removeAll()
        }

        func isSet() -> Bool { fired }
    }

    func testSameCacheWaitsButDifferentCacheCanLoad() async throws {
        let gate = ModelCacheAccess()
        let root = URL(fileURLWithPath: "/models")
        let first = root.appendingPathComponent("first")
        let entered = Signal()
        let release = Signal()
        let later = Signal()

        let owner = Task {
            try await gate.withAccess(to: first) {
                await entered.fire()
                await release.wait()
            }
        }
        await entered.wait()
        let waiter = Task {
            try await gate.withAccess(to: first) { await later.fire() }
        }
        defer {
            owner.cancel()
            waiter.cancel()
        }
        let otherLoaded = try await gate.withAccess(to: root.appendingPathComponent("second")) { true }
        XCTAssertTrue(otherLoaded)
        let ranDuringOwner = await later.isSet()
        XCTAssertFalse(ranDuringOwner)
        await release.fire()
        try await owner.value
        try await waiter.value
        let ranAfterRelease = await later.isSet()
        XCTAssertTrue(ranAfterRelease)
    }

    func testCancelledWaiterDoesNotStartAndFailureReleasesCache() async throws {
        enum LoaderError: Error { case expected }
        let gate = ModelCacheAccess()
        let directory = URL(fileURLWithPath: "/models/shared")
        let entered = Signal()
        let release = Signal()
        let attempted = Signal()

        let owner = Task {
            try await gate.withAccess(to: directory) {
                await entered.fire()
                await release.wait()
                throw LoaderError.expected
            }
        }
        await entered.wait()
        let waiter = Task {
            await attempted.fire()
            try await gate.withAccess(to: directory) {
                XCTFail("Cancelled waiter must not start loading")
            }
        }
        await attempted.wait()
        waiter.cancel()
        do {
            try await waiter.value
            XCTFail("Expected cancellation while the cache is occupied")
        } catch is CancellationError {}
        await release.fire()
        do {
            try await owner.value
            XCTFail("Expected loader failure")
        } catch LoaderError.expected {}
        let subsequentLoad = try await gate.withAccess(to: directory) { true }
        XCTAssertTrue(subsequentLoad)
    }
}
