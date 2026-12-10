import Foundation

final class LiveSessionLimit: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    private var heavyInUse = false

    func enter(heavy: Bool) -> Bool {
        lock.withLock {
            guard count < 4, !heavy || !heavyInUse else { return false }
            count += 1
            if heavy { heavyInUse = true }
            return true
        }
    }

    func promote() -> Bool {
        lock.withLock {
            guard !heavyInUse else { return false }
            heavyInUse = true
            return true
        }
    }

    func leave(heavy: Bool) {
        lock.withLock {
            count -= 1
            if heavy { heavyInUse = false }
        }
    }
}
