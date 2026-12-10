import Foundation

/// A single file transcription/preparation at a time. Never queue uploaded bodies.
final class FileTranscriptionSlot: @unchecked Sendable {
    private let lock = NSLock()
    private var busy = false

    func acquire() -> Lease? {
        lock.withLock {
            guard !busy else { return nil }
            busy = true
            return Lease { [self] in lock.withLock { busy = false } }
        }
    }

    /// The response body retains the lease during SSE. Deinit also runs cleanup
    /// if the HTTP server discards the response without starting its body.
    final class Lease: @unchecked Sendable {
        private let lock = NSLock()
        private var cleanup: (() -> Void)?

        fileprivate init(releaseSlot: @escaping () -> Void) { cleanup = releaseSlot }

        func addCleanup(_ action: @escaping () -> Void) {
            let alreadyReleased = lock.withLock {
                guard let release = cleanup else { return true }
                cleanup = { action(); release() }
                return false
            }
            if alreadyReleased { action() }
        }

        func release() {
            let action = lock.withLock {
                defer { cleanup = nil }
                return cleanup
            }
            action?()
        }

        deinit { release() }
    }
}
