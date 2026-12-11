import Foundation

/// Serializes initialization that can write or recover the same on-disk cache.
/// Inference must run outside this gate: sessions own independent model state.
actor ModelCacheAccess {
    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, any Error>
    }

    private var owners: Set<URL> = []
    private var queues: [URL: [Waiter]] = [:]

    func withAccess<Result: Sendable>(
        to directory: URL, perform: @Sendable () async throws -> Result
    ) async throws -> Result {
        try Task.checkCancellation()
        if !owners.insert(directory).inserted {
            let id = UUID()
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                    queues[directory, default: []].append(Waiter(id: id, continuation: continuation))
                }
            } onCancel: {
                Task { await self.cancel(id, in: directory) }
            }
        }
        defer { release(directory) }
        try Task.checkCancellation()
        return try await perform()
    }

    private func cancel(_ id: UUID, in directory: URL) {
        guard let index = queues[directory]?.firstIndex(where: { $0.id == id }),
              let waiter = queues[directory]?.remove(at: index) else { return }
        if queues[directory]?.isEmpty == true { queues[directory] = nil }
        waiter.continuation.resume(throwing: CancellationError())
    }

    private func release(_ directory: URL) {
        if let waiter = queues[directory]?.removeFirst() {
            if queues[directory]?.isEmpty == true { queues[directory] = nil }
            waiter.continuation.resume()
        } else {
            owners.remove(directory)
        }
    }
}
