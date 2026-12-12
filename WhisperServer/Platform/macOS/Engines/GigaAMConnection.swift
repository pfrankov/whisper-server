import Foundation
import Network

final class GigaAMConnection: Sendable {
    private let connection: NWConnection

    init(port: UInt16) async throws {
        guard let endpoint = NWEndpoint.Port(rawValue: port) else {
            throw GigaAMTranscriptionService.Failure.workerUnavailable
        }
        connection = NWConnection(host: "127.0.0.1", port: endpoint, using: .tcp)
        connection.start(queue: .global(qos: .userInitiated))
    }

    func cancel() { connection.cancel() }

    func send(_ bytes: Data) async throws {
        let connection = self.connection
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (reply: CheckedContinuation<Void, Error>) in
                connection.send(content: bytes, completion: .contentProcessed { error in
                    if let error { reply.resume(throwing: error) } else { reply.resume() }
                })
            }
        } onCancel: {
            connection.cancel()
        }
    }

    func receive(_ count: Int) async throws -> Data {
        let connection = self.connection
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { reply in
                connection.receive(minimumIncompleteLength: count, maximumLength: count) { data, _, _, error in
                    if let error { reply.resume(throwing: error) }
                    else if let data, data.count == count { reply.resume(returning: data) }
                    else { reply.resume(throwing: GigaAMTranscriptionService.Failure.invalidWorkerOutput) }
                }
            }
        } onCancel: {
            connection.cancel()
        }
    }
}
