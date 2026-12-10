import Foundation

protocol LiveASRSession: Sendable {
    func push(_ samples: [Float]) async throws -> LiveASRUpdate
    func finish() async throws -> LiveASRUpdate
    func close() async
}

enum LiveASRUpdate: Sendable {
    case tinyEvents(String)
    /// Full text so far. The client replaces its displayed hypothesis, not appends to it.
    case snapshot(String)
}
