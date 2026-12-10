import Foundation

/// One audio turn driven sequentially by the connection worker. No transport,
/// engine registry or platform is needed to exercise its recognition lifecycle.
final class RealtimeAudioTurn {
    enum StateError: Error { case noSession }

    private var session: (any LiveASRSession)?
    private var resampler = PCM24kTo16kResampler()
    private var transcript = LiveTranscript()

    var hasSession: Bool { session != nil }

    func append(_ audio: Data, makeSession: @Sendable () async throws -> any LiveASRSession) async throws {
        if session == nil { session = try await makeSession() }
        try Task.checkCancellation()
        try await push(resampler.append(audio))
    }

    func finish() async throws -> String {
        guard let session else { throw StateError.noSession }
        try await push(resampler.finish())
        try Task.checkCancellation()
        try transcript.consume(try await session.finish())
        return transcript.text
    }

    private func push(_ samples: [Float]) async throws {
        guard let session else { return }
        for start in stride(from: 0, to: samples.count, by: 3_200) {
            try Task.checkCancellation()
            let update = try await session.push(Array(samples[start ..< min(start + 3_200, samples.count)]))
            try transcript.consume(update)
        }
    }

    func close() async {
        if let session { await session.close() }
        session = nil
    }
}
