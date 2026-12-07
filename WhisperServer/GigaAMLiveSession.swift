import CryptoKit
import Foundation
import Network

/// One authenticated, loopback-only connection to the opted-in model worker.
actor GigaAMLiveSession: LiveASRSession {
    private struct Reply: Decodable {
        let ready: Bool?
        let text: String?
        let end: Bool?
        let error: Bool?
    }

    private let connection: NWConnection
    private var transcript = ""
    private var transcriptBytes = 0
    private var snapshot = ""
    private var finished = false

    private init(port: NWEndpoint.Port) {
        connection = NWConnection(host: "127.0.0.1", port: port, using: .tcp)
    }

    static func make(installation: GigaAMTranscriptionService.Installation) async throws -> any LiveASRSession {
        guard let rawPort = installation.livePort, let port = NWEndpoint.Port(rawValue: rawPort) else {
            throw GigaAMTranscriptionService.Failure.workerUnavailable
        }
        let session = GigaAMLiveSession(port: port)
        do {
            try await session.start(token: installation.token)
            return session
        } catch {
            await session.close()
            throw error
        }
    }

    private func start(token: String) async throws {
        connection.start(queue: .global(qos: .userInitiated))
        let key = SymmetricKey(data: Data(token.utf8))
        var generator = SystemRandomNumberGenerator()
        let clientNonce = Data((0..<32).map { _ in UInt8.random(in: .min ... .max, using: &generator) })
        try await send(clientNonce)

        let challenge = try await receive(64)
        let nonces = clientNonce + challenge.prefix(32)
        let serverMessage = Data("gigaam-live-v1/server\0".utf8) + nonces
        guard HMAC<SHA256>.isValidAuthenticationCode(challenge.suffix(32), authenticating: serverMessage, using: key) else {
            throw GigaAMTranscriptionService.Failure.workerUnavailable
        }

        let clientMessage = Data("gigaam-live-v1/client\0".utf8) + nonces
        try await send(Data(HMAC<SHA256>.authenticationCode(for: clientMessage, using: key)))
        guard try await receiveReply().ready == true else {
            throw GigaAMTranscriptionService.Failure.workerUnavailable
        }
    }

    func push(_ samples: [Float]) async throws -> LiveASRUpdate {
        guard !finished, !samples.isEmpty, samples.count <= 5120 else {
            throw GigaAMTranscriptionService.Failure.invalidAudio
        }
        // The app targets arm64, whose Float buffer is already IEEE 754 little-endian.
        var request = frameHeader(bytes: samples.count * MemoryLayout<Float>.size)
        samples.withUnsafeBytes { request.append(contentsOf: $0) }
        try await send(request)
        return try await update(ending: false)
    }

    func finish() async throws -> LiveASRUpdate {
        guard !finished else { return .snapshot(snapshot) }
        finished = true
        try await send(frameHeader(bytes: 0))
        return try await update(ending: true)
    }

    func close() async {
        finished = true
        connection.cancel()
    }

    private func frameHeader(bytes: Int) -> Data {
        var length = UInt32(bytes).littleEndian
        return withUnsafeBytes(of: &length) { Data($0) }
    }

    private func send(_ bytes: Data) async throws {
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

    private func receive(_ count: Int) async throws -> Data {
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

    private func receiveReply() async throws -> Reply {
        let length = Int((try await receive(4)).withUnsafeBytes {
            $0.loadUnaligned(as: UInt32.self).littleEndian
        })
        guard (1...65536).contains(length) else {
            throw GigaAMTranscriptionService.Failure.invalidWorkerOutput
        }
        let data = try await receive(length)
        return try JSONDecoder().decode(Reply.self, from: data)
    }

    private func update(ending: Bool) async throws -> LiveASRUpdate {
        let reply = try await receiveReply()
        guard reply.error != true, (reply.end == true) == ending, let text = reply.text,
              text.utf8.count <= 1_048_576 - transcriptBytes else {
            throw GigaAMTranscriptionService.Failure.invalidWorkerOutput
        }
        if !text.isEmpty {
            transcript += text
            transcriptBytes += text.utf8.count
            snapshot = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return .snapshot(snapshot)
    }
}
