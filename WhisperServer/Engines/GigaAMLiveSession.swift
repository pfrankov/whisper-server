#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif
import Foundation

/// One authenticated, loopback-only connection to the opted-in model worker.
actor GigaAMLiveSession: LiveASRSession {
    private struct Reply: Decodable {
        let ready: Bool?
        let text: String?
        let end: Bool?
        let error: Bool?
    }

    private let connection: GigaAMConnection
    private var transcript = ""
    private var transcriptBytes = 0
    private var snapshot = ""
    private var finished = false

    private init(_ connection: GigaAMConnection) {
        self.connection = connection
    }

    static func make(installation: GigaAMTranscriptionService.Installation) async throws -> GigaAMLiveSession {
        guard let port = installation.livePort else { throw GigaAMTranscriptionService.Failure.workerUnavailable }
        let session = GigaAMLiveSession(try await GigaAMConnection(port: port))
        do {
            try await session.start(token: installation.token)
            return session
        } catch {
            await session.close()
            throw error
        }
    }

    private func start(token: String) async throws {
        let key = SymmetricKey(data: Data(token.utf8))
        var generator = SystemRandomNumberGenerator()
        let clientNonce = Data((0..<32).map { _ in UInt8.random(in: .min ... .max, using: &generator) })
        try await connection.send(clientNonce)

        let challenge = try await connection.receive(64)
        let nonces = clientNonce + challenge.prefix(32)
        let serverMessage = Data("gigaam-live-v1/server\0".utf8) + nonces
        guard HMAC<SHA256>.isValidAuthenticationCode(challenge.suffix(32), authenticating: serverMessage, using: key) else {
            throw GigaAMTranscriptionService.Failure.workerUnavailable
        }

        let clientMessage = Data("gigaam-live-v1/client\0".utf8) + nonces
        try await connection.send(Data(HMAC<SHA256>.authenticationCode(for: clientMessage, using: key)))
        guard try await receiveReply().ready == true else {
            throw GigaAMTranscriptionService.Failure.workerUnavailable
        }
    }

    func push(_ samples: [Float]) async throws -> LiveASRUpdate {
        guard !finished, !samples.isEmpty, samples.count <= 5120 else {
            throw GigaAMTranscriptionService.Failure.invalidAudio
        }
        // Both supported architectures use IEEE 754 little-endian Float samples.
        var request = frameHeader(bytes: samples.count * MemoryLayout<Float>.size)
        samples.withUnsafeBytes { request.append(contentsOf: $0) }
        try await connection.send(request)
        return try await update(ending: false)
    }

    func finish() async throws -> LiveASRUpdate {
        guard !finished else { return .snapshot(snapshot) }
        finished = true
        try await connection.send(frameHeader(bytes: 0))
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

    private func receiveReply() async throws -> Reply {
        let length = Int((try await connection.receive(4)).withUnsafeBytes {
            $0.loadUnaligned(as: UInt32.self).littleEndian
        })
        guard (1...65536).contains(length) else {
            throw GigaAMTranscriptionService.Failure.invalidWorkerOutput
        }
        let data = try await connection.receive(length)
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
