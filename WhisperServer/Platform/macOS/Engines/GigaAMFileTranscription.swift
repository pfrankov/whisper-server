import AVFoundation
import CryptoKit
import Darwin
import Foundation

extension GigaAMTranscriptionService {
    static var workerDirectory: URL? {
        guard let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        else { return nil }
        return support
            .appendingPathComponent(Bundle.main.bundleIdentifier ?? "pfrankov.WhisperServer", isDirectory: true)
            .appendingPathComponent("Models/GigaAM", isDirectory: true)
    }

    private struct Reply: Decodable {
        let text: String?
        let end: Bool?
        let error: Bool?
    }

    private final class LocalOnly: NSObject, URLSessionTaskDelegate {
        func urlSession(
            _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
        ) {
            completionHandler(nil)
        }
    }

    static func transcribe(
        _ audio: URL,
        installation: Installation,
        onDelta: (String) async throws -> Void = { _ in }
    ) async throws -> String {
        let pcm = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data, Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try decode(audio) })
            }
        }
        try Task.checkCancellation()

        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 600
        config.connectionProxyDictionary = [:]
        let session = URLSession(configuration: config, delegate: LocalOnly(), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        var components = URLComponents()
        components.scheme = "http"
        components.host = "127.0.0.1"
        components.port = Int(installation.port)
        let key = SymmetricKey(data: Data(installation.token.utf8))
        let nonce = SymmetricKey(size: .bits256).withUnsafeBytes { hex($0) }

        let stream: URLSession.AsyncBytes
        let response: URLResponse
        do {
            guard Installation.find() == installation else { throw Failure.workerUnavailable }
            components.path = "/proof"
            guard let proofURL = components.url else { throw Failure.workerUnavailable }
            try await verifyWorker(at: proofURL, session: session, key: key, nonce: nonce)

            components.path = "/transcribe"
            guard let url = components.url else { throw Failure.workerUnavailable }
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            let mac = HMAC<SHA256>.authenticationCode(for: Data(("transcribe:" + nonce).utf8), using: key)
            request.setValue("GigaAM " + hex(mac), forHTTPHeaderField: "Authorization")
            request.setValue(nonce, forHTTPHeaderField: "X-GigaAM-Nonce")
            request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
            request.httpBody = pcm
            try Task.checkCancellation()
            guard Installation.find() == installation else { throw Failure.workerUnavailable }
            (stream, response) = try await session.bytes(for: request)
        } catch {
            try Task.checkCancellation()
            throw Failure.workerUnavailable
        }
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw Failure.workerUnavailable
        }
        let decoder = JSONDecoder()
        var pending = Data()
        var transcript = ""
        var byteCount = 0
        for try await byte in stream {
            byteCount += 1
            guard byteCount <= 1_048_576, pending.count <= 65_536 else { throw Failure.invalidWorkerOutput }
            if byte == 10 {
                let record = try decoder.decode(Reply.self, from: pending)
                pending.removeAll(keepingCapacity: true)
                if record.error == true { throw Failure.invalidWorkerOutput }
                if record.end == true { return transcript.trimmingCharacters(in: .whitespacesAndNewlines) }
                guard let delta = record.text else { throw Failure.invalidWorkerOutput }
                transcript += delta
                try await onDelta(delta)
            } else {
                pending.append(byte)
            }
        }
        throw Failure.invalidWorkerOutput
    }

    private static func hex<S: Sequence>(_ bytes: S) -> String where S.Element == UInt8 {
        bytes.map { String(format: "%02x", $0) }.joined()
    }

    private static func verifyWorker(
        at url: URL, session: URLSession, key: SymmetricKey, nonce: String
    ) async throws {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 3)
        request.setValue(nonce, forHTTPHeaderField: "X-GigaAM-Nonce")
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse,
              http.statusCode == 200, http.expectedContentLength == 32 else {
            throw Failure.workerUnavailable
        }
        var proof = Data()
        for try await byte in bytes {
            guard proof.count < 32 else { throw Failure.workerUnavailable }
            proof.append(byte)
        }
        guard proof.count == 32,
              HMAC<SHA256>.isValidAuthenticationCode(proof, authenticating: Data(("proof:" + nonce).utf8), using: key)
        else { throw Failure.workerUnavailable }
    }

    private static func decode(_ audio: URL) throws -> Data {
        guard let file = try? AVAudioFile(forReading: audio),
              file.length > 0, (1...384_000).contains(file.processingFormat.sampleRate),
              (1...32).contains(file.processingFormat.channelCount),
              Double(file.length) / file.processingFormat.sampleRate <= 600,
              file.length <= Int64(UInt32.max),
              let samples = WhisperAudioConverter.convertToWhisperFormat(from: audio), !samples.isEmpty
        else { throw Failure.invalidAudio }
        return samples.withUnsafeBytes { Data($0) }
    }
}
