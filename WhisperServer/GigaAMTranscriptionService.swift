import AVFoundation
import Foundation

/// Local ONNX RNN-T through an opt-in worker. The app keeps its normal sandbox.
enum GigaAMTranscriptionService {
    static let modelID = "gigaam-v4-rnnt"
    static let displayName = "GigaAM v4 RNN-T"
    static let maximumUploadBytes = 32 * 1024 * 1024

    struct Installation: Decodable {
        let port: UInt16
        let token: String

        static func find() -> Self? {
            guard let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            else { return nil }
            let descriptor = support
                .appendingPathComponent(Bundle.main.bundleIdentifier ?? "pfrankov.WhisperServer", isDirectory: true)
                .appendingPathComponent("Models/GigaAM/worker.json")
            guard let data = try? Data(contentsOf: descriptor), data.count <= 1024,
                  let worker = try? JSONDecoder().decode(Self.self, from: data),
                  worker.port >= 1024, worker.token.utf8.count == 64,
                  worker.token.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
            else { return nil }
            return worker
        }
    }

    enum Failure: Error {
        case invalidAudio
        case workerUnavailable
        case invalidWorkerOutput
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
        components.path = "/transcribe"
        guard let url = components.url else { throw Failure.workerUnavailable }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("Bearer " + installation.token, forHTTPHeaderField: "Authorization")
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.httpBody = pcm

        let stream: URLSession.AsyncBytes
        let response: URLResponse
        do {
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
