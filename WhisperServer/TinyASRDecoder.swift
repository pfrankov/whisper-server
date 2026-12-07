import Foundation
import TinyASR

/// Owns the native model; consecutive transcriptions use independent file state.
final class TinyASRDecoder: @unchecked Sendable {
    enum Language: String, Sendable {
        case auto, en, ru, uk

        static func parse(_ raw: String?) -> Self? {
            guard let raw else { return .auto }
            let code = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !code.isEmpty, code != "auto" else { return .auto }
            guard let primary = code.split(separator: "-", maxSplits: 1, omittingEmptySubsequences: false).first,
                  let language = Self(rawValue: String(primary)), language != .auto else { return nil }
            return language
        }
    }

    struct Piece: Equatable, Sendable {
        let text: String
        let start: TimeInterval
        let end: TimeInterval
    }

    enum Failure: LocalizedError {
        case unsupportedABI
        case loading(String)
        case invalidAudio
        case invalidResponse

        var errorDescription: String? {
            switch self {
            case .unsupportedABI: return "Unsupported TinyASR library version"
            case .loading(let message): return "Could not load TinyASR: \(message)"
            case .invalidAudio: return "Could not initialize TinyASR audio"
            case .invalidResponse: return "TinyASR returned invalid segment data"
            }
        }
    }

    private struct Word: Decodable {
        let text: String
        let start: TimeInterval
        let end: TimeInterval
    }

    private let model: OpaquePointer

    init(asr: Data, vad: Data, threads: UInt32) throws {
        guard tinyasr_version() == 7 else { throw Failure.unsupportedABI }
        var error = [CChar](repeating: 0, count: 512)
        let loaded = asr.withUnsafeBytes { recognizer in
            vad.withUnsafeBytes { detector in
                error.withUnsafeMutableBufferPointer { message in
                    tinyasr_load(
                        recognizer.bindMemory(to: UInt8.self).baseAddress, recognizer.count,
                        detector.bindMemory(to: UInt8.self).baseAddress, detector.count,
                        message.baseAddress, message.count
                    )
                }
            }
        }
        guard let loaded else {
            throw Failure.loading(error.withUnsafeBufferPointer { bytes in
                bytes.baseAddress.flatMap(String.init(validatingUTF8:)) ?? "unknown error"
            })
        }
        tinyasr_set_threads(loaded, max(1, threads))
        model = loaded
    }

    deinit { tinyasr_free(model) }

    /// One native session per connection; only the connection's worker calls it.
    final class LiveSession: @unchecked Sendable {
        private let owner: TinyASRDecoder
        private let state: OpaquePointer

        fileprivate init(decoder: TinyASRDecoder, language: Language) throws {
            let session = language == .auto
                ? tinyasr_session_new(decoder.model, nil, nil, nil, 0)
                : language.rawValue.withCString { tinyasr_session_new(decoder.model, $0, nil, nil, 0) }
            guard let session else { throw Failure.invalidAudio }
            owner = decoder
            state = session
        }

        deinit {
            tinyasr_session_free(state)
            withExtendedLifetime(owner) {}
        }

        func push(_ samples: [Float]) throws -> String {
            try samples.withUnsafeBufferPointer {
                try events(tinyasr_session_push(state, $0.baseAddress, $0.count))
            }
        }

        func finish() throws -> String {
            try events(tinyasr_session_finish(state))
        }

        private func events(_ raw: UnsafePointer<CChar>?) throws -> String {
            // The result is borrowed until the next call; copy it on this worker.
            guard let raw, let result = String(validatingUTF8: raw),
                  result.first == "[", result.last == "]" else { throw Failure.invalidResponse }
            return result
        }
    }

    func liveSession(language: Language) throws -> LiveSession {
        try LiveSession(decoder: self, language: language)
    }

    /// Calls `emit` once for each committed piece, never for a revisable hypothesis.
    func decode(
        _ samples: [Float], language: Language, beam: UInt32 = 0, emit: (Piece) async throws -> Void
    ) async throws {
        try Task.checkCancellation()
        guard !samples.isEmpty else { throw Failure.invalidAudio }
        let file = samples.withUnsafeBufferPointer { pcm in
            if language == .auto {
                return tinyasr_file_new(model, pcm.baseAddress, pcm.count, nil, beam)
            }
            return language.rawValue.withCString {
                tinyasr_file_new(model, pcm.baseAddress, pcm.count, $0, beam)
            }
        }
        guard let file else { throw Failure.invalidAudio }
        defer {
            tinyasr_file_free(file)
            withExtendedLifetime(self) {}
        }
        let decoder = JSONDecoder()
        while true {
            try Task.checkCancellation()
            guard let utf8 = tinyasr_file_next(file) else { break }
            try Task.checkCancellation()
            // The borrowed string expires on the next native call.
            let data = Data(bytes: utf8, count: strlen(utf8))
            let words = try decoder.decode([Word].self, from: data)
            guard !words.isEmpty else { continue }
            guard words.allSatisfy({ $0.start.isFinite && $0.end.isFinite && $0.start >= 0 && $0.end >= $0.start }),
                  let first = words.first, let last = words.last else { throw Failure.invalidResponse }
            let text = words.map(\.text).joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            try await emit(Piece(text: text, start: first.start, end: max(first.start, last.end)))
        }
    }
}
