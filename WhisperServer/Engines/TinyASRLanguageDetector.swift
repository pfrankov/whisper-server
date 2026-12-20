import Foundation
import TinyASR

/// The detector is immutable after startup. It is loaded lazily for automatic file recognition.
final class TinyASRLanguageDetector: @unchecked Sendable {
    static let shared = TinyASRLanguageDetector()
    private let model: OpaquePointer
    private let codes: [String]

    private init?() {
        guard let handle = tinylid_bundled() else { return nil }
        tinylid_set_threads(handle, 4)
        model = handle
        codes = (0..<tinylid_num_languages(handle)).map { i in
            tinylid_language(handle, i).map { String(cString: $0).lowercased() } ?? ""
        }
    }

    deinit { tinylid_free(model) }

    typealias Language = TinyASRDecoder.Language

    private static func matches(_ lang: Language, _ prediction: String) -> Bool {
        let code = lang.rawValue.lowercased()
        return code == prediction || code.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) == prediction
    }

    /// Keep automatic requests local to the packaged languages unless the caller supplied a language list.
    func identify(_ audio: UnsafeBufferPointer<Float>, hints: [String], native: OpaquePointer) throws -> (Language, Float)? {
        guard audio.count >= 2_560, audio.contains(where: { abs($0) > 0.0001 }) else { return nil }
        var probabilities = [Float](repeating: 0, count: codes.count)
        guard tinylid_predict_parallel(model, audio.baseAddress, audio.count, 16_000, 0, &probabilities) == 0 else {
            throw TinyASRDecoder.Failure.invalidResponse
        }
        let candidates: [Language] = hints.isEmpty ? [.en, .ru, .uk] : hints.map { Language(rawValue: $0) }
        var choice: (Language, Float)?
        for (code, score) in zip(codes, probabilities) where score > (choice?.1 ?? 0) {
            if let match = candidates.first(where: { Self.matches($0, code) }) {
                choice = (match, score)
            }
        }
        // A recognizer can resolve a close RU/UK choice from the actual words.
        if (choice?.1 ?? 0) < 0.75, candidates.allSatisfy({ $0.pack?.bundled == true }),
           let code = tinyasr_probe_language(native, audio.baseAddress, audio.count),
           let spoken = Language.parse(String(cString: code)), candidates.contains(spoken) {
            return (spoken, 0.75)
        }
        return choice
    }
}
