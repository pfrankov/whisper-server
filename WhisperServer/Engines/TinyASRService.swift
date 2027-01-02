#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif
import Foundation

enum TinyASRService {
    static let id = "tinyasr-en-ru-uk"
    static let alias = "tinyasr"
    static let fastID = "tinyasr-fast"
    static let transcriptionAlias = "gpt-transcribe"
    static let diarizationAlias = "gpt-4o-transcribe-diarize"
    static let name = "TinyASR"

    static func matches(_ id: String) -> Bool {
        id.caseInsensitiveCompare(Self.id) == .orderedSame || id.caseInsensitiveCompare(alias) == .orderedSame
    }

    static func fileProfile(_ id: String) -> TinyASRDecoder.Profile? {
        if id.caseInsensitiveCompare(fastID) == .orderedSame { return .fast }
        return matches(id) ? .quality : nil
    }

    private enum AssetError: LocalizedError {
        case missing(String), invalid(String)

        var errorDescription: String? {
            switch self {
            case .missing(let file): return "Missing TinyASR resource: \(file)"
            case .invalid(let file): return "Invalid TinyASR resource: \(file)"
            }
        }
    }

    static func load(from directory: URL, threads: UInt32, cache: URL? = nil, offline: Bool = false,
                     fileBackend: TinyASRDecoder.FileBackend = .auto) async throws -> TinyASRDecoder {
        async let recognizer = loadResource(in: directory,
            "en-ru-uk.tzf", size: 38_257_705,
            sha: "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
        )
        async let vad = loadResource(in: directory,
            "silero_vad.onnx", size: 2_204_103,
            sha: "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
        )
        return try await TinyASRDecoder(asr: recognizer, vad: vad, threads: threads,
                                         resources: .init(directory: cache ?? directory, offline: offline, bundledDirectory: directory),
                                         fileBackend: fileBackend)
    }

    private static func loadResource(in directory: URL, _ name: String, size: Int, sha: String) async throws -> Data {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe) else {
            throw AssetError.missing(name)
        }
        guard data.count == size,
              SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == sha else {
            throw AssetError.invalid(name)
        }
        return data
    }
}
