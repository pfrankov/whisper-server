import CryptoKit
import Darwin
import Foundation

enum TinyASRService {
    static let id = "tinyasr-en-ru-uk"
    static let alias = "tinyasr"
    static let name = "TinyASR (EN/RU/UK, CPU)"
    private static let store = Store()

    static func matches(_ id: String) -> Bool {
        id.caseInsensitiveCompare(Self.id) == .orderedSame || id.caseInsensitiveCompare(alias) == .orderedSame
    }

    /// Bring the bundled model into memory without delaying server startup.
    static func prepare() async throws {
        _ = try await store.decoder()
        try Task.checkCancellation()
    }

    static var isResident: Bool {
        get async { await store.isResident }
    }

    static var hasBundledAssets: Bool {
        guard let directory = Bundle.main.resourceURL?.appendingPathComponent("TinyASRModels") else { return false }
        let sizes = ["en-ru-uk.tzf": 38_257_705, "silero_vad.onnx": 2_204_103]
        return sizes.allSatisfy { name, size in
            (try? directory.appendingPathComponent(name).resourceValues(forKeys: [.fileSizeKey]).fileSize) == size
        }
    }

    static func liveSession(language: TinyASRDecoder.Language) async throws -> TinyASRDecoder.LiveSession {
        let decoder = try await store.decoder()
        try Task.checkCancellation()
        return try decoder.liveSession(language: language)
    }

    static func transcribe(
        at audioURL: URL, language: TinyASRDecoder.Language, emit: (TinyASRDecoder.Piece) async throws -> Void
    ) async throws -> TimeInterval {
        async let model = store.decoder()
        async let audio = convertAudio(at: audioURL)
        let (decoder, pcm) = try await (model, audio)
        try Task.checkCancellation()
        try await decoder.decode(pcm, language: language, emit: emit)
        return Double(pcm.count) / WhisperAudioConverter.targetSampleRate
    }

    private static func convertAudio(at url: URL) async throws -> [Float] {
        try Task.checkCancellation()
        guard let pcm = WhisperAudioConverter.convertToWhisperFormat(from: url) else {
            throw TinyASRDecoder.Failure.invalidAudio
        }
        try Task.checkCancellation()
        return pcm
    }

    private actor Store {
        private var loaded: TinyASRDecoder?
        private var loading: Task<TinyASRDecoder, Error>?
        var isResident: Bool { loaded != nil }

        func decoder() async throws -> TinyASRDecoder {
            try Task.checkCancellation()
            if let loaded { return loaded }
            if let loading { return try await loading.value }

            let loading = Task(priority: .userInitiated) { try await TinyASRService.load() }
            self.loading = loading
            defer { self.loading = nil }
            let decoder = try await loading.value
            loaded = decoder
            return decoder
        }
    }

    private enum AssetError: LocalizedError {
        case missing(String), invalid(String)

        var errorDescription: String? {
            switch self {
            case .missing(let file): return "Missing bundled TinyASR resource: \(file)"
            case .invalid(let file): return "Invalid bundled TinyASR resource: \(file)"
            }
        }
    }

    private static func load() async throws -> TinyASRDecoder {
        async let recognizer = loadResource(
            "en-ru-uk.tzf", size: 38_257_705,
            sha: "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
        )
        async let vad = loadResource(
            "silero_vad.onnx", size: 2_204_103,
            sha: "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
        )
        return try await TinyASRDecoder(asr: recognizer, vad: vad, threads: decodingThreads())
    }

    private static func loadResource(_ name: String, size: Int, sha: String) async throws -> Data {
        guard let directory = Bundle.main.resourceURL?.appendingPathComponent("TinyASRModels", isDirectory: true),
              let data = try? Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe) else {
            throw AssetError.missing(name)
        }
        guard data.count == size,
              SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == sha else {
            throw AssetError.invalid(name)
        }
        return data
    }

    private static func decodingThreads() -> UInt32 {
        var count: Int32 = 0
        var size = MemoryLayout.size(ofValue: count)
        if sysctlbyname("hw.perflevel0.physicalcpu", &count, &size, nil, 0) == 0, count > 0 {
            return UInt32(min(count, 4))
        }
        return UInt32(max(1, min(ProcessInfo.processInfo.activeProcessorCount, 4)))
    }

}
