import Darwin
import Foundation

extension TinyASRService {
    private static let store = Store()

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

            guard let resources = Bundle.main.resourceURL else { throw CocoaError(.fileNoSuchFile) }
            let loading = Task(priority: .userInitiated) {
                try await TinyASRService.load(
                    from: resources.appendingPathComponent("TinyASRModels", isDirectory: true),
                    threads: TinyASRService.decodingThreads()
                )
            }
            self.loading = loading
            defer { self.loading = nil }
            let decoder = try await loading.value
            loaded = decoder
            return decoder
        }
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
