import Darwin
import Foundation

extension TinyASRService {
    private static let store = Store()
    static var resources: TinyASRResources {
        let base = URL.applicationSupportDirectory.appendingPathComponent(Bundle.main.bundleIdentifier ?? "WhisperServer")
        return .init(directory: base.appendingPathComponent("TinyASRModels"), offline: OfflineQA.configuration != nil,
                     bundledDirectory: Bundle.main.resourceURL?.appendingPathComponent("TinyASRModels"))
    }
    static func bundledDecoder() async throws -> TinyASRDecoder { try await store.decoder() }
    static func fileBackend(for profile: TinyASRDecoder.Profile) async -> String? {
        await store.backend(for: profile)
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
        return try await decoder.liveSession(language: language)
    }

    static func convertAudio(at url: URL) async throws -> [Float] {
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
        func backend(for profile: TinyASRDecoder.Profile) -> String? {
            loaded?.residentBackend(for: profile)
        }

        func decoder() async throws -> TinyASRDecoder {
            try Task.checkCancellation()
            if let loaded { return loaded }
            if let loading { return try await loading.value }

            guard let resources = Bundle.main.resourceURL else { throw CocoaError(.fileNoSuchFile) }
            let loading = Task(priority: .userInitiated) {
                try await TinyASRService.load(
                    from: resources.appendingPathComponent("TinyASRModels", isDirectory: true),
                    threads: TinyASRService.decodingThreads(),
                    cache: TinyASRService.resources.directory, offline: TinyASRService.resources.offline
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
