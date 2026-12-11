import AVFoundation
import FluidAudio
import Foundation

/// Stateful live adapters over the already-installed FluidAudio models.
enum NemotronLiveSession {
    private static let sampleRate = 16_000

    enum Failure: Error {
        case modelUnavailable
        case unsupportedLanguage
        case bufferAllocationFailed
    }

    static func supports(variant: NemotronTranscriptionService.Variant, language: String?) -> Bool {
        switch variant {
        case .unified:
            return NemotronTranscriptionService.unifiedLanguage(language) != nil
        case .english:
            let code = languageCode(language).lowercased().replacingOccurrences(of: "_", with: "-")
            return code == "auto" || code == "en" || code.hasPrefix("en-")
        case .multilingual:
            // As in the upload API, unrecognized hints fall back to the model's automatic prompt.
            return true
        }
    }

    static func isAvailable(
        variant: NemotronTranscriptionService.Variant, language: String?, baseDirectory: URL? = nil
    ) -> Bool {
        cachedModel(variant: variant, language: language, baseDirectory: baseDirectory) != nil
    }

    static func hasFileAssets(variant: NemotronTranscriptionService.Variant, language: String?) -> Bool {
        cachedModel(variant: variant, language: language, useFileConfiguration: true) != nil
    }

    static func make(
        variant: NemotronTranscriptionService.Variant, language: String?
    ) async throws -> any LiveASRSession {
        guard supports(variant: variant, language: language) else { throw Failure.unsupportedLanguage }
        guard let model = cachedModel(variant: variant, language: language, validateBundles: true) else {
            throw Failure.modelUnavailable
        }

        let engine: Engine
        let chunkSamples: Int
        switch model {
        case .english(let directory, let tier):
            let manager = StreamingNemotronAsrManager(requestedChunkSize: tier)
            try await manager.loadModels(from: directory)
            engine = .english(manager)
            chunkSamples = samples(for: tier)
        case .multilingual(let directory, let tier):
            let manager = StreamingNemotronMultilingualAsrManager()
            try await manager.loadModels(from: directory)
            await manager.setLanguage(languageCode(language))
            chunkSamples = samples(for: tier)
            engine = .multilingual(manager)

            // Match the existing file route: prime left context before real input.
            let silence = [Float](repeating: 0, count: chunkSamples)
            do {
                for _ in 0..<NemotronTranscriptionService.multilingualLeadPadChunks {
                    _ = try await manager.process(samples: silence)
                }
            } catch {
                await engine.close()
                throw error
            }
        case .unified(let directory, let config):
            let manager = StreamingUnifiedAsrManager(config: config, encoderPrecision: .fp16)
            try await manager.loadModels(from: directory)
            engine = .unified(manager)
            return Session(
                engine: engine, chunkSamples: config.chunkSamples,
                firstChunkSamples: config.chunkSamples + config.rightSamples
            )
        }

        return Session(engine: engine, chunkSamples: chunkSamples)
    }

    private enum CachedModel {
        case english(URL, NemotronChunkSize)
        case multilingual(URL, NemotronChunkSize)
        case unified(URL, UnifiedConfig)
    }

    private static func cachedModel(
        variant: NemotronTranscriptionService.Variant, language: String?, validateBundles: Bool = false,
        useFileConfiguration: Bool = false, baseDirectory: URL? = nil
    ) -> CachedModel? {
        let base = baseDirectory ?? NemotronTranscriptionService.cacheBaseDirectory()
        let exists: (URL, String) -> Bool = { directory, name in
            let url = directory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { return false }
            return !validateBundles || !name.hasSuffix(".mlmodelc") || compiledBundleComplete(url)
        }
        let optionalBundlesComplete: (URL, [String]) -> Bool = { directory, names in
            !validateBundles || names.allSatisfy { name in
                let url = directory.appendingPathComponent(name)
                return !FileManager.default.fileExists(atPath: url.path) || compiledBundleComplete(url)
            }
        }
        let tiers: [NemotronChunkSize] = useFileConfiguration ? [.ms2240] : [.ms560, .ms1120, .ms2240]
        switch variant {
        case .english:
            typealias Names = ModelNames.NemotronStreaming
            for tier in tiers {
                let directory = base.appendingPathComponent(tier.repo.folderName, isDirectory: true)
                let metadata = directory.appendingPathComponent(Names.metadata)
                guard englishMetadataMatches(metadata, tier: tier),
                      exists(directory, Names.encoderV2File) || exists(directory, Names.encoderInt8File),
                      [Names.decoderFile, Names.jointFile, Names.tokenizer].allSatisfy({ exists(directory, $0) }),
                      optionalBundlesComplete(directory, [Names.decoderJointFile])
                else { continue }
                return .english(directory, tier)
            }
        case .multilingual:
            typealias Names = ModelNames.NemotronMultilingualStreaming
            let preferredVocabulary = StreamingNemotronMultilingualAsrManager.languageDirectory(
                for: languageCode(language)
            )
            // When the smaller Latin cache is absent, the full vocabulary still supports its languages.
            let vocabularies = useFileConfiguration || preferredVocabulary == "multilingual"
                ? [preferredVocabulary] : [preferredVocabulary, "multilingual"]
            let root = base.appendingPathComponent(Repo.nemotronMultilingual.folderName, isDirectory: true)
            for tier in tiers {
                for vocabulary in vocabularies {
                    let directory = root.appendingPathComponent(vocabulary, isDirectory: true)
                        .appendingPathComponent("\(tier.rawValue)ms", isDirectory: true)
                    let hasEncoder = [Names.encoderV2File, Names.encoderFile, Names.encoderPackage]
                        .contains { exists(directory, $0) }
                    let hasBareDecoder = (exists(directory, Names.decoderFile) || exists(directory, Names.decoderPackage))
                        && (exists(directory, Names.jointFile) || exists(directory, Names.jointPackage))
                    let fused = ["decoder_joint", "decoder_joint_argmax", "decoder_joint_noencproj"]
                    let hasFusedDecoder = fused.contains {
                        exists(directory, "\($0).mlmodelc") || exists(directory, "\($0).mlpackage")
                    }
                    let optional = (fused + ["joint_noencproj_batched"]).map { $0 + ".mlmodelc" }
                        + [Names.encoderV2File, Names.decoderFile, Names.jointFile]
                    let metadata = directory.appendingPathComponent(Names.metadata)
                    guard hasEncoder, hasBareDecoder || hasFusedDecoder, exists(directory, Names.tokenizer),
                          smallMetadataFile(metadata),
                          let config = try? NemotronMultilingualStreamingConfig(from: metadata),
                          config.chunkMs == tier.rawValue, config.chunkMelFrames == tier.rawValue / 10,
                          optionalBundlesComplete(directory, optional)
                    else { continue }
                    return .multilingual(directory, tier)
                }
            }
        case .unified:
            guard let language = NemotronTranscriptionService.unifiedLanguage(language) else { return nil }
            let config = NemotronTranscriptionService.unifiedStreamingConfig(language: language)
            let family = config.family
            let directory = base.appendingPathComponent(family.repo.folderName, isDirectory: true)
            let encoder = family.streamingEncoderFile(precision: .fp16, contextSuffix: config.contextSuffix)
            if [encoder, family.decoderFile, family.jointDecisionFile, family.vocab]
                .allSatisfy({ exists(directory, $0) }) {
                return .unified(directory, config)
            }
        }
        return nil
    }

    private static func englishMetadataMatches(_ url: URL, tier: NemotronChunkSize) -> Bool {
        // Without metadata, FluidAudio uses its default 2240 ms config even
        // when the manager was constructed with a different requested tier.
        guard FileManager.default.fileExists(atPath: url.path) else { return tier == .ms2240 }
        guard smallMetadataFile(url), let config = try? NemotronStreamingConfig(from: url) else { return false }
        return config.chunkMs == tier.rawValue && config.chunkMelFrames == tier.rawValue / 10
    }

    private static func smallMetadataFile(_ url: URL) -> Bool {
        guard let bytes = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize else { return false }
        return (1...262_144).contains(bytes)
    }

    /// Avoid passing interrupted cache entries to Core ML. FluidAudio's offline
    /// manager entry points do not run the downloader's bundle validation.
    private static func compiledBundleComplete(_ directory: URL) -> Bool {
        func size(_ path: URL) -> Int {
            (try? path.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        }

        guard size(directory.appendingPathComponent("coremldata.bin")) > 0 else { return false }
        let program = directory.appendingPathComponent("model.mil")
        if size(program) > 0 {
            guard size(program) <= 8_388_608,
                  let model = try? String(contentsOf: program, encoding: .utf8),
                  model.last(where: { !$0.isWhitespace }) == "}"
            else { return false }

            let marker = "@model_path/"
            var tail = model[...]
            while let reference = tail.range(of: marker) {
                tail = tail[reference.upperBound...]
                guard let end = tail.firstIndex(of: "\"") else { return false }
                let path = tail[..<end]
                guard !path.isEmpty, path.first != "/", !path.split(separator: "/").contains(".."),
                      size(directory.appendingPathComponent(String(path))) > 0
                else { return false }
                tail = tail[tail.index(after: end)...]
            }
            return true
        }
        return size(directory.appendingPathComponent("model.espresso.net")) > 0
    }

    private static func languageCode(_ language: String?) -> String {
        NemotronTranscriptionService.normalizedLanguageCode(language)
    }

    private static func samples(for tier: NemotronChunkSize) -> Int { tier.rawValue * sampleRate / 1000 }

    private enum Engine: Sendable {
        case english(StreamingNemotronAsrManager)
        case multilingual(StreamingNemotronMultilingualAsrManager)
        case unified(StreamingUnifiedAsrManager)

        func process(_ samples: [Float]) async throws {
            switch self {
            case .english(let manager):
                _ = try await manager.process(audioBuffer: Self.buffer(samples))
            case .multilingual(let manager):
                _ = try await manager.process(samples: samples)
            case .unified(let manager):
                try await manager.appendAudio(Self.buffer(samples))
                try await manager.processBufferedAudio()
                _ = await manager.consumeTokenTimings()
            }
        }

        func snapshot() async -> String {
            switch self {
            case .english(let manager): return await manager.getPartialTranscript()
            case .multilingual(let manager): return await manager.getPartialTranscript()
            case .unified(let manager): return await manager.getPartialTranscript()
            }
        }

        func finish(chunkSamples: Int) async throws -> String {
            switch self {
            case .english(let manager):
                return try await manager.finish()
            case .multilingual(let manager):
                for _ in 0..<NemotronTranscriptionService.multilingualTailPadChunks {
                    _ = try await manager.process(samples: [Float](repeating: 0, count: chunkSamples))
                }
                return try await manager.finish()
            case .unified(let manager):
                let text = try await manager.finish()
                _ = await manager.consumeTokenTimings()
                return text
            }
        }

        func close() async {
            switch self {
            case .english(let manager): await manager.cleanup()
            case .multilingual(let manager): await manager.cleanup()
            case .unified(let manager): await manager.cleanup()
            }
        }

        private static func buffer(_ samples: [Float]) throws -> AVAudioPCMBuffer {
            guard let format = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false
            ),
                let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
                let channel = buffer.floatChannelData?.pointee
            else { throw Failure.bufferAllocationFailed }

            buffer.frameLength = AVAudioFrameCount(samples.count)
            samples.withUnsafeBufferPointer {
                if let source = $0.baseAddress { channel.update(from: source, count: $0.count) }
            }
            return buffer
        }
    }

    private actor Session: LiveASRSession {
        private let engine: Engine
        private let chunkSamples: Int
        private var nextChunkSamples: Int
        private var pending: [Float] = []
        private var lastSnapshot = ""

        init(engine: Engine, chunkSamples: Int, firstChunkSamples: Int? = nil) {
            self.engine = engine
            self.chunkSamples = chunkSamples
            self.nextChunkSamples = firstChunkSamples ?? chunkSamples
        }

        func push(_ samples: [Float]) async throws -> LiveASRUpdate {
            pending.append(contentsOf: samples)
            var consumed = 0
            while pending.count - consumed >= nextChunkSamples {
                try Task.checkCancellation()
                let next = consumed + nextChunkSamples
                try await engine.process(Array(pending[consumed..<next]))
                consumed = next
                nextChunkSamples = chunkSamples
            }
            if consumed > 0 {
                pending.removeFirst(consumed)
                lastSnapshot = await engine.snapshot()
            }
            return .snapshot(lastSnapshot)
        }

        func finish() async throws -> LiveASRUpdate {
            if !pending.isEmpty {
                try await engine.process(pending)
                pending.removeAll(keepingCapacity: false)
            }
            return .snapshot(try await engine.finish(chunkSamples: chunkSamples))
        }

        func close() async { await engine.close() }
    }
}
