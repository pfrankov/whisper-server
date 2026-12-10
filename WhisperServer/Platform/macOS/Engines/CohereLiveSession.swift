import FluidAudio
import Foundation

/// Runs a non-streaming recognizer on bounded utterances, not the full session prefix.
actor CohereLiveSession: LiveASRSession {
    struct Utterance {
        struct Work {
            let samples: [Float]
            let commit: Bool
            let reusesPreview: Bool
        }

        // At most 12.288 s of PCM. Revisions only affect this window.
        static let firstPartial = 8 * VadManager.chunkSize
        static let maximum = 48 * VadManager.chunkSize

        private var samples: [Float] = []
        private var preRoll: [Float] = []
        private var previewSamples: Int?

        mutating func push(_ frame: [Float], speech: Bool, finalFrame: Bool = false) -> Work? {
            if speech {
                if samples.isEmpty { samples = preRoll }
                preRoll = []
                samples.append(contentsOf: frame)
                if samples.count >= Self.maximum || finalFrame { return finish() }
                // One tentative pass per utterance; repeating the fixed-window encoder
                // while audio queues behind it delays the final text.
                if previewSamples == nil, samples.count >= Self.firstPartial {
                    previewSamples = samples.count
                    return Work(samples: samples, commit: false, reusesPreview: false)
                }
                return nil
            }

            // Carry one preceding frame into the next utterance to protect its onset.
            defer { preRoll = frame }
            return finish()
        }

        mutating func finish() -> Work? {
            guard !samples.isEmpty else { return nil }
            defer {
                samples = []
                preRoll = []
                previewSamples = nil
            }
            return Work(samples: samples, commit: true, reusesPreview: previewSamples == samples.count)
        }
    }

    private let models: CoherePipeline.LoadedModels
    private let language: CohereAsrConfig.Language?
    private let pipeline = CoherePipeline()
    private let vad: VadManager
    private var vadState = VadStreamState.initial()
    private var frame: [Float] = []
    private var utterance = Utterance()
    private var committed = ""
    private var snapshot = ""
    private var previewIsComplete = false
    private var finished = false

    init(models: CoherePipeline.LoadedModels, language: CohereAsrConfig.Language?, vad: VadManager) {
        self.models = models
        self.language = language
        self.vad = vad
    }

    static func vadModelURL(baseDirectory: URL) -> URL {
        // Match FluidAudio 0.18.6 VadManager(modelDirectory:) cache layout.
        baseDirectory.appendingPathComponent("Models", isDirectory: true)
            .appendingPathComponent(Repo.vad.folderName, isDirectory: true)
            .appendingPathComponent(ModelNames.VAD.sileroVadFile, isDirectory: true)
    }

    static func isCached(
        baseDirectory: URL = CohereTranscriptionService.cacheBaseDirectory()
    ) -> Bool {
        CohereTranscriptionService.isCached(.transcribe2Nano, baseDirectory: baseDirectory)
            && CohereTranscriptionService.hasLocalAsset(at: vadModelURL(baseDirectory: baseDirectory))
    }

    static func make(language: CohereAsrConfig.Language?) async throws -> CohereLiveSession {
        let models = try await CohereTranscriptionService.load(.transcribe2Nano)
        try Task.checkCancellation()
        let vad = try await VadManager(modelDirectory: CohereTranscriptionService.cacheBaseDirectory())
        try Task.checkCancellation()
        return CohereLiveSession(models: models, language: language, vad: vad)
    }

    func push(_ samples: [Float]) async throws -> LiveASRUpdate {
        guard !finished else { return .snapshot(snapshot) }
        var offset = 0
        while offset < samples.count {
            let count = min(samples.count - offset, VadManager.chunkSize - frame.count)
            frame.append(contentsOf: samples[offset..<(offset + count)])
            offset += count
            if frame.count == VadManager.chunkSize {
                try await processFrame(final: false)
            }
        }
        return .snapshot(snapshot)
    }

    func finish() async throws -> LiveASRUpdate {
        guard !finished else { return .snapshot(snapshot) }
        finished = true
        if !frame.isEmpty { try await processFrame(final: true) }
        if let work = utterance.finish() { try await decode(work) }
        return .snapshot(snapshot)
    }

    func close() {
        finished = true
        frame = []
        utterance = Utterance()
    }

    private func processFrame(final: Bool) async throws {
        var vadFrame = frame
        if vadFrame.count < VadManager.chunkSize {
            vadFrame += Array(repeating: 0, count: VadManager.chunkSize - vadFrame.count)
        }
        let result = try await vad.processStreamingChunk(vadFrame, state: vadState)
        vadState = result.state
        let work = utterance.push(frame, speech: vadState.triggered, finalFrame: final)
        frame.removeAll(keepingCapacity: true)
        if let work { try await decode(work) }
    }

    private func decode(_ work: Utterance.Work) async throws {
        if work.reusesPreview, previewIsComplete, snapshot != committed {
            committed = snapshot
            return
        }
        // A transport tail shorter than one mel frame cannot contain a new word.
        guard work.samples.count >= 160 else { return }
        try Task.checkCancellation()
        let result = try await pipeline.transcribe(
            audio: work.samples, models: models, language: language,
            maxNewTokens: work.commit ? nil : 40
        )
        try Task.checkCancellation()
        previewIsComplete = !work.commit && result.cappedWindows == 0
        let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        // Keep the last useful hypothesis if a final pass returns no words.
        guard !text.isEmpty else {
            if work.commit { committed = snapshot }
            return
        }
        let noSpace = committed.isEmpty || language?.writesWithoutSpaces == true
            || (Self.isCJK(committed.unicodeScalars.last) && Self.isCJK(text.unicodeScalars.first))
        snapshot = committed + (noSpace ? "" : " ") + text
        if work.commit { committed = snapshot }
    }

    private static func isCJK(_ scalar: Unicode.Scalar?) -> Bool {
        guard let value = scalar?.value else { return false }
        return (0x3000...0x30FF).contains(value) || (0x3400...0x9FFF).contains(value)
            || (0x20000...0x323AF).contains(value)
    }
}
