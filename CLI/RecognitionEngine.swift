import CWhisper
import Foundation

/// One resident ggml context. The upload lease covers both model loading and decoding.
actor RecognitionEngine {
    private var context: NativeRecognition?
    private var loading: Task<NativeRecognition, Error>?
    private var stopped = false
    private var external: (model: FileModel, language: String?, session: RecognitionSession)?
    private weak var liveSession: RecognitionSession?
    nonisolated let directory: URL
    nonisolated let offline: Bool
    var resident: FileModel? { context?.model ?? external?.model }

    init(directory: URL, offline: Bool) {
        self.directory = directory
        self.offline = offline
        whisper_log_set({ _, _, _ in }, nil)
        parakeet_log_set({ _, _, _ in }, nil)
    }

    // Vapor routes can outlive the listener. Release the last ggml allocation
    // before the process destroys the global Metal device registry.
    func shutdown() async {
        stopped = true
        let resident = context
        let pending = loading
        let worker = external?.session
        context = nil
        external = nil
        await resident?.close()
        if let pending, let loaded = try? await pending.value { await loaded.close() }
        await worker?.close()
        await liveSession?.close()
    }

    func makeLiveSession(model: FileModel, language: String?) async throws -> RecognitionSession {
        guard !stopped else { throw CancellationError() }
        let session = try await RecognitionSession.make(model: model, language: language, live: true)
        guard !stopped else { await session.close(); throw CancellationError() }
        liveSession = session
        return session
    }

    func backends(live: Bool = false) -> [FileModel: ComputeBackend] {
        var result: [FileModel: ComputeBackend] = [.tinyASR: .cpu]
        if GigaAMTranscriptionService.available { result[.gigaAM] = .cpu }
        if live {
            if let session = liveSession, session.running { result[session.model] = session.backend }
        } else if let context {
            result[context.model] = context.backend
        } else if let session = external?.session, session.running {
            result[session.model] = session.backend
        }
        return result
    }

    func prepare(_ model: FileModel, language: String?) async throws {
        guard !stopped else { throw CancellationError() }
        if model.usesWorker {
            if let external, external.model == model, external.language == language, external.session.running { return }
            context = nil
            external = nil
            let worker = try await RecognitionSession.make(model: model, language: language, live: false)
            guard !stopped else { await worker.close(); throw CancellationError() }
            external = (model, language, worker)
            return
        }
        guard model != resident, let asset = model.asset else { return }
        let file = try await asset.prepare(in: directory, offline: offline)
        try Task.checkCancellation()
        guard !stopped else { throw CancellationError() }
        context = nil
        external = nil
        let pending = Task {
            try await withCheckedThrowingContinuation { (reply: CheckedContinuation<NativeRecognition, Error>) in
                DispatchQueue.global(qos: .userInitiated).async {
                    reply.resume(with: Result { try NativeRecognition(model: model, file: file) })
                }
            }
        }
        loading = pending
        defer { loading = nil }
        let prepared = try await pending.value
        try Task.checkCancellation()
        guard !stopped else { throw CancellationError() }
        context = prepared
    }

    func recognizeWindows(
        _ samples: [Float], model: FileModel, seconds: Int,
        emit: (WhisperSubtitleFormatter.TranscriptionSegment) async throws -> Void
    ) async throws {
        guard let worker = external, worker.model == model, !samples.isEmpty else {
            throw Command.Invalid("Recognition model or audio is missing.")
        }
        let rate = AudioFileLimits.targetRate
        for range in WhisperVoiceActivity.windows(samples, seconds: seconds) {
            try Task.checkCancellation()
            guard samples[range].contains(where: { $0 != 0 }) else { continue }
            let text: String
            do { text = try await worker.session.recognize(samples[range]) }
            catch {
                external = nil
                throw error
            }
            if !text.isEmpty {
                try await emit(.init(startTime: Double(range.lowerBound) / rate,
                                     endTime: Double(range.upperBound) / rate, text: text))
            }
        }
    }

    func recognize(_ samples: [Float], model: FileModel, language: String?, prompt: String?) async throws
        -> [WhisperSubtitleFormatter.TranscriptionSegment] {
        if model.usesWorker {
            var segments = [WhisperSubtitleFormatter.TranscriptionSegment]()
            try await recognizeWindows(samples, model: model, seconds: 30) { segments.append($0) }
            return segments
        }
        guard let context, context.model == model, !samples.isEmpty else {
            throw Command.Invalid("Recognition model or audio is missing.")
        }
        return try await context.recognize(samples, language: language, prompt: prompt)
    }
}
