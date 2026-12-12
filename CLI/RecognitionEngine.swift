import CWhisper
import Foundation

/// One resident ggml context. The upload lease covers both model loading and decoding.
actor RecognitionEngine {
    private var context: NativeRecognition?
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

    func makeLiveSession(model: FileModel, language: String?) async throws -> RecognitionSession {
        let session = try await RecognitionSession.make(model: model, language: language, live: true)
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
        if model.usesWorker {
            if let external, external.model == model, external.language == language, external.session.running { return }
            context = nil
            external = nil
            external = (model, language, try await RecognitionSession.make(model: model, language: language, live: false))
            return
        }
        guard model != resident, let asset = model.asset else { return }
        let file = try await asset.prepare(in: directory, offline: offline)
        try Task.checkCancellation()
        context = nil
        external = nil
        let prepared = try await withCheckedThrowingContinuation { (reply: CheckedContinuation<NativeRecognition, Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                reply.resume(with: Result { try NativeRecognition(model: model, file: file) })
            }
        }
        try Task.checkCancellation()
        context = prepared
    }

    /// Keep a full sentence together. Prefer a pause near the model window boundary.
    static func windows(_ samples: [Float], seconds: Int = 30) -> [Range<Int>] {
        let rate = Int(AudioFileLimits.targetRate)
        let limit = seconds * rate
        guard samples.count > limit else { return [samples.indices] }
        let speech = WhisperVoiceActivity.ranges(in: samples)
        let pauses = zip(speech, speech.dropFirst()).map { ($0.upperBound + $1.lowerBound) / 2 }
        var result: [Range<Int>] = []
        var start = 0
        var cursor = 0
        while start < samples.count {
            let end = min(start + limit, samples.count)
            var split = end
            if end < samples.count {
                while cursor < pauses.count && pauses[cursor] <= end {
                    if pauses[cursor] >= end - min(10, seconds / 2) * rate { split = pauses[cursor] }
                    cursor += 1
                }
            }
            result.append(start..<split)
            start = split
        }
        return result
    }

    func recognizeWindows(
        _ samples: [Float], model: FileModel, seconds: Int,
        emit: (WhisperSubtitleFormatter.TranscriptionSegment) async throws -> Void
    ) async throws {
        guard let worker = external, worker.model == model, !samples.isEmpty else {
            throw Command.Invalid("Recognition model or audio is missing.")
        }
        let rate = AudioFileLimits.targetRate
        for range in Self.windows(samples, seconds: seconds) {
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
