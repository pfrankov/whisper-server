import CWhisper
import Foundation

/// One resident ggml context. The upload lease covers both model loading and decoding.
actor RecognitionEngine {
    private final class Context {
        let model: FileModel
        let pointer: OpaquePointer
        let backend: ComputeBackend

        init(model: FileModel, file: URL) throws {
            self.model = model
            let selection = ComputeBackend.native
            backend = selection.backend
            let loaded: OpaquePointer?
            if model.isParakeet {
                var options = parakeet_context_default_params()
                options.use_gpu = backend != .cpu
                options.gpu_device = selection.ordinal
                loaded = file.path.withCString { parakeet_init_from_file_with_params($0, options) }
            } else {
                var options = whisper_context_default_params()
                options.use_gpu = backend != .cpu
                options.gpu_device = selection.ordinal
                loaded = file.path.withCString { whisper_init_from_file_with_params($0, options) }
            }
            guard let loaded else { throw Command.Invalid("Could not load \(model.rawValue).") }
            pointer = loaded
        }

        deinit {
            if model.isParakeet { parakeet_free(pointer) } else { whisper_free(pointer) }
        }
    }

    private var context: Context?
    private var external: (model: FileModel, language: String?, session: RecognitionSession)?
    private weak var liveSession: RecognitionSession?
    nonisolated let directory: URL
    nonisolated let offline: Bool
    private let threads = Int32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount)))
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
        context = try Context(model: model, file: file)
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
        while start < samples.count {
            let end = min(start + limit, samples.count)
            let pause = end == samples.count ? nil : pauses.last { $0 <= end && $0 >= end - min(10, seconds / 2) * rate }
            result.append(start..<(pause ?? end))
            start = pause ?? end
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
        let pointer = context.pointer
        let rate = Int(AudioFileLimits.targetRate)
        var segments = [WhisperSubtitleFormatter.TranscriptionSegment]()
        if model.isParakeet {
            var params = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY)
            params.no_context = true
            params.n_threads = threads
            params.abort_callback = { _ in Task.isCancelled }
            // Bound the dynamic attention graph on long recordings.
            for range in Self.windows(samples) {
                try Task.checkCancellation()
                let start = range.lowerBound
                let end = range.upperBound
                // The native normalizer needs at least two valid 10 ms frames.
                guard range.count >= 320 else { continue }
                let result = samples[start..<end].withUnsafeBufferPointer {
                    parakeet_full(pointer, params, $0.baseAddress, Int32($0.count))
                }
                guard result == 0 else { throw Command.Invalid("Parakeet inference failed.") }
                for index in 0..<parakeet_full_n_segments(pointer) {
                    guard let raw = parakeet_full_get_segment_text(pointer, index) else { continue }
                    let text = String(cString: raw).trimmingCharacters(in: .whitespacesAndNewlines)
                    if text.isEmpty { continue }
                    segments.append(.init(startTime: Double(start) / Double(rate),
                                          endTime: Double(end) / Double(rate), text: text))
                }
            }
        } else {
            var params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY)
            params.n_threads = threads
            params.print_progress = false
            params.print_realtime = false
            params.print_timestamps = false
            params.no_context = true
            params.abort_callback = { _ in Task.isCancelled }
            let lang = strdup(language ?? "auto")
            let initial = prompt.flatMap { strdup($0) }
            defer { free(lang); free(initial) }
            guard let lang, prompt == nil || initial != nil else { throw CocoaError(.fileReadUnknown) }
            params.language = UnsafePointer(lang)
            params.initial_prompt = UnsafePointer(initial)
            for range in Self.windows(samples) {
                try Task.checkCancellation()
                let result = samples[range].withUnsafeBufferPointer {
                    whisper_full(pointer, params, $0.baseAddress, Int32($0.count))
                }
                guard result == 0 else { throw Command.Invalid("Whisper inference failed.") }
                let offset = Double(range.lowerBound) / Double(rate)
                for index in 0..<whisper_full_n_segments(pointer) {
                    guard let raw = whisper_full_get_segment_text(pointer, index) else { continue }
                    let text = String(cString: raw).trimmingCharacters(in: .whitespacesAndNewlines)
                    if text.isEmpty { continue }
                    let start = offset + Double(whisper_full_get_segment_t0(pointer, index)) / 100
                    let end = offset + Double(whisper_full_get_segment_t1(pointer, index)) / 100
                    segments.append(.init(startTime: start, endTime: max(start, end), text: text))
                }
            }
        }
        return segments
    }
}
