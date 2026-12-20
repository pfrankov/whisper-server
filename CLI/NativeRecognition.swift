import CWhisper
import Foundation

/// Run blocking ggml calls independently of catalog and live-session requests.
actor NativeRecognition {
    private final class Executor: SerialExecutor {
        private let queue = DispatchQueue(label: "WhisperServer.native-asr", qos: .userInitiated)

        func enqueue(_ job: consuming ExecutorJob) {
            let job = UnownedJob(job)
            queue.async { job.runSynchronously(on: self.asUnownedSerialExecutor()) }
        }
    }

    private static let executor = Executor()
    nonisolated var unownedExecutor: UnownedSerialExecutor { Self.executor.asUnownedSerialExecutor() }

    private let threads = Int32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount)))
    nonisolated let model: FileModel
    private var pointer: OpaquePointer?
    nonisolated let backend: ComputeBackend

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

    private static func release(_ pointer: OpaquePointer?, model: FileModel) {
        guard let pointer else { return }
        if model.isParakeet { parakeet_free(pointer) } else { whisper_free(pointer) }
    }

    deinit { Self.release(pointer, model: model) }

    // This actor's serial executor drains any native call before the free.
    func close() {
        Self.release(pointer, model: model)
        pointer = nil
    }

    func recognize(_ samples: [Float], language: String?, prompt: String?) throws
        -> [WhisperSubtitleFormatter.TranscriptionSegment] {
        guard let pointer else { throw CancellationError() }
        let rate = Int(AudioFileLimits.targetRate)
        var segments = [WhisperSubtitleFormatter.TranscriptionSegment]()
        if model.isParakeet {
            var params = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY)
            params.no_context = true
            params.n_threads = threads
            params.abort_callback = { _ in Task.isCancelled }
            // Bound the dynamic attention graph on long recordings.
            for range in WhisperVoiceActivity.windows(samples) {
                try Task.checkCancellation()
                let start = range.lowerBound
                let end = range.upperBound
                // The native normalizer needs at least two valid 10 ms frames.
                guard range.count >= 320, samples[range].contains(where: { $0 != 0 }) else { continue }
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
            for range in WhisperVoiceActivity.whisperWindows(samples) {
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
                    if let segment = WhisperSubtitleFormatter.TranscriptionSegment.whisper(
                        text, t0: whisper_full_get_segment_t0(pointer, index),
                        t1: whisper_full_get_segment_t1(pointer, index),
                        start: offset, end: Double(range.upperBound) / Double(rate)
                    ) {
                        segments.append(segment)
                    }
                }
            }
        }
        return segments
    }
}
