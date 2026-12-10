import Foundation
import whisper
import Darwin

/// Audio transcription service using whisper.cpp
struct WhisperTranscriptionService {
    // MARK: - Type Aliases
    
    /// Re-export types from our component modules
    typealias TranscriptionSegment = WhisperSubtitleFormatter.TranscriptionSegment
    typealias ResponseFormat = WhisperSubtitleFormatter.ResponseFormat
    
    /// Per-call dependencies keep tests independent of model files and global overrides.
    /// The default implementation uses the real context manager and whisper.cpp.
    struct ChunkDependencies {
        typealias ModelPaths = (binPath: URL, encoderDir: URL)

        let usesIsolatedContext: () -> Bool
        let acquireSharedContext: (ModelPaths?) -> OpaquePointer?
        let releaseSharedContext: () -> Void
        let createIsolatedContext: (ModelPaths?) -> OpaquePointer?
        let freeIsolatedContext: (OpaquePointer) -> Void
        let runInference: (OpaquePointer, whisper_full_params, UnsafePointer<Float>?, Int32) -> Int32
        let segmentCount: (OpaquePointer) -> Int32

        static let live = ChunkDependencies(
            usesIsolatedContext: { false },
            acquireSharedContext: { WhisperContextManager.acquireContext(modelPaths: $0) },
            releaseSharedContext: { WhisperContextManager.releaseContext() },
            createIsolatedContext: { WhisperContextManager.createIsolatedContext(modelPaths: $0) },
            freeIsolatedContext: { whisper_free($0) },
            runInference: { whisper_full($0, $1, $2, $3) },
            segmentCount: { whisper_full_n_segments($0) }
        )
    }

    // MARK: - Constants
    
    /// Notification name for when Metal is activated
    static let metalActivatedNotificationName = Notification.Name.whisperMetalActivated

    /// Broadcasts transcription progress changes to observers
    static func reportTranscriptionProgress(progress: Double, isProcessing: Bool, modelName: String? = nil) {
        let clampedProgress = max(0.0, min(1.0, progress))
        var userInfo: [String: Any] = [
            TranscriptionProgressUserInfoKey.progress: clampedProgress,
            TranscriptionProgressUserInfoKey.isProcessing: isProcessing
        ]

        if let modelName {
            userInfo[TranscriptionProgressUserInfoKey.modelName] = modelName
        }

        NotificationCenter.default.post(
            name: .transcriptionProgressUpdated,
            object: nil,
            userInfo: userInfo
        )
    }

    private static func reportTranscriptionProgress(processedChunks: Int, totalChunks: Int, isProcessing: Bool, modelName: String?) {
        guard totalChunks > 0 else {
            reportTranscriptionProgress(progress: isProcessing ? 0.0 : 1.0, isProcessing: isProcessing, modelName: modelName)
            return
        }

        let progressValue = Double(processedChunks) / Double(totalChunks)
        reportTranscriptionProgress(progress: progressValue, isProcessing: isProcessing, modelName: modelName)
    }
    
    // MARK: - Delegation to Component Modules
    
    /// Formats timestamps for SRT format (HH:MM:SS,mmm)
    static func formatSRTTimestamp(_ seconds: Double) -> String {
        return WhisperSubtitleFormatter.formatSRTTimestamp(seconds)
    }
    
    /// Formats timestamps for VTT format (HH:MM:SS.mmm)
    static func formatVTTTimestamp(_ seconds: Double) -> String {
        return WhisperSubtitleFormatter.formatVTTTimestamp(seconds)
    }
    
    /// Formats segments as SRT subtitles
    static func formatAsSRT(segments: [TranscriptionSegment]) -> String {
        return WhisperSubtitleFormatter.formatAsSRT(segments: segments)
    }
    
    /// Formats segments as WebVTT subtitles
    static func formatAsVTT(segments: [TranscriptionSegment]) -> String {
        return WhisperSubtitleFormatter.formatAsVTT(segments: segments)
    }
    
    /// Formats segments as verbose JSON (OpenAI Whisper API compatible)
    static func formatAsVerboseJSON(segments: [TranscriptionSegment]) -> String {
        return WhisperSubtitleFormatter.formatAsVerboseJSON(segments: segments)
    }
    
    // MARK: - Context Management
    
    /// Frees resources on application termination
    static func cleanup() {
        WhisperContextManager.cleanup()
    }
    
    /// Forcibly releases and reinitializes the Whisper context when the model changes
    static func reinitializeContext() {
        WhisperContextManager.reinitializeContext()
    }
    
    /// Sets the inactivity timeout in seconds
    /// - Parameter seconds: Number of seconds of inactivity before resources are released
    static func setInactivityTimeout(seconds: TimeInterval) {
        WhisperContextManager.setInactivityTimeout(seconds: seconds)
    }
    
    static func preloadModelForShaderCaching(modelBinPath: URL, modelEncoderDir: URL) -> Bool {
        WhisperContextManager.preloadModelForShaderCaching(modelPaths: (modelBinPath, modelEncoderDir))
    }

    // MARK: - Core Transcription Logic
    
    /// Performs transcription of audio data received from HTTP request and returns the result
    /// - Parameters:
    ///   - audioURL: URL of the original audio file
    ///   - language: Audio language code (optional, by default determined automatically)
    ///   - prompt: Prompt to improve recognition (optional)
    ///   - modelPaths: Optional model paths to use for initialization if context doesn't exist
    /// - Returns: String with transcription result or nil in case of error
    static func transcribeAudio(at audioURL: URL,
                                language: String? = nil,
                                prompt: String? = nil,
                                modelPaths: (binPath: URL, encoderDir: URL)? = nil,
                                modelName: String? = nil) -> String? {
        guard WhisperContextManager.getOrCreateContext(modelPaths: modelPaths) != nil else { return nil }
        guard let chunks = WhisperAudioConverter.speechChunks(from: audioURL) else { return nil }
        return processChunks(chunks, language: language, prompt: prompt, modelPaths: modelPaths, modelName: modelName)
    }
    
    /// Performs transcription of audio data and returns segments with timestamps for subtitle formats
    /// - Parameters:
    ///   - audioURL: URL of the original audio file
    ///   - language: Audio language code (optional, by default determined automatically)
    ///   - prompt: Prompt to improve recognition (optional)
    ///   - modelPaths: Optional model paths to use for initialization if context doesn't exist
    /// - Returns: Array of segments with timestamps or nil in case of error
    static func transcribeAudioToSegments(at audioURL: URL,
                                         language: String? = nil,
                                         prompt: String? = nil,
                                         modelPaths: (binPath: URL, encoderDir: URL)? = nil,
                                         modelName: String? = nil) -> [TranscriptionSegment]? {
        guard WhisperContextManager.getOrCreateContext(modelPaths: modelPaths) != nil else { return nil }
        guard let chunks = WhisperAudioConverter.speechChunks(from: audioURL) else { return nil }
        return processChunksToSegments(chunks, language: language, prompt: prompt, modelPaths: modelPaths, modelName: modelName)
    }

    /// Alias for transcribeAudioToSegments for backward compatibility
    static func transcribeAudioWithTimestamps(at audioURL: URL,
                                             language: String? = nil,
                                             prompt: String? = nil,
                                             modelPaths: (binPath: URL, encoderDir: URL)? = nil,
                                             modelName: String? = nil) -> [TranscriptionSegment]? {
        return transcribeAudioToSegments(
            at: audioURL,
            language: language,
            prompt: prompt,
            modelPaths: modelPaths,
            modelName: modelName
        )
    }
    
    // MARK: - Private Methods

    /// Creates and configures whisper parameters and returns them along with allocated C strings.
    /// Callers must free returned C-string pointers after whisper_full returns.
    private static func makeWhisperParams(printTimestamps: Bool,
                                          language: String?,
                                          prompt: String?) -> (whisper_full_params, UnsafeMutablePointer<CChar>?, UnsafeMutablePointer<CChar>?) {
        var params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY)
        params.print_realtime = false
        params.print_progress = false
        params.print_timestamps = printTimestamps
        params.print_special = false
        params.translate = false
        params.single_segment = false
        params.max_tokens = 0
        params.audio_ctx = 0

        var langPtr: UnsafeMutablePointer<CChar>? = nil
        var promptPtr: UnsafeMutablePointer<CChar>? = nil
        if let lang = language { langPtr = strdup(lang) }
        if let promptText = prompt { promptPtr = strdup(promptText) }
        params.language = UnsafePointer(langPtr)
        params.initial_prompt = UnsafePointer(promptPtr)
        return (params, langPtr, promptPtr)
    }
    
    /// Processes audio chunks and returns the combined transcription
    private static func processChunks(_ chunks: [(samples: [Float], startTime: Double, endTime: Double)],
                                     language: String?,
                                     prompt: String?,
                                     modelPaths: (binPath: URL, encoderDir: URL)?,
                                     modelName: String?) -> String? {
        guard !chunks.isEmpty else {
            print("❌ No audio chunks to process")
            reportTranscriptionProgress(progress: 0.0, isProcessing: false, modelName: modelName)
            return nil
        }

        print("🔄 Processing \(chunks.count) audio chunk(s)")
        reportTranscriptionProgress(processedChunks: 0, totalChunks: chunks.count, isProcessing: true, modelName: modelName)
        var transcriptions = [String]()

        for (index, chunk) in chunks.enumerated() {
            print("🎯 Processing chunk \(index + 1)/\(chunks.count) (\(String(format: "%.1f", chunk.startTime))s - \(String(format: "%.1f", chunk.endTime))s)")

            if let result = transcribeChunk(chunk.samples, language: language, prompt: prompt, modelPaths: modelPaths) {
                if !result.isEmpty {
                    transcriptions.append(result)
                    print("✅ Chunk \(index + 1) transcribed: \(result.prefix(50))...")
                } else {
                    print("⚠️ Chunk \(index + 1) produced empty transcription")
                }
            } else {
                print("❌ Failed to transcribe chunk \(index + 1)")
            }

            reportTranscriptionProgress(processedChunks: index + 1, totalChunks: chunks.count, isProcessing: true, modelName: modelName)
        }

        let finalResult = transcriptions.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        print("🎉 Final transcription: \(finalResult.isEmpty ? "EMPTY" : String(finalResult.prefix(100)))...")

        reportTranscriptionProgress(processedChunks: chunks.count, totalChunks: chunks.count, isProcessing: false, modelName: modelName)

        return finalResult.isEmpty ? nil : finalResult
    }

    /// Processes audio chunks and returns segments with timestamps
    private static func processChunksToSegments(_ chunks: [(samples: [Float], startTime: Double, endTime: Double)],
                                               language: String?,
                                               prompt: String?,
                                               modelPaths: (binPath: URL, encoderDir: URL)?,
                                               modelName: String?) -> [TranscriptionSegment]? {
        guard !chunks.isEmpty else {
            print("❌ No audio chunks to process")
            reportTranscriptionProgress(progress: 0.0, isProcessing: false, modelName: modelName)
            return nil
        }

        print("🔄 Processing \(chunks.count) audio chunk(s) for segments")
        reportTranscriptionProgress(processedChunks: 0, totalChunks: chunks.count, isProcessing: true, modelName: modelName)
        var allSegments = [TranscriptionSegment]()

        for (index, chunk) in chunks.enumerated() {
            print("🎯 Processing chunk \(index + 1)/\(chunks.count) (\(String(format: "%.1f", chunk.startTime))s - \(String(format: "%.1f", chunk.endTime))s)")

            if let segments = transcribeChunkToSegments(chunk.samples, chunkStartTime: chunk.startTime, language: language, prompt: prompt, modelPaths: modelPaths) {
                allSegments.append(contentsOf: segments)
                print("✅ Chunk \(index + 1) produced \(segments.count) segment(s)")
            } else {
                print("❌ Failed to transcribe chunk \(index + 1) to segments")
            }

            reportTranscriptionProgress(processedChunks: index + 1, totalChunks: chunks.count, isProcessing: true, modelName: modelName)
        }

        print("🎉 Total segments generated: \(allSegments.count)")
        reportTranscriptionProgress(processedChunks: chunks.count, totalChunks: chunks.count, isProcessing: false, modelName: modelName)
        return allSegments.isEmpty ? nil : allSegments
    }
    
    /// Transcribes a single audio chunk
    static func transcribeChunk(_ samples: [Float],
                                language: String?,
                                prompt: String?,
                                modelPaths: (binPath: URL, encoderDir: URL)?,
                                dependencies: ChunkDependencies = .live) -> String? {

        // Snapshot ownership before acquisition. A settings change during inference
        // must not switch a shared lease to isolated cleanup (or vice versa).
        let usesIsolatedContext = dependencies.usesIsolatedContext()
        let context: OpaquePointer?
        if usesIsolatedContext {
            context = dependencies.createIsolatedContext(modelPaths)
        } else {
            context = dependencies.acquireSharedContext(modelPaths)
        }
        guard let ctx = context else { return nil }

        defer {
            if usesIsolatedContext {
                // Clean up isolated context
                dependencies.freeIsolatedContext(ctx)
            } else {
                dependencies.releaseSharedContext()
            }
        }

        // Configure parameters
        let (params, langPtr, promptPtr) = makeWhisperParams(printTimestamps: false, language: language, prompt: prompt)

        // Process the audio
        let result = samples.withUnsafeBufferPointer { buffer in
            dependencies.runInference(ctx, params, buffer.baseAddress, Int32(buffer.count))
        }

        // Free temporary C-strings
        if let lp = langPtr { free(lp) }
        if let pp = promptPtr { free(pp) }
        
        guard result == 0 else {
            print("❌ whisper_full failed with code: \(result)")
            return nil
        }
        
        // Extract transcription
        let segmentCount = dependencies.segmentCount(ctx)
        var transcription = ""
        
        for i in 0..<segmentCount {
            if let segmentText = whisper_full_get_segment_text(ctx, i) {
                let text = String(cString: segmentText).trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty {
                    transcription += text + " "
                }
            }
        }
        
        return transcription.trimmingCharacters(in: .whitespacesAndNewlines)
    }
    
    /// Transcribes a single audio chunk and returns segments with timestamps
    static func transcribeChunkToSegments(_ samples: [Float],
                                          chunkStartTime: Double,
                                          language: String?,
                                          prompt: String?,
                                          modelPaths: (binPath: URL, encoderDir: URL)?,
                                          dependencies: ChunkDependencies = .live) -> [TranscriptionSegment]? {

        // Snapshot ownership before acquisition. A settings change during inference
        // must not switch a shared lease to isolated cleanup (or vice versa).
        let usesIsolatedContext = dependencies.usesIsolatedContext()
        let context: OpaquePointer?
        if usesIsolatedContext {
            context = dependencies.createIsolatedContext(modelPaths)
        } else {
            context = dependencies.acquireSharedContext(modelPaths)
        }
        guard let ctx = context else { return nil }

        defer {
            if usesIsolatedContext {
                // Clean up isolated context
                dependencies.freeIsolatedContext(ctx)
            } else {
                dependencies.releaseSharedContext()
            }
        }

        // Configure parameters
        let (params, langPtr, promptPtr) = makeWhisperParams(printTimestamps: true, language: language, prompt: prompt)

        // Process the audio
        let result = samples.withUnsafeBufferPointer { buffer in
            dependencies.runInference(ctx, params, buffer.baseAddress, Int32(buffer.count))
        }

        // Free temporary C-strings
        if let lp = langPtr { free(lp) }
        if let pp = promptPtr { free(pp) }
        
        guard result == 0 else {
            print("❌ whisper_full failed with code: \(result)")
            return nil
        }
        
        // Extract segments with timestamps
        let segmentCount = dependencies.segmentCount(ctx)
        var segments = [TranscriptionSegment]()
        
        for i in 0..<segmentCount {
            if let segmentText = whisper_full_get_segment_text(ctx, i) {
                let text = String(cString: segmentText).trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty {
                    let startTime = Double(whisper_full_get_segment_t0(ctx, i)) / 100.0 + chunkStartTime
                    let endTime = Double(whisper_full_get_segment_t1(ctx, i)) / 100.0 + chunkStartTime
                    
                    segments.append(TranscriptionSegment(
                        startTime: startTime,
                        endTime: endTime,
                        text: text
                    ))
                }
            }
        }
        
        return segments
    }
}
