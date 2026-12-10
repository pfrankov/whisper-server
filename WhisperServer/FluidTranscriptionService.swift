import Foundation
import FluidAudio

/// Audio transcription service using FluidAudio
struct FluidTranscriptionService {
    struct ModelDescriptor {
        let id: String
        let displayName: String
        let parakeetVersion: AsrModelVersion?
        let cohereModel: CohereAsrConfig.Model?
        var supportsLiveStreaming: Bool {
            cohereModel != nil || NemotronTranscriptionService.variant(forModelID: id) != nil
        }
        private let matchingIdentifiers: Set<String>

        init(
            id: String, displayName: String, parakeetVersion: AsrModelVersion? = nil,
            cohereModel: CohereAsrConfig.Model? = nil, aliases: [String] = []
        ) {
            self.id = id
            self.displayName = displayName
            self.parakeetVersion = parakeetVersion
            self.cohereModel = cohereModel
            var identifiers = Set<String>()
            identifiers.insert(id.lowercased())
            for alias in aliases {
                identifiers.insert(alias.lowercased())
            }
            self.matchingIdentifiers = identifiers
        }

        func matches(_ rawIdentifier: String) -> Bool {
            matchingIdentifiers.contains(rawIdentifier.lowercased())
        }

        var allIdentifiers: [String] {
            Array(matchingIdentifiers).sorted()
        }
    }

    typealias TranscriptionSegment = WhisperSubtitleFormatter.TranscriptionSegment

    struct TranscriptionResult {
        let text: String
        let segments: [TranscriptionSegment]
        let duration: TimeInterval
        let speakerSegments: [SpeakerSegment]
    }

    struct SpeakerSegment {
        let speakerId: String
        let startTime: TimeInterval
        let endTime: TimeInterval
        let text: String
    }

    private static let sentenceTerminators: Set<Character> = [
        ".",
        "!",
        "?",
        "。",
        "！",
        "？",
        "؟",
        "۔",
        "।"
    ]
    private static let tokenGapBreak: TimeInterval = 1.2
    private static let maxSegmentDuration: TimeInterval = 7.5
    private static let minSegmentDuration: TimeInterval = 0.06
    
    /// Regex pattern to collapse multiple whitespace characters into a single space
    private static let whitespacePattern = "\\s+"

    private static let availableModelsInternal: [ModelDescriptor] = [
        ModelDescriptor(
            id: "parakeet-tdt-0.6b-v3",
            displayName: "Parakeet TDT v3 (0.6B)",
            parakeetVersion: .v3,
            aliases: ["default", "fluid-default", "parakeet-tdt-0.6b-v3-coreml"]
        ),
        ModelDescriptor(
            id: "parakeet-tdt-0.6b-v2",
            displayName: "Parakeet TDT v2 (0.6B, English)",
            parakeetVersion: .v2,
            aliases: ["parakeet-tdt-0.6b-v2-coreml"]
        ),
        ModelDescriptor(
            id: "nemotron-speech-streaming-en-0.6b",
            displayName: "Nemotron Streaming EN (0.6B)",
            aliases: ["nemotron", "nemotron-en", "nemotron-streaming-en", "nemotron-speech-streaming-en-0.6b-coreml"]
        ),
        ModelDescriptor(
            id: "nemotron-3.5-asr-streaming-multilingual-0.6b",
            displayName: "Nemotron 3.5 Streaming Multilingual (0.6B)",
            aliases: [
                "nemotron-multilingual", "nemotron-3.5", "nemotron-3.5-asr",
                "nemotron-3.5-asr-streaming-multilingual-0.6b-coreml"
            ]
        ),
        ModelDescriptor(
            id: NemotronTranscriptionService.unifiedModelID,
            displayName: "Nemotron Labs Unified ASR (0.6B)",
            aliases: ["nemotron-unified", "nemotron-labs-unified-asr-0.6b-coreml"]
        )
    ]

    private static let cohereModels: [ModelDescriptor] = [
        ModelDescriptor(
            id: "cohere-transcribe-2.0-nano", displayName: "Cohere Transcribe 2 Nano", cohereModel: .transcribe2Nano
        ),
        ModelDescriptor(id: "cohere-transcribe-2.0", displayName: "Cohere Transcribe 2", cohereModel: .transcribe2)
    ]

    static var availableModels: [ModelDescriptor] {
        if #available(macOS 15.0, *) { return availableModelsInternal + cohereModels }
        return availableModelsInternal
    }

    static var defaultModel: ModelDescriptor {
        guard let model = availableModelsInternal.first else {
            fatalError("FluidAudio model catalog is empty")
        }
        return model
    }

    static func modelDescriptor(for rawIdentifier: String) -> ModelDescriptor? {
        let normalized = rawIdentifier.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return nil }
        return availableModels.first { $0.matches(normalized) }
    }

    static var availableModelIDs: [String] {
        availableModels.map { $0.id }
    }

    static func cacheDirectory(for version: AsrModelVersion = .v3, baseDirectory: URL? = nil) -> URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let bundleID = Bundle.main.bundleIdentifier ?? "WhisperServer"
        let base = appSupport
            .appendingPathComponent(bundleID, isDirectory: true)
            .appendingPathComponent("Models", isDirectory: true)
            .appendingPathComponent("FluidAudio", isDirectory: true)
        let defaultLeaf = AsrModels.defaultCacheDirectory(for: version).lastPathComponent
        return (baseDirectory ?? base).appendingPathComponent(defaultLeaf, isDirectory: true)
    }

    static func parakeetCacheDirectories(baseDirectory: URL? = nil) -> [URL] {
        availableModels.compactMap { $0.parakeetVersion }.map {
            cacheDirectory(for: $0, baseDirectory: baseDirectory)
        }
    }

    static func isParakeetModelDownloaded(baseDirectory: URL? = nil) -> Bool {
        parakeetCacheDirectories(baseDirectory: baseDirectory).contains { directory in
            let contents = try? FileManager.default.contentsOfDirectory(atPath: directory.path)
            return !(contents?.isEmpty ?? true)
        }
    }

    // Menu startup and HTTP can load the same cold cache simultaneously.
    // Share only the in-flight work, not the completed model for future requests.
    private static let parakeetLoads = ModelLoadGate<AsrModels>()

    actor ModelLoadGate<Value: Sendable> {
        private var inFlight: [URL: Task<Value, Error>] = [:]

        func load(at directory: URL, perform: @Sendable @escaping () async throws -> Value) async throws -> Value {
            try Task.checkCancellation()
            let task: Task<Value, Error>
            if let existing = inFlight[directory] {
                task = existing
            } else {
                task = Task {
                    defer { inFlight[directory] = nil }
                    // One caller cancelling must not interrupt another caller's download.
                    return try await perform()
                }
                inFlight[directory] = task
            }
            let result = await task.result
            try Task.checkCancellation()
            return try result.get()
        }
    }

    static func loadParakeetModel(_ model: ModelDescriptor) async throws -> AsrModels {
        guard let version = model.parakeetVersion else {
            throw ModelManager.ModelPreparationError.modelNotFound(model.id)
        }
        let directory = prepareCacheDirectory(version: version)
        return try await parakeetLoads.load(at: directory) {
            try await AsrModels.downloadAndLoad(to: directory, version: version)
        }
    }

    static func diarizerCacheDirectory() -> URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let bundleID = Bundle.main.bundleIdentifier ?? "WhisperServer"
        return appSupport
            .appendingPathComponent(bundleID, isDirectory: true)
            .appendingPathComponent("Models", isDirectory: true)
            .appendingPathComponent("FluidAudio", isDirectory: true)
            .appendingPathComponent("speaker-diarization-coreml", isDirectory: true)
    }

    // MARK: - Public API

    /// Transcribe a file to plain text using FluidAudio (non-streaming)
    /// - Parameters:
    ///   - audioURL: URL to the input audio file
    ///   - language: Optional BCP-47 language code (e.g., "en", "ru-RU"). Defaults to current locale when nil.
    /// - Returns: Recognized text, or nil on failure
    static func transcribeText(
        at audioURL: URL,
        language: String?,
        model: ModelDescriptor = FluidTranscriptionService.defaultModel
    ) async -> String? {
        if let variant = NemotronTranscriptionService.variant(forModelID: model.id) {
            return await NemotronTranscriptionService.transcribeText(
                at: audioURL, language: language, variant: variant)
        }
        do {
            let models = try await loadParakeetModel(model)
            let asrManager = AsrManager(config: .default)
            try await asrManager.loadModels(models)

            guard let asrResult = try await runTranscription(using: asrManager, audioURL: audioURL) else {
                return nil
            }
            return extractTrimmedText(from: asrResult)
        } catch {
            print("❌ FluidAudio transcription failed: \(error)")
            return nil
        }
    }

    /// Transcribe a file and return segment information with timing metadata.
    /// - Parameters:
    ///   - audioURL: URL to the input audio file
    ///   - language: Optional BCP-47 language code.
    ///   - model: Model descriptor to use for transcription.
    /// - Returns: A structured transcription result, or nil when recognition fails.
    static func transcribeAudio(
        at audioURL: URL,
        language: String?,
        model: ModelDescriptor = FluidTranscriptionService.defaultModel,
        includeDiarization: Bool = false
    ) async -> TranscriptionResult? {
        if let variant = NemotronTranscriptionService.variant(forModelID: model.id) {
            return await NemotronTranscriptionService.transcribeAudio(
                at: audioURL, language: language, variant: variant,
                includeDiarization: includeDiarization)
        }
        do {
            let models = try await loadParakeetModel(model)
            let asrManager = AsrManager(config: .default)
            try await asrManager.loadModels(models)

            guard let asrResult = try await runTranscription(using: asrManager, audioURL: audioURL) else {
                return nil
            }

            return await makeTranscriptionResult(
                from: asrResult,
                audioURL: audioURL,
                includeDiarization: includeDiarization
            )
        } catch {
            print("❌ FluidAudio transcription failed: \(error)")
            return nil
        }
    }

    // MARK: - Helpers

    private static func makeTranscriptionResult(
        from asrResult: ASRResult,
        audioURL: URL,
        includeDiarization: Bool
    ) async -> TranscriptionResult? {
        guard let trimmedText = extractTrimmedText(from: asrResult) else { return nil }

        let segments = buildSegments(
            from: asrResult.tokenTimings ?? [],
            fallbackText: trimmedText,
            duration: asrResult.duration
        )

        return TranscriptionResult(
            text: trimmedText,
            segments: segments,
            duration: asrResult.duration,
            speakerSegments: includeDiarization
                ? await runDiarization(
                    for: audioURL,
                    tokenTimings: asrResult.tokenTimings ?? [],
                    fallbackText: trimmedText,
                    duration: asrResult.duration
                )
                : []
        )
    }

    private static func extractTrimmedText(from asrResult: ASRResult) -> String? {
        let trimmed = asrResult.text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func runTranscription(using asrManager: AsrManager, audioURL: URL) async throws -> ASRResult? {
        if
            let samples = WhisperAudioConverter.convertToWhisperFormat(from: audioURL),
            !samples.isEmpty
        {
            var sampleState = try TdtDecoderState()
            let sampleResult = try await asrManager.transcribe(samples, decoderState: &sampleState)
            if extractTrimmedText(from: sampleResult) != nil {
                if !(sampleResult.tokenTimings?.isEmpty ?? true) {
                    return sampleResult
                }
                var directState = try TdtDecoderState()
                let directResult = try await asrManager.transcribe(audioURL, decoderState: &directState)
                if let directTrimmed = extractTrimmedText(from: directResult) {
                    if !(directResult.tokenTimings?.isEmpty ?? true) {
                        return directResult
                    }
                    // Timings missing in both runs; prefer direct result to align with file duration.
                    return directResult
                }
                return sampleResult
            }
        }

        var fileState = try TdtDecoderState()
        let fileResult = try await asrManager.transcribe(audioURL, decoderState: &fileState)
        guard extractTrimmedText(from: fileResult) != nil else { return nil }
        return fileResult
    }

    static func detectSpeakerTurns(samples: [Float]) async throws -> [TimedSpeakerSegment] {
        try await FluidDiarizerCoordinator.shared.diarize(samples: samples)?.segments ?? []
    }

    static func runDiarization(
        for audioURL: URL,
        tokenTimings: [TokenTiming],
        fallbackText: String,
        duration: TimeInterval
    ) async -> [SpeakerSegment] {
        do {
            let converter = AudioConverter()
            let samples = try converter.resampleAudioFile(audioURL)
            guard !samples.isEmpty else { return [] }

            guard let diarizationResult = try await FluidDiarizerCoordinator.shared.diarize(samples: samples) else {
                return []
            }

            let speakerSegments = mapDiarizationSegments(
                diarizationResult.segments,
                tokens: tokenTimings,
                duration: duration
            )

            if speakerSegments.isEmpty,
               !fallbackText.isEmpty,
               let firstSegment = diarizationResult.segments.first
            {
                let speakerIdentifier = String(describing: firstSegment.speakerId)
                return [
                    SpeakerSegment(
                        speakerId: speakerIdentifier,
                        startTime: 0.0,
                        endTime: duration,
                        text: fallbackText
                    )
                ]
            }

            return speakerSegments
        } catch {
            print("⚠️ FluidAudio diarization failed: \(error)")
            return []
        }
    }

    private static func normalizeSegmentText(_ raw: String) -> String {
        guard !raw.isEmpty else { return "" }

        // SentencePiece word markers from the Nemotron multilingual tokenizer
        var normalized = raw.replacingOccurrences(of: "\u{2581}", with: " ")
        normalized = normalized.replacingOccurrences(of: "\n", with: " ")
        normalized = normalized.replacingOccurrences(
            of: whitespacePattern,
            with: " ",
            options: .regularExpression
        )

        let spacingFixes: [String: String] = [
            " ,": ",",
            " .": ".",
            " !": "!",
            " ?": "?",
            " :": ":",
            " ;": ";",
            " n't": "n't",
            " '": "'"
        ]

        for (pattern, replacement) in spacingFixes {
            normalized = normalized.replacingOccurrences(of: pattern, with: replacement)
        }

        normalized = normalized.trimmingCharacters(in: .whitespacesAndNewlines)
        normalized = stripLeadingArtifacts(from: normalized)
        return normalized
    }

    /// Decoder padding has no user-visible text (unlike a standalone word separator).
    static func isPaddingToken(_ token: String) -> Bool {
        token.isEmpty || token == "<blank>" || token == "<pad>"
    }

    /// Fit a nonempty interval inside the recording, including the minimum-duration
    /// adjustment. At EOF, move the start back instead of extending the end. A
    /// recording shorter than the preferred minimum uses only its actual duration.
    static func boundedTimeRange(
        start: TimeInterval,
        end: TimeInterval,
        duration: TimeInterval
    ) -> (start: TimeInterval, end: TimeInterval)? {
        guard duration.isFinite, duration > 0,
              start.isFinite, end.isFinite, end >= start else { return nil }

        let latestStart = min(max(0, duration - minSegmentDuration), duration.nextDown)
        let boundedStart = min(max(0, start), latestStart)
        let boundedEnd = min(duration, max(end, boundedStart + minSegmentDuration))
        return (boundedStart, boundedEnd)
    }

    static func buildSegments(
        from tokenTimings: [TokenTiming],
        fallbackText: String,
        duration: TimeInterval
    ) -> [TranscriptionSegment] {
        guard duration.isFinite, duration > 0 else { return [] }
        let textTokens = tokenTimings.filter { !isPaddingToken($0.token) }
        guard !textTokens.isEmpty else {
            return fallbackSegments(text: fallbackText, duration: duration)
        }

        // Do not return a partial transcript when a decoder supplies invalid timings.
        // Keep the complete text as one bounded fallback segment instead.
        guard textTokens.allSatisfy({
            $0.startTime.isFinite && $0.endTime.isFinite
                && $0.startTime >= 0 && $0.endTime >= $0.startTime
        }) else {
            return fallbackSegments(text: fallbackText, duration: duration)
        }
        let sortedTokens = sortedTokenTimings(textTokens)

        var segments: [TranscriptionSegment] = []
        var currentStart: TimeInterval?
        var lastEnd: TimeInterval?
        var previousTokenEnd: TimeInterval?
        var buffer = ""

        func closeSegment() {
            guard let start = currentStart, let end = lastEnd else {
                buffer = ""
                currentStart = nil
                lastEnd = nil
                return
            }

            let text = normalizeSegmentText(buffer)
            buffer = ""
            currentStart = nil
            lastEnd = nil

            guard !text.isEmpty,
                  let bounds = boundedTimeRange(start: start, end: end, duration: duration) else { return }
            segments.append(
                TranscriptionSegment(
                    startTime: bounds.start,
                    endTime: bounds.end,
                    text: text
                )
            )
        }

        for token in sortedTokens {
            // Whitespace/word-boundary pieces still separate words, but padding-only
            // pieces must not start a subtitle or extend the last spoken interval.
            let visiblePiece = token.token.replacingOccurrences(of: "\u{2581}", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if visiblePiece.isEmpty {
                buffer += token.token
                if token.token.contains("\n") { closeSegment() }
                continue
            }

            let start = token.startTime
            let end = max(token.endTime, start + minSegmentDuration)

            if let previousEnd = previousTokenEnd, start - previousEnd >= tokenGapBreak {
                closeSegment()
            }

            if currentStart == nil {
                currentStart = start
            }

            buffer += token.token
            lastEnd = max(lastEnd ?? end, end)

            let trimmedToken = token.token.trimmingCharacters(in: .whitespacesAndNewlines)
            var shouldClose = false

            if let lastCharacter = trimmedToken.last, sentenceTerminators.contains(lastCharacter) {
                shouldClose = true
            }

            if token.token.contains("\n") {
                shouldClose = true
            }

            if let segmentStart = currentStart, end - segmentStart >= maxSegmentDuration {
                shouldClose = true
            }

            if shouldClose {
                closeSegment()
            }

            previousTokenEnd = end
        }

        closeSegment()

        if segments.isEmpty {
            print("⚠️ No valid segments created from \(sortedTokens.count) tokens, using fallback")
            return fallbackSegments(text: fallbackText, duration: duration)
        }

        return segments
    }

    private static func fallbackSegments(text: String, duration: TimeInterval) -> [TranscriptionSegment] {
        let cleaned = normalizeSegmentText(text)
        guard !cleaned.isEmpty, duration.isFinite, duration > 0 else { return [] }
        return [
            TranscriptionSegment(
                startTime: 0.0,
                endTime: duration,
                text: cleaned
            )
        ]
    }

    private static let leadingTrimCharacters: Set<Character> = [",", ".", "!", "?", ":", ";"]

    private static func stripLeadingArtifacts(from text: String) -> String {
        var result = text
        while
            let first = result.first,
            leadingTrimCharacters.contains(first),
            result.dropFirst().contains(where: { $0.isLetter || $0.isNumber })
        {
            result.removeFirst()
            result = result.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return result
    }

    private static func prepareCacheDirectory(version: AsrModelVersion = .v3) -> URL {
        let directory = cacheDirectory(for: version)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: nil)
        } catch {
            print("⚠️ Failed to create FluidAudio cache directory: \(error)")
        }
        return directory
    }

    static func prepareDiarizerCacheDirectory() -> URL {
        let directory = diarizerCacheDirectory()
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: nil)
        } catch {
            print("⚠️ Failed to create FluidAudio diarizer directory: \(error)")
        }
        return directory
    }

    static func sortedTokenTimings(_ tokenTimings: [TokenTiming]) -> [TokenTiming] {
        guard tokenTimings.count > 1 else { return tokenTimings }
        let requiresSort = tokenTimings.indices.dropFirst().contains { index in
            tokenTimings[index].startTime < tokenTimings[index - 1].startTime
        }
        if requiresSort {
            print("⚠️ Token timings are not sorted, sorting now")
            return tokenTimings.sorted { $0.startTime < $1.startTime }
        }
        return tokenTimings
    }

    static func mapDiarizationSegments(
        _ diarizationSegments: [TimedSpeakerSegment],
        tokens: [TokenTiming],
        duration: TimeInterval
    ) -> [SpeakerSegment] {
        guard !diarizationSegments.isEmpty else { return [] }
        guard duration.isFinite, duration > 0 else { return [] }

        let sortedTokens = sortedTokenTimings(tokens)
        var speakerSegments: [SpeakerSegment] = []
        var currentTokenIndex = 0

        for diarSegment in diarizationSegments {
            let diarStart = TimeInterval(diarSegment.startTimeSeconds)
            let diarEnd = TimeInterval(diarSegment.endTimeSeconds)
            let sanitizedStart = max(0.0, diarStart)
            let sanitizedEnd = min(duration, max(sanitizedStart, diarEnd))

            guard sanitizedEnd > sanitizedStart else { continue }
            guard sanitizedStart.isFinite, sanitizedEnd.isFinite else { continue }

            while currentTokenIndex < sortedTokens.count,
                  sortedTokens[currentTokenIndex].endTime <= sanitizedStart {
                currentTokenIndex += 1
            }

            var buffer = ""
            var scanIndex = currentTokenIndex

            while scanIndex < sortedTokens.count {
                let token = sortedTokens[scanIndex]
                if token.startTime >= sanitizedEnd {
                    break
                }

                if token.endTime > sanitizedStart {
                    buffer += token.token
                }
                scanIndex += 1
            }

            let normalizedText = normalizeSegmentText(buffer)
            if !normalizedText.isEmpty {
                let speakerIdentifier = String(describing: diarSegment.speakerId)
                speakerSegments.append(
                    SpeakerSegment(
                        speakerId: speakerIdentifier,
                        startTime: sanitizedStart,
                        endTime: sanitizedEnd,
                        text: normalizedText
                    )
                )
            }

            currentTokenIndex = scanIndex
        }

        return speakerSegments
    }
}

private actor FluidDiarizerCoordinator {
    static let shared = FluidDiarizerCoordinator()

    private var diarizer: DiarizerManager?

    func diarize(samples: [Float]) async throws -> DiarizationResult? {
        guard !samples.isEmpty else { return nil }
        let manager = try await resolveManager()
        return try manager.performCompleteDiarization(samples)
    }

    func reset() {
        diarizer?.cleanup()
        diarizer = nil
    }

    private func resolveManager() async throws -> DiarizerManager {
        if let existing = diarizer {
            return existing
        }

        let models = try await DiarizerModels.downloadIfNeeded(to: FluidTranscriptionService.prepareDiarizerCacheDirectory())
        let config = DiarizerConfig(
            clusteringThreshold: 0.65,  // Speaker separation sensitivity (0.5-0.9)
            minSpeechDuration: 0.75,     // Minimum speech segment (seconds)
            minSilenceGap: 0.25          // Minimum gap between speakers (seconds)
        )
        let manager = DiarizerManager(config: config)
        manager.initialize(models: models)
        diarizer = manager
        return manager
    }
}
