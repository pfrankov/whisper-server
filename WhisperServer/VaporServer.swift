import Foundation
import Vapor
import FluidAudio

/// The same upload contract drives model discovery and request validation.
struct ASRAPICapabilities: Content {
    typealias Format = WhisperSubtitleFormatter.ResponseFormat
    enum StreamOutput: String, Codable { case final, incremental }
    enum LanguagePolicy: String, Codable { case fixed, automatic, selectable }

    let fileFormats: [String]
    let streamFormats: [String]
    let streamOutput: StreamOutput
    let diarizationFormats: [String]
    let streamDiarizationFormats: [String]
    let streamOutputWithDiarization: StreamOutput?
    let languagePolicy: LanguagePolicy
    let languageCodes: [String]?
    let allowsPrompt: Bool
    let liveAudio: Bool

    enum CodingKeys: String, CodingKey {
        case fileFormats = "file_formats"
        case streamFormats = "stream_formats"
        case streamOutput = "stream_output"
        case diarizationFormats = "diarization_formats"
        case streamDiarizationFormats = "stream_diarization_formats"
        case streamOutputWithDiarization = "stream_output_with_diarization"
        case languagePolicy = "language_policy"
        case languageCodes = "language_codes"
        case allowsPrompt = "allows_prompt"
        case liveAudio = "live_audio"
    }

    private init(
        files: [Format], streams: [Format], output: StreamOutput,
        diarization: [Format] = [], streamDiarization: [Format] = [],
        allowsPrompt: Bool = false, liveAudio: Bool,
        languagePolicy: LanguagePolicy = .selectable, languageCodes: [String]? = nil
    ) {
        self.fileFormats = files.map(\.rawValue)
        self.streamFormats = streams.map(\.rawValue)
        self.streamOutput = output
        self.diarizationFormats = diarization.map(\.rawValue)
        self.streamDiarizationFormats = streamDiarization.map(\.rawValue)
        self.streamOutputWithDiarization = streamDiarization.isEmpty ? nil : .final
        self.languagePolicy = languagePolicy
        self.languageCodes = languageCodes
        self.allowsPrompt = allowsPrompt
        self.liveAudio = liveAudio
    }

    private static let textAndJSON: [Format] = [.text, .json]
    private static let withoutDiarization = Format.allCases.filter { $0 != .diarizedJson }
    static let whisper = Self(
        files: withoutDiarization, streams: textAndJSON, output: .final,
        allowsPrompt: true, liveAudio: false
    )
    static let tiny = Self(
        files: withoutDiarization, streams: textAndJSON, output: .incremental, liveAudio: true,
        languageCodes: ["en", "ru", "uk"]
    )
    static func gigaam(live: Bool) -> Self {
        Self(files: textAndJSON, streams: textAndJSON, output: .incremental, liveAudio: live,
             languagePolicy: .automatic, languageCodes: ["en", "ru"])
    }
    static func fluid(_ model: FluidTranscriptionService.ModelDescriptor) -> Self {
        let cohere = model.cohereModel != nil
        let fixedEnglish = model.parakeetVersion == .v2
            || NemotronTranscriptionService.variant(forModelID: model.id) == .english
        let languagePolicy: LanguagePolicy = fixedEnglish ? .fixed : (model.parakeetVersion == .v3 ? .automatic : .selectable)
        let languageCodes = fixedEnglish ? ["en"] : (cohere ? CohereAsrConfig.Language.allCases.map(\.rawValue) : nil)
        return Self(
            files: cohere ? textAndJSON + [.diarizedJson] : Format.allCases,
            streams: textAndJSON + [.diarizedJson],
            output: model.id == NemotronTranscriptionService.unifiedModelID ? .incremental : .final,
            diarization: cohere ? [.json, .diarizedJson] : [.json, .verboseJson, .diarizedJson],
            streamDiarization: [.json, .diarizedJson], liveAudio: model.supportsLiveStreaming,
            languagePolicy: languagePolicy, languageCodes: languageCodes
        )
    }

    func validateLanguage(_ language: String?, model: FluidTranscriptionService.ModelDescriptor) throws {
        if languagePolicy == .fixed, let code = language, code != "auto", code != "en",
           !code.hasPrefix("en-"), !code.hasPrefix("en_") {
            throw Abort(.badRequest, reason: "Unsupported language for this model; allowed: en")
        }
        if model.id == NemotronTranscriptionService.unifiedModelID,
           NemotronTranscriptionService.unifiedLanguage(language) == nil {
            throw Abort(.badRequest, reason: "Unsupported language for Nemotron Labs Unified ASR")
        }
        if model.cohereModel != nil {
            do {
                _ = try CohereTranscriptionService.language(for: language)
            } catch {
                throw Abort(.badRequest, reason: "Unsupported Cohere transcription language.")
            }
        }
    }

    func validate(
        format: Format, stream: Bool, diarize: Bool, prompt: String?
    ) throws {
        let formats = stream ? streamFormats : fileFormats
        guard formats.contains(format.rawValue) else {
            throw Abort(.badRequest, reason: "Unsupported response_format for this model and mode; allowed: " + formats.joined(separator: ", "))
        }
        let speakerFormats = stream ? streamDiarizationFormats : diarizationFormats
        guard !diarize || speakerFormats.contains(format.rawValue) else {
            throw Abort(.badRequest, reason: "diarize=true is not supported for this model, mode or response_format")
        }
        guard allowsPrompt || prompt?.isEmpty != false else {
            throw Abort(.badRequest, reason: "prompt is not supported for this model")
        }
    }
}

/// HTTP server for processing Whisper API requests using Vapor
final class VaporServer {
    // MARK: - Properties
    
    /// The Vapor application
    private var app: Application?
    
    /// The port the server listens on
    private let port: Int
    
    /// Model manager instance
    private let modelManager: ModelManager
    
    /// Serial queue coordinating transcription requests
    private let fileSlot = FileTranscriptionSlot()

    /// Tracks the Whisper model currently loaded in the transcription context
    private var activeWhisperModelID: String?
    
    /// Flag indicating whether the server is running
    private(set) var isRunning = false
    
    // MARK: - Initialization
    
    /// Creates a new instance of the Vapor server
    /// - Parameter port: Port to listen for connections
    /// - Parameter modelManager: The manager for Whisper models
    init(port: Int, modelManager: ModelManager) {
        self.port = port
        self.modelManager = modelManager
    }
    
    // MARK: - Public Methods
    
    /// Starts the HTTP server
    func start() {
        guard !isRunning else { return }
        do {
            let env = try Environment.detect()
            let app = Application(env)
            self.app = app

            // Configure the server
            let hostname = OfflineQA.configuration == nil ? SettingsStore.shared.serverHostname : "127.0.0.1"
            app.http.server.configuration.hostname = hostname
            app.http.server.configuration.port = port

            // Authenticate LAN clients when required; loopback is always allowed through.
            app.middleware.use(OpenAIAudioErrorMiddleware())
            app.middleware.use(APIKeyAuthMiddleware())

            // Register routes
            try routes(app)

            // Start without blocking the current thread
            try app.start()
            Task(priority: .utility) {
                do {
                    try await TinyASRService.prepare()
                } catch {
                    print("TinyASR preload failed: \(error.localizedDescription)")
                }
            }
            DispatchQueue.main.async {
                self.isRunning = true
                if hostname == "0.0.0.0" {
                    if let lanIP = NetworkUtility.primaryLocalIPv4() {
                        print("✅ Vapor server listening on 0.0.0.0:\(self.port) — reachable at http://\(lanIP):\(self.port)")
                    } else {
                        print("✅ Vapor server listening on 0.0.0.0:\(self.port)")
                    }
                } else {
                    print("✅ Vapor server started on http://\(hostname):\(self.port)")
                }
            }
        } catch {
            print("❌ Failed to start Vapor server: \(error)")
            DispatchQueue.main.async { self.isRunning = false }
        }
    }
    
    /// Stops the HTTP server
    func stop() {
        guard let app = app else { return }
        app.shutdown()
        self.isRunning = false
        print("🛑 Vapor server stopped")
    }
    
    // MARK: - Private Methods

    /// Supported providers
    private enum Provider: String { case whisper, fluid }
    
    /// Helper to manage progress tracking with automatic cleanup
    private final class ProgressTracker {
        private let modelName: String
        private var finalProgress: Double = 0.0
        
        init(modelName: String) {
            self.modelName = modelName
            WhisperTranscriptionService.reportTranscriptionProgress(
                progress: 0.0,
                isProcessing: true,
                modelName: modelName
            )
        }
        
        func markComplete() {
            finalProgress = 1.0
        }
        
        deinit {
            WhisperTranscriptionService.reportTranscriptionProgress(
                progress: finalProgress,
                isProcessing: false,
                modelName: modelName
            )
        }
    }

    /// REST response model for GET /v1/models
    private struct APIModelListResponse: Content {
        let object: String
        let data: [APIModelResource]
        let defaults: ASRModelReadiness.Defaults
        let stream_event_formats: [String]
    }

    /// Individual model descriptor for API responses
    private struct APIModelResource: Content {
        let id: String
        let object: String
        let ownedBy: String
        let created: Int
        let provider: String
        let name: String
        let type: String
        let aliases: [String]?
        let supportsStreaming: Bool
        let supportsLiveStreaming: Bool
        let capabilities: ASRAPICapabilities
        let isDefault: Bool?

        enum CodingKeys: String, CodingKey {
            case id
            case object
            case ownedBy = "owned_by"
            case created
            case provider
            case name
            case type
            case aliases
            case supportsStreaming = "supports_streaming"
            case supportsLiveStreaming = "supports_live_streaming"
            case capabilities
            case isDefault = "default"
        }
    }

    /// Parses response format string, returning json as default when nil
    /// - Throws: Abort(.badRequest) for unsupported formats provided by the client
    private func parseResponseFormat(_ raw: String?) throws -> WhisperSubtitleFormatter.ResponseFormat {
        guard let raw else { return .json }
        if let format = WhisperSubtitleFormatter.ResponseFormat(
            rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        ) {
            return format
        }
        throw Abort(.badRequest, reason: "Unsupported response_format '\(raw)'")
    }

    /// Maps response format to content-type when not using SSE
    private func contentType(for format: WhisperSubtitleFormatter.ResponseFormat) -> String {
        switch format {
        case .json, .diarizedJson: return "application/json"
        case .text: return "text/plain; charset=utf-8"
        case .srt: return "application/x-subrip"
        case .vtt: return "text/vtt"
        case .verboseJson: return "application/json"
        }
    }

    private func serializeSpeakerSegments(_ segments: [FluidTranscriptionService.SpeakerSegment]) -> [[String: Any]] {
        segments.map { segment in
            [
                "speaker": segment.speakerId,
                "start": segment.startTime,
                "end": segment.endTime,
                "text": segment.text
            ]
        }
    }

    private func fluidJSONPayload(
        _ result: FluidTranscriptionService.TranscriptionResult,
        includeDiarization: Bool
    ) -> [String: Any] {
        var payload: [String: Any] = ["text": result.text]
        if includeDiarization {
            payload["speaker_segments"] = serializeSpeakerSegments(result.speakerSegments)
            payload["speaker_segments_status"] = !result.speakerSegments.isEmpty
                ? "available" : (result.text.isEmpty ? "empty_transcript" : "unavailable")
        }
        return payload
    }

    private func verboseJSON(
        for result: FluidTranscriptionService.TranscriptionResult,
        includeDiarization: Bool
    ) -> String? {
        let segmentDicts: [[String: Any]] = result.segments.enumerated().compactMap { index, segment in
            let trimmedText = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedText.isEmpty else { return nil }
            return [
                "id": index,
                "start": segment.startTime,
                "end": segment.endTime,
                "text": trimmedText
            ]
        }

        var payload = fluidJSONPayload(result, includeDiarization: includeDiarization)
        payload["segments"] = segmentDicts
        payload["duration"] = result.duration
        payload["task"] = "transcribe"

        guard JSONSerialization.isValidJSONObject(payload),
              let data = try? JSONSerialization.data(withJSONObject: payload, options: .prettyPrinted),
              let json = String(data: data, encoding: .utf8) else {
            return nil
        }
        return json
    }

    /// Encodes a JSON object to String (UTF-8). Returns nil on failure.
    private func jsonString(_ object: Any) -> String? {
        guard JSONSerialization.isValidJSONObject(object) else { return nil }
        return (try? JSONSerialization.data(withJSONObject: object)).flatMap { String(data: $0, encoding: .utf8) }
    }

    /// Ensures the requested Whisper model is available and resets the context if needed
    private func prepareWhisperModelForRequest(_ requestedModelID: String?) async throws -> (binPath: URL, encoderDir: URL) {
        let paths = try await modelManager.prepareModelForUse(modelID: requestedModelID)
        if let selectedID = modelManager.selectedModelID {
            if activeWhisperModelID != selectedID {
                WhisperTranscriptionService.reinitializeContext()
            }
            activeWhisperModelID = selectedID
        } else {
            WhisperTranscriptionService.reinitializeContext()
            activeWhisperModelID = nil
        }
        return paths
    }

    private func tinyASRBatch(
        upload: URL, language: TinyASRDecoder.Language, format: WhisperSubtitleFormatter.ResponseFormat
    ) async throws -> Response {
        let progress = ProgressTracker(modelName: TinyASRService.name)
        var segments: [WhisperSubtitleFormatter.TranscriptionSegment] = []
        let duration = try await TinyASRService.transcribe(at: upload, language: language) { piece in
            segments.append(.init(startTime: piece.start, endTime: piece.end, text: piece.text))
        }
        progress.markComplete()
        let transcript = segments.map(\.text).joined(separator: " ")
        let output: String
        switch format {
        case .text: output = transcript
        case .srt: output = WhisperTranscriptionService.formatAsSRT(segments: segments)
        case .vtt: output = WhisperTranscriptionService.formatAsVTT(segments: segments)
        case .diarizedJson:
            throw Abort(.badRequest, reason: "TinyASR does not support diarization")
        case .json, .verboseJson:
            let result = FluidTranscriptionService.TranscriptionResult(
                text: transcript, segments: segments, duration: duration, speakerSegments: []
            )
            let encoded = format == .json
                ? jsonString(["text": transcript]) : verboseJSON(for: result, includeDiarization: false)
            guard let encoded else { throw Abort(.internalServerError, reason: "Could not encode TinyASR output") }
            output = encoded
        }
        var headers = HTTPHeaders()
        headers.add(name: "Content-Type", value: contentType(for: format))
        return Response(status: .ok, headers: headers, body: .init(string: output))
    }

    private func fileResponse(_ format: WhisperSubtitleFormatter.ResponseFormat, body: String) -> Response {
        var headers = HTTPHeaders()
        headers.replaceOrAdd(name: "Content-Type", value: contentType(for: format))
        return Response(status: .ok, headers: headers, body: .init(string: body))
    }

    private func fluidFileResponse(
        _ result: FluidTranscriptionService.TranscriptionResult, format: ASRAPICapabilities.Format, diarize: Bool
    ) throws -> Response {
        let body: String?
        switch format {
        case .text: body = result.text
        case .srt: body = WhisperSubtitleFormatter.formatAsSRT(segments: result.segments)
        case .vtt: body = WhisperSubtitleFormatter.formatAsVTT(segments: result.segments)
        case .json: body = jsonString(fluidJSONPayload(result, includeDiarization: diarize))
        case .verboseJson: body = verboseJSON(for: result, includeDiarization: diarize)
        case .diarizedJson:
            body = String(decoding: try JSONEncoder().encode(OpenAIAudioWire.diarized(result)), as: UTF8.self)
        }
        guard let body else { throw Abort(.internalServerError, reason: "Could not encode transcription") }
        return fileResponse(format, body: body)
    }

    /// The file is already complete; this does not imply a streaming input encoder.
    private func streamWhisper(
        request: Request, upload: URL, language: String?, prompt: String?,
        modelPaths: (binPath: URL, encoderDir: URL), modelName: String?, cleanup: @escaping () -> Void
    ) -> Response {
        OpenAIAudioWire.stream(request, cleanup: cleanup) { emit in
            let segments = await Task.detached(priority: .userInitiated) {
                WhisperTranscriptionService.transcribeAudioToSegments(
                    at: upload, language: language, prompt: prompt, modelPaths: modelPaths, modelName: modelName
                )
            }.value
            guard let segments else { throw Abort(.internalServerError, reason: "Transcription failed") }
            var text = ""
            for segment in segments {
                let piece = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !piece.isEmpty else { continue }
                try Task.checkCancellation()
                let delta = text.isEmpty ? piece : " " + piece
                try await emit(.delta(delta))
                text.append(delta)
            }
            return .init(text: text)
        }
    }

    private func fluidRecognition(
        _ upload: URL, model: FluidTranscriptionService.ModelDescriptor, language: String?, diarize: Bool
    ) async throws -> FluidTranscriptionService.TranscriptionResult {
        if let cohere = model.cohereModel {
            do {
                return try await CohereTranscriptionService.transcribe(
                    upload, model: cohere, language: try CohereTranscriptionService.language(for: language),
                    includeDiarization: diarize
                )
            } catch CohereTranscriptionService.Failure.invalidAudio {
                throw Abort(.badRequest, reason: "Cohere requires valid audio up to 10 minutes long.")
            }
        }
        guard let result = await FluidTranscriptionService.transcribeAudio(
            at: upload, language: language, model: model, includeDiarization: diarize, allowEmpty: true
        ) else { throw Abort(.internalServerError, reason: "Transcription failed") }
        return result
    }

    private func streamFluid(
        request: Request, upload: URL, model: FluidTranscriptionService.ModelDescriptor,
        language: String?, diarize: Bool, cleanup: @escaping () -> Void
    ) -> Response {
        OpenAIAudioWire.stream(request, cleanup: cleanup) { emit in
            let progress = ProgressTracker(modelName: model.displayName)
            if model.id == NemotronTranscriptionService.unifiedModelID, !diarize {
                var text = ""
                let success = await NemotronTranscriptionService.streamUnified(
                    at: upload, language: language, allowEmpty: true
                ) { delta in
                    try await emit(.delta(delta))
                    text.append(delta)
                }
                guard success else { throw Abort(.internalServerError, reason: "Transcription failed") }
                progress.markComplete()
                return .init(text: text)
            }

            // Final-only engines do not invent partials. Diarized segments keep their own IDs.
            let result = try await self.fluidRecognition(upload, model: model, language: language, diarize: diarize)
            let labeled = diarize ? OpenAIAudioWire.diarized(result) : nil
            for segment in labeled?.segments ?? [] { try await emit(.segment(segment)) }
            progress.markComplete()
            return .init(text: result.text, speakerStatus: labeled?.speaker_segments_status)
        }
    }

    // MARK: - Routes
    
    private func routes(_ app: Application) throws {
        app.get("v1", "models") { [self] _ -> APIModelListResponse in
            let currentProvider = self.modelManager.selectedProvider
            let selectedWhisperID = self.modelManager.selectedModelID
            let resolvedWhisperSelection = selectedWhisperID ?? self.modelManager.availableModels.first?.id
            let defaults = ASRModelReadiness.defaults(for: modelManager)

            let whisperModels = self.modelManager.availableModels.map { model -> APIModelResource in
                let isDefault = (currentProvider == .whisper && resolvedWhisperSelection == model.id)
                return APIModelResource(
                    id: model.id,
                    object: "model",
                    ownedBy: "whisperserver",
                    created: 0,
                    provider: Provider.whisper.rawValue,
                    name: model.name,
                    type: "audio.transcription",
                    aliases: nil,
                    supportsStreaming: true,
                    supportsLiveStreaming: false,
                    capabilities: .whisper,
                    isDefault: isDefault
                )
            }

            let fluidDefaultModelID = self.modelManager.selectedFluidModelDescriptor.id
            let fluidModels = FluidTranscriptionService.availableModels.map { descriptor -> APIModelResource in
                let aliasCandidates = descriptor.allIdentifiers.filter { $0.caseInsensitiveCompare(descriptor.id) != .orderedSame }
                let aliases = aliasCandidates.isEmpty ? nil : aliasCandidates
                let isDefault = (currentProvider == .fluid && descriptor.id == fluidDefaultModelID)
                return APIModelResource(
                    id: descriptor.id,
                    object: "model",
                    ownedBy: "fluidaudio",
                    created: 0,
                    provider: Provider.fluid.rawValue,
                    name: descriptor.displayName,
                    type: "audio.transcription",
                    aliases: aliases,
                    supportsStreaming: true,
                    supportsLiveStreaming: descriptor.supportsLiveStreaming,
                    capabilities: .fluid(descriptor),
                    isDefault: isDefault
                )
            }

            let tinyASR = APIModelResource(
                id: TinyASRService.id, object: "model", ownedBy: "tinyasr", created: 0,
                provider: ModelManager.Provider.tinyasr.rawValue, name: TinyASRService.name,
                type: "audio.transcription", aliases: [TinyASRService.alias], supportsStreaming: true,
                supportsLiveStreaming: true,
                capabilities: .tiny,
                isDefault: currentProvider == .tinyasr
            )
            var models = whisperModels + fluidModels + [tinyASR]
            if let installation = GigaAMTranscriptionService.Installation.find() {
                models.append(APIModelResource(
                    id: GigaAMTranscriptionService.modelID,
                    object: "model",
                    ownedBy: "ai-sage",
                    created: 0,
                    provider: "gigaam",
                    name: GigaAMTranscriptionService.displayName,
                    type: "audio.transcription",
                    aliases: nil,
                    supportsStreaming: true,
                    supportsLiveStreaming: installation.livePort != nil,
                    capabilities: .gigaam(live: installation.livePort != nil),
                    isDefault: currentProvider == .gigaam
                ))
            }
            return APIModelListResponse(
                object: "list", data: models, defaults: defaults,
                stream_event_formats: ["openai"]
            )
        }

        ASRModelReadiness.register(on: app, models: modelManager)
        ASRLiveRoute.register(on: app, catalog: MacLiveASR.catalog, sessions: MacLiveASR.sessions)
        OpenAIRealtimeTranscription.register(on: app, catalog: MacLiveASR.catalog, sessions: MacLiveASR.sessions)

        app.on(.POST, "v1", "audio", "transcriptions", body: .stream) { [self] req async throws -> Response in
            guard let lease = fileSlot.acquire() else {
                throw Abort(.tooManyRequests, reason: "Another file transcription is in progress")
            }
            defer { withExtendedLifetime(lease) {} }
            try Task.checkCancellation()
            struct TranscriptionRequest: Decodable {
                var file: File
                var language: String?
                var prompt: String?
                var response_format: String?
                var stream: Bool?
                var model: String? // Extension: when omitted, use the app's selected model.
                var diarize: Bool?
                var temperature: Double?
                var chunking_strategy: String?
                // MultipartKit decodes OpenAI's name[]=value parts under the base name.
                var timestamp_granularities: [String]?
                var include: [String]?
                var keywords: [String]?
                var languages: [String]?
                var known_speaker_names: [String]?
                var known_speaker_references: [String]?
            }

            let input = try await BoundedMultipartUpload.decode(TranscriptionRequest.self, from: req)
            guard input.file.data.readableBytes > 0 else {
                throw Abort(.badRequest, reason: "The uploaded file is empty")
            }
            let format = try parseResponseFormat(input.response_format)
            let streaming = input.stream == true
            let diarize = format == .diarizedJson || input.diarize == true
            let language = ASRLanguage.normalize(input.language)
            let explicitModel = input.model?.trimmingCharacters(in: .whitespacesAndNewlines)
            guard explicitModel?.isEmpty != true else {
                throw Abort(.badRequest, reason: "model must not be blank; omit it to use the selected model")
            }
            guard input.temperature == nil || input.temperature == 0 else {
                throw Abort(.badRequest, reason: "Only temperature=0 is supported")
            }
            guard input.chunking_strategy == nil || input.chunking_strategy == "auto" else {
                throw Abort(.badRequest, reason: "Only chunking_strategy=auto is supported")
            }
            if let granularities = input.timestamp_granularities, !granularities.isEmpty {
                guard !streaming, format == .verboseJson, granularities == ["segment"] else {
                    throw Abort(.badRequest, reason: "Only segment timestamps in non-streaming verbose_json are supported")
                }
            }
            let unsupported: [(String, [String]?)] = [
                ("include", input.include), ("keywords", input.keywords),
                ("languages", input.languages),
                ("known_speaker_names", input.known_speaker_names),
                ("known_speaker_references", input.known_speaker_references)
            ]
            if let (name, _) = unsupported.first(where: { $0.1?.isEmpty == false }) {
                throw Abort(.badRequest, reason: "\(name) is not supported by this server")
            }

            let ext = URL(fileURLWithPath: input.file.filename).pathExtension
            let allowed = !ext.isEmpty && ext.utf8.count <= 12 && ext.utf8.allSatisfy {
                (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0)
            }
            let filename = UUID().uuidString + (allowed ? "." + ext : "")
            let upload = FileManager.default.temporaryDirectory.appendingPathComponent(filename)
            lease.addCleanup { try? FileManager.default.removeItem(at: upload) }
            try Task.checkCancellation()

            guard let model = explicitModel ?? ASRModelReadiness.defaults(for: modelManager).batch else {
                throw Abort(.badRequest, reason: "No default model is configured; supply model")
            }
            if model.caseInsensitiveCompare(GigaAMTranscriptionService.modelID) == .orderedSame {
                try ASRAPICapabilities.gigaam(live: false).validate(
                    format: format, stream: streaming, diarize: diarize, prompt: input.prompt
                )
                guard GigaAMTranscriptionService.supportsLanguage(language) else {
                    throw Abort(.badRequest, reason: "GigaAM supports Russian and English.")
                }
                guard input.file.data.readableBytes <= GigaAMTranscriptionService.maximumUploadBytes else {
                    throw Abort(.payloadTooLarge, reason: "GigaAM supports uploads up to 32 MiB.")
                }
                guard let installation = GigaAMTranscriptionService.Installation.find() else {
                    throw Abort(.serviceUnavailable, reason: "Start the GigaAM worker first")
                }
                try await req.fileio.writeFile(input.file.data, at: upload.path)
                if streaming {
                    return OpenAIAudioWire.stream(req, cleanup: lease.release) { emit in
                        let text = try await GigaAMTranscriptionService.transcribe(upload, installation: installation) {
                            try await emit(.delta($0))
                        }
                        return .init(text: text)
                    }
                }
                do {
                    let text = try await GigaAMTranscriptionService.transcribe(upload, installation: installation)
                    guard let body = format == .json ? jsonString(["text": text]) : text else {
                        throw Abort(.internalServerError, reason: "Could not encode transcription")
                    }
                    return fileResponse(format, body: body)
                } catch GigaAMTranscriptionService.Failure.invalidAudio {
                    throw Abort(.badRequest, reason: "GigaAM requires valid audio up to 10 minutes long.")
                } catch GigaAMTranscriptionService.Failure.workerUnavailable {
                    throw Abort(.serviceUnavailable, reason: "The GigaAM worker is not reachable")
                }
            }

            if TinyASRService.matches(model) {
                guard let parsed = TinyASRDecoder.Language.parse(language) else {
                    throw Abort(.badRequest, reason: "TinyASR supports English, Russian and Ukrainian")
                }
                try ASRAPICapabilities.tiny.validate(
                    format: format, stream: streaming, diarize: diarize, prompt: input.prompt
                )
                try await req.fileio.writeFile(input.file.data, at: upload.path)
                if streaming {
                    return OpenAIAudioWire.stream(req, cleanup: lease.release) { emit in
                        let progress = ProgressTracker(modelName: TinyASRService.name)
                        var text = ""
                        _ = try await TinyASRService.transcribe(at: upload, language: parsed) { piece in
                            let delta = text.isEmpty ? piece.text : " " + piece.text
                            try await emit(.delta(delta))
                            text.append(delta)
                        }
                        progress.markComplete()
                        return .init(text: text)
                    }
                }
                do {
                    return try await tinyASRBatch(upload: upload, language: parsed, format: format)
                } catch TinyASRDecoder.Failure.invalidAudio {
                    throw Abort(.badRequest, reason: "TinyASR requires a valid audio file")
                }
            }

            if let descriptor = FluidTranscriptionService.modelDescriptor(for: model) {
                let capabilities = ASRAPICapabilities.fluid(descriptor)
                try capabilities.validate(format: format, stream: streaming, diarize: diarize, prompt: input.prompt)
                try capabilities.validateLanguage(language, model: descriptor)
                try await req.fileio.writeFile(input.file.data, at: upload.path)
                if streaming {
                    return streamFluid(
                        request: req, upload: upload, model: descriptor, language: language,
                        diarize: diarize, cleanup: lease.release
                    )
                }
                let progress = ProgressTracker(modelName: descriptor.displayName)
                let result = try await fluidRecognition(upload, model: descriptor, language: language, diarize: diarize)
                progress.markComplete()
                return try fluidFileResponse(result, format: format, diarize: diarize)
            }

            guard let whisper = modelManager.availableModels.first(where: {
                $0.id.caseInsensitiveCompare(model) == .orderedSame || $0.name.caseInsensitiveCompare(model) == .orderedSame
            }) else {
                throw Abort(.notFound, reason: "Model '\(model)' is not available")
            }
            try ASRAPICapabilities.whisper.validate(
                format: format, stream: streaming, diarize: diarize, prompt: input.prompt
            )
            let paths = try await prepareWhisperModelForRequest(whisper.id)
            try await req.fileio.writeFile(input.file.data, at: upload.path)
            if streaming {
                return streamWhisper(
                    request: req, upload: upload, language: language, prompt: input.prompt,
                    modelPaths: paths, modelName: whisper.name, cleanup: lease.release
                )
            }

            switch format {
            case .json, .text:
                guard let result = WhisperTranscriptionService.transcribeAudio(
                    at: upload, language: language, prompt: input.prompt, modelPaths: paths, modelName: whisper.name
                ) else { throw Abort(.internalServerError, reason: "Transcription failed") }
                guard let body = format == .json ? jsonString(["text": result]) : result else {
                    throw Abort(.internalServerError, reason: "Could not encode transcription")
                }
                return fileResponse(format, body: body)
            case .srt, .vtt, .verboseJson:
                guard let segments = WhisperTranscriptionService.transcribeAudioWithTimestamps(
                    at: upload, language: language, prompt: input.prompt, modelPaths: paths, modelName: whisper.name
                ) else { throw Abort(.internalServerError, reason: "Transcription failed") }
                switch format {
                case .srt: return fileResponse(format, body: WhisperSubtitleFormatter.formatAsSRT(segments: segments))
                case .vtt: return fileResponse(format, body: WhisperSubtitleFormatter.formatAsVTT(segments: segments))
                default: return fileResponse(format, body: WhisperSubtitleFormatter.formatAsVerboseJSON(segments: segments))
                }
            case .diarizedJson:
                throw Abort(.badRequest, reason: "The selected model does not support diarization")
            }
        }
    }
}
