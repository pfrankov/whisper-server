import Foundation
import Vapor
import FluidAudio

extension ASRAPICapabilities {
    static func fluid(_ model: FluidTranscriptionService.ModelDescriptor) -> Self {
        let cohere = model.cohereModel != nil
        let fixedEnglish = model.parakeetVersion == .v2
            || NemotronTranscriptionService.variant(forModelID: model.id) == .english
        let languagePolicy: LanguagePolicy = fixedEnglish ? .fixed : (model.parakeetVersion == .v3 ? .automatic : .selectable)
        let languageCodes = fixedEnglish ? ["en"] : (cohere ? CohereAsrConfig.Language.allCases.map(\.rawValue) : nil)
        return speechModel(
            cohere: cohere, incremental: model.id == NemotronTranscriptionService.unifiedModelID,
            live: model.supportsLiveStreaming, speakers: true, policy: languagePolicy, languages: languageCodes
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
            // Cocoa defaults and Launch Services flags belong to the menu bar app.
            // Forwarding them to Vapor can turn a normal launch into an unknown command.
            let env = try Environment.detect(arguments: [ProcessInfo.processInfo.processName])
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
        
        func update(_ value: Double) {
            WhisperTranscriptionService.reportTranscriptionProgress(
                progress: value, isProcessing: true, modelName: modelName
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

    private func fluidFileResponse(
        _ result: FluidTranscriptionService.TranscriptionResult, format: ASRAPICapabilities.Format, diarize: Bool
    ) throws -> Response {
        let body: String?
        switch format {
        case .text: body = result.text
        case .srt: body = WhisperSubtitleFormatter.formatAsSRT(segments: result.segments)
        case .vtt: body = WhisperSubtitleFormatter.formatAsVTT(segments: result.segments)
        case .json: body = OpenAIAudioWire.jsonString(fluidJSONPayload(result, includeDiarization: diarize))
        case .verboseJson:
            body = OpenAIAudioWire.verboseJSON(
                payload: fluidJSONPayload(result, includeDiarization: diarize),
                segments: result.segments, duration: result.duration
            )
        case .diarizedJson:
            body = String(decoding: try JSONEncoder().encode(OpenAIAudioWire.diarized(result)), as: UTF8.self)
        }
        guard let body else { throw Abort(.internalServerError, reason: "Could not encode transcription") }
        return format.response(body: body)
    }

    /// The file is already complete; this does not imply a streaming input encoder.
    private func streamWhisper(
        request: Request, upload: URL, language: String?, prompt: String?,
        modelPaths: (binPath: URL, encoderDir: URL), modelName: String?, cleanup: @escaping () -> Void
    ) -> Response {
        OpenAIAudioWire.stream(request, cleanup: cleanup) { emit in
            let recognition = Task.detached(priority: .userInitiated) { () -> [WhisperSubtitleFormatter.TranscriptionSegment]? in
                guard let chunks = WhisperAudioConverter.speechChunks(from: upload) else { return nil }
                return WhisperTranscriptionService.transcribeAudioToSegments(
                    chunks, language: language, prompt: prompt, modelPaths: modelPaths, modelName: modelName
                )
            }
            let segments = await withTaskCancellationHandler {
                await recognition.value
            } onCancel: {
                recognition.cancel()
            }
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

            let tinyASR = APIModelResource.tiny(isDefault: currentProvider == .tinyasr)
            var models = whisperModels + fluidModels + [tinyASR, .tiny(isDefault: false, profile: .fast)]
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

        FileTranscriptionRequest.register(on: app, fileSlot: fileSlot) { [self] req, input, lease in
            let format = input.format
            let streaming = input.streaming
            let diarize = input.diarize
            let language = input.language
            let ext = URL(fileURLWithPath: input.file.filename).pathExtension
            let allowed = !ext.isEmpty && ext.utf8.count <= 12 && ext.utf8.allSatisfy {
                (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0)
            }
            let filename = UUID().uuidString + (allowed ? "." + ext : "")
            let upload = FileManager.default.temporaryDirectory.appendingPathComponent(filename)
            lease.addCleanup { try? FileManager.default.removeItem(at: upload) }
            try Task.checkCancellation()

            guard let model = input.model ?? ASRModelReadiness.defaults(for: modelManager).batch else {
                throw Abort(.badRequest, reason: "No default model is configured; supply model")
            }
            if input.tinyOptions && TinyASRService.fileProfile(model) == nil {
                throw Abort(.badRequest, reason: "Known speakers, keywords, languages and word timestamps require TinyASR")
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
                    guard let body = format == .json ? OpenAIAudioWire.jsonString(["text": text]) : text else {
                        throw Abort(.internalServerError, reason: "Could not encode transcription")
                    }
                    return format.response(body: body)
                } catch GigaAMTranscriptionService.Failure.invalidAudio {
                    throw Abort(.badRequest, reason: "GigaAM requires valid audio up to 10 minutes long.")
                } catch GigaAMTranscriptionService.Failure.workerUnavailable {
                    throw Abort(.serviceUnavailable, reason: "The GigaAM worker is not reachable")
                }
            }

            if let profile = TinyASRService.fileProfile(model) {
                let parsed = try input.tinyASRLanguage()
                try await req.fileio.writeFile(input.file.data, at: upload.path)
                let progress = ProgressTracker(modelName: profile == .fast ? "TinyASR Fast" : TinyASRService.name)
                if streaming && !diarize {
                    return try await input.fileResponse(req, lease: lease) { emit in
                        defer { progress.markComplete() }
                        async let decoder = TinyASRService.bundledDecoder()
                        let samples = try await TinyASRService.convertAudio(at: upload)
                        try await decoder.decode(samples, language: parsed, prompt: input.prompt, streaming: true,
                                                 profile: profile, progress: progress.update, emit: emit)
                        return Double(samples.count) / AudioFileLimits.targetRate
                    }
                }
                async let decoder = TinyASRService.bundledDecoder()
                async let pcm = TinyASRService.convertAudio(at: upload)
                do {
                    return try await input.tinyResponse(req, lease: lease, samples: pcm, decoder: decoder,
                                                       profile: profile, progress: progress.update, finished: { progress.markComplete() }) { reference in
                        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                            .appendingPathExtension(reference.ext)
                        defer { try? FileManager.default.removeItem(at: path) }
                        try reference.data.write(to: path, options: .atomic)
                        guard let audio = WhisperAudioConverter.convertToWhisperFormat(from: path, maximumSeconds: 10)
                        else { throw TinyASRDecoder.Failure.invalidAudio }
                        return audio
                    }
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

            guard let chunks = WhisperAudioConverter.speechChunks(from: upload) else {
                throw Abort(.badRequest, reason: "Whisper requires a valid audio file")
            }
            switch format {
            case .json, .text:
                guard let result = WhisperTranscriptionService.transcribeAudio(
                    chunks, language: language, prompt: input.prompt, modelPaths: paths, modelName: whisper.name
                ) else { throw Abort(.internalServerError, reason: "Transcription failed") }
                guard let body = format == .json ? OpenAIAudioWire.jsonString(["text": result]) : result else {
                    throw Abort(.internalServerError, reason: "Could not encode transcription")
                }
                return format.response(body: body)
            case .srt, .vtt, .verboseJson:
                guard let segments = WhisperTranscriptionService.transcribeAudioToSegments(
                    chunks, language: language, prompt: input.prompt, modelPaths: paths, modelName: whisper.name
                ) else { throw Abort(.internalServerError, reason: "Transcription failed") }
                switch format {
                case .srt: return format.response(body: WhisperSubtitleFormatter.formatAsSRT(segments: segments))
                case .vtt: return format.response(body: WhisperSubtitleFormatter.formatAsVTT(segments: segments))
                default: return format.response(body: WhisperSubtitleFormatter.formatAsVerboseJSON(segments: segments))
                }
            case .diarizedJson:
                throw Abort(.badRequest, reason: "The selected model does not support diarization")
            }
        }
    }
}
