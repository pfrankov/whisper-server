import Foundation
import Vapor
import FluidAudio

/// Serial queue ensuring only one transcription request is processed at a time.
actor TranscriptionRequestQueue {
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var isProcessing = false

    /// Suspends the caller until it becomes their turn to process.
    func waitTurn() async {
        if !isProcessing {
            isProcessing = true
            return
        }

        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
        isProcessing = true
    }

    /// Marks the current request as finished and resumes the next waiter if present.
    func finishTurn() {
        if let next = waiters.first {
            waiters.removeFirst()
            next.resume()
        } else {
            isProcessing = false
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
    private let transcriptionQueue = TranscriptionRequestQueue()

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
            let hostname = SettingsStore.shared.serverHostname
            app.http.server.configuration.hostname = hostname
            app.http.server.configuration.port = port

            // Authenticate LAN clients when required; loopback is always allowed through.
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
            case isDefault = "default"
        }
    }

    /// Parses response format string, returning json as default when nil
    /// - Throws: Abort(.badRequest) for unsupported formats provided by the client
    private func parseResponseFormat(_ raw: String?) throws -> WhisperSubtitleFormatter.ResponseFormat {
        guard let raw = raw else { return .json }
        print("📦 parseResponseFormat called with \(raw)")
        if let format = WhisperSubtitleFormatter.ResponseFormat(rawValue: raw) {
            return format
        }
        throw Abort(.badRequest, reason: "Unsupported response_format '\(raw)'")
    }

    /// Maps response format to content-type when not using SSE
    private func contentType(for format: WhisperSubtitleFormatter.ResponseFormat) -> String {
        switch format {
        case .json: return "application/json"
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
        }
        return payload
    }

    private func verboseJSON(
        for result: FluidTranscriptionService.TranscriptionResult,
        includeDiarization: Bool
    ) -> String? {
        let segmentDicts: [[String: Any]] = result.segments.compactMap { segment in
            let trimmedText = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedText.isEmpty else { return nil }
            return [
                "start": segment.startTime,
                "end": segment.endTime,
                "text": trimmedText
            ]
        }

        var payload: [String: Any] = [
            "text": result.text,
            "segments": segmentDicts
        ]

        if includeDiarization {
            payload["speaker_segments"] = serializeSpeakerSegments(result.speakerSegments)
        }

        guard JSONSerialization.isValidJSONObject(payload),
              let data = try? JSONSerialization.data(withJSONObject: payload, options: .prettyPrinted),
              let json = String(data: data, encoding: .utf8) else {
            return nil
        }
        return json
    }

    /// Wrap data for SSE if needed
    private func wrapForSSE(_ data: String, enabled: Bool) -> String {
        return enabled ? formatSSEData(data) : data
    }

    /// Checks if the client supports Server-Sent Events
    /// - Parameter request: The incoming HTTP request
    /// - Returns: True if SSE is supported, false otherwise
    private func supportsSSE(_ request: Request) -> Bool {
        guard let acceptHeader = request.headers.first(name: .accept) else { return false }
        return acceptHeader.contains("text/event-stream")
    }
    
    /// Formats data for SSE transmission
    /// - Parameter data: The data to format
    /// - Returns: SSE-formatted string
    private func formatSSEData(_ data: String) -> String {
        let lines = data.components(separatedBy: .newlines)
        let formattedLines = lines.map { "data: \($0)" }.joined(separator: "\n")
        return "\(formattedLines)\n\n"
    }

    /// Builds response headers depending on streaming mode/content type
    private func buildHeaders(useSSE: Bool, format: WhisperSubtitleFormatter.ResponseFormat) -> HTTPHeaders {
        var headers = HTTPHeaders()
        if useSSE {
            headers.add(name: "Content-Type", value: "text/event-stream")
            headers.add(name: "Cache-Control", value: "no-cache")
            headers.add(name: "Connection", value: "keep-alive")
            headers.add(name: "Access-Control-Allow-Origin", value: "*")
        } else {
            headers.add(name: "Content-Type", value: self.contentType(for: format))
        }
        return headers
    }
    /// Writes a text chunk to the stream, wrapping as SSE if needed
    private func writeChunk(_ output: String, req: Request, useSSE: Bool, writer: (ByteBuffer) -> Void) {
        let finalOutput = self.wrapForSSE(output, enabled: useSSE)
        var buffer = req.byteBufferAllocator.buffer(capacity: finalOutput.utf8.count)
        buffer.writeString(finalOutput)
        writer(buffer)
    }

    /// Finishes the body and releases request resources on the event loop.
    private func finishStream(
        req: Request, useSSE: Bool, writer: any BodyStreamWriter,
        upload: URL, releaseQueue: @escaping () -> Void
    ) {
        req.eventLoop.execute {
            if useSSE {
                let endEvent = "event: end\ndata: \n\n"
                var buffer = req.byteBufferAllocator.buffer(capacity: endEvent.utf8.count)
                buffer.writeString(endEvent)
                writer.write(.buffer(buffer), promise: nil)
            }
            writer.write(.end, promise: nil)
            releaseQueue()
            try? FileManager.default.removeItem(at: upload)
        }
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

    private func streamGigaAM(
        _ req: Request,
        audio: URL,
        installation: GigaAMTranscriptionService.Installation,
        format: WhisperSubtitleFormatter.ResponseFormat,
        cleanup: @escaping () -> Void
    ) -> Response {
        let useSSE = supportsSSE(req)
        let body = Response.Body(managedAsyncStream: { writer in
            defer { cleanup() }
            let allocator = ByteBufferAllocator()
            func write(_ value: String) async throws {
                var buffer = allocator.buffer(capacity: value.utf8.count)
                buffer.writeString(value)
                try await writer.write(.buffer(buffer))
            }

            if useSSE { try await write(":ok\n\n") }
            var writeFailed = false
            do {
                _ = try await GigaAMTranscriptionService.transcribe(audio, installation: installation) { delta in
                    let chunk = format == .json
                        ? (self.jsonString(["text": delta]) ?? "{}") + (useSSE ? "" : "\n")
                        : delta
                    do {
                        try await write(self.wrapForSSE(chunk, enabled: useSSE))
                    } catch {
                        writeFailed = true
                        throw error
                    }
                }
            } catch {
                if writeFailed || error is CancellationError || Task.isCancelled { throw error }
                req.logger.warning("GigaAM streaming failed")
                let message = "GigaAM could not transcribe the audio."
                let failure = self.jsonString(["error": message]) ?? "{}"
                if useSSE {
                    try await write("event: error\n" + self.formatSSEData(failure))
                } else {
                    try await write((format == .json ? failure : message) + "\n")
                }
            }
            if useSSE { try await write("event: end\ndata: \n\n") }
        })
        return Response(status: .ok, headers: buildHeaders(useSSE: useSSE, format: format), body: body)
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

    private func tinyASRStream(
        req: Request, upload: URL, language: TinyASRDecoder.Language,
        format: WhisperSubtitleFormatter.ResponseFormat, releaseQueue: @escaping () -> Void
    ) -> Response {
        let useSSE = supportsSSE(req)
        let body = Response.Body(managedAsyncStream: { writer in
            defer {
                try? FileManager.default.removeItem(at: upload)
                releaseQueue()
            }
            let progress = ProgressTracker(modelName: TinyASRService.name)
            let allocator = ByteBufferAllocator()
            var writeFailed = false
            func write(_ value: String) async throws {
                var buffer = allocator.buffer(capacity: value.utf8.count)
                buffer.writeString(value)
                do {
                    try await writer.write(.buffer(buffer))
                } catch {
                    writeFailed = true
                    throw error
                }
            }

            if useSSE { try await write(":ok\n\n") }
            var isFirst = true
            do {
                _ = try await TinyASRService.transcribe(at: upload, language: language) { piece in
                    let delta = isFirst ? piece.text : " " + piece.text
                    isFirst = false
                    if format == .json {
                        guard let json = self.jsonString(["text": delta]) else {
                            throw Abort(.internalServerError, reason: "Could not encode TinyASR output")
                        }
                        try await write(self.wrapForSSE(useSSE ? json : json + "\n", enabled: useSSE))
                    } else {
                        try await write(self.wrapForSSE(delta, enabled: useSSE))
                    }
                }
                progress.markComplete()
            } catch {
                // A disconnected or canceled writer cannot receive error/terminal frames.
                if writeFailed || error is CancellationError || Task.isCancelled { throw error }
                req.logger.warning("TinyASR streaming failed")
                let failure = #"{"error":"TinyASR could not transcribe the audio"}"#
                if useSSE {
                    try await write("event: error\n" + self.formatSSEData(failure))
                } else {
                    try await write((format == .json ? failure : "TinyASR could not transcribe the audio") + "\n")
                }
            }

            if useSSE { try await write("event: end\ndata: \n\n") }
        })
        return Response(status: .ok, headers: buildHeaders(useSSE: useSSE, format: format), body: body)
    }

    // MARK: - Routes
    
    private func routes(_ app: Application) throws {
        // Set a high limit for streaming body collection to handle large audio files.
        // Vapor streams requests larger than 16KB to a temporary file on disk by default.
        app.routes.defaultMaxBodySize = "1gb"

        app.get("v1", "models") { [self] _ -> APIModelListResponse in
            let currentProvider = self.modelManager.selectedProvider
            let selectedWhisperID = self.modelManager.selectedModelID
            let resolvedWhisperSelection = selectedWhisperID ?? self.modelManager.availableModels.first?.id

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
                    isDefault: isDefault
                )
            }

            let tinyASR = APIModelResource(
                id: TinyASRService.id, object: "model", ownedBy: "tinyasr", created: 0,
                provider: ModelManager.Provider.tinyasr.rawValue, name: TinyASRService.name,
                type: "audio.transcription", aliases: [TinyASRService.alias], supportsStreaming: true,
                supportsLiveStreaming: true,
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
                    isDefault: currentProvider == .gigaam
                ))
            }
            return APIModelListResponse(object: "list", data: models)
        }

        ASRLiveRoute.register(on: app)

        app.post("v1", "audio", "transcriptions") { [self] req async throws -> Response in
            
            struct WhisperRequest: Content {
                var file: File
                var language: String?
                var prompt: String?
                var response_format: String?
                var stream: Bool?
                var model: String?    // optional model identifier; when absent, use the selected provider
                var diarize: Bool?
            }
            
            let whisperReq = try req.content.decode(WhisperRequest.self)
            let requestedModelID = whisperReq.model?.trimmingCharacters(in: .whitespacesAndNewlines)
            let normalizedModelID = (requestedModelID?.isEmpty ?? true) ? nil : requestedModelID
            await self.transcriptionQueue.waitTurn()
            var queueReleased = false
            let releaseQueue: () -> Void = {
                if queueReleased { return }
                queueReleased = true
                Task {
                    await self.transcriptionQueue.finishTurn()
                }
            }
            var shouldReleaseQueueOnExit = true
            defer {
                if shouldReleaseQueueOnExit {
                    releaseQueue()
                }
            }
            
            // Capture the implicit provider once after acquiring the request's queue turn.
            let selectedProvider = modelManager.selectedProvider
            let isGigaAM = normalizedModelID?.lowercased() == GigaAMTranscriptionService.modelID
                || (normalizedModelID == nil && selectedProvider == .gigaam)
            if isGigaAM, whisperReq.file.data.readableBytes > GigaAMTranscriptionService.maximumUploadBytes {
                throw Abort(.payloadTooLarge, reason: "GigaAM supports uploads up to 32 MiB.")
            }

            // Generate a temporary file path
            let tempDir = FileManager.default.temporaryDirectory
            let fileName = whisperReq.file.filename
            let tempName = isGigaAM
                ? UUID().uuidString + "." + URL(fileURLWithPath: fileName).pathExtension
                : UUID().uuidString + "-" + fileName
            let tempFileURL = tempDir.appendingPathComponent(tempName)

            // Write the file buffer to the temporary path
            try await req.fileio.writeFile(whisperReq.file.data, at: tempFileURL.path)
            
            // Ensure temp file is cleaned on early error paths; disabled for streaming below
            var shouldCleanupTempFileOnExit = true
            let isStreaming = (whisperReq.stream == true)
            if isStreaming && !isGigaAM {
                // Existing streaming responses manage cleanup on completion
                shouldCleanupTempFileOnExit = false
            }
            defer {
                if shouldCleanupTempFileOnExit {
                    try? FileManager.default.removeItem(at: tempFileURL)
                }
            }
            
            let responseFormat: WhisperSubtitleFormatter.ResponseFormat
            do {
                responseFormat = try self.parseResponseFormat(whisperReq.response_format)
            } catch {
                try? FileManager.default.removeItem(at: tempFileURL)
                throw error
            }
            if isGigaAM {
                guard responseFormat == .text || responseFormat == .json,
                      whisperReq.diarize != true,
                      whisperReq.prompt?.isEmpty != false else {
                    throw Abort(.badRequest, reason: "GigaAM supports text/json without prompt or diarization.")
                }
                if let language = whisperReq.language?.lowercased(), !language.isEmpty,
                   !["ru", "ru-ru", "en", "en-us", "en-gb"].contains(language) {
                    throw Abort(.badRequest, reason: "GigaAM supports Russian and English.")
                }
                guard let installation = GigaAMTranscriptionService.Installation.find() else {
                    throw Abort(.serviceUnavailable, reason: "GigaAM worker is not running. See docs/gigaam.md.")
                }
                if isStreaming {
                    shouldReleaseQueueOnExit = false
                    shouldCleanupTempFileOnExit = false
                    return self.streamGigaAM(
                        req, audio: tempFileURL, installation: installation, format: responseFormat,
                        cleanup: {
                            try? FileManager.default.removeItem(at: tempFileURL)
                            releaseQueue()
                        }
                    )
                }
                do {
                    let text = try await GigaAMTranscriptionService.transcribe(tempFileURL, installation: installation)
                    let body = responseFormat == .json ? (self.jsonString(["text": text]) ?? "{}") : text
                    var headers = HTTPHeaders()
                    headers.add(name: "Content-Type", value: self.contentType(for: responseFormat))
                    return Response(status: .ok, headers: headers, body: .init(string: body))
                } catch GigaAMTranscriptionService.Failure.invalidAudio {
                    throw Abort(.badRequest, reason: "GigaAM requires valid audio up to 10 minutes long.")
                } catch GigaAMTranscriptionService.Failure.workerUnavailable {
                    throw Abort(.serviceUnavailable, reason: "GigaAM worker is not reachable.")
                } catch {
                    throw Abort(.internalServerError, reason: "GigaAM inference failed. Check the local installation.")
                }
            }

            let includeDiarization = (whisperReq.diarize == true)

            let useTinyASR = normalizedModelID.map(TinyASRService.matches)
                ?? (selectedProvider == .tinyasr)
            if useTinyASR {
                shouldCleanupTempFileOnExit = true
                guard let language = TinyASRDecoder.Language.parse(whisperReq.language) else {
                    throw Abort(.badRequest, reason: "TinyASR supports English, Russian and Ukrainian")
                }
                guard !includeDiarization else {
                    throw Abort(.badRequest, reason: "TinyASR does not support speaker diarization")
                }
                if isStreaming {
                    guard responseFormat == .text || responseFormat == .json else {
                        throw Abort(.badRequest, reason: "TinyASR streams text and JSON only")
                    }
                    shouldCleanupTempFileOnExit = false
                    shouldReleaseQueueOnExit = false
                    return tinyASRStream(
                        req: req, upload: tempFileURL, language: language, format: responseFormat,
                        releaseQueue: releaseQueue
                    )
                }
                return try await tinyASRBatch(upload: tempFileURL, language: language, format: responseFormat)
            }

            // Resolve Fluid IDs and aliases once, before falling back to the Whisper catalog.
            let requestedFluidModel = normalizedModelID.flatMap { FluidTranscriptionService.modelDescriptor(for: $0) }
            if let requested = normalizedModelID, requestedFluidModel == nil,
               !modelManager.availableModels.contains(where: {
                   $0.id.caseInsensitiveCompare(requested) == .orderedSame ||
                   $0.name.caseInsensitiveCompare(requested) == .orderedSame
               }) {
                let errorBody = "{\"error\": \"Model '\(requested)' is not available\"}"
                var headers = HTTPHeaders()
                headers.add(name: "Content-Type", value: self.contentType(for: .json))
                try? FileManager.default.removeItem(at: tempFileURL)
                return Response(status: .badRequest, headers: headers, body: .init(string: errorBody))
            }

            var provider: Provider
            var whisperModelID: String? = nil
            var fluidModelDescriptor: FluidTranscriptionService.ModelDescriptor?

            if let descriptor = requestedFluidModel {
                provider = .fluid
                fluidModelDescriptor = descriptor
            } else if normalizedModelID == nil,
                      selectedProvider == .fluid {
                provider = .fluid
            } else {
                provider = .whisper
                whisperModelID = normalizedModelID
            }

            var modelPaths: (binPath: URL, encoderDir: URL)? = nil
            if provider == .whisper {
                do {
                    modelPaths = try await self.prepareWhisperModelForRequest(whisperModelID)
                } catch let error as ModelManager.ModelPreparationError {
                    switch error {
                    case .modelNotFound, .noModelSelected:
                        throw Abort(.badRequest, reason: error.localizedDescription)
                    default:
                        throw Abort(.internalServerError, reason: error.localizedDescription)
                    }
                } catch {
                    throw Abort(.internalServerError, reason: "Failed to prepare model: \(error.localizedDescription)")
                }

                if modelPaths == nil {
                    throw Abort(.internalServerError, reason: "Model not configured")
                }
            }

            let fluidLanguage = whisperReq.language
            var cohereLanguage: CohereAsrConfig.Language?
            if provider == .fluid {
                if fluidModelDescriptor == nil {
                    fluidModelDescriptor = self.modelManager.selectedFluidModelDescriptor
                }
                if let cohere = fluidModelDescriptor?.cohereModel {
                    shouldCleanupTempFileOnExit = true
                    guard responseFormat == .text || responseFormat == .json,
                          whisperReq.prompt?.isEmpty != false else {
                        throw Abort(.badRequest, reason: "Cohere supports text/json without prompt.")
                    }
                    do {
                        cohereLanguage = try CohereTranscriptionService.language(for: fluidLanguage)
                    } catch {
                        throw Abort(.badRequest, reason: "Unsupported Cohere transcription language.")
                    }
                    if isStreaming {
                        shouldCleanupTempFileOnExit = false
                    } else {
                        let result: FluidTranscriptionService.TranscriptionResult
                        do {
                            result = try await CohereTranscriptionService.transcribe(
                                tempFileURL, model: cohere, language: cohereLanguage,
                                includeDiarization: includeDiarization && responseFormat == .json
                            )
                        } catch CohereTranscriptionService.Failure.invalidAudio {
                            throw Abort(.badRequest, reason: "Cohere requires valid audio up to 10 minutes long.")
                        } catch {
                            req.logger.warning("Cohere transcription failed", metadata: ["error": "\(error)"])
                            throw Abort(.internalServerError, reason: "Cohere transcription failed.")
                        }
                        let body = responseFormat == .text
                            ? result.text
                            : (self.jsonString(self.fluidJSONPayload(result, includeDiarization: includeDiarization))
                                ?? "{\"error\":\"Failed to encode JSON response\"}")
                        var headers = HTTPHeaders()
                        headers.add(name: "Content-Type", value: self.contentType(for: responseFormat))
                        return Response(status: .ok, headers: headers, body: .init(string: body))
                    }
                }
                if fluidModelDescriptor?.id == NemotronTranscriptionService.unifiedModelID,
                   NemotronTranscriptionService.unifiedLanguage(fluidLanguage) == nil {
                    // Streaming has not started; let the route's defer remove the upload.
                    shouldCleanupTempFileOnExit = true
                    throw Abort(.badRequest, reason: "Unsupported language for Nemotron Labs Unified ASR")
                }
            }

            let progressModelName: String? = {
                switch provider {
                case .whisper:
                    return self.modelManager.selectedModelName
                case .fluid:
                    return fluidModelDescriptor?.displayName
                        ?? self.modelManager.selectedFluidModelDescriptor.displayName
                }
            }()

            if whisperReq.stream == true {
                // Check if client supports SSE
                let useSSE = self.supportsSSE(req)
                shouldReleaseQueueOnExit = false
                // Choose the appropriate streaming method based on format
                switch responseFormat {
                case .srt, .vtt, .verboseJson:
                    guard provider == .whisper else {
                        // FluidAudio currently supports streaming only for text/json
                        let errorBody = "{\"error\": \"FluidAudio provider supports only text/json for streaming\"}"
                        var headers = HTTPHeaders()
                        headers.add(name: "Content-Type", value: self.contentType(for: .json))
                        try? FileManager.default.removeItem(at: tempFileURL)
                        releaseQueue()
                        return Response(status: .badRequest, headers: headers, body: .init(string: errorBody))
                    }
                    // Timestamp streaming mode
                    var segmentCounter = 0
                    let body = Response.Body(stream: { streamWriter in
                        if useSSE {
                            let prelude = ":ok\n\n"
                            var buffer = req.byteBufferAllocator.buffer(capacity: prelude.utf8.count)
                            buffer.writeString(prelude)
                            streamWriter.write(.buffer(buffer), promise: nil)
                        }
                        let success = WhisperTranscriptionService.transcribeAudioStreamWithTimestamps(
                            at: tempFileURL,
                            language: whisperReq.language,
                            prompt: whisperReq.prompt,
                            modelPaths: modelPaths,
                            modelName: progressModelName,
                            onSegment: { segment in
                                req.eventLoop.execute {
                                    segmentCounter += 1
                                    let output: String
                                    switch responseFormat {
                                    case .srt:
                                        let startTime = WhisperTranscriptionService.formatSRTTimestamp(segment.startTime)
                                        let endTime = WhisperTranscriptionService.formatSRTTimestamp(segment.endTime)
                                        let text = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                        output = "\(segmentCounter)\n\(startTime) --> \(endTime)\n\(text)\n\n"
                                    case .vtt:
                                        if segmentCounter == 1 {
                                            // Add VTT header only for first segment
                                            let startTime = WhisperTranscriptionService.formatVTTTimestamp(segment.startTime)
                                            let endTime = WhisperTranscriptionService.formatVTTTimestamp(segment.endTime)
                                            let text = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                            output = "WEBVTT\n\n\(startTime) --> \(endTime)\n\(text)\n\n"
                                        } else {
                                            let startTime = WhisperTranscriptionService.formatVTTTimestamp(segment.startTime)
                                            let endTime = WhisperTranscriptionService.formatVTTTimestamp(segment.endTime)
                                            let text = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                            output = "\(startTime) --> \(endTime)\n\(text)\n\n"
                                        }
                                    case .verboseJson:
                                        let segmentDict: [String: Any] = [
                                            "start": segment.startTime,
                                            "end": segment.endTime,
                                            "text": segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                        ]
                                        output = (self.jsonString(segmentDict) ?? "") + "\n"
                                    default:
                                        output = segment.text
                                    }
                                    
                                    // Format output based on streaming method
                                    self.writeChunk(output, req: req, useSSE: useSSE) { buffer in
                                        streamWriter.write(.buffer(buffer), promise: nil)
                                    }
                                    
                                    // Chunk written
                                }
                            },
                            onCompletion: {
                                self.finishStream(
                                    req: req, useSSE: useSSE, writer: streamWriter,
                                    upload: tempFileURL, releaseQueue: releaseQueue
                                )
                            }
                        )
                        if !success {
                            self.finishStream(
                                req: req, useSSE: useSSE, writer: streamWriter,
                                upload: tempFileURL, releaseQueue: releaseQueue
                            )
                        }
                    })
                    let headers = self.buildHeaders(useSSE: useSSE, format: responseFormat)
                    return Response(status: .ok, headers: headers, body: body)
                case .json, .text:
                    // Streaming contract: send chunks as they are ready.
                    // Most FluidAudio models send one final chunk; Unified can supply text deltas.
                    let body = Response.Body(stream: { streamWriter in
                        if useSSE {
                            let prelude = ":ok\n\n"
                            var buffer = req.byteBufferAllocator.buffer(capacity: prelude.utf8.count)
                            buffer.writeString(prelude)
                            streamWriter.write(.buffer(buffer), promise: nil)
                        }
                        switch provider {
                        case .whisper:
                            let success = WhisperTranscriptionService.transcribeAudioStream(
                                at: tempFileURL,
                                language: whisperReq.language,
                                prompt: whisperReq.prompt,
                                modelPaths: modelPaths,
                                modelName: progressModelName,
                                onSegment: { segment in
                                    req.eventLoop.execute {
                                        let output: String
                                        switch responseFormat {
                                        case .json:
                                            let jsonSegment = ["text": segment]
                                            output = (self.jsonString(jsonSegment) ?? "") + "\n"
                                        default: // text
                                            output = segment
                                        }

                                        // Format output based on streaming method
                                        self.writeChunk(output, req: req, useSSE: useSSE) { buffer in
                                            streamWriter.write(.buffer(buffer), promise: nil)
                                        }

                                        // Regular chunk written
                                    }
                                },
                                onCompletion: {
                                    self.finishStream(
                                        req: req, useSSE: useSSE, writer: streamWriter,
                                        upload: tempFileURL, releaseQueue: releaseQueue
                                    )
                                }
                            )
                            if !success {
                                self.finishStream(
                                    req: req, useSSE: useSSE, writer: streamWriter,
                                    upload: tempFileURL, releaseQueue: releaseQueue
                                )
                            }
                        case .fluid:
                            Task {
                                let descriptor = fluidModelDescriptor ?? self.modelManager.selectedFluidModelDescriptor
                                let activeModelName = progressModelName ?? descriptor.displayName
                                let progressTracker = ProgressTracker(modelName: activeModelName)
                                let selectedLanguage = fluidLanguage
                                defer {
                                    self.finishStream(
                                        req: req, useSSE: useSSE, writer: streamWriter,
                                        upload: tempFileURL, releaseQueue: releaseQueue
                                    )
                                }

                                func writeFluidChunk(_ output: String) {
                                    req.eventLoop.execute {
                                        self.writeChunk(output, req: req, useSSE: useSSE) { buffer in
                                            streamWriter.write(.buffer(buffer), promise: nil)
                                        }
                                    }
                                }

                                if let cohere = descriptor.cohereModel {
                                    do {
                                        let result = try await CohereTranscriptionService.transcribe(
                                            tempFileURL, model: cohere, language: cohereLanguage,
                                            includeDiarization: includeDiarization && responseFormat == .json
                                        )
                                        let output = responseFormat == .json
                                            ? (self.jsonString(self.fluidJSONPayload(
                                                result, includeDiarization: includeDiarization
                                            )) ?? "{\"error\":\"Failed to encode JSON response\"}") + "\n"
                                            : result.text + "\n"
                                        writeFluidChunk(output)
                                        progressTracker.markComplete()
                                    } catch {
                                        req.logger.warning("Cohere transcription failed", metadata: ["error": "\(error)"])
                                        writeFluidChunk("{\"error\":\"Cohere transcription failed\"}\n")
                                    }
                                    return
                                }

                                if descriptor.id == NemotronTranscriptionService.unifiedModelID,
                                   !includeDiarization {
                                    let ok = await NemotronTranscriptionService.streamUnified(
                                        at: tempFileURL, language: selectedLanguage
                                    ) { delta in
                                        let output = responseFormat == .json
                                            ? (self.jsonString(["text": delta]) ?? "") + "\n" : delta
                                        writeFluidChunk(output)
                                    }
                                    if ok {
                                        progressTracker.markComplete()
                                    } else {
                                        writeFluidChunk("{\"error\":\"Nemotron Unified streaming failed\"}\n")
                                    }
                                    return
                                }

                                if let result = await FluidTranscriptionService.transcribeAudio(
                                    at: tempFileURL,
                                    language: selectedLanguage,
                                    model: descriptor,
                                    includeDiarization: includeDiarization
                                ) {
                                    let trimmed = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                    let output: String
                                    switch responseFormat {
                                    case .json:
                                        var jsonResponse: [String: Any] = trimmed.isEmpty
                                            ? ["error": "Empty transcription", "text": ""]
                                            : ["text": trimmed]

                                        if includeDiarization {
                                            jsonResponse["speaker_segments"] = self.serializeSpeakerSegments(result.speakerSegments)
                                        }

                                        if let jsonData = try? JSONSerialization.data(withJSONObject: jsonResponse),
                                           let jsonString = String(data: jsonData, encoding: .utf8) {
                                            output = jsonString + "\n"
                                        } else {
                                            output = "{\"error\":\"Failed to encode JSON response\"}\n"
                                        }
                                    default:
                                        output = trimmed.isEmpty ? "No speech detected\n" : (trimmed + "\n")
                                    }
                                    progressTracker.markComplete()

                                    writeFluidChunk(output)
                                } else {
                                    let errorJSON = "{\"error\": \"Transcription failed\"}\n"
                                    writeFluidChunk(errorJSON)
                                }
                            }
                        }
                    })
                    let headers = self.buildHeaders(useSSE: useSSE, format: responseFormat)
                    return Response(status: .ok, headers: headers, body: body)
                }
            } else {
                // Non-streaming case - determine which transcription method to use
                let responseBody: String
                let contentType: String
                
                // Handle subtitle formats that need timestamps
                switch responseFormat {
                case .srt, .vtt, .verboseJson:
                    switch provider {
                    case .whisper:
                        if let segments = WhisperTranscriptionService.transcribeAudioWithTimestamps(
                            at: tempFileURL,
                            language: whisperReq.language,
                            prompt: whisperReq.prompt,
                            modelPaths: modelPaths,
                            modelName: progressModelName
                        ) {
                            switch responseFormat {
                            case .srt:
                                responseBody = WhisperTranscriptionService.formatAsSRT(segments: segments)
                                contentType = self.contentType(for: .srt)
                            case .vtt:
                                responseBody = WhisperTranscriptionService.formatAsVTT(segments: segments)
                                contentType = self.contentType(for: .vtt)
                            case .verboseJson:
                                responseBody = WhisperTranscriptionService.formatAsVerboseJSON(segments: segments)
                                contentType = self.contentType(for: .verboseJson)
                            default:
                                responseBody = "{\"error\": \"Unsupported response format\"}"
                                contentType = self.contentType(for: .json)
                            }
                        } else {
                            responseBody = "{\"error\": \"Failed to transcribe audio with timestamps\"}"
                            contentType = self.contentType(for: .json)
                        }
                    case .fluid:
                        let descriptor = fluidModelDescriptor ?? self.modelManager.selectedFluidModelDescriptor
                        let activeModelName = progressModelName ?? descriptor.displayName
                        let progressTracker = ProgressTracker(modelName: activeModelName)

                        if let result = await FluidTranscriptionService.transcribeAudio(
                            at: tempFileURL,
                            language: fluidLanguage,
                            model: descriptor,
                            includeDiarization: includeDiarization
                        ) {
                            progressTracker.markComplete()
                            switch responseFormat {
                            case .srt:
                                responseBody = WhisperTranscriptionService.formatAsSRT(segments: result.segments)
                                contentType = self.contentType(for: .srt)
                            case .vtt:
                                responseBody = WhisperTranscriptionService.formatAsVTT(segments: result.segments)
                                contentType = self.contentType(for: .vtt)
                            case .verboseJson:
                                if let verbose = self.verboseJSON(for: result, includeDiarization: includeDiarization) {
                                    responseBody = verbose
                                    contentType = self.contentType(for: .verboseJson)
                                } else {
                                    responseBody = "{\"error\": \"Failed to create verbose JSON response.\"}"
                                    contentType = self.contentType(for: .json)
                                }
                            default:
                                responseBody = "{\"error\": \"Unsupported response format\"}"
                                contentType = self.contentType(for: .json)
                            }
                        } else {
                            responseBody = "{\"error\": \"Transcription failed\"}"
                            contentType = self.contentType(for: .json)
                        }
                    }
                case .json, .text:
                    // Handle regular formats (json, text)
                    switch provider {
                    case .whisper:
                        if let transcription = WhisperTranscriptionService.transcribeAudio(
                            at: tempFileURL,
                            language: whisperReq.language,
                            prompt: whisperReq.prompt,
                            modelPaths: modelPaths,
                            modelName: progressModelName
                        ) {
                            switch responseFormat {
                            case .json:
                                let jsonResponse = ["text": transcription]
                                if let jsonData = try? JSONSerialization.data(withJSONObject: jsonResponse),
                                   let jsonString = String(data: jsonData, encoding: .utf8) {
                                    responseBody = jsonString
                                    contentType = self.contentType(for: .json)
                                } else {
                                    responseBody = "{\"error\": \"Failed to create JSON response.\"}"
                                    contentType = self.contentType(for: .json)
                                }
                            case .text:
                                responseBody = transcription
                                contentType = self.contentType(for: .text)
                            default:
                                responseBody = "Unsupported response format"
                                contentType = self.contentType(for: .text)
                            }
                        } else {
                            responseBody = "{\"error\": \"Transcription failed\"}"
                            contentType = self.contentType(for: .json)
                        }
                    case .fluid:
                        let descriptor = fluidModelDescriptor ?? self.modelManager.selectedFluidModelDescriptor
                        let activeModelName = progressModelName ?? descriptor.displayName
                        let progressTracker = ProgressTracker(modelName: activeModelName)
                        
                        if let result = await FluidTranscriptionService.transcribeAudio(
                            at: tempFileURL,
                            language: fluidLanguage,
                            model: descriptor,
                            includeDiarization: includeDiarization
                        ) {
                            progressTracker.markComplete()
                            switch responseFormat {
                            case .json:
                                let jsonResponse = self.fluidJSONPayload(result, includeDiarization: includeDiarization)
                                if let jsonData = try? JSONSerialization.data(withJSONObject: jsonResponse),
                                   let jsonString = String(data: jsonData, encoding: .utf8) {
                                    responseBody = jsonString
                                    contentType = self.contentType(for: .json)
                                } else {
                                    responseBody = "{\"error\": \"Failed to create JSON response.\"}"
                                    contentType = self.contentType(for: .json)
                                }
                            case .text:
                                responseBody = result.text
                                contentType = self.contentType(for: .text)
                            default:
                                responseBody = "Unsupported response format"
                                contentType = self.contentType(for: .text)
                            }
                        } else {
                            responseBody = "{\"error\": \"Transcription failed\"}"
                            contentType = self.contentType(for: .json)
                        }
                    }
                }
                
                var headers = HTTPHeaders()
                headers.add(name: "Content-Type", value: contentType)
                
                let response = Response(status: .ok, headers: headers, body: .init(string: responseBody))
                try? FileManager.default.removeItem(at: tempFileURL) // Clean up
                return response
            }
        }
    }
}
