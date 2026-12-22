import Foundation
import NIOCore
import Vapor

enum HeadlessServer {
    static func run(host: String, port: Int, decoder: TinyASRDecoder, engine: RecognitionEngine, selected: FileModel) async throws {
        if selected == .gigaAM && !GigaAMTranscriptionService.available {
            throw Command.Invalid("Start the GigaAM worker and set GIGAAM_ROOT.")
        }
        if selected.usesWorker && !selected.available {
            throw Command.Invalid("Install the requested model with scripts/setup_runtime.py and set WHISPER_RUNTIME_DIR.")
        }
        let key = ProcessInfo.processInfo.environment["WHISPER_API_KEY"]
        if let key, key.isEmpty || key.utf8.count > 128 || !key.utf8.allSatisfy({ (33...126).contains($0) }) {
            throw Command.Invalid("WHISPER_API_KEY must contain 1 to 128 printable ASCII characters without spaces.")
        }
        let environment = Environment(name: "production", arguments: ["whisper-server", "serve"])
        let app = try await Application.make(environment)
        app.http.server.configuration.hostname = host
        app.http.server.configuration.port = port
        app.middleware.use(OpenAIAudioErrorMiddleware())
        app.middleware.use(APIKeyAuthMiddleware(isRequired: { key != nil }, currentKey: { key }))
        register(on: app, decoder: decoder, engine: engine, selected: selected)
        let upgrade = Task(priority: .utility) {
            let turbo = ModelAsset.whisperTurbo
            guard !engine.offline,
                  FileManager.default.fileExists(atPath: engine.directory.appendingPathComponent(turbo.filename).path)
            else { return }
            do {
                _ = try await turbo.prepare(in: engine.directory, offline: false, existingOnly: true)
            } catch {
                if !Task.isCancelled { app.logger.warning("Whisper Turbo update deferred: \(error.localizedDescription)") }
            }
        }
        func stop() async throws {
            upgrade.cancel()
            try await app.asyncShutdown()
            await engine.shutdown()
        }
        do {
            try await app.execute()
        } catch {
            try await stop()
            if let failure = error as? IOError, failure.errnoCode == EADDRINUSE {
                throw Command.Invalid("Address already in use at \(host):\(port). Choose another port with --port.")
            }
            throw error
        }
        try await stop()
    }

    private static func resolve(model: String?, language: String?) throws -> TinyASRDecoder.Language {
        let name = model?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard name.isEmpty || TinyASRService.matches(name) else {
            throw Abort(.badRequest, reason: "The selected model is not available")
        }
        guard let parsed = TinyASRDecoder.Language.parse(language) else {
            throw Abort(.badRequest, reason: "Unsupported TinyASR language")
        }
        return parsed
    }

    private static func register(on app: Application, decoder: TinyASRDecoder, engine: RecognitionEngine, selected: FileModel) {
        let id = TinyASRService.id
        @Sendable func tinyBackend(_ profile: TinyASRDecoder.Profile) -> ComputeBackend? {
            decoder.residentBackend(for: profile).flatMap(ComputeBackend.init(rawValue:))
        }
        app.get("v1", "models") { _ async -> APIModelListResponse in
            var active = await engine.backends()
            active[.tinyASR] = tinyBackend(.quality)
            active[.tinyASRFast] = tinyBackend(.fast)
            let models = FileModel.allCases.filter(\.available)
            return APIModelListResponse(
                object: "list", data: models.map { model in
                    var item = model.resource(selected: selected)
                    item.device = active[model]?.device
                    item.backend = active[model]?.rawValue
                    return item
                },
                defaults: .init(batch: selected.rawValue, fileStream: selected.rawValue, live: id), stream_event_formats: ["openai"]
            )
        }
        app.get("v1", "audio", "transcriptions", "status") { request async throws -> ASRModelReadiness.Status in
            let options = try request.query.decode(ASRModelReadiness.Options.self)
            let mode = options.mode ?? .batch
            let name = options.model?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let defaultID = mode == .live ? id : selected.rawValue
            let alias = name == TinyASRService.diarizationAlias && mode != .live
            let requestID = alias || (name == TinyASRService.transcriptionAlias && mode != .live)
                ? TinyASRService.id : (name.isEmpty ? defaultID : name)
            guard let model = FileModel(id: requestID),
                  mode != .live || model.capabilities.liveAudio else {
                throw Abort(.badRequest, reason: "Model not available for this mode")
            }
            let supportsSpeakers = mode == .live ? model.capabilities.liveDiarization
                : !model.capabilities.diarizationFormats.isEmpty
            if options.diarize == true && !supportsSpeakers {
                throw Abort(.badRequest, reason: "Diarization is not supported for this model and mode")
            }
            do { try model.validate(language: ASRLanguage.normalize(options.language)) }
            catch { throw Abort(.badRequest, reason: error.localizedDescription) }
            let backend: ComputeBackend?
            if let profile = model.tinyProfile, mode != .live {
                backend = tinyBackend(profile)
            } else {
                backend = await engine.backends(live: mode == .live)[model]
            }
            let local: Bool
            if model.tinyProfile != nil, let language = TinyASRDecoder.Language.parse(options.language) {
                local = await decoder.resources.verified(language, speakers: options.diarize == true || alias)
            } else {
                local = await model.asset?.present(in: engine.directory) ?? model.available
            }
            return .init(model: model.rawValue, mode: mode, availability: local ? .local : .missing,
                         resident: local && backend != nil, device: backend?.device, backend: backend?.rawValue)
        }
        let catalog = LiveModelCatalog(defaultModelID: id) { model, language, diarize in
            let model = model?.trimmingCharacters(in: .whitespacesAndNewlines)
            if diarize, let model, !model.isEmpty, !TinyASRService.matches(model) {
                throw Abort(.badRequest, reason: "Live speaker labels require TinyASR")
            }
            if let name = model, let choice = FileModel(id: name), choice.usesWorker, choice.capabilities.liveAudio {
                let code = ASRLanguage.normalize(language)
                do { try choice.validate(language: code) }
                catch { throw Abort(.badRequest, reason: error.localizedDescription) }
                return LiveModel(
                    id: choice.rawValue, heavy: true, downloadsMissingAssets: false,
                    checkAvailability: { choice.available },
                    createSession: { try await engine.makeLiveSession(model: choice, language: code) }
                )
            }
            if let model, FileModel(id: model) == .gigaAM {
                guard GigaAMTranscriptionService.supportsLanguage(ASRLanguage.normalize(language)) else {
                    throw Abort(.badRequest, reason: "GigaAM supports Russian and English.")
                }
                return LiveModel(
                    id: FileModel.gigaAM.rawValue, heavy: true, downloadsMissingAssets: false,
                    checkAvailability: { GigaAMTranscriptionService.available },
                    createSession: { try await GigaAMTranscriptionService.session() }
                )
            }
            let parsed = try resolve(model: model, language: language)
            return LiveModel(
                id: id, heavy: diarize || parsed.pack?.bundled == false, downloadsMissingAssets: !engine.offline,
                checkAvailability: { decoder.resources.available(parsed, speakers: diarize) },
                createSession: {
                    try await TinyASRLiveSession(decoder.liveSession(language: parsed),
                                                 speakers: diarize ? decoder.resources : nil)
                }
            )
        }
        let sessions = LiveSessionLimit()
        ASRLiveRoute.register(on: app, catalog: catalog, sessions: sessions)
        OpenAIRealtimeTranscription.register(on: app, catalog: catalog, sessions: sessions)
        FileTranscription.register(on: app, decoder: decoder, engine: engine, selected: selected)
    }
}
