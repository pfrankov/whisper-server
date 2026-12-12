import Foundation
import NIOCore
import Vapor

enum HeadlessServer {
    static func run(host: String, port: Int, decoder: TinyASRDecoder, engine: CPURecognition, selected: FileModel) async throws {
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
        do {
            try await app.execute()
        } catch {
            try await app.asyncShutdown()
            if let failure = error as? IOError, failure.errnoCode == EADDRINUSE {
                throw Command.Invalid("Address already in use at \(host):\(port). Choose another port with --port.")
            }
            throw error
        }
        try await app.asyncShutdown()
    }

    private static func resolve(model: String?, language: String?) throws -> TinyASRDecoder.Language {
        let name = model?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard name.isEmpty || TinyASRService.matches(name) else {
            throw Abort(.badRequest, reason: "The selected model is not available")
        }
        guard let parsed = TinyASRDecoder.Language.parse(language) else {
            throw Abort(.badRequest, reason: "TinyASR supports English, Russian and Ukrainian")
        }
        return parsed
    }

    private static func register(on app: Application, decoder: TinyASRDecoder, engine: CPURecognition, selected: FileModel) {
        let id = TinyASRService.id
        app.get("v1", "models") { _ -> APIModelListResponse in
            APIModelListResponse(
                object: "list", data: FileModel.allCases.map { $0.resource(selected: selected) },
                defaults: .init(batch: selected.rawValue, fileStream: selected.rawValue, live: id), stream_event_formats: ["openai"]
            )
        }
        app.get("v1", "audio", "transcriptions", "status") { request async throws -> ASRModelReadiness.Status in
            let options = try request.query.decode(ASRModelReadiness.Options.self)
            guard options.diarize != true else { throw Abort(.badRequest, reason: "Diarization is not supported") }
            let mode = options.mode ?? .batch
            let name = options.model?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let defaultID = mode == .live ? id : selected.rawValue
            guard let model = FileModel(id: name.isEmpty ? defaultID : name),
                  mode != .live || model.capabilities.liveAudio else {
                throw Abort(.badRequest, reason: "Model not available for this mode")
            }
            do { try model.validate(language: ASRLanguage.normalize(options.language)) }
            catch { throw Abort(.badRequest, reason: error.localizedDescription) }
            let resident = await engine.resident
            let local = model.asset?.present(in: engine.directory) ?? true
            return .init(model: model.rawValue, mode: mode, availability: local ? .local : .missing,
                         resident: model == .tinyASR || resident == model)
        }
        let catalog = LiveModelCatalog(defaultModelID: id) { model, language in
            let parsed = try resolve(model: model, language: language)
            return LiveModel(
                id: id, heavy: false, downloadsMissingAssets: false,
                checkAvailability: { true },
                createSession: { TinyASRLiveSession(try decoder.liveSession(language: parsed)) }
            )
        }
        let sessions = LiveSessionLimit()
        ASRLiveRoute.register(on: app, catalog: catalog, sessions: sessions)
        OpenAIRealtimeTranscription.register(on: app, catalog: catalog, sessions: sessions)
        FileTranscription.register(on: app, decoder: decoder, engine: engine, selected: selected)
    }
}
