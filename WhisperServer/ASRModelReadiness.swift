import Foundation
import FluidAudio
import Vapor

extension ASRModelReadiness {
    private enum Target {
        case live(LiveModel)
        case tiny(TinyASRDecoder.Profile)
        case gigaam
        case fluid(FluidTranscriptionService.ModelDescriptor)
        case whisper(String)

        var id: String {
            switch self {
            case .live(let selection): return selection.id
            case .tiny(let profile): return profile.modelID
            case .gigaam: return GigaAMTranscriptionService.modelID
            case .fluid(let descriptor): return descriptor.id
            case .whisper(let id): return id
            }
        }
    }

    static func defaults(for models: ModelManager) -> Defaults {
        let file: String?
        switch models.selectedProvider {
        case .whisper: file = models.selectedModelID ?? models.availableModels.first?.id
        case .fluid: file = models.selectedFluidModelDescriptor.id
        case .tinyasr: file = TinyASRService.id
        case .gigaam: file = GigaAMTranscriptionService.modelID
        }
        return Defaults(batch: file, fileStream: file, live: MacLiveASR.catalog.defaultModelID)
    }

    static func register(on app: Application, models: ModelManager) {
        let routes = app.grouped("v1", "audio", "transcriptions")
        routes.get("status") { request async throws -> Status in
            let options = try request.query.decode(Options.self)
            let mode = options.mode ?? .batch
            let target = try resolve(options, mode: mode, models: models)
            return await status(target, options: options, mode: mode, models: models)
        }
    }

    private static func resolve(_ options: Options, mode: Mode, models: ModelManager) throws -> Target {
        let language = ASRLanguage.normalize(options.language)
        if mode == .live {
            return .live(try MacLiveASR.catalog.resolve(options.model, language, options.diarize == true))
        }
        let trimmed = options.model?.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let id = (trimmed?.isEmpty == false ? trimmed : nil) ?? defaults(for: models).batch else {
            throw Abort(.badRequest, reason: "No model selected")
        }
        if let descriptor = FluidTranscriptionService.modelDescriptor(for: id) {
            try ASRAPICapabilities.fluid(descriptor).validateLanguage(language, model: descriptor)
            return .fluid(descriptor)
        }
        if TinyASRService.fileProfile(id) != nil || id == TinyASRService.diarizationAlias || id == TinyASRService.transcriptionAlias {
            guard TinyASRDecoder.Language.parse(language) != nil else {
                throw Abort(.badRequest, reason: "Unsupported TinyASR language")
            }
            return .tiny(TinyASRService.fileProfile(id) ?? .quality)
        }
        guard options.diarize != true else {
            throw Abort(.badRequest, reason: "The selected model does not support diarization")
        }
        if id.lowercased() == GigaAMTranscriptionService.modelID {
            guard GigaAMTranscriptionService.supportsLanguage(language) else {
                throw Abort(.badRequest, reason: "GigaAM supports Russian and English")
            }
            return .gigaam
        }
        guard let model = models.availableModels.first(where: { model in
            model.id.caseInsensitiveCompare(id) == .orderedSame || model.name.caseInsensitiveCompare(id) == .orderedSame
        }) else {
            throw Abort(.badRequest, reason: "The selected model is not available")
        }
        return .whisper(model.id)
    }

    private static func status(
        _ target: Target, options: Options, mode: Mode, models: ModelManager
    ) async -> Status {
        let available: Bool
        let resident: Bool?
        var backend: String?
        switch target {
        case .live(let selection):
            if selection.id == TinyASRService.id {
                let verified = await TinyASRService.resources.verified(
                    TinyASRDecoder.Language.parse(options.language) ?? .auto, speakers: options.diarize == true
                )
                available = selection.available && verified
                let loaded = await TinyASRService.isResident
                resident = available && loaded
                backend = "cpu"
            } else {
                available = selection.available
                resident = nil
            }
        case .tiny(let profile):
            let language = TinyASRDecoder.Language.parse(options.language) ?? .auto
            let speakers = options.diarize == true || options.model == TinyASRService.diarizationAlias
            let verified = await TinyASRService.resources.verified(language, speakers: speakers)
            available = TinyASRService.hasBundledAssets && verified
            backend = await TinyASRService.fileBackend(for: profile)
            resident = available && backend != nil
        case .gigaam:
            available = GigaAMTranscriptionService.Installation.find() != nil
            resident = nil
        case .whisper(let id):
            available = models.localWhisperPaths(modelID: id) != nil
            resident = nil
        case .fluid(let descriptor):
            if let model = descriptor.cohereModel {
                available = CohereTranscriptionService.isCached(model)
            } else if let variant = NemotronTranscriptionService.variant(forModelID: descriptor.id) {
                available = NemotronTranscriptionService.hasFileAssets(
                    variant, language: ASRLanguage.normalize(options.language),
                    streamingUnified: mode == .fileStream && options.diarize != true
                )
            } else if let version = descriptor.parakeetVersion {
                available = AsrModels.modelsExist(
                    at: FluidTranscriptionService.cacheDirectory(for: version), version: version
                )
            } else {
                available = false
            }
            resident = nil
        }
        return Status(
            model: target.id, mode: mode, availability: available ? .local : .missing,
            resident: resident, device: backend.map { $0 == "cpu" ? "cpu" : "gpu" }, backend: backend
        )
    }
}
