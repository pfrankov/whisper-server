import Foundation
import FluidAudio
import Vapor

/// macOS engine registry. The HTTP and WebSocket adapters share one admission limit.
enum MacLiveASR {
    static let sessions = LiveSessionLimit()

    static let catalog = LiveModelCatalog(defaultModelID: TinyASRService.id) { model, language, diarize in
        let selection = try select(model: model, language: language, diarize: diarize)
        return LiveModel(
            id: selection.id, heavy: selection.heavy, downloadsMissingAssets: selection.downloadsMissingAssets,
            checkAvailability: { selection.available },
            createSession: { try await selection.createSession() }
        )
    }

    private enum Selection: Sendable {
        case tiny(TinyASRDecoder.Language, Bool)
        case nemotron(String, NemotronTranscriptionService.Variant, String?)
        case gigaam
        case cohereNano(String, CohereAsrConfig.Language?)

        var heavy: Bool {
            if case .tiny(let language, let speakers) = self { return speakers || language.pack?.bundled == false }
            return true
        }

        var id: String {
            switch self {
            case .tiny: return TinyASRService.id
            case .gigaam: return GigaAMTranscriptionService.modelID
            case .nemotron(let id, _, _), .cohereNano(let id, _): return id
            }
        }

        var downloadsMissingAssets: Bool {
            switch self {
            case .cohereNano, .nemotron: return true
            case .tiny(let language, let speakers):
                return (speakers || language.pack?.bundled == false) && !TinyASRService.resources.offline
            case .gigaam: return false
            }
        }

        var available: Bool {
            switch self {
            case .tiny(let language, let speakers):
                return TinyASRService.hasBundledAssets && TinyASRService.resources.available(language, speakers: speakers)
            case .gigaam: return GigaAMTranscriptionService.Installation.find()?.livePort != nil
            case .nemotron(_, let variant, let language):
                return NemotronLiveSession.isAvailable(variant: variant, language: language)
            case .cohereNano: return CohereLiveSession.isCached()
            }
        }

        func createSession() async throws -> any LiveASRSession {
            switch self {
            case .tiny(let language, let speakers):
                return try await TinyASRLiveSession(TinyASRService.liveSession(language: language),
                                                    speakers: speakers ? TinyASRService.resources : nil)
            case .nemotron(_, let variant, let language):
                return try await NemotronTranscriptionService.withCacheAccess(variant) {
                    if !available {
                        try await NemotronTranscriptionService.prepare(
                            variant, language: language, streamingUnified: true
                        )
                        try Task.checkCancellation()
                    }
                    return try await NemotronLiveSession.make(variant: variant, language: language)
                }
            case .gigaam:
                guard let installation = GigaAMTranscriptionService.Installation.find(),
                      installation.livePort != nil else {
                    throw Abort(.serviceUnavailable, reason: "Start the GigaAM worker with live support first")
                }
                return try await GigaAMLiveSession.make(installation: installation)
            case .cohereNano(_, let language):
                return try await CohereLiveSession.make(language: language)
            }
        }
    }

    private static func select(model rawModel: String?, language rawLanguage: String?, diarize: Bool) throws -> Selection {
        let language = ASRLanguage.normalize(rawLanguage)
        let trimmed = rawModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        let model = (trimmed?.isEmpty == false ? trimmed : nil) ?? TinyASRService.id
        if TinyASRService.matches(model) {
            guard let parsed = TinyASRDecoder.Language.parse(language) else {
                throw Abort(.badRequest, reason: "Unsupported TinyASR language")
            }
            return .tiny(parsed, diarize)
        }
        guard !diarize else { throw Abort(.badRequest, reason: "Live speaker labels require TinyASR") }

        if model.lowercased() == GigaAMTranscriptionService.modelID {
            guard GigaAMTranscriptionService.supportsLanguage(language) else {
                throw Abort(.badRequest, reason: "GigaAM live supports Russian and English")
            }
            return .gigaam
        }

        guard let descriptor = FluidTranscriptionService.modelDescriptor(for: model),
              descriptor.supportsLiveStreaming else {
            throw Abort(.badRequest, reason: "The selected model does not support live audio")
        }
        if descriptor.cohereModel == .transcribe2Nano {
            let parsed: CohereAsrConfig.Language?
            do {
                parsed = try CohereTranscriptionService.language(for: language)
            } catch {
                throw Abort(.badRequest, reason: "Unsupported Cohere transcription language.")
            }
            return .cohereNano(descriptor.id, parsed)
        }

        if let variant = NemotronTranscriptionService.variant(forModelID: descriptor.id) {
            guard NemotronLiveSession.supports(variant: variant, language: language) else {
                throw Abort(.badRequest, reason: "Unsupported language for the selected live model")
            }
            return .nemotron(descriptor.id, variant, language)
        }
        throw Abort(.badRequest, reason: "The selected model does not support live audio")
    }
}
