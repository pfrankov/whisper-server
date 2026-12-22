import Foundation
import CWhisper
import Vapor

enum FileModel: String, CaseIterable, Sendable {
    case tinyASR = "tinyasr-en-ru-uk"
    case tinyASRFast = "tinyasr-fast"
    case whisperTiny = "tiny-q5_1"
    case whisperMedium = "medium-q5_0"
    case whisperTurbo = "large-v3-turbo-q5_0"
    case gigaAM = "gigaam-v4-rnnt"
    case cohere = "cohere-transcribe-2.0"
    case cohereNano = "cohere-transcribe-2.0-nano"
    case unified = "nemotron-labs-unified-asr-0.6b"
    case nemotronEN = "nemotron-speech-streaming-en-0.6b"
    case nemotronMulti = "nemotron-3.5-asr-streaming-multilingual-0.6b"
    case parakeetV2 = "parakeet-tdt-0.6b-v2"
    case parakeet = "parakeet-tdt-0.6b-v3"

    init?(id: String) {
        let id = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if TinyASRService.matches(id) { self = .tinyASR }
        else if let model = Self.allCases.first(where: { $0.aliases?.contains(id) == true }) { self = model }
        else { self.init(rawValue: id) }
    }

    var aliases: [String]? {
        switch self {
        case .unified: return ["nemotron-unified"]
        case .nemotronEN: return ["nemotron", "nemotron-en", "nemotron-streaming-en"]
        case .nemotronMulti: return ["nemotron-multilingual", "nemotron-3.5", "nemotron-3.5-asr"]
        case .parakeet: return ["default", "fluid-default"]
        default: return nil
        }
    }

    var maximumSeconds: Int {
        isCohere || self == .gigaAM ? 600 : Int(AudioFileLimits.maximumDuration)
    }

    var tinyProfile: TinyASRDecoder.Profile? { TinyASRService.fileProfile(rawValue) }

    var isCohere: Bool { self == .cohere || self == .cohereNano }
    var isNemotron: Bool { self == .nemotronEN || self == .nemotronMulti || self == .unified }
    var usesWorker: Bool { isNemotron || isCohere }

    private var languages: [String]? {
        if englishOnly { return ["en"] }
        if isCohere { return ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"] }
        if self == .unified {
            return ["bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it",
                    "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"]
        }
        return nil
    }

    var englishOnly: Bool { self == .parakeetV2 || self == .nemotronEN }
    var available: Bool {
        if self == .gigaAM { return GigaAMTranscriptionService.available }
        if usesWorker { return RecognitionSession.installed(self) }
        return true
    }

    var isParakeet: Bool { self == .parakeet || self == .parakeetV2 }

    var capabilities: ASRAPICapabilities {
        switch self {
        case .tinyASR: return .tiny
        case .tinyASRFast: return .tinyFile(.fast)
        case .gigaAM: return .gigaam(live: true)
        case .cohere, .cohereNano, .parakeet, .parakeetV2, .nemotronEN, .nemotronMulti, .unified:
            return .speechModel(
                cohere: isCohere, incremental: self == .unified, live: isNemotron || self == .cohereNano,
                speakers: SpeakerRecognition.directory != nil,
                policy: englishOnly ? .fixed : (self == .parakeet ? .automatic : .selectable),
                languages: languages
            )
        default: return .whisper
        }
    }

    func resource(selected: FileModel) -> APIModelResource {
        if let tinyProfile { return .tiny(isDefault: self == selected, profile: tinyProfile) }
        if self == .gigaAM {
            return APIModelResource(
                id: rawValue, object: "model", ownedBy: "ai-sage", created: 0,
                provider: "gigaam", name: GigaAMTranscriptionService.displayName, type: "audio.transcription",
                aliases: nil, supportsStreaming: true, supportsLiveStreaming: true,
                capabilities: capabilities, isDefault: self == selected
            )
        }
        return APIModelResource(
            id: rawValue, object: "model", ownedBy: owner, created: 0,
            provider: provider,
            name: displayName,
            type: "audio.transcription", aliases: aliases,
            supportsStreaming: true, supportsLiveStreaming: capabilities.liveAudio, capabilities: capabilities, isDefault: self == selected
        )
    }

    private var owner: String {
        if isCohere { return "cohere" }
        return isParakeet || isNemotron ? "nvidia" : "whisperserver"
    }

    private var provider: String {
        if isCohere { return "cohere" }
        if isNemotron { return "nemotron" }
        return isParakeet ? "parakeet" : "whisper"
    }

    private var displayName: String {
        if self == .unified { return "Nemotron Labs Unified ASR" }
        if self == .cohere { return "Cohere Transcribe 2" }
        if self == .cohereNano { return "Cohere Transcribe 2 Nano" }
        if self == .nemotronEN { return "Nemotron Streaming EN" }
        if self == .nemotronMulti { return "Nemotron 3.5 Streaming Multilingual" }
        if isParakeet { return "Parakeet TDT 0.6B \(rawValue.suffix(2))" }
        return "Whisper " + rawValue
    }

    func validate(language: String?, prompt: String? = nil) throws {
        if let prompt, !prompt.isEmpty, !capabilities.allowsPrompt || prompt.utf8.contains(0) {
            throw Command.Invalid("Invalid or unsupported prompt for this model.")
        }
        if tinyProfile != nil, !TinyASRDecoder.acceptsVocabulary(prompt) {
            throw TinyASRDecoder.Failure.invalidVocabulary
        }
        guard let language, language != "auto" else { return }
        switch self {
        case .tinyASR, .tinyASRFast:
            guard TinyASRDecoder.Language.parse(language) != nil else {
                throw Command.Invalid("Unsupported TinyASR language.")
            }
        case .gigaAM:
            guard GigaAMTranscriptionService.supportsLanguage(language) else {
                throw Command.Invalid("GigaAM supports Russian and English.")
            }
        case .cohere, .cohereNano, .unified:
            let primary = language.prefix { $0 != "-" && $0 != "_" }
            guard languages?.contains(String(primary)) == true else {
                throw Command.Invalid("Unsupported language for \(displayName).")
            }
        case .nemotronMulti:
            guard language.utf8.count <= 32, language.first?.isLetter == true,
                  language.allSatisfy({ $0.isASCII && ($0.isLetter || $0 == "-" || $0 == "_") }) else {
                throw Command.Invalid("Invalid language code.")
            }
        case .parakeetV2, .nemotronEN:
            guard language == "en" || language.hasPrefix("en-") || language.hasPrefix("en_") else {
                throw Command.Invalid("\(displayName) supports English only.")
            }
        case .parakeet: break // Parakeet v3 detects the language itself.
        default:
            guard !language.utf8.contains(0), whisper_lang_id(language) >= 0 else {
                throw Command.Invalid("Unsupported Whisper language.")
            }
        }
    }

    private static let assets = Dictionary(uniqueKeysWithValues: allCases.compactMap { model in
        model.assetDefinition.map { (model, $0) }
    })

    var asset: ModelAsset? { Self.assets[self] }

    private var assetDefinition: ModelAsset? {
        switch self {
        case .tinyASR, .tinyASRFast, .gigaAM, .nemotronEN, .nemotronMulti, .unified, .cohere, .cohereNano: return nil
        case .whisperTiny:
            return ModelAsset(filename: "ggml-\(rawValue).bin", bytes: 32_152_673,
                         sha: "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7")
        case .whisperMedium:
            return ModelAsset(filename: "ggml-\(rawValue).bin", bytes: 539_212_467,
                         sha: "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f")
        case .whisperTurbo: return .whisperTurbo
        case .parakeetV2:
            return ModelAsset(filename: "ggml-\(rawValue)-q4_0.bin", bytes: 350_355_828,
                         sha: "177dc926c2b6c14a34c167f740042275a300f0f0f910aa3934bb368ea2089e2b",
                         source: "JoaoZaokk/parakeet-tdt-0.6b-v2-ggml/resolve/873e1ee9a7e4871e407c77b2f413d8a5e8c0af17")
        case .parakeet:
            return ModelAsset(filename: "ggml-\(rawValue)-q4_0.bin", bytes: 355_615_679,
                         sha: "aa7fe2f5fb47d863ca23e8b1d490632d63a2599f515268b6d6bd656158dad45e",
                         source: "ggml-org/parakeet-GGUF/resolve/35156454d1a39de06863303dd209fd2bed6ee079")
        }
    }
}
