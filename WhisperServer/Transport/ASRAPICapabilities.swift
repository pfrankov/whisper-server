import Vapor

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
    let liveDiarization: Bool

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
        case liveDiarization = "live_diarization"
    }

    init(
        files: [Format], streams: [Format], output: StreamOutput,
        diarization: [Format] = [], streamDiarization: [Format] = [],
        allowsPrompt: Bool = false, liveAudio: Bool, liveDiarization: Bool = false,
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
        self.liveDiarization = liveDiarization
    }

    static let textAndJSON: [Format] = [.text, .json]
    private static let withoutDiarization = Format.allCases.filter { $0 != .diarizedJson }
    static let whisper = Self(
        files: withoutDiarization, streams: textAndJSON, output: .final,
        allowsPrompt: true, liveAudio: false
    )
    static let tiny = tinyFile(.quality)
    static func tinyFile(_ profile: TinyASRDecoder.Profile) -> Self {
        Self(
            files: Format.allCases, streams: textAndJSON + [.diarizedJson], output: .incremental,
            diarization: [.json, .verboseJson, .diarizedJson], streamDiarization: [.json, .diarizedJson],
            allowsPrompt: true, liveAudio: profile == .quality, liveDiarization: profile == .quality,
            languageCodes: TinyASRResources.languages
        )
    }
    static func gigaam(live: Bool) -> Self {
        Self(files: textAndJSON, streams: textAndJSON, output: .incremental, liveAudio: live,
             languagePolicy: .automatic, languageCodes: ["en", "ru"])
    }

    /// The desktop and console use the same file and live contracts for these model families.
    static func speechModel(
        cohere: Bool, incremental: Bool, live: Bool, speakers: Bool,
        policy: LanguagePolicy, languages: [String]?
    ) -> Self {
        let streams = textAndJSON + (speakers ? [.diarizedJson] : [])
        let labels: [Format] = speakers ? [.json, .diarizedJson] : []
        return Self(
            files: cohere ? streams : (speakers ? Format.allCases : withoutDiarization),
            streams: streams, output: incremental ? .incremental : .final,
            diarization: cohere || !speakers ? labels : [.json, .verboseJson, .diarizedJson],
            streamDiarization: labels, liveAudio: live, languagePolicy: policy, languageCodes: languages
        )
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
