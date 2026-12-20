import Foundation
import Vapor

/// Validate the same multipart contract and hold the upload slot through the last SSE event.
struct FileTranscriptionRequest {
    let file: File
    let language: String?
    let prompt: String?
    let format: WhisperSubtitleFormatter.ResponseFormat
    let streaming: Bool
    let model: String?
    let diarize: Bool
    let references: [VoiceReference]
    let wordTimestamps: Bool
    let tinyOptions: Bool
    let languageHints: [String]

    static func register(
        on app: Application, fileSlot: FileTranscriptionSlot = FileTranscriptionSlot(),
        handle: @escaping @Sendable (Request, Self, FileTranscriptionSlot.Lease) async throws -> Response
    ) {
        app.on(.POST, "v1", "audio", "transcriptions", body: .stream) { req async throws -> Response in
            guard let lease = fileSlot.acquire() else {
                throw Abort(.tooManyRequests, reason: "Another file transcription is in progress")
            }
            defer { withExtendedLifetime(lease) {} }
            try Task.checkCancellation()

            struct Multipart: Decodable {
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

            let input = try await BoundedMultipartUpload.decode(Multipart.self, from: req)
            guard input.file.data.readableBytes > 0 else {
                throw Abort(.badRequest, reason: "The uploaded file is empty")
            }
            let format = try parseResponseFormat(input.response_format)
            let streaming = input.stream == true
            let languageHints = input.languages ?? []
            guard languageHints.isEmpty || (languageHints.count <= TinyASRResources.languages.count && input.language == nil) else {
                throw Abort(.badRequest, reason: "Choose either language or a list of supported languages[]")
            }
            let codes = try languageHints.map { hint -> String in
                guard let code = TinyASRDecoder.Language.parse(hint), code != .auto else {
                    throw Abort(.badRequest, reason: "Unknown TinyASR language hint")
                }
                return code.rawValue
            }
            let language = ASRLanguage.normalize(input.language ?? (codes.count == 1 ? codes.first : nil))
            let requested = input.model?.trimmingCharacters(in: .whitespacesAndNewlines)
            let speakerAlias = requested == TinyASRService.diarizationAlias
            let explicitModel = speakerAlias || requested == TinyASRService.transcriptionAlias ? TinyASRService.id : requested
            let diarize = format == .diarizedJson || input.diarize == true || (speakerAlias && format == .json)
            let references = try VoiceReference.parse(names: input.known_speaker_names,
                                                      urls: input.known_speaker_references, diarize: diarize)
            let keywords = input.keywords ?? []
            guard keywords.count <= 512, keywords.allSatisfy({
                !$0.trimmingCharacters(in: .whitespaces).isEmpty && $0.rangeOfCharacter(from: CharacterSet(charactersIn: "<>\r\n")) == nil
            }) else { throw Abort(.badRequest, reason: "Invalid TinyASR keywords[]") }
            let terms = ([input.prompt].compactMap { $0 } + keywords).joined(separator: "\n")
            let prompt: String? = terms.isEmpty ? nil : terms
            if let prompt, prompt.utf8.count > 65_536 || prompt.utf8.contains(0) {
                throw Abort(.badRequest, reason: "Invalid or oversized prompt")
            }
            guard explicitModel?.isEmpty != true else {
                throw Abort(.badRequest, reason: "model must not be blank; omit it to use the selected model")
            }
            guard input.temperature == nil || input.temperature == 0 else {
                throw Abort(.badRequest, reason: "Only temperature=0 is supported")
            }
            guard input.chunking_strategy == nil || input.chunking_strategy == "auto" else {
                throw Abort(.badRequest, reason: "Only chunking_strategy=auto is supported")
            }
            let timestamps = input.timestamp_granularities ?? []
            let wordTimestamps = timestamps.contains("word")
            if !timestamps.isEmpty {
                guard !streaming, format == .verboseJson, Set(timestamps).isSubset(of: ["segment", "word"]),
                      Set(timestamps).count == timestamps.count, !(wordTimestamps && diarize) else {
                    throw Abort(.badRequest, reason: "Use segment or word timestamps with non-streaming verbose_json")
                }
            }
            if input.include?.isEmpty == false {
                throw Abort(.badRequest, reason: "include is not supported by this server")
            }

            let options = Self(
                file: input.file, language: language, prompt: prompt, format: format,
                streaming: streaming, model: explicitModel, diarize: diarize, references: references,
                wordTimestamps: wordTimestamps,
                tinyOptions: wordTimestamps || !references.isEmpty || !keywords.isEmpty || !languageHints.isEmpty,
                languageHints: codes.count > 1 ? codes : []
            )
            return try await handle(req, options, lease)
        }
    }

    /// Parses response format string, returning json as default when nil
    /// - Throws: Abort(.badRequest) for unsupported formats provided by the client
    private static func parseResponseFormat(_ raw: String?) throws -> WhisperSubtitleFormatter.ResponseFormat {
        guard let raw else { return .json }
        if let format = WhisperSubtitleFormatter.ResponseFormat(
            rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        ) {
            return format
        }
        throw Abort(.badRequest, reason: "Unsupported response_format '\(raw)'")
    }
}
