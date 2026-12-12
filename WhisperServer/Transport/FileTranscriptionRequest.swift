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

            let options = Self(
                file: input.file, language: language, prompt: input.prompt, format: format,
                streaming: streaming, model: explicitModel, diarize: diarize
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
