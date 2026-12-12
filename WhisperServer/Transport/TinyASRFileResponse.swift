import Foundation
import Vapor

extension FileTranscriptionRequest {
    func tinyASRLanguage() throws -> TinyASRDecoder.Language {
        guard let parsed = TinyASRDecoder.Language.parse(language) else {
            throw Abort(.badRequest, reason: "TinyASR supports English, Russian and Ukrainian")
        }
        try ASRAPICapabilities.tiny.validate(format: format, stream: streaming, diarize: diarize, prompt: prompt)
        return parsed
    }

    /// The caller supplies decoded audio or a platform-specific file reader. Both use the same response contract.
    func fileResponse(
        _ request: Request,
        lease: FileTranscriptionSlot.Lease,
        transcribe: @escaping (_ emit: (TinyASRDecoder.Piece) async throws -> Void) async throws -> TimeInterval
    ) async throws -> Response {
        if streaming {
            return OpenAIAudioWire.stream(request, cleanup: lease.release) { emit in
                var text = ""
                _ = try await transcribe { piece in
                    let delta = text.isEmpty ? piece.text : " " + piece.text
                    try await emit(.delta(delta))
                    text.append(delta)
                }
                return .init(text: text)
            }
        }

        var segments: [WhisperSubtitleFormatter.TranscriptionSegment] = []
        let duration: TimeInterval
        do {
            duration = try await transcribe { piece in
                segments.append(.init(startTime: piece.start, endTime: piece.end, text: piece.text))
            }
        } catch TinyASRDecoder.Failure.invalidAudio {
            throw Abort(.badRequest, reason: "TinyASR requires a valid audio file")
        }

        return format.response(body: try format.render(segments, duration: duration))
    }
}

extension WhisperSubtitleFormatter.ResponseFormat {
    func render(_ segments: [WhisperSubtitleFormatter.TranscriptionSegment], duration: TimeInterval) throws -> String {
        let transcript = segments.map(\.text).joined(separator: " ")
        let output: String?
        switch self {
        case .text: output = transcript
        case .srt: output = WhisperSubtitleFormatter.formatAsSRT(segments: segments)
        case .vtt: output = WhisperSubtitleFormatter.formatAsVTT(segments: segments)
        case .diarizedJson:
            throw Abort(.badRequest, reason: "This model does not support diarization")
        case .json: output = OpenAIAudioWire.jsonString(["text": transcript])
        case .verboseJson:
            output = OpenAIAudioWire.verboseJSON(
                payload: ["text": transcript], segments: segments, duration: duration
            )
        }
        guard let output else { throw Abort(.internalServerError, reason: "Could not encode transcription") }
        return output
    }
}
