import Foundation
import Vapor

extension FileTranscriptionRequest {
    func tinyASRLanguage() throws -> TinyASRDecoder.Language {
        guard var parsed = TinyASRDecoder.Language.parse(language) else {
            throw Abort(.badRequest, reason: "Unsupported TinyASR language")
        }
        try ASRAPICapabilities.tiny.validate(format: format, stream: streaming, diarize: diarize, prompt: prompt)
        guard TinyASRDecoder.acceptsVocabulary(prompt) else {
            throw Abort(.badRequest, reason: TinyASRDecoder.Failure.invalidVocabulary.localizedDescription)
        }
        parsed.choices = languageHints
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
                    for (i, part) in piece.deltas.enumerated() {
                        let delta = !text.isEmpty && !piece.joinsPrevious && i == 0 ? " " + part : part
                        try await emit(.delta(delta))
                        text.append(delta)
                    }
                }
                return .init(text: text)
            }
        }

        var segments: [WhisperSubtitleFormatter.TranscriptionSegment] = []
        var text = ""
        var words = [[String: Any]]()
        let duration: TimeInterval
        do {
            duration = try await transcribe { piece in
                piece.append(to: &text)
                if wordTimestamps { words.append(contentsOf: piece.timedWords) }
                segments.append(.init(startTime: piece.start, endTime: piece.end, text: piece.text))
            }
        } catch TinyASRDecoder.Failure.invalidVocabulary {
            throw Abort(.badRequest, reason: TinyASRDecoder.Failure.invalidVocabulary.localizedDescription)
        } catch is ModelAsset.Failure {
            throw Abort(.serviceUnavailable, reason: "Could not prepare the requested TinyASR models")
        } catch TinyASRDecoder.Failure.invalidAudio {
            throw Abort(.badRequest, reason: "TinyASR requires a valid audio file")
        }

        return format.response(body: try format.render(segments, duration: duration, text: text, words: wordTimestamps ? words : nil))
    }
}

extension WhisperSubtitleFormatter.ResponseFormat {
    func render(_ segments: [WhisperSubtitleFormatter.TranscriptionSegment], duration: TimeInterval,
                text: String? = nil, words: [[String: Any]]? = nil) throws -> String {
        let transcript = text ?? segments.map(\.text).joined(separator: " ")
        let output: String?
        switch self {
        case .text: output = transcript
        case .srt: output = WhisperSubtitleFormatter.formatAsSRT(segments: segments)
        case .vtt: output = WhisperSubtitleFormatter.formatAsVTT(segments: segments)
        case .diarizedJson:
            throw Abort(.badRequest, reason: "This model does not support diarization")
        case .json: output = OpenAIAudioWire.jsonString(["text": transcript])
        case .verboseJson:
            var payload: [String: Any] = ["text": transcript]
            if let words { payload["words"] = words }
            output = OpenAIAudioWire.verboseJSON(payload: payload, segments: segments, duration: duration)
        }
        guard let output else { throw Abort(.internalServerError, reason: "Could not encode transcription") }
        return output
    }
}
