import Foundation
import Vapor

extension WhisperSubtitleFormatter.ResponseFormat {
    /// Maps response format to content-type when not using SSE
    private var contentType: String {
        switch self {
        case .json, .diarizedJson: return "application/json"
        case .text: return "text/plain; charset=utf-8"
        case .srt: return "application/x-subrip"
        case .vtt: return "text/vtt"
        case .verboseJson: return "application/json"
        }
    }

    func response(body: String) -> Response {
        var headers = HTTPHeaders()
        headers.replaceOrAdd(name: "Content-Type", value: contentType)
        return Response(status: .ok, headers: headers, body: .init(string: body))
    }
}

extension OpenAIAudioWire {
    /// Encodes a JSON object to String (UTF-8). Returns nil on failure.
    static func jsonString(_ object: Any) -> String? {
        guard JSONSerialization.isValidJSONObject(object) else { return nil }
        return (try? JSONSerialization.data(withJSONObject: object)).flatMap { String(data: $0, encoding: .utf8) }
    }

    static func verboseJSON(
        payload: [String: Any], segments: [WhisperSubtitleFormatter.TranscriptionSegment], duration: TimeInterval
    ) -> String? {
        let segmentDicts: [[String: Any]] = segments.enumerated().compactMap { index, segment in
            let trimmedText = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedText.isEmpty else { return nil }
            return [
                "id": index,
                "start": segment.startTime,
                "end": segment.endTime,
                "text": trimmedText
            ]
        }

        var payload = payload
        payload["segments"] = segmentDicts
        payload["duration"] = duration
        payload["task"] = "transcribe"

        guard JSONSerialization.isValidJSONObject(payload),
              let data = try? JSONSerialization.data(withJSONObject: payload, options: .prettyPrinted),
              let json = String(data: data, encoding: .utf8) else {
            return nil
        }
        return json
    }
}
