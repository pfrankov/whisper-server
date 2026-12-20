import Foundation

/// The OpenAI Audio API's file-transcription wire format. Live transport is separate.
enum OpenAIAudioWire {
    struct Segment: Encodable, Equatable, Sendable {
        let type = "transcript.text.segment"
        let id: String
        let start: Double
        let end: Double
        let text: String
        let speaker: String
    }

    struct Diarized: Encodable {
        let task = "transcribe"
        let duration: Double
        let segments: [Segment]
        let text: String
        let speaker_segments_status: String?
    }

    struct Failure: Encodable {
        let message: String
        let type: String
        let code: String?
        let param: String?

        enum CodingKeys: String, CodingKey { case message, type, code, param }

        func encode(to encoder: Encoder) throws {
            var fields = encoder.container(keyedBy: CodingKeys.self)
            try fields.encode(message, forKey: .message)
            try fields.encode(type, forKey: .type)
            try fields.encode(code, forKey: .code)
            try fields.encode(param, forKey: .param)
        }

        static func http(_ status: Int, reason: String?) -> Self {
            let classification: (type: String, code: String?)
            switch status {
            case 401: classification = ("invalid_request_error", "invalid_api_key")
            case 403: classification = ("invalid_request_error", "permission_denied")
            case 404: classification = ("invalid_request_error", "model_not_found")
            case 413: classification = ("invalid_request_error", "file_too_large")
            case 429: classification = ("rate_limit_error", "rate_limit_exceeded")
            case 400..<500: classification = ("invalid_request_error", nil)
            case 503: classification = ("server_error", "service_unavailable")
            default: classification = ("server_error", "internal_error")
            }
            return Self(
                message: reason ?? (status < 500 ? "Invalid transcription request" : "Transcription service failed"),
                type: classification.type, code: classification.code,
                param: classification.code == "model_not_found" ? "model" : nil
            )
        }

        static let recognition = Self(
            message: "Transcription failed", type: "server_error", code: "recognition_failed", param: nil
        )
    }

    struct ErrorBody: Encodable { let error: Failure }

    enum Event {
        case delta(String, segmentID: String? = nil)
        case segment(Segment)
        case done(String, speakerStatus: String? = nil)
        case error(Failure)

        func frame() throws -> String {
            struct Delta: Encodable {
                let type = "transcript.text.delta"
                let delta: String
                let segment_id: String?
            }
            struct Done: Encodable {
                let type = "transcript.text.done"
                let text: String
                let speaker_segments_status: String?
            }
            struct ErrorEvent: Encodable {
                let type = "error"
                let error: Failure
            }

            let encoder = JSONEncoder()
            let data: Data
            switch self {
            case .delta(let text, let segmentID): data = try encoder.encode(Delta(delta: text, segment_id: segmentID))
            case .segment(let segment): data = try encoder.encode(segment)
            case .done(let text, let status): data = try encoder.encode(Done(text: text, speaker_segments_status: status))
            case .error(let error): data = try encoder.encode(ErrorEvent(error: error))
            }
            return "data: " + String(decoding: data, as: UTF8.self) + "\n\n"
        }
    }

    struct SpeakerSegment {
        let speakerID: String
        let start: Double
        let end: Double
        let text: String
    }

    static func diarized(text: String, duration: Double, segments: [SpeakerSegment],
                         known: [String: String] = [:]) -> Diarized {
        var labels = known
        var next = 0
        let reserved = Set(known.values)
        let labeled = segments.enumerated().map { index, segment in
            let label: String
            if let assigned = labels[segment.speakerID] {
                label = assigned
            } else {
                while reserved.contains(speakerLabel(next)) { next += 1 }
                label = speakerLabel(next)
                next += 1
                labels[segment.speakerID] = label
            }
            return Segment(
                id: "seg_\(index)", start: segment.start, end: segment.end,
                text: segment.text, speaker: label
            )
        }
        let status = labeled.isEmpty ? (text.isEmpty ? "empty_transcript" : "unavailable") : nil
        return Diarized(duration: duration, segments: labeled, text: text, speaker_segments_status: status)
    }

    // Stable capital-letter labels in order of first appearance, including >26 speakers.
    private static func speakerLabel(_ index: Int) -> String {
        var n = index
        var letters = [UInt8]()
        repeat {
            letters.append(UInt8(65 + n % 26))
            n = n / 26 - 1
        } while n >= 0
        return String(decoding: letters.reversed(), as: UTF8.self)
    }
}
