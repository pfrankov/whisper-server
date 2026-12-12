import Foundation
import Vapor

/// Identify speaker turns locally, then transcribe each turn with Parakeet TDT.
struct SpeakerRecognition {
    private struct Turn: Decodable {
        let speaker: Int
        let start: Double
        let end: Double
    }

    static let directory: URL? = {
        guard let path = ProcessInfo.processInfo.environment["WHISPER_SPEAKER_DIR"], path.hasPrefix("/") else {
            return nil
        }
        let root = URL(fileURLWithPath: path, isDirectory: true)
        let required = ["venv/bin/python", "speaker_turns.py", "segmentation.onnx", "embedding.onnx"]
        return required.allSatisfy { FileManager.default.isReadableFile(atPath: root.appendingPathComponent($0).path) }
            ? root : nil
    }()

    let wire: OpenAIAudioWire.Diarized

    static func recognize(_ samples: [Float], model: FileModel, engine: CPURecognition) async throws -> Self {
        guard let root = directory else { throw Command.Invalid("Set up speaker diarization first.") }
        let turns: [Turn] = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result {
                    let result = try AudioProcess.run(
                        root.appendingPathComponent("venv/bin/python"),
                        arguments: ["-I", root.appendingPathComponent("speaker_turns.py").path],
                        timeout: 600, maximumBytes: 4 * 1024 * 1024
                    ) { url in
                        try samples.withUnsafeBytes { bytes in
                            guard let base = bytes.baseAddress else { throw WaveAudio.Failure.malformed }
                            try Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: base), count: bytes.count,
                                     deallocator: .none).write(to: url)
                        }
                    }
                    return try JSONDecoder().decode([Turn].self, from: result)
                })
            }
        }
        let rate = AudioFileLimits.targetRate
        let duration = Double(samples.count) / rate
        var segments = [OpenAIAudioWire.SpeakerSegment]()
        var previousEnd = 0
        for turn in turns {
            try Task.checkCancellation()
            guard turn.start >= 0, turn.start < turn.end, turn.end <= duration + 1, turn.speaker >= 0 else {
                throw Command.Invalid("Invalid speaker turn.")
            }
            let start = max(previousEnd, Int(turn.start * rate))
            let end = min(samples.count, Int(turn.end * rate))
            guard end - start >= 320 else { continue }
            previousEnd = end
            let parts = try await engine.recognize(
                Array(samples[start..<end]), model: model, language: nil, prompt: nil
            )
            let text = parts.map(\.text).joined(separator: " ")
            guard !text.isEmpty else { continue }
            segments.append(.init(speakerID: String(turn.speaker), start: Double(start) / rate,
                                  end: Double(end) / rate, text: text))
        }
        let text = segments.map(\.text).joined(separator: " ")
        return Self(wire: OpenAIAudioWire.diarized(text: text, duration: duration, segments: segments))
    }

    func render(_ format: WhisperSubtitleFormatter.ResponseFormat) throws -> String {
        if format == .diarizedJson { return String(decoding: try JSONEncoder().encode(wire), as: UTF8.self) }
        let speakerSegments: [[String: Any]] = wire.segments.map {
            ["speaker": $0.speaker, "start": $0.start, "end": $0.end, "text": $0.text]
        }
        let payload: [String: Any] = ["text": wire.text, "speaker_segments": speakerSegments,
                                      "speaker_segments_status": wire.speaker_segments_status ?? "available"]
        if format == .verboseJson {
            let segments: [WhisperSubtitleFormatter.TranscriptionSegment] = wire.segments.map {
                .init(startTime: $0.start, endTime: $0.end, text: $0.text)
            }
            guard let body = OpenAIAudioWire.verboseJSON(payload: payload, segments: segments, duration: wire.duration)
            else { throw Abort(.internalServerError) }
            return body
        }
        guard let body = OpenAIAudioWire.jsonString(payload) else { throw Abort(.internalServerError) }
        return body
    }
}
