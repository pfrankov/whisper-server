import Foundation
import Vapor

struct VoiceReference: Sendable {
    let name: String
    let ext: String
    let data: Data

    static func parse(names: [String]?, urls: [String]?, diarize: Bool) throws -> [Self] {
        let names = (names ?? []).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        let urls = urls ?? []
        if names.isEmpty && urls.isEmpty { return [] }
        guard diarize, names.count == urls.count, (1...4).contains(names.count),
              Set(names).count == names.count, names.allSatisfy({
                  !$0.isEmpty && $0.utf8.count <= 128 && $0.rangeOfCharacter(from: .controlCharacters) == nil
              }) else {
            throw Abort(.badRequest, reason: "Provide 1–4 unique known_speaker_names[] with matching known_speaker_references[] for diarization")
        }
        let types = ["audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
                     "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/mp4": "m4a", "audio/m4a": "m4a",
                     "audio/x-m4a": "m4a", "audio/aac": "aac", "audio/flac": "flac", "audio/ogg": "ogg",
                     "audio/webm": "webm", "video/webm": "webm", "video/mp4": "mp4", "video/quicktime": "mov"]
        return try zip(names, urls).map { name, url in
            guard url.utf8.count <= 12 * 1024 * 1024, let comma = url.firstIndex(of: ",") else {
                throw Abort(.badRequest, reason: "Expected a short audio data URL in known_speaker_references[]")
            }
            let header = url[..<comma].lowercased()
            guard header.hasPrefix("data:"), header.hasSuffix(";base64"),
                  let ext = types[String(header.dropFirst(5).dropLast(7))],
                  let data = Data(base64Encoded: String(url[url.index(after: comma)...])), !data.isEmpty else {
                throw Abort(.badRequest, reason: "Speaker references require base64-encoded audio data URLs")
            }
            return Self(name: name, ext: ext, data: data)
        }
    }
}

extension FileTranscriptionRequest {
    func tinyResponse(
        _ request: Request, lease: FileTranscriptionSlot.Lease, samples: [Float], decoder: TinyASRDecoder,
        profile: TinyASRDecoder.Profile, progress: ((Double) -> Void)? = nil, finished: @escaping () -> Void = {},
        decodeReference: (VoiceReference) async throws -> [Float]
    ) async throws -> Response {
        let code = try tinyASRLanguage()
        guard !samples.isEmpty else { throw Abort(.badRequest, reason: "Expected valid audio") }
        if decoder.resources.offline, !(await decoder.resources.verified(code, speakers: diarize)) {
            throw Abort(.serviceUnavailable, reason: "The requested TinyASR resources are missing in offline mode")
        }
        if !diarize {
            return try await fileResponse(request, lease: lease) { emit in
                defer { finished() }
                try await decoder.decode(samples, language: code, prompt: prompt, streaming: streaming,
                                         profile: profile, progress: progress, emit: emit)
                return Double(samples.count) / AudioFileLimits.targetRate
            }
        }
        var known: [TinyASRSpeakers.Reference] = []
        for reference in references {
            let pcm: [Float]
            do { pcm = try await decodeReference(reference) }
            catch is CancellationError { throw CancellationError() }
            catch { throw Abort(.badRequest, reason: "Expected a valid 2–10 second speaker reference") }
            guard (32_000...160_000).contains(pcm.count) else {
                throw Abort(.badRequest, reason: "Speaker references must last 2–10 seconds")
            }
            known.append(.init(name: reference.name, samples: pcm))
        }
        let enrolled = known
        let recognize = { () async throws -> OpenAIAudioWire.Diarized in
            defer { finished() }
            do {
                return try await TinyASRSpeakers.transcribe(
                    samples, decoder: decoder, language: code, prompt: prompt, profile: profile, references: enrolled, progress: progress
                )
            } catch TinyASRSpeakers.Failure.noSpeech {
                throw Abort(.badRequest, reason: "Expected clear speech in the speaker reference")
            } catch TinyASRDecoder.Failure.invalidVocabulary {
                throw Abort(.badRequest, reason: TinyASRDecoder.Failure.invalidVocabulary.localizedDescription)
            } catch is ModelAsset.Failure {
                throw Abort(.serviceUnavailable, reason: "Could not prepare the requested TinyASR models")
            }
        }
        if streaming {
            return OpenAIAudioWire.stream(request, cleanup: lease.release) { emit in
                let result = try await recognize()
                if result.segments.isEmpty && !result.text.isEmpty { try await emit(.delta(result.text)) }
                for segment in result.segments {
                    try await emit(.delta(segment.text, segmentID: segment.id))
                    try await emit(.segment(segment))
                }
                return .init(text: result.text, speakerStatus: result.speaker_segments_status)
            }
        }
        let result = try await recognize()
        return format.response(body: try result.render(format))
    }
}
