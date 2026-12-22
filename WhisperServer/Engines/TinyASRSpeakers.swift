import Foundation
import TinyASR

struct TinyASRSpeakers {
    struct Reference: Sendable {
        let name: String
        let samples: [Float]
    }

    struct Turn: Decodable, Sendable {
        let speaker: Int
        let reference: Int?
        let start: Double
        let end: Double
    }

    enum Failure: LocalizedError {
        case noSpeech, unavailable
        var errorDescription: String? {
            switch self {
            case .noSpeech: return "A speaker reference must contain clear speech by one person."
            case .unavailable: return "Could not analyze speakers."
            }
        }
    }

    final class Engine: @unchecked Sendable {
        static func load(_ resources: TinyASRResources) async throws -> Engine {
            async let segmentation = resources.data(TinyASRResources.segmentation)
            async let embedding = resources.data(TinyASRResources.embedding)
            return try await Engine(segmentation: segmentation, embedding: embedding)
        }

        func live(_ samples: [Float], finish: Bool) throws -> [Turn]? {
            let result = samples.withUnsafeBufferPointer {
                tinyasr_speakers_live(pointer, $0.baseAddress, $0.count, finish ? 1 : 0)
            }
            guard let result else { throw Failure.unavailable }
            guard result.pointee != 0 else { return nil }
            return try decode(result)
        }

        private func decode(_ result: UnsafePointer<CChar>) throws -> [Turn] {
            try JSONDecoder().decode([Turn].self, from: Data(bytes: result, count: strlen(result)))
        }

        private let pointer: OpaquePointer

        init(segmentation: Data, embedding: Data) throws {
            let engine = segmentation.withUnsafeBytes { first in
                embedding.withUnsafeBytes { second in
                    tinyasr_speakers_new(first.bindMemory(to: UInt8.self).baseAddress, first.count,
                                         second.bindMemory(to: UInt8.self).baseAddress, second.count)
                }
            }
            guard let engine else { throw Failure.unavailable }
            pointer = engine
        }

        deinit { tinyasr_speakers_free(pointer) }

        func recognize(_ pcm: [Float], references: [Reference]) throws -> [Turn] {
            guard tinyasr_speakers_begin(pointer, pcm.count) == 1 else { throw Failure.unavailable }
            for reference in references {
                try Task.checkCancellation()
                let result = reference.samples.withUnsafeBufferPointer {
                    tinyasr_speakers_enroll(pointer, $0.baseAddress, $0.count)
                }
                guard result == 1 else { throw Failure.noSpeech }
            }
            while true {
                try Task.checkCancellation()
                let result = pcm.withUnsafeBufferPointer {
                    tinyasr_speakers_step(pointer, $0.baseAddress, $0.count)
                }
                guard result >= 0 else { throw Failure.unavailable }
                if result == 1 { break }
            }
            guard let raw = tinyasr_speakers_finish(pointer) else { throw Failure.unavailable }
            return try decode(raw)
        }
    }

    /// Hold the network weights and GPU shaders between calls. No reference audio or embeddings are cached.
    private actor Store {
        private var idle: Engine?
        private var expire: Task<Void, Never>?

        func recognize(_ pcm: [Float], references: [Reference], resources: TinyASRResources) async throws -> [Turn] {
            let engine: Engine
            if let cached = idle, await resources.verified(.auto, speakers: true) {
                engine = cached
            } else {
                engine = try await Engine.load(resources)
            }
            expire?.cancel()
            idle = nil
            let result = try engine.recognize(pcm, references: references)
            idle = engine
            expire = Task { [weak self] in
                try? await Task.sleep(for: .seconds(90))
                await self?.releaseIfIdle()
            }
            return result
        }

        private func releaseIfIdle() {
            if !Task.isCancelled { idle = nil }
        }
    }

    private static let store = Store()

    static func transcribe(_ samples: [Float], decoder: TinyASRDecoder, language: TinyASRDecoder.Language,
                           prompt: String?, profile: TinyASRDecoder.Profile = .quality, references: [Reference],
                           progress: ((Double) -> Void)? = nil) async throws -> OpenAIAudioWire.Diarized {
        async let turns = store.recognize(samples, references: references, resources: decoder.resources)
        var pieces = [TinyASRDecoder.Piece]()
        try await decoder.decode(samples, language: language, prompt: prompt, profile: profile, progress: progress) { pieces.append($0) }
        return try await align(pieces, turns: turns, duration: Double(samples.count) / 16_000,
                               names: references.map(\.name))
    }

    /// Preserve the single ASR text stream even if local speaker tracks overlap.
    static func align(_ pieces: [TinyASRDecoder.Piece], turns: [Turn], duration: Double,
                      names: [String]) -> OpenAIAudioWire.Diarized {
        let text = pieces.reduce(into: "") { $1.append(to: &$0) }
        guard !turns.isEmpty else { return OpenAIAudioWire.diarized(text: text, duration: duration, segments: []) }
        var segments = [OpenAIAudioWire.SpeakerSegment]()
        var known = [String: String]()
        var cursor = 0
        var previous: Int?
        var before: Turn?
        var active = [Turn]()
        func match(start: Double, end: Double) -> Int {
            while cursor < turns.count && turns[cursor].start <= end {
                active.append(turns[cursor])
                cursor += 1
            }
            var best: Turn?
            var coverage = 0.0
            active.removeAll { turn in
                if turn.end <= start {
                    if before == nil || (before?.end ?? 0) < turn.end { before = turn }
                    return true
                }
                let overlap = min(end, turn.end) - max(start, turn.start)
                if overlap > coverage || (overlap == coverage && (best == nil || turn.speaker == previous)) {
                    best = turn
                    coverage = overlap
                }
                return false
            }
            if best == nil {
                let after = cursor < turns.count ? turns[cursor] : nil
                if let after, before == nil || after.start - end < start - (before?.end ?? 0) {
                    best = after
                } else { best = before }
            }
            let turn = best ?? turns[0]
            previous = turn.speaker
            if let reference = turn.reference, names.indices.contains(reference) {
                known[String(turn.speaker)] = names[reference]
            }
            return turn.speaker
        }

        for (index, piece) in pieces.enumerated() {
            let prefix = index == 0 || piece.joinsPrevious ? "" : " "
            let words = piece.words
            guard let first = words.first else {
                let speaker = match(start: piece.start, end: piece.end)
                segments.append(.init(speakerID: String(speaker), start: piece.start, end: piece.end, text: prefix + piece.text))
                continue
            }
            let bytes = Array(piece.text.utf8)
            var speaker = match(start: first.start, end: first.end)
            var start = piece.start
            var from = 0
            for i in 1...words.count {
                let next = i == words.count ? nil : match(start: words[i].start, end: words[i].end)
                if next == speaker { continue }
                let to = i == words.count ? bytes.count : words[i].from
                let end = i == words.count ? piece.end : words[i].start
                let part = (from == 0 ? prefix : "") + String(decoding: bytes[from..<to], as: UTF8.self)
                segments.append(.init(speakerID: String(speaker), start: start, end: end, text: part))
                if let next { speaker = next }
                from = to
                start = end
            }
        }
        return OpenAIAudioWire.diarized(text: text, duration: duration, segments: segments, known: known)
    }
}
