import Foundation

actor TinyASRLiveSession: LiveASRSession {
    private let session: TinyASRDecoder.LiveSession
    private var speakers: SpeakerState?

    init(_ session: TinyASRDecoder.LiveSession, speakers resources: TinyASRResources?) async throws {
        self.session = session
        if let resources {
            speakers = SpeakerState(engine: try await TinyASRSpeakers.Engine.load(resources))
        }
    }

    func push(_ samples: [Float]) throws -> LiveASRUpdate {
        let events = try session.push(samples)
        return .tinyEvents(try speakers?.update(events, samples: samples, final: false) ?? events)
    }

    func finish() throws -> LiveASRUpdate {
        let events = try session.finish()
        return .tinyEvents(try speakers?.update(events, samples: [], final: true) ?? events)
    }

    func close() { speakers = nil }

    /// Speaker assignments can change as a meeting grows. Only send the changed
    /// suffix and never alter or repeat the live recognizer's commit events.
    private struct SpeakerState {
        private struct Event: Decodable {
            struct Word: Decodable {
                let text: String
                let start: Double
                let end: Double
                let join: Bool?
            }

            let type: String
            let words: [Word]?
        }

        private struct Update: Encodable {
            let type = "speakers"
            let from: Int
            let segments: [OpenAIAudioWire.Segment]
            let final: Bool
        }

        let engine: TinyASRSpeakers.Engine
        private var count = 0
        private var pieces = [TinyASRDecoder.Piece]()
        private var prior = [OpenAIAudioWire.Segment]()

        init(engine: TinyASRSpeakers.Engine) { self.engine = engine }

        mutating func update(_ events: String, samples: [Float], final: Bool) throws -> String {
            count += samples.count
            let duration = Double(count) / 16_000
            if events.contains(#""commit""#) {
                for event in try JSONDecoder().decode([Event].self, from: Data(events.utf8))
                    where event.type == "commit" {
                    append(event.words ?? [], duration: duration)
                }
            }
            guard let turns = try engine.live(samples, finish: final) else { return events }
            let next = TinyASRSpeakers.align(pieces, turns: turns, duration: duration, names: []).segments
            var common = 0
            while common < min(prior.count, next.count), prior[common] == next[common] { common += 1 }
            if !final && common == prior.count && common == next.count { return events }
            let change = Update(from: common, segments: Array(next[common...]), final: final)
            let json = String(decoding: try JSONEncoder().encode(change), as: UTF8.self)
            prior = next
            return events.dropLast() + (events == "[]" ? "" : ",") + json + "]"
        }

        private mutating func append(_ words: [Event.Word], duration: Double) {
            var text = ""
            var times = [TinyASRDecoder.Piece.Word]()
            for word in words where !word.text.isEmpty {
                if !text.isEmpty && word.join != true { text += " " }
                let offset = text.utf8.count
                text += word.text
                let start = min(duration, max(0, word.start))
                times.append(.init(from: offset, to: text.utf8.count, start: start, end: min(duration, max(start, word.end))))
            }
            guard let first = times.first, let last = times.last else { return }
            pieces.append(.init(text: text, start: first.start, end: last.end, words: times,
                                joinsPrevious: words.first?.join == true))
        }
    }
}
