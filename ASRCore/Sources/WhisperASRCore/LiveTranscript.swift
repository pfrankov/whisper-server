import Foundation

struct LiveTranscript {
    private struct TinyEvent: Decodable {
        struct Word: Decodable { let text: String; let join: Bool? }
        let type: String
        let words: [Word]?
    }

    private(set) var text = ""

    mutating func consume(_ update: LiveASRUpdate) throws {
        switch update {
        case .snapshot(let snapshot):
            text = snapshot
        case .tinyEvents(let events):
            for event in try JSONDecoder().decode([TinyEvent].self, from: Data(events.utf8))
                where event.type == "commit" {
                for word in event.words ?? [] where !word.text.isEmpty {
                    if !text.isEmpty && word.join != true { text.append(" ") }
                    text.append(word.text)
                }
            }
        }
    }
}
