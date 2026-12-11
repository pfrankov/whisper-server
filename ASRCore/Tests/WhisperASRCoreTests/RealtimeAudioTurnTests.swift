import Foundation
import XCTest
@testable import WhisperASRCore

@MainActor
final class RealtimeAudioTurnTests: XCTestCase {
    private actor Engine: LiveASRSession {
        enum Failure: Error { case finish }
        private(set) var creations = 0
        private var samples = 0
        private var closes = 0
        private let final: LiveASRUpdate?

        init(final: LiveASRUpdate?) { self.final = final }

        func open() -> any LiveASRSession { creations += 1; return self }

        func push(_ block: [Float]) -> LiveASRUpdate {
            samples += block.count
            return .snapshot("tentative result")
        }
        func finish() throws -> LiveASRUpdate {
            guard let final else { throw Failure.finish }
            return final
        }
        func close() { closes += 1 }
        func stats() -> (samples: Int, closes: Int) { (samples, closes) }
    }

    func testOneEngineRunsBeforeCommitAndFlushesOnlyTheTail() async throws {
        let engine = Engine(final: .snapshot("corrected result"))
        let turn = RealtimeAudioTurn()
        let packet = Data(repeating: 0, count: 4_800)
        for _ in 0 ..< 2 {
            try await turn.append(packet) { await engine.open() }
        }
        let creations = await engine.creations
        XCTAssertEqual(creations, 1)
        let before = await engine.stats()
        XCTAssertGreaterThan(before.samples, 0)
        XCTAssertLessThan(before.samples, 3_200)
        let final = try await turn.finish()
        XCTAssertEqual(final, "corrected result")
        await turn.close()
        await turn.close()
        let after = await engine.stats()
        XCTAssertEqual(after.samples, 3_200, "Do not replay audio at commit")
        XCTAssertEqual(after.closes, 1)
    }

    func testEmptyFinalReplacesNonEmptyHypothesis() async throws {
        let engine = Engine(final: .snapshot(""))
        let turn = RealtimeAudioTurn()
        try await turn.append(Data(repeating: 0, count: 4_800)) { engine }
        let final = try await turn.finish()
        XCTAssertEqual(final, "")
        await turn.close()
    }

    func testRecognitionFailureDoesNotReturnBufferedHypothesis() async throws {
        let engine = Engine(final: nil)
        let turn = RealtimeAudioTurn()
        try await turn.append(Data(repeating: 0, count: 4_800)) { engine }
        do {
            _ = try await turn.finish()
            XCTFail("Expected failure, not the last hypothesis")
        } catch Engine.Failure.finish {}
        await turn.close()
    }

    func testTinyEventsUseCommittedWordsOnlyAndPreservePunctuation() throws {
        var transcript = LiveTranscript()
        try transcript.consume(.tinyEvents(#"[{"type":"partial","words":[{"text":"ignore"}]},{"type":"commit","words":[{"text":"Hello"},{"text":",","join":true}]}]"#))
        try transcript.consume(.tinyEvents(#"[{"type":"commit","words":[{"text":"world"},{"text":"!","join":true}]}]"#))
        XCTAssertEqual(transcript.text, "Hello, world!")
    }
}
