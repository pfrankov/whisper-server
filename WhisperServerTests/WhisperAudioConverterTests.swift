import AVFoundation
import XCTest
@testable import WhisperServer

final class WhisperAudioConverterTests: XCTestCase {
    func testReadsPastTheFirstBufferAndKeepsShortFinalBlock() throws {
        let original = [Float](repeating: -0.5, count: 16_000) + [Float](repeating: 0.25, count: 17)
        let url = try audioURL(original)
        defer { try? FileManager.default.removeItem(at: url) }
        let samples = try XCTUnwrap(WhisperAudioConverter.convertToWhisperFormat(from: url))
        XCTAssertEqual(samples.count, original.count)
        XCTAssertEqual(samples.first, -0.5)
        XCTAssertEqual(samples.last, 0.25)
    }

    private func audioURL(_ samples: [Float]) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
        let format = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000,
                                                 channels: 1, interleaved: false))
        let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32,
                                   interleaved: false)
        let count = AVAudioFrameCount(samples.count)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count))
        buffer.frameLength = count
        let channel = try XCTUnwrap(buffer.floatChannelData?[0])
        channel.update(from: samples, count: samples.count)
        try file.write(from: buffer)
        return url
    }

    func testQuietSpeechSurvivesLouderNeighbors() throws {
        let quiet = [Float](repeating: 0.004, count: 16_000)
        let loud = [Float](repeating: 0.1, count: 16_000)
        let original = quiet + loud + quiet + loud + quiet
        let url = try audioURL(original)
        defer { try? FileManager.default.removeItem(at: url) }
        let chunks = try XCTUnwrap(WhisperAudioConverter.speechChunks(from: url))
        XCTAssertEqual(chunks.count, 1)
        let chunk = try XCTUnwrap(chunks.first)
        XCTAssertEqual(chunk.startTime, 0)
        XCTAssertEqual(chunk.endTime, 5)
        XCTAssertTrue(chunk.samples.elementsEqual(original))
    }

    func testSilentWindowDoesNotShiftTheNextSubtitle() throws {
        let pause = [Float](repeating: 0, count: 30 * 16_000)
        let quiet = [Float](repeating: -0.002, count: 16_000)
        let url = try audioURL(pause + quiet)
        defer { try? FileManager.default.removeItem(at: url) }
        let chunks = try XCTUnwrap(WhisperAudioConverter.speechChunks(from: url))
        XCTAssertEqual(chunks.count, 1)
        let chunk = try XCTUnwrap(chunks.first)
        XCTAssertEqual(chunk.startTime, 30)
        XCTAssertEqual(chunk.endTime, 31)
        XCTAssertTrue(chunk.samples.elementsEqual(quiet))
    }

    func testDigitalSilenceProducesNoWhisperInput() throws {
        let url = try audioURL([Float](repeating: 0, count: 32_000))
        defer { try? FileManager.default.removeItem(at: url) }
        let chunks = try XCTUnwrap(WhisperAudioConverter.speechChunks(from: url))
        XCTAssertTrue(chunks.isEmpty)
    }

    func testFailureAfterFirstWindowRejectsTheWholeRecording() throws {
        let url = try audioURL([Float](repeating: 0.003, count: 31 * 16_000))
        defer { try? FileManager.default.removeItem(at: url) }
        let chunks = try XCTUnwrap(WhisperAudioConverter.speechChunks(from: url))
        var calls = 0
        let text: [String]? = WhisperTranscriptionService.processChunks(chunks, modelName: nil) { _ in
            calls += 1
            return calls == 1 ? ["first sentence"] : nil
        }
        XCTAssertEqual(calls, 2)
        XCTAssertNil(text)
    }

    func testRejectsNonfinitePCMInLaterBlocks() throws {
        for invalid in [Float.nan, .infinity, -.infinity] {
            let url = try audioURL([Float](repeating: 0.01, count: 16_000) + [invalid])
            defer { try? FileManager.default.removeItem(at: url) }
            XCTAssertTrue(WhisperAudioConverter.convertToWhisperFormat(from: url) == nil)
        }
    }
}
