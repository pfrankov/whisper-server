import AVFoundation
import XCTest
@testable import WhisperServer

final class WhisperAudioConverterTests: XCTestCase {
    func testReadsPastTheFirstBufferAndKeepsShortFinalBlock() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
        defer { try? FileManager.default.removeItem(at: url) }
        let format = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000,
                                                 channels: 1, interleaved: false))
        let count: AVAudioFrameCount = 16_017
        do {
            let file = try AVAudioFile(forWriting: url, settings: format.settings,
                                       commonFormat: .pcmFormatFloat32, interleaved: false)
            let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count))
            buffer.frameLength = count
            let channel = try XCTUnwrap(buffer.floatChannelData?[0])
            for i in 0..<Int(count) { channel[i] = i < 16_000 ? -0.5 : 0.25 }
            try file.write(from: buffer)
        }
        let samples = try XCTUnwrap(WhisperAudioConverter.convertToWhisperFormat(from: url))
        XCTAssertEqual(samples.count, Int(count))
        XCTAssertEqual(samples.first, -0.5)
        XCTAssertEqual(samples.last, 0.25)
    }
}
