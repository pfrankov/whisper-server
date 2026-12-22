import Foundation
import XCTest
@testable import WhisperServerCLI

final class WaveAudioTests: XCTestCase {
    private func littleEndian(_ number: Int, bytes: Int) -> Data {
        Data((0..<bytes).map { UInt8(truncatingIfNeeded: number >> (8 * $0)) })
    }

    private func wav(_ samples: [Int16], rate: Int = 16_000, channels: Int = 1, metadata: Bool = false) -> Data {
        var body = Data("WAVEfmt ".utf8)
        body += littleEndian(16, bytes: 4)
        body += littleEndian(1, bytes: 2)
        body += littleEndian(channels, bytes: 2)
        body += littleEndian(rate, bytes: 4)
        body += littleEndian(rate * channels * 2, bytes: 4)
        body += littleEndian(channels * 2, bytes: 2)
        body += littleEndian(16, bytes: 2)
        if metadata { body += Data("JUNK".utf8) + Data([1, 0, 0, 0, 42, 0]) }
        body += Data("data".utf8) + littleEndian(samples.count * 2, bytes: 4)
        for sample in samples { body += littleEndian(Int(sample), bytes: 2) }
        return Data("RIFF".utf8) + littleEndian(body.count, bytes: 4) + body
    }

    func testDecodedFrameLimitAppliesBeforeResampling() throws {
        let data = wav([1, 2, 3, 4], rate: 8_000)
        XCTAssertEqual(try WaveAudio.decode(data: data, maximumFrames: 8).count, 8)
        XCTAssertThrowsError(try WaveAudio.decode(data: data, maximumFrames: 7))
        XCTAssertEqual(FileModel.cohereNano.maximumSeconds, 600)
        XCTAssertEqual(FileModel.gigaAM.maximumSeconds, 600)
        XCTAssertEqual(FileModel.whisperTurbo.maximumSeconds, 7200)
    }

    func testPCM16PreservesSignedSamplesAndSkipsPaddedChunks() throws {
        let data = wav([.min, -16_384, 0, .max], metadata: true)
        XCTAssertEqual(try WaveAudio.decode(data: data), [-1, -0.5, 0, 32_767.0 / 32_768])
    }

    func testMonoVectorsAndTailsAreExactAtUnalignedOffsets() throws {
        let values = (0...65_535).map { Int16(truncatingIfNeeded: $0) }
        let data = Data([0]) + wav(values, metadata: true)
        XCTAssertEqual(try WaveAudio.decode(data: data.dropFirst()), values.map { Float($0) / 32_768 })
        for count in 1...17 {
            let samples = Array(values.suffix(count))
            let bytes = Data([1, 2, 3]) + wav(samples)
            XCTAssertEqual(try WaveAudio.decode(data: bytes.dropFirst(3)), samples.map { Float($0) / 32_768 })
        }
    }

    func testStereoDownmixAvoidsOverflowAndAcceptsUnalignedBuffers() throws {
        let data = Data([0]) + wav([.min, .min, -20_000, 20_000, 16_384, 0], channels: 2)
        XCTAssertEqual(try WaveAudio.decode(data: data.dropFirst()), [-1, 0, 0.25])
    }

    func testRateConversionPreservesToneAndRejectsAliasing() throws {
        func tone(rate: Int, frequency: Double) throws -> [Float] {
            let input = (0..<(rate / 5)).map { frame in
                Int16(16_384 * sin(2 * .pi * frequency * Double(frame) / Double(rate)))
            }
            return try WaveAudio.decode(data: wav(input, rate: rate))
        }

        for rate in [8_000, 11_025, 22_050, 24_000, 32_000, 44_100, 48_000] {
            let output = try tone(rate: rate, frequency: 1_000)
            XCTAssertEqual(output.count, 3_200)
            for i in stride(from: 64, to: output.count - 64, by: 31) {
                XCTAssertEqual(output[i], Float(0.5 * sin(.pi * Double(i) / 8)), accuracy: 0.003, "rate \(rate)")
            }
        }
        let rejected = try tone(rate: 48_000, frequency: 10_000)
        XCTAssertTrue(rejected.dropFirst(64).dropLast(64).allSatisfy { abs($0) < 0.005 })
    }

    func testTruncationInconsistentLengthsAndUnsupportedFormatsFail() {
        let data = wav([1, 2, 3, 4])
        for length in 0..<data.count {
            var truncated = data.prefix(length)
            if length >= 12 { truncated.replaceSubrange(4..<8, with: littleEndian(length - 8, bytes: 4)) }
            XCTAssertThrowsError(try WaveAudio.decode(data: truncated))
        }
        for (index, value) in [(4, 255), (16, 255), (20, 3), (22, 0), (28, 1), (32, 4), (34, 8), (43, 255)] {
            var invalid = data
            invalid[index] = UInt8(value)
            XCTAssertThrowsError(try WaveAudio.decode(data: invalid), "offset \(index)")
        }
        for invalid in [wav([]), wav([1], channels: 2), wav([0], rate: 1), wav([0], rate: 192_000)] {
            XCTAssertThrowsError(try WaveAudio.decode(data: invalid))
        }
    }
}
