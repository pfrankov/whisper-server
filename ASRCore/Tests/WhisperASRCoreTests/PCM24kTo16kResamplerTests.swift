import Foundation
import XCTest
@testable import WhisperASRCore

final class PCM24kTo16kResamplerTests: XCTestCase {
    private typealias Resampler = PCM24kTo16kResampler

    private func pcm(_ samples: [Int16]) -> Data {
        Data(samples.flatMap { value -> [UInt8] in
            let bits = UInt16(bitPattern: value)
            return [UInt8(truncatingIfNeeded: bits), UInt8(truncatingIfNeeded: bits >> 8)]
        })
    }

    private func resample(_ bytes: Data) -> [Float] {
        var resampler = Resampler()
        var output = resampler.append(bytes)
        output += resampler.finish()
        return output
    }

    func testResample24kPCM16To16kPreservesDurationAndSignedSamples() {
        let output = resample(pcm(Array(repeating: -16_384, count: 6_000)))
        XCTAssertEqual(output.count, 4_000)
        XCTAssertEqual(output[output.count / 2], -0.5, accuracy: 0.0001)
    }

    func testResamplingIsIndependentOfPacketBoundariesAndFlushesTail() {
        let bytes = pcm((0 ..< 1_103).map { Int16(($0 * 821) % 29_000 - 14_500) })
        let expected = resample(bytes)
        var packetized = Resampler()
        var actual: [Float] = []
        let packetSizes = [2, 4, 6, 14, 62, 128, 320, 4]
        var offset = 0
        var packets = 0
        while offset < bytes.count {
            let end = min(offset + packetSizes[packets % packetSizes.count], bytes.count)
            actual += packetized.append(bytes.subdata(in: offset ..< end))
            offset = end
            packets += 1
        }
        XCTAssertFalse(actual.isEmpty)
        XCTAssertLessThan(actual.count, expected.count)
        actual += packetized.finish()
        XCTAssertEqual(actual, expected)
        XCTAssertEqual(actual.count, (1_103 * 2 + 1) / 3)
        XCTAssertTrue(packetized.finish().isEmpty)
    }

    func testResamplerSuppressesFrequenciesAboveOutputNyquist() {
        func toneRMS(frequency: Double) -> Double {
            let input = pcm((0 ..< 6_000).map {
                Int16(16_384 * sin(2 * .pi * frequency * Double($0) / 24_000))
            })
            let stable = resample(input).dropFirst(64).dropLast(64)
            return sqrt(stable.reduce(0) { $0 + Double($1 * $1) } / Double(stable.count))
        }
        XCTAssertEqual(toneRMS(frequency: 1_000), 0.5 / sqrt(2), accuracy: 0.003)
        XCTAssertLessThan(toneRMS(frequency: 10_000), 0.01)
    }
}
