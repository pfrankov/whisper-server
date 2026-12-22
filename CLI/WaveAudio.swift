import Foundation

/// RIFF/WAVE PCM16 input for the headless server. Only decoded mono samples survive the call.
enum WaveAudio {
    enum Failure: LocalizedError {
        case malformed, unsupported, tooLong

        var errorDescription: String? {
            switch self {
            case .malformed: return "Invalid or incomplete WAV audio."
            case .unsupported: return "Expected a PCM16 WAV file with one or two channels at 8 to 48 kHz."
            case .tooLong: return "Audio exceeds the maximum duration."
            }
        }
    }

    static func decode(data: Data, maximumFrames: Int = AudioFileLimits.maximumOutputFrames) throws -> [Float] {
        try data.withUnsafeBytes { try decode(bytes: $0, maximumFrames: maximumFrames) }
    }

    private static func decode(bytes: UnsafeRawBufferPointer, maximumFrames: Int) throws -> [Float] {
        // All integer fields are little-endian. Check each enclosing header before reading fields.
        func word(_ i: Int) -> Int { Int(bytes[i]) | (Int(bytes[i + 1]) << 8) }
        func dword(_ i: Int) -> Int { word(i) | (word(i + 2) << 16) }

        guard bytes.count >= 12, bytes[0..<4].elementsEqual("RIFF".utf8),
              bytes[8..<12].elementsEqual("WAVE".utf8) else { throw Failure.unsupported }
        guard dword(4) == bytes.count - 8 else { throw Failure.malformed }

        var format: (channels: Int, rate: Int)?
        var audio: Range<Int>?
        var offset = 12
        while offset < bytes.count {
            try Task.checkCancellation()
            guard bytes.count - offset >= 8 else { throw Failure.malformed }
            let id = bytes[offset..<(offset + 4)]
            let size = dword(offset + 4)
            offset += 8
            let padded = size + size % 2
            guard padded <= bytes.count - offset else { throw Failure.malformed }
            if id.elementsEqual("fmt ".utf8) {
                guard format == nil, size >= 16 else { throw Failure.malformed }
                let channels = word(offset + 2)
                let rate = dword(offset + 4)
                guard word(offset) == 1, (1...2).contains(channels), (8_000...48_000).contains(rate),
                      word(offset + 14) == 16 else { throw Failure.unsupported }
                guard word(offset + 12) == channels * 2, dword(offset + 8) == rate * channels * 2 else {
                    throw Failure.malformed
                }
                format = (channels, rate)
            } else if id.elementsEqual("data".utf8) {
                guard audio == nil, size > 0 else { throw Failure.malformed }
                audio = offset..<(offset + size)
            }
            offset += padded
        }

        guard let (channels, rate) = format, let audio, audio.count % (channels * 2) == 0 else {
            throw Failure.malformed
        }
        let frames = audio.count / (channels * 2)
        guard let limit = AudioFileLimits.outputFrames(
            inputFrames: Int64(frames), rate: Double(rate), channels: UInt32(channels)
        ), limit <= maximumFrames else { throw Failure.tooLong }

        func mono(_ frame: Int) -> Float {
            let i = audio.lowerBound + frame * channels * 2
            let left = Float(Int16(truncatingIfNeeded: word(i)))
            if channels == 1 { return left / 32_768 }
            let right = Float(Int16(truncatingIfNeeded: word(i + 2)))
            return (left + right) / 65_536
        }

        let target = Int(AudioFileLimits.targetRate)
        // The mono 16 kHz path only needs exact signed scaling. Read unaligned
        // little-endian samples in vectors and fill the final PCM buffer once.
        #if _endian(little)
        if rate == target && channels == 1 {
            return try [Float](unsafeUninitializedCapacity: frames) { output, count in
                let target = UnsafeMutableRawBufferPointer(output)
                var i = 0
                while i + 8 <= frames {
                    if i % 4_096 == 0 { try Task.checkCancellation() }
                    let samples = bytes.loadUnaligned(fromByteOffset: audio.lowerBound + i * 2, as: SIMD8<Int16>.self)
                    let scaled = SIMD8<Float>(samples) * (1.0 / 32_768.0)
                    target.storeBytes(of: scaled, toByteOffset: i * MemoryLayout<Float>.stride, as: SIMD8<Float>.self)
                    i += 8
                }
                while i < frames {
                    output[i] = mono(i)
                    i += 1
                }
                count = frames
            }
        }
        #endif

        var output: [Float] = []
        output.reserveCapacity(limit)
        if rate == target {
            for frame in 0..<frames {
                if frame % 4_096 == 0 { try Task.checkCancellation() }
                output.append(mono(frame))
            }
            return output
        }

        // Quantize only the filter phase, never the sample position. All common rates
        // (including 44.1 kHz and 11.025 kHz) align exactly on this grid.
        let phaseCount = 640
        let radius = rate / 1_000
        let cutoff = 0.48 * min(1, Double(target) / Double(rate))
        var phases = [[Float]?](repeating: nil, count: phaseCount)
        let count = max(1, (frames * target + rate / 2) / rate)
        for frame in 0..<count {
            if frame % 4_096 == 0 { try Task.checkCancellation() }
            let time = frame * rate
            let center = time / target
            let phase = (time % target) * phaseCount / target
            let taps = phases[phase] ?? PCMResamplingFilter.coefficients(
                radius: radius, phase: Double(phase) / Double(phaseCount), cutoff: cutoff
            )
            phases[phase] = taps
            let first = center - radius
            var sample: Float = 0
            for tap in max(0, -first)..<min(taps.count, frames - first) {
                sample += mono(first + tap) * taps[tap]
            }
            output.append(sample)
        }
        return output
    }
}
