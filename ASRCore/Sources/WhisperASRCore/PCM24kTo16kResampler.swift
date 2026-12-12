import Foundation

/// Unit-gain Hann-windowed low-pass kernel shared by realtime and file resampling.
/// Both phase and cutoff are expressed in input sample units.
enum PCMResamplingFilter {
    static func coefficients(radius: Int, phase: Double, cutoff: Double) -> [Float] {
        let coefficients = (-radius ... radius).map { offset -> Double in
            let t = Double(offset) - phase
            guard abs(t) < Double(radius) else { return 0 }
            let omega = 2 * Double.pi * cutoff * t
            let lowpass = t == 0 ? 2 * cutoff : sin(omega) / (Double.pi * t)
            let window = 0.5 + 0.5 * cos(Double.pi * t / Double(radius))
            return lowpass * window
        }
        let gain = coefficients.reduce(0, +)
        return coefficients.map { Float($0 / gain) }
    }
}

/// Simple fixed 3:2 polyphase FIR. The two phases sample the same low-pass
/// kernel at integer and half-integer input positions. Delay each output by
/// up to 24 samples (1 ms) to use genuine lookahead across packet boundaries.
struct PCM24kTo16kResampler {
    private static let radius = 24
    private static let phases: [[Float]] = (0 ... 1).map { phase in
        let radius = PCM24kTo16kResampler.radius
        let cutoff = 0.32 // Below the 16 kHz output Nyquist, normalized to 24 kHz input.
        return PCMResamplingFilter.coefficients(radius: radius, phase: Double(phase) / 2, cutoff: cutoff)
    }

    private var input: [Float] = []
    private var start = 0
    private var sampleCount = 0
    private var outputCount = 0

    mutating func append(_ bytes: Data) -> [Float] {
        bytes.withUnsafeBytes { (pcm: UnsafeRawBufferPointer) in
            for index in stride(from: 0, to: pcm.count - pcm.count % 2, by: 2) {
                let sample = UInt16(pcm[index]) | (UInt16(pcm[index + 1]) << 8)
                input.append(Float(Int16(bitPattern: sample)) / 32768)
            }
        }
        sampleCount += bytes.count / 2
        return reduce(final: false)
    }

    mutating func finish() -> [Float] { reduce(final: true) }

    private mutating func reduce(final: Bool) -> [Float] {
        let radius = Self.radius
        let limit = (sampleCount * 2 + 1) / 3 // Nearest 16 kHz duration.
        var result: [Float] = []
        result.reserveCapacity(max(0, limit - outputCount))
        while outputCount < limit {
            let position = outputCount * 3 / 2
            if !final && position + radius >= sampleCount { break }
            let filter = Self.phases[outputCount % 2]
            let first = position - radius
            let left = max(0, -first)
            let right = min(filter.count, sampleCount - first)
            var value: Float = 0
            for tap in left ..< right {
                value += input[first + tap - start] * filter[tap]
            }
            result.append(value)
            outputCount += 1
        }
        let retainedFrom = max(0, outputCount * 3 / 2 - radius)
        let discarded = min(input.count, retainedFrom - start)
        if discarded > 0 {
            input.removeFirst(discarded)
            start += discarded
        }
        return result
    }
}
