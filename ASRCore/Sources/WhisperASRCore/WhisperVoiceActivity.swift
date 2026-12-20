import Foundation

enum WhisperVoiceActivity {
    /// Long digital silence can make Whisper invent a subtitle or cut through
    /// the first word. Keep quiet audio, including any nonzero samples, intact.
    static func whisperWindows(_ samples: [Float]) -> [Range<Int>] {
        let rate = Int(AudioFileLimits.targetRate)
        var regions = [Range<Int>]()
        var start = 0
        var end = 0
        for offset in stride(from: 0, to: samples.count, by: rate) {
            let next = min(offset + rate, samples.count)
            guard samples[offset..<next].contains(where: { $0 != 0 }) else { continue }
            if offset - end >= 2 * rate {
                if end > start { regions.append(start..<end) }
                start = min(offset, samples.count - rate)
            }
            end = next
        }
        guard end > start else { return [] }
        if samples.count - end < 2 * rate { end = samples.count }
        regions.append(start..<end)
        return split(samples, regions: regions, limit: 30 * rate, whisper: true)
    }

    static func windows(_ samples: [Float], seconds: Int = 30) -> [Range<Int>] {
        guard !samples.isEmpty else { return [] }
        return split(samples, regions: [samples.indices], limit: seconds * Int(AudioFileLimits.targetRate),
                     whisper: false)
    }

    /// Energy peaks only suggest cut points. Never discard quieter words between them.
    private static func split(_ samples: [Float], regions: [Range<Int>],
                              limit: Int, whisper: Bool) -> [Range<Int>] {
        let rate = Int(AudioFileLimits.targetRate)
        let minimumTail = whisper ? rate : 0
        precondition(limit > minimumTail)
        guard regions.contains(where: { $0.count > limit }) else { return regions }
        let speech = detectSpeechSegments(samples: samples)
        let pauses = zip(speech, speech.dropFirst()).map { ($0.endSample + $1.startSample) / 2 }
        var result = [Range<Int>]()
        var cursor = 0
        for region in regions {
            var start = region.lowerBound
            while region.upperBound - start > limit {
                let end = min(start + limit, region.upperBound - minimumTail)
                var split = end
                while cursor < pauses.count && pauses[cursor] <= end {
                    if pauses[cursor] >= start + limit - min(10 * rate, limit / 2) { split = pauses[cursor] }
                    cursor += 1
                }
                if whisper && split == end {
                    split = quietBoundary(samples, from: start + limit - 10 * rate, to: end)
                }
                result.append(start..<split)
                start = split
            }
            result.append(start..<region.upperBound)
        }
        return result
    }

    /// Below the activity threshold a quiet sentence can still contain short
    /// pauses. Look for 200 ms with at most a quarter of the local mean power.
    private static func quietBoundary(_ samples: [Float], from: Int, to: Int) -> Int {
        let block = Int(AudioFileLimits.targetRate) / 50
        let width = 10
        let count = (to - from) / block
        var energy = [Double](repeating: 0, count: width)
        var total = 0.0
        var recent = 0.0
        var minimum = Double.infinity
        var cut = to
        for i in 0..<count {
            let start = from + i * block
            var power = 0.0
            for value in samples[start..<(start + block)] { power += Double(value) * Double(value) }
            let slot = i % width
            recent += power - energy[slot]
            energy[slot] = power
            total += power
            if i + 1 >= width && recent <= minimum {
                minimum = recent
                cut = start + block - width * block / 2
            }
        }
        return minimum * Double(count) < total * Double(width) * 0.25 ? cut : to
    }

    private struct SpeechSegment {
        let startSample: Int
        let endSample: Int
    }

    /// Simple energy-based Voice Activity Detection
    /// - Parameters:
    ///   - samples: Audio samples at 16kHz
    ///   - sampleRate: Sample rate (should be 16000)
    ///   - energyThreshold: Energy threshold for speech detection (0.0-1.0)
    ///   - minSpeechDuration: Minimum duration to consider as speech (seconds)
    ///   - minSilenceDuration: Minimum duration to consider as silence (seconds)
    /// - Returns: Array of detected speech segments
    private static func detectSpeechSegments(samples: [Float],
                                           sampleRate: Double = AudioFileLimits.targetRate,
                                           energyThreshold: Float = 0.02,
                                           minSpeechDuration: Double = 0.3,
                                           minSilenceDuration: Double = 0.5) -> [SpeechSegment] {
        // Optimized energy-based VAD: sliding RMS without per-window allocations
        let windowSize = max(1, Int(sampleRate * 0.02)) // ~20ms
        let hopSize = max(1, windowSize / 2)

        guard samples.count >= windowSize else {
            return []
        }

        var speechSegments: [SpeechSegment] = []
        var isSpeech = false
        var speechStartSample = 0
        var lastSpeechEndSample = 0

        // Initialize sum of squares for the first window
        var sumSquares: Float = 0
        for i in 0..<windowSize {
            let s = samples[i]
            sumSquares += s * s
        }

        var windowStart = 0
        var windowEnd = windowSize

        func rmsEnergy() -> Float {
            return sqrt(max(0, sumSquares) / Float(windowSize))
        }

        while windowEnd <= samples.count {
            let energy = rmsEnergy()

            if energy > energyThreshold {
                if !isSpeech {
                    speechStartSample = windowStart
                    isSpeech = true
                }
                lastSpeechEndSample = windowEnd
            } else {
                if isSpeech {
                    let silenceDuration = Double(windowStart - lastSpeechEndSample) / sampleRate
                    if silenceDuration > minSilenceDuration {
                        let speechDuration = Double(lastSpeechEndSample - speechStartSample) / sampleRate
                        if speechDuration > minSpeechDuration {
                            speechSegments.append(SpeechSegment(
                                startSample: speechStartSample,
                                endSample: lastSpeechEndSample
                            ))
                        }
                        isSpeech = false
                    }
                }
            }

            // Advance by hop; update sumSquares incrementally
            if windowEnd + hopSize > samples.count {
                break
            }

            // Remove leaving samples
            let leaveCount = hopSize
            for i in windowStart..<(windowStart + leaveCount) {
                let s = samples[i]
                sumSquares -= s * s
            }
            // Add incoming samples
            for i in windowEnd..<(windowEnd + hopSize) {
                let s = samples[i]
                sumSquares += s * s
            }

            windowStart += hopSize
            windowEnd += hopSize
        }

        // Close any pending speech segment
        if isSpeech {
            let speechDuration = Double(lastSpeechEndSample - speechStartSample) / sampleRate
            if speechDuration > minSpeechDuration {
                speechSegments.append(SpeechSegment(
                    startSample: speechStartSample,
                    endSample: lastSpeechEndSample
                ))
            }
        }

        return speechSegments
    }
}
