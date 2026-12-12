import Foundation

enum WhisperVoiceActivity {
    /// Keep a quiet file available to the decoder even if no region exceeds the threshold.
    static func ranges(in samples: [Float]) -> [Range<Int>] {
        guard !samples.isEmpty else { return [] }
        let segments = detectSpeechSegments(samples: samples)
        if segments.isEmpty { return [samples.indices] }
        return segments.map { $0.startSample..<$0.endSample }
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
