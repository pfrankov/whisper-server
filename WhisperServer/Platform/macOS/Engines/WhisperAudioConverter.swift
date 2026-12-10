import AVFoundation
import Foundation

/// Decodes supported files to mono float PCM for local recognition.
enum WhisperAudioConverter {
    static let targetSampleRate = AudioFileLimits.targetRate

    private struct SpeechSegment {
        let startSample: Int
        let endSample: Int
    }

    static func convertToWhisperFormat(from url: URL) -> [Float]? {
        guard let file = try? AVAudioFile(forReading: url) else { return nil }
        let source = file.processingFormat
        let length = file.length
        guard let estimatedFrames = AudioFileLimits.outputFrames(
            inputFrames: length, rate: source.sampleRate, channels: source.channelCount
        ), let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: targetSampleRate,
                                      channels: 1, interleaved: false) else { return nil }

        let blockFrames = AVAudioFrameCount(min(length, Int64(source.sampleRate)))
        guard let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: blockFrames) else { return nil }
        let matchesTarget = source == target
        let converter = matchesTarget ? nil : AVAudioConverter(from: source, to: target)
        guard matchesTarget || converter != nil else { return nil }
        let output = converter.flatMap { _ in
            AVAudioPCMBuffer(pcmFormat: target, frameCapacity: AVAudioFrameCount(targetSampleRate * 1.1))
        }
        guard matchesTarget || output != nil else { return nil }

        var samples: [Float] = []
        // Avoid allocating an entire large result from metadata alone.
        samples.reserveCapacity(min(estimatedFrames, 960_000))
        var remaining = length
        while remaining > 0 {
            guard !Task.isCancelled else { return nil }
            let requested = AVAudioFrameCount(min(remaining, Int64(blockFrames)))
            do { try file.read(into: input, frameCount: requested) } catch { return nil }
            guard input.frameLength > 0 else { break }
            remaining -= Int64(input.frameLength)

            let pcm: AVAudioPCMBuffer
            if let converter, let output {
                var error: NSError?
                var provided = false
                let status = converter.convert(to: output, error: &error) { _, flag in
                    flag.pointee = provided ? .noDataNow : .haveData
                    if provided { return nil }
                    provided = true
                    return input
                }
                guard status != .error, error == nil else { return nil }
                pcm = output
            } else {
                pcm = input
            }

            let count = Int(pcm.frameLength)
            guard count > 0 else { continue }
            guard samples.count <= AudioFileLimits.maximumOutputFrames - count,
                  let channel = pcm.floatChannelData?[0] else { return nil }
            samples.append(contentsOf: UnsafeBufferPointer(start: channel, count: count))
        }
        return samples.isEmpty ? nil : samples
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
                                           sampleRate: Double = targetSampleRate,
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

    /// Whisper uses one VAD policy. Keep a quiet file available to the decoder
    /// so low-volume speech below the energy threshold is not discarded.
    static func speechChunks(from url: URL) -> [(samples: [Float], startTime: Double, endTime: Double)]? {
        guard let samples = convertToWhisperFormat(from: url) else { return nil }
        let rate = targetSampleRate
        let segments = detectSpeechSegments(samples: samples)
        if segments.isEmpty { return [(samples, 0, Double(samples.count) / rate)] }
        return segments.map { segment in
            (
                Array(samples[segment.startSample..<segment.endSample]),
                Double(segment.startSample) / rate,
                Double(segment.endSample) / rate
            )
        }
    }
}
