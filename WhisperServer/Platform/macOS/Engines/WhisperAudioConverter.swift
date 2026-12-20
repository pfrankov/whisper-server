import AVFoundation
import Foundation

/// Decodes supported files to mono float PCM for local recognition.
enum WhisperAudioConverter {
    static let targetSampleRate = AudioFileLimits.targetRate

    static func convertToWhisperFormat(from url: URL, maximumSeconds: Int = Int(AudioFileLimits.maximumDuration)) -> [Float]? {
        guard let file = try? AVAudioFile(forReading: url) else { return nil }
        let source = file.processingFormat
        let length = file.length
        guard let estimatedFrames = AudioFileLimits.outputFrames(
            inputFrames: length, rate: source.sampleRate, channels: source.channelCount
        ), estimatedFrames <= maximumSeconds * Int(targetSampleRate),
              let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: targetSampleRate,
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
            let frames = UnsafeBufferPointer(start: channel, count: count)
            guard frames.allSatisfy(\.isFinite) else { return nil }
            samples.append(contentsOf: frames)
        }
        return samples.isEmpty ? nil : samples
    }

    typealias Chunk = (samples: [Float], startTime: Double, endTime: Double)
    typealias SpeechChunks = LazyMapCollection<[Range<Int>], Chunk>

    /// Retain one recording and materialize only the active Whisper window.
    static func speechChunks(from url: URL) -> SpeechChunks? {
        guard let samples = convertToWhisperFormat(from: url) else { return nil }
        return WhisperVoiceActivity.whisperWindows(samples).lazy.map { range in
            (Array(samples[range]), Double(range.lowerBound) / targetSampleRate, Double(range.upperBound) / targetSampleRate)
        }
    }
}
