/// Bounds the decoded working set before a provider reserves a PCM buffer.
enum AudioFileLimits {
    static let targetRate = 16_000.0
    static let maximumDuration = 7_200.0
    static let maximumOutputFrames = Int(targetRate * maximumDuration)

    static func outputFrames(inputFrames: Int64, rate: Double, channels: UInt32) -> Int? {
        guard inputFrames > 0, (1...384_000).contains(rate), (1...32).contains(channels) else { return nil }
        let duration = Double(inputFrames) / rate
        guard duration <= maximumDuration else { return nil }
        return max(1, Int((duration * targetRate).rounded(.up)))
    }
}
