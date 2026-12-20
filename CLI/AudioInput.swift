import Foundation

enum AudioInput {
    static func decode(_ data: Data, model: FileModel, maximumSeconds: Int? = nil) async throws -> [Float] {
        let seconds = min(model.maximumSeconds, maximumSeconds ?? model.maximumSeconds)
        guard !data.isEmpty, data.count <= BoundedMultipartUpload.maxBytes else { throw WaveAudio.Failure.malformed }
        if data.starts(with: "RIFF".utf8) {
            return try WaveAudio.decode(data: data, maximumFrames: seconds * Int(AudioFileLimits.targetRate))
        }
        // Keep the blocking child process off Vapor's event loop and Swift's cooperative executor.
        let result: [Float] = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try convert(data, seconds: seconds) })
            }
        }
        try Task.checkCancellation()
        return result
    }

    private static func convert(_ data: Data, seconds: Int) throws -> [Float] {
        let manager = FileManager.default
        let paths = ProcessInfo.processInfo.environment["PATH"]?.split(separator: ":") ?? []
        guard let executable = paths.filter({ $0.hasPrefix("/") })
            .map({ URL(fileURLWithPath: String($0)).appendingPathComponent("ffmpeg") })
            .first(where: { manager.isExecutableFile(atPath: $0.path) }) else {
            throw Command.Invalid("Install FFmpeg 7 or newer to decode compressed audio.")
        }
        // A seekable descriptor supports M4A with trailing metadata without accepting URLs or playlists.
        let arguments = [
            "-nostdin", "-v", "error", "-xerror", "-threads", "2",
            "-protocol_whitelist", "fd", "-format_whitelist", "mp3,mov,mp4,m4a,3gp,3g2,mj2,aac,flac,ogg,matroska,webm",
            "-fd", "0", "-i", "fd:", "-map", "0:a:0", "-ac", "1", "-ar", "16000",
            "-t", String(seconds + 1), "-f", "f32le", "pipe:1"
        ]
        let raw = try AudioProcess.run(
            executable, arguments: arguments, timeout: 120, maximumBytes: seconds * Int(AudioFileLimits.targetRate) * 4
        ) { try data.write(to: $0) }
        guard raw.count.isMultiple(of: 4) else { throw WaveAudio.Failure.malformed }
        var samples = [Float](repeating: 0, count: raw.count / 4)
        _ = samples.withUnsafeMutableBytes { raw.copyBytes(to: $0) }
        guard samples.allSatisfy(\.isFinite) else { throw WaveAudio.Failure.malformed }
        return samples
    }
}
