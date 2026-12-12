import Foundation

enum AudioInput {
    static func decode(_ data: Data) async throws -> [Float] {
        guard !data.isEmpty, data.count <= BoundedMultipartUpload.maxBytes else { throw WaveAudio.Failure.malformed }
        if data.starts(with: "RIFF".utf8) { return try WaveAudio.decode(data: data) }
        // Keep the blocking child process off Vapor's event loop and Swift's cooperative executor.
        let result: [Float] = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try convert(data) })
            }
        }
        try Task.checkCancellation()
        return result
    }

    private static func convert(_ data: Data) throws -> [Float] {
        let manager = FileManager.default
        let paths = ProcessInfo.processInfo.environment["PATH"]?.split(separator: ":") ?? []
        guard let executable = paths.filter({ $0.hasPrefix("/") })
            .map({ URL(fileURLWithPath: String($0)).appendingPathComponent("ffmpeg") })
            .first(where: { manager.isExecutableFile(atPath: $0.path) }) else {
            throw Command.Invalid("Install FFmpeg 7 or newer to decode compressed audio.")
        }
        let directory = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try manager.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? manager.removeItem(at: directory) }
        let source = directory.appendingPathComponent("input")
        let pcm = directory.appendingPathComponent("audio.f32")
        try data.write(to: source)
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        guard manager.createFile(atPath: pcm.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
        let output = try FileHandle(forWritingTo: pcm)
        defer { try? output.close() }
        let process = Process()
        process.executableURL = executable
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        // A seekable descriptor supports M4A with trailing metadata without accepting URLs or playlists.
        process.arguments = [
            "-nostdin", "-v", "error", "-xerror", "-threads", "2",
            "-protocol_whitelist", "fd", "-format_whitelist", "mp3,mov,mp4,m4a,3gp,3g2,mj2,aac,flac,ogg,matroska,webm",
            "-fd", "0", "-i", "fd:", "-map", "0:a:0", "-ac", "1", "-ar", "16000",
            "-t", String(Int(AudioFileLimits.maximumDuration) + 1), "-f", "f32le", "pipe:1"
        ]
        let done = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in done.signal() }
        try process.run()
        if done.wait(timeout: .now() + 120) == .timedOut {
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
            process.waitUntilExit()
            throw WaveAudio.Failure.malformed
        }
        let length = try output.offset()
        guard length <= AudioFileLimits.maximumOutputFrames * 4 else { throw WaveAudio.Failure.tooLong }
        guard process.terminationStatus == 0, length > 0, length.isMultiple(of: 4) else {
            throw WaveAudio.Failure.malformed
        }
        let raw = try Data(contentsOf: pcm, options: .mappedIfSafe)
        var samples = [Float](repeating: 0, count: Int(length) / 4)
        _ = samples.withUnsafeMutableBytes { raw.copyBytes(to: $0) }
        guard samples.allSatisfy(\.isFinite) else { throw WaveAudio.Failure.malformed }
        return samples
    }
}
