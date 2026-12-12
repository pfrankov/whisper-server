import Foundation

/// Pass media through seekable descriptors. Neither child receives user-controlled paths or URLs.
enum AudioProcess {
    static func run(
        _ executable: URL, arguments: [String], timeout: Int, maximumBytes: Int,
        writeInput: (URL) throws -> Void
    ) throws -> Data {
        let manager = FileManager.default
        let directory = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try manager.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? manager.removeItem(at: directory) }
        let source = directory.appendingPathComponent("input")
        let pcm = directory.appendingPathComponent("output")
        try writeInput(source)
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
        process.arguments = arguments
        let done = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in done.signal() }
        try process.run()
        if done.wait(timeout: .now() + .seconds(timeout)) == .timedOut {
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
            process.waitUntilExit()
            throw WaveAudio.Failure.malformed
        }
        let length = try output.offset()
        guard length <= maximumBytes else { throw WaveAudio.Failure.tooLong }
        guard process.terminationStatus == 0, length > 0 else { throw WaveAudio.Failure.malformed }
        return try Data(contentsOf: pcm, options: .mappedIfSafe)
    }
}
