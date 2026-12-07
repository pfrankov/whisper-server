import AVFoundation
import Foundation

/// Opt-in, local ONNX RNN-T inference. A fresh worker owns the decoder state for each request.
enum GigaAMTranscriptionService {
    static let modelID = "gigaam-v4-rnnt"
    static let displayName = "GigaAM v4 RNN-T"
    static let maximumUploadBytes = 32 * 1024 * 1024

    struct Installation {
        let python: URL
        let runner: URL
        let models: URL
        let prefix: String

        static func find() -> Self? {
            guard let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first,
                  let runner = Bundle.main.url(forResource: "GigaAMRunner", withExtension: "txt")
            else { return nil }
            let root = support
                .appendingPathComponent(Bundle.main.bundleIdentifier ?? "pfrankov.WhisperServer", isDirectory: true)
                .appendingPathComponent("Models/GigaAM", isDirectory: true)
            let python = root.appendingPathComponent("venv/bin/python")
            let models = root.appendingPathComponent("onnx", isDirectory: true)
            let prefixFile = models.appendingPathComponent("prefix.txt")
            guard FileManager.default.isExecutableFile(atPath: python.path),
                  let data = try? String(contentsOf: prefixFile, encoding: .utf8)
            else { return nil }
            let prefix = data.trimmingCharacters(in: .whitespacesAndNewlines)
            guard prefix.hasPrefix("v4_rnnt"), prefix.count < 64,
                  prefix.utf8.allSatisfy({
                      (48...57).contains($0) || (97...122).contains($0) || $0 == 95
                  }),
                  FileManager.default.isReadableFile(
                      atPath: models.appendingPathComponent(prefix + ".streaming.json").path
                  )
            else { return nil }
            return Self(python: python, runner: runner, models: models, prefix: prefix)
        }
    }

    enum Failure: Error {
        case invalidAudio
        case workerFailed
        case invalidWorkerOutput
    }

    static func transcribe(
        _ audio: URL,
        installation: Installation,
        onDelta: @escaping (String) throws -> Void = { _ in }
    ) async throws -> String {
        let worker = Worker()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                DispatchQueue.global(qos: .userInitiated).async {
                    continuation.resume(with: Result {
                        try run(audio, installation: installation, worker: worker, onDelta: onDelta)
                    })
                }
            }
        } onCancel: {
            worker.stop()
        }
    }

    private final class Worker: @unchecked Sendable {
        private let lock = NSLock()
        private var stopped = false
        private var process: Process?

        func start(_ process: Process) throws {
            try lock.withLock {
                guard !stopped else { throw CancellationError() }
                try process.run()
                self.process = process
            }
        }

        func stop() {
            lock.withLock {
                guard !stopped else { return }
                stopped = true
                if let process, process.isRunning { process.terminate() }
            }
        }
    }

    private static func run(
        _ audio: URL,
        installation: Installation,
        worker: Worker,
        onDelta: (String) throws -> Void
    ) throws -> String {
        // Decode with the existing native converter. The worker sees only local float32 PCM.
        let pcm = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".f32")
        defer { try? FileManager.default.removeItem(at: pcm) }
        guard let file = try? AVAudioFile(forReading: audio),
              file.length > 0, (1...384_000).contains(file.processingFormat.sampleRate),
              (1...32).contains(file.processingFormat.channelCount),
              Double(file.length) / file.processingFormat.sampleRate <= 600,
              file.length <= Int64(UInt32.max),
              let samples = WhisperAudioConverter.convertToWhisperFormat(from: audio), !samples.isEmpty
        else { throw Failure.invalidAudio }
        try samples.withUnsafeBytes { try Data($0).write(to: pcm, options: .withoutOverwriting) }

        let process = Process()
        process.executableURL = installation.python
        process.arguments = ["-I", installation.runner.path, installation.models.path, installation.prefix, pcm.path]
        process.currentDirectoryURL = installation.models
        let output = Pipe()
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try worker.start(process)
        try? output.fileHandleForWriting.close()
        let timeout = DispatchWorkItem { worker.stop() }
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 600, execute: timeout)
        defer {
            timeout.cancel()
            worker.stop()
            process.waitUntilExit()
        }

        let reader = output.fileHandleForReading
        defer { try? reader.close() }
        let decoder = JSONDecoder()
        var pending = Data()
        var transcript = ""
        var totalBytes = 0
        while let bytes = try reader.read(upToCount: 8192), !bytes.isEmpty {
            totalBytes += bytes.count
            guard totalBytes <= 1_048_576 else { throw Failure.invalidWorkerOutput }
            pending.append(bytes)
            while let newline = pending.firstIndex(of: 10) {
                let record = pending[..<newline]
                guard record.count <= 65_536, let delta = try? decoder.decode(String.self, from: record)
                else { throw Failure.invalidWorkerOutput }
                pending.removeFirst(record.count + 1)
                transcript += delta
                try onDelta(delta)
            }
            guard pending.count <= 65_536 else { throw Failure.invalidWorkerOutput }
        }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw Failure.workerFailed }
        guard pending.isEmpty else { throw Failure.invalidWorkerOutput }
        return transcript.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
