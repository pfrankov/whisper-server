import CWhisper
import Foundation
#if os(Linux)
import Glibc
#endif

@main
enum WhisperServerCLI {
    static func main() async {
        let arguments = Array(CommandLine.arguments.dropFirst())
        if arguments == ["--version"] {
            print(WHISPER_SERVER_VERSION)
            return
        }
        if arguments.isEmpty || arguments.contains("--help") || arguments.contains("-h") {
            print(Command.help)
            return
        }
        do {
            guard let executable = Bundle.main.executableURL else { throw CocoaError(.fileNoSuchFile) }
            let command = try Command(arguments: arguments, executable: executable.resolvingSymlinksInPath())
            #if os(Linux)
            // A headless WSL session can inherit a WSLg socket whose compositor
            // never replies. Do not let Vulkan wait for a presentation surface.
            if getenv("WSL_DISTRO_NAME") != nil {
                unsetenv("WAYLAND_DISPLAY")
                unsetenv("DISPLAY")
            }
            #endif
            let engine = RecognitionEngine(directory: command.models, offline: command.offline)
            func tinyASR() async throws -> TinyASRDecoder {
                try await TinyASRService.load(
                    from: command.models, threads: UInt32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount))),
                    offline: command.offline, fileBackend: command.tinyASRBackend
                )
            }
            switch command.action {
            case .serve(let host, let port):
                try await HeadlessServer.run(host: host, port: port, decoder: tinyASR(), engine: engine, selected: command.model)
            case .transcribe(let file, let language):
                let info = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
                guard info.isRegularFile == true, let size = info.fileSize, size <= BoundedMultipartUpload.maxBytes else {
                    throw Command.Invalid("Expected a regular audio file up to 128 MiB.")
                }
                if command.model == .gigaAM, size > GigaAMTranscriptionService.maximumUploadBytes {
                    throw Command.Invalid("GigaAM supports files up to 32 MiB.")
                }
                let data = try Data(contentsOf: file, options: .mappedIfSafe)
                let samples = try await AudioInput.decode(data, model: command.model)
                if command.model == .gigaAM {
                    let text = try await GigaAMTranscriptionService.recognize(samples) { _ in }
                    if command.format == .text { print(text) }
                    else { print(String(decoding: try JSONEncoder().encode(["text": text]), as: UTF8.self)) }
                    return
                }
                if let profile = command.model.tinyProfile {
                    guard let parsed = TinyASRDecoder.Language.parse(language) else {
                        throw Command.Invalid("Invalid TinyASR language.")
                    }
                    let decoder = try await tinyASR()
                    if command.diarize {
                        let result = try await TinyASRSpeakers.transcribe(
                            samples, decoder: decoder, language: parsed, prompt: command.prompt, profile: profile, references: []
                        )
                        print(try result.render(command.format))
                        return
                    }
                    let output = try await transcribeTinyASR(
                        samples, decoder: decoder, language: parsed, profile: profile, command: command
                    )
                    print(output)
                    return
                }
                try await engine.prepare(command.model, language: language)
                if command.diarize {
                    let result = try await SpeakerRecognition.recognize(samples, model: command.model, engine: engine)
                    print(try result.render(command.format))
                    return
                }
                let segments = try await engine.recognize(
                    samples, model: command.model, language: language, prompt: command.prompt
                )
                print(try command.format.render(segments, duration: Double(samples.count) / AudioFileLimits.targetRate))
            }
        } catch {
            FileHandle.standardError.write(Data("whisper-server: \(error.localizedDescription)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    // A closure created inside main() hops to the main actor for each
    // sentence. Keep collection on the decoder's executor for the whole file.
    private static func transcribeTinyASR(
        _ samples: [Float], decoder: TinyASRDecoder, language: TinyASRDecoder.Language,
        profile: TinyASRDecoder.Profile, command: Command
    ) async throws -> String {
        var segments = [WhisperSubtitleFormatter.TranscriptionSegment]()
        var exactText: String?
        var benchmark = FileBenchmark(runs: command.benchmarkRuns)
        for run in 0...benchmark.runs {
            var text = ""
            var time = TinyASRDecoder.DeviceTime()
            segments.removeAll(keepingCapacity: true)
            let start = ContinuousClock.now
            try await decoder.decode(samples, language: language, prompt: command.prompt,
                                     profile: profile, timing: benchmark.runs > 0 ? { time.add($0) } : nil) { piece in
                piece.append(to: &text)
                segments.append(.init(startTime: piece.start, endTime: piece.end, text: piece.text))
            }
            if run == 0 { exactText = text }
            try benchmark.record(text: text, reference: exactText, run: run,
                                 elapsed: start.duration(to: .now), device: time,
                                 backend: decoder.residentBackend(for: profile))
        }
        try benchmark.report(samples: samples.count, model: profile.modelID)
        return try command.format.render(
            segments, duration: Double(samples.count) / AudioFileLimits.targetRate, text: exactText
        )
    }
}

/// The first call primes the same engine and verifies the subsequent timed calls.
/// Formatting, printing and the optional report are outside the measured region.
private struct FileBenchmark {
    let runs: Int
    private var backend = ""
    private var elapsed: [Double] = []
    private var gpu: [TinyASRDecoder.DeviceTime] = []

    init(runs: Int?) { self.runs = runs ?? 0 }

    mutating func record(text: String, reference: String?, run: Int, elapsed: Duration,
                         device: TinyASRDecoder.DeviceTime, backend: String?) throws {
        guard runs > 0 else { return }
        guard let backend else { throw Command.Invalid("A benchmark needs recognizable speech on one device.") }
        if run == 0 {
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw Command.Invalid("A benchmark needs recognizable speech.")
            }
            self.backend = backend
            return
        }
        guard text.utf8.elementsEqual((reference ?? "").utf8), backend == self.backend else {
            throw Command.Invalid("Benchmark output or device changed between passes.")
        }
        let parts = elapsed.components
        let seconds = Double(parts.seconds) + Double(parts.attoseconds) / 1e18
        guard seconds > 0 else { throw Command.Invalid("Invalid benchmark duration.") }
        self.elapsed.append(seconds)
        gpu.append(device)
    }

    func report(samples: Int, model: String) throws {
        guard runs > 0 else { return }
        func median(_ times: [Double]) -> Double {
            let values = times.sorted()
            return (values[runs / 2] + values[(runs - 1) / 2]) * 0.5
        }
        let audio = Double(samples) / AudioFileLimits.targetRate
        var fields: [String: Any] = [
            "model": model, "backend": backend, "audio_s": audio, "runs": runs,
            "recognition_s": elapsed, "median_s": median(elapsed), "realtime_x": audio / median(elapsed)
        ]
        if backend == "cuda" {
            let network = gpu.map(\.total)
            guard network.allSatisfy({ $0.isFinite && $0 > 0 }) else {
                throw Command.Invalid("Missing CUDA timing.")
            }
            fields["encoder_s"] = gpu.map(\.encoder)
            fields["greedy_s"] = gpu.map(\.greedy)
            fields["beam_s"] = gpu.map(\.review)
            fields["model_s"] = network
            fields["model_realtime_x"] = audio / median(network)
        }
        var output = try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
        output.append(10)
        FileHandle.standardError.write(output)
    }
}
