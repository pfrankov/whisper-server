import Foundation

@main
enum WhisperServerCLI {
    static func main() async {
        let arguments = Array(CommandLine.arguments.dropFirst())
        if arguments.isEmpty || arguments.contains("--help") || arguments.contains("-h") {
            print(Command.help)
            return
        }
        do {
            guard let executable = Bundle.main.executableURL else { throw CocoaError(.fileNoSuchFile) }
            let command = try Command(arguments: arguments, executable: executable.resolvingSymlinksInPath())
            let engine = RecognitionEngine(directory: command.models, offline: command.offline)
            func tinyASR() async throws -> TinyASRDecoder {
                try await TinyASRService.load(
                    from: command.models, threads: UInt32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount)))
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
                let samples = try await AudioInput.decode(data)
                if command.model.isCohere, samples.count > 600 * 16_000 {
                    throw Command.Invalid("Cohere supports up to 10 minutes.")
                }
                if command.model == .gigaAM {
                    let text = try await GigaAMTranscriptionService.recognize(samples) { _ in }
                    if command.format == .text { print(text) }
                    else { print(String(decoding: try JSONEncoder().encode(["text": text]), as: UTF8.self)) }
                    return
                }
                var segments = [WhisperSubtitleFormatter.TranscriptionSegment]()
                if command.model == .tinyASR {
                    guard let parsed = TinyASRDecoder.Language.parse(language) else {
                        throw Command.Invalid("Invalid TinyASR language.")
                    }
                    try await tinyASR().decode(samples, language: parsed) { piece in
                        segments.append(.init(startTime: piece.start, endTime: piece.end, text: piece.text))
                    }
                } else {
                    try await engine.prepare(command.model, language: language)
                    if command.diarize {
                        let result = try await SpeakerRecognition.recognize(samples, model: command.model, engine: engine)
                        print(try result.render(command.format))
                        return
                    }
                    segments = try await engine.recognize(
                        samples, model: command.model, language: language, prompt: command.prompt
                    )
                }
                print(try command.format.render(segments, duration: Double(samples.count) / AudioFileLimits.targetRate))
            }
        } catch {
            FileHandle.standardError.write(Data("whisper-server: \(error.localizedDescription)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }
}
