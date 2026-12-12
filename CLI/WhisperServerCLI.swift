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
            let decoder = try await TinyASRService.load(
                from: command.models, threads: UInt32(max(1, min(4, ProcessInfo.processInfo.activeProcessorCount)))
            )
            switch command.action {
            case .serve(let host, let port):
                try await HeadlessServer.run(host: host, port: port, decoder: decoder)
            case .transcribe(let file, let language):
                let info = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
                guard info.isRegularFile == true, let size = info.fileSize, size <= BoundedMultipartUpload.maxBytes else {
                    throw Command.Invalid("Expected a regular WAV file up to 128 MiB.")
                }
                let data = try Data(contentsOf: file, options: .mappedIfSafe)
                let samples = try WaveAudio.decode(data: data)
                var pieces = [String]()
                try await decoder.decode(samples, language: language) { pieces.append($0.text) }
                print(pieces.joined(separator: " "))
            }
        } catch {
            FileHandle.standardError.write(Data("whisper-server: \(error.localizedDescription)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }
}
