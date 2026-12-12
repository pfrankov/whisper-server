import Foundation

struct Command {
    enum Action {
        case serve(host: String, port: Int)
        case transcribe(file: URL, language: TinyASRDecoder.Language)
    }

    struct Invalid: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    static let help = """
    Usage:
      whisper-server serve [--host ADDRESS] [--port PORT] [--models DIRECTORY]
      whisper-server transcribe FILE.wav [--language auto|en|ru|uk] [--models DIRECTORY]

    Serve runs in the foreground on 127.0.0.1:12017 by default. Stop with Ctrl-C or SIGTERM.
    Set WHISPER_API_KEY to require a bearer token for non-loopback clients.
    Transcribe prints the text of one 16-bit PCM WAV file to stdout without starting a server.
    Models default to the TinyASRModels directory next to the executable.
    """

    let action: Action
    let models: URL

    init(arguments: [String], executable: URL) throws {
        var args = arguments.makeIterator()
        guard let command = args.next(), ["serve", "transcribe"].contains(command) else {
            throw Invalid("Expected serve or transcribe. See --help.")
        }
        let isServer = command == "serve"
        var host = "127.0.0.1"
        var port = 12017
        var models = executable.deletingLastPathComponent().appendingPathComponent("TinyASRModels")
        var language = TinyASRDecoder.Language.auto
        var file: URL?
        var seen = Set<String>()
        while let option = args.next() {
            if !isServer, !option.hasPrefix("-"), file == nil, !option.isEmpty {
                file = URL(fileURLWithPath: option)
                continue
            }
            guard seen.insert(option).inserted else { throw Invalid("Repeated option: \(option)") }
            guard let value = args.next(), !value.isEmpty, !value.hasPrefix("--") else {
                throw Invalid("Expected a value for \(option). See --help.")
            }
            switch option {
            case "--models":
                models = URL(fileURLWithPath: value, isDirectory: true)
            case "--host" where isServer:
                host = value
            case "--port" where isServer:
                guard let number = Int(value), (1...65535).contains(number) else {
                    throw Invalid("Port must be between 1 and 65535.")
                }
                port = number
            case "--language" where !isServer:
                guard let parsed = TinyASRDecoder.Language.parse(value) else {
                    throw Invalid("Expected language auto, en, ru or uk.")
                }
                language = parsed
            default:
                throw Invalid("Unexpected argument: \(option). See --help.")
            }
        }
        self.models = models
        if let file {
            action = .transcribe(file: file, language: language)
        } else if isServer {
            action = .serve(host: host, port: port)
        } else {
            throw Invalid("Expected a WAV file. See --help.")
        }
    }
}
