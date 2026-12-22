import Foundation

struct Command {
    enum Action {
        case serve(host: String, port: Int)
        case transcribe(file: URL, language: String)
    }

    struct Invalid: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    typealias Format = WhisperSubtitleFormatter.ResponseFormat
    var model = FileModel.tinyASR
    var tinyASRBackend = TinyASRDecoder.FileBackend.auto
    var prompt: String?
    var format = Format.text
    var offline = false
    var diarize = false
    var benchmarkRuns: Int?

    static let help = """
    Usage:
      whisper-server --version
      whisper-server serve [--host ADDRESS] [--port PORT] [OPTIONS]
      whisper-server transcribe FILE [--language CODE] [--prompt TEXT] [--format FORMAT] [OPTIONS]

    Options:
      --model ID          tinyasr (default), tinyasr-fast, tiny-q5_1, medium-q5_0, large-v3-turbo-q5_0,
                          parakeet-tdt-0.6b-v2, parakeet-tdt-0.6b-v3, gigaam-v4-rnnt,
                          nemotron-en, nemotron-multilingual, nemotron-unified,
                          cohere-transcribe-2.0-nano or cohere-transcribe-2.0
      --benchmark N       Run TinyASR once to warm up, then time 1–9 file transcriptions
      --tinyasr-backend   auto (default), cuda, vulkan, metal or cpu for TinyASR files
      --models DIRECTORY  Local model cache
      --offline           Never download missing weights
      --format FORMAT     text (default), json, verbose_json, srt, vtt or diarized_json
      --diarize           Add speaker labels. TinyASR defaults to diarized_json with this flag.
      --prompt TEXT       Whisper context or newline-separated TinyASR dictionary entries

    Serve runs in the foreground on 127.0.0.1:12017 by default. Stop with Ctrl-C or SIGTERM.
    Set WHISPER_API_KEY to require a bearer token for non-loopback clients.
    Transcribe prints the text of one audio file to stdout without starting a server.
    For gigaam-v4-rnnt, start its separate worker and set GIGAAM_ROOT.
    Use scripts/setup_runtime.py and WHISPER_RUNTIME_DIR for Nemotron, Cohere or Parakeet speaker labels.
    Supported models use the GPU automatically when available.

    TinyASR can use Metal on macOS and Vulkan or CUDA on Linux for file recognition.
    Choose --tinyasr-backend cuda to require CUDA. Speaker analysis uses Metal, Vulkan or CPU.
    Auto uses CPU for short clips. Live recognition uses CPU. Speaker labels work without Python.
    English, Russian and Ukrainian are included. Other languages and speaker weights download on demand.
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
        var language = "auto"
        var file: URL?
        var seen = Set<String>()
        while let option = args.next() {
            if !isServer, !option.hasPrefix("-"), file == nil, !option.isEmpty {
                file = URL(fileURLWithPath: option)
                continue
            }
            guard seen.insert(option).inserted else { throw Invalid("Repeated option: \(option)") }
            if !isServer && option == "--diarize" {
                diarize = true
                continue
            }
            if option == "--offline" {
                offline = true
                continue
            }
            guard let value = args.next(), !value.isEmpty, !value.hasPrefix("--") else {
                throw Invalid("Expected a value for \(option). See --help.")
            }
            switch option {
            case "--benchmark" where !isServer:
                guard let count = Int(value), (1...9).contains(count) else {
                    throw Invalid("Choose 1–9 timed runs with --benchmark.")
                }
                benchmarkRuns = count
            case "--tinyasr-backend":
                guard let selected = TinyASRDecoder.FileBackend(rawValue: value.lowercased()) else {
                    throw Invalid("Unknown TinyASR backend. See --help.")
                }
                tinyASRBackend = selected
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
                language = value.lowercased()
            case "--prompt" where !isServer:
                prompt = value
            case "--format" where !isServer:
                guard let parsed = Format(rawValue: value) else {
                    throw Invalid("Unsupported output format.")
                }
                format = parsed
            case "--model":
                guard let selected = FileModel(id: value) else { throw Invalid("Unknown model. See --help.") }
                model = selected
            default:
                throw Invalid("Unexpected argument: \(option). See --help.")
            }
        }
        self.models = models
        if let file {
            if seen.contains("--tinyasr-backend") && model.tinyProfile == nil {
                throw Invalid("--tinyasr-backend applies to TinyASR files only.")
            }
            if model.tinyProfile != nil, diarize, !seen.contains("--format") { format = .diarizedJson }
            if format == .diarizedJson { diarize = true }
            if benchmarkRuns != nil && (model.tinyProfile == nil || diarize) {
                throw Invalid("Use --benchmark with tinyasr or tinyasr-fast without speaker analysis.")
            }
            if diarize {
                let allowed = model.capabilities.diarizationFormats
                guard !allowed.isEmpty else {
                    throw Invalid("Speaker labels are unavailable for this model. See --help.")
                }
                guard allowed.contains(format.rawValue) else {
                    throw Invalid("For speaker labels, use --format " + allowed.joined(separator: " or --format ") + ".")
                }
            }
            guard model.capabilities.fileFormats.contains(format.rawValue) else {
                throw Invalid("Unsupported output format for this model.")
            }
            try model.validate(language: language, prompt: prompt)
            action = .transcribe(file: file, language: language)
        } else if isServer {
            action = .serve(host: host, port: port)
        } else {
            throw Invalid("Expected an audio file. See --help.")
        }
    }
}
