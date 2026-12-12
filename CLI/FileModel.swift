import Foundation
import AsyncHTTPClient
import CWhisper
import Crypto
import Vapor

enum FileModel: String, CaseIterable, Sendable {
    case tinyASR = "tinyasr-en-ru-uk"
    case whisperTiny = "tiny-q5_1"
    case whisperMedium = "medium-q5_0"
    case whisperTurbo = "large-v3-turbo-q5_0"
    case gigaAM = "gigaam-v4-rnnt"
    case parakeetV2 = "parakeet-tdt-0.6b-v2"
    case parakeet = "parakeet-tdt-0.6b-v3"

    init?(id: String) {
        let id = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if TinyASRService.matches(id) { self = .tinyASR }
        else if id == "default" || id == "fluid-default" { self = .parakeet }
        else { self.init(rawValue: id) }
    }

    var isParakeet: Bool { self == .parakeet || self == .parakeetV2 }

    var capabilities: ASRAPICapabilities {
        switch self {
        case .tinyASR: return .tiny
        case .gigaAM: return .gigaam(live: true)
        case .parakeet, .parakeetV2:
            let speakers = SpeakerRecognition.directory != nil
            let files = ASRAPICapabilities.Format.allCases.filter { speakers || $0 != .diarizedJson }
            return .init(files: files, streams: speakers ? [.text, .json, .diarizedJson] : [.text, .json],
                         output: .final, diarization: speakers ? [.json, .verboseJson, .diarizedJson] : [],
                         streamDiarization: speakers ? [.json, .diarizedJson] : [],
                         liveAudio: false, languagePolicy: self == .parakeetV2 ? .fixed : .automatic,
                         languageCodes: self == .parakeetV2 ? ["en"] : nil)
        default: return .whisper
        }
    }

    func resource(selected: FileModel) -> APIModelResource {
        if self == .tinyASR { return .tiny(isDefault: self == selected) }
        if self == .gigaAM {
            return APIModelResource(
                id: rawValue, object: "model", ownedBy: "ai-sage", created: 0,
                provider: "gigaam", name: GigaAMTranscriptionService.displayName, type: "audio.transcription",
                aliases: nil, supportsStreaming: true, supportsLiveStreaming: true,
                capabilities: capabilities, isDefault: self == selected
            )
        }
        return APIModelResource(
            id: rawValue, object: "model", ownedBy: isParakeet ? "nvidia" : "whisperserver", created: 0,
            provider: isParakeet ? "parakeet" : "whisper",
            name: isParakeet ? "Parakeet TDT 0.6B \(rawValue.suffix(2)) (CPU)" : "Whisper " + rawValue,
            type: "audio.transcription", aliases: self == .parakeet ? ["default", "fluid-default"] : nil,
            supportsStreaming: true, supportsLiveStreaming: false, capabilities: capabilities, isDefault: self == selected
        )
    }

    func validate(language: String?, prompt: String? = nil) throws {
        if let prompt, !prompt.isEmpty, !capabilities.allowsPrompt || prompt.utf8.contains(0) {
            throw Command.Invalid("Invalid or unsupported prompt for this model.")
        }
        guard let language, language != "auto" else { return }
        switch self {
        case .tinyASR:
            guard TinyASRDecoder.Language.parse(language) != nil else {
                throw Command.Invalid("TinyASR supports English, Russian and Ukrainian.")
            }
        case .gigaAM:
            guard GigaAMTranscriptionService.supportsLanguage(language) else {
                throw Command.Invalid("GigaAM supports Russian and English.")
            }
        case .parakeetV2:
            guard language == "en" || language.hasPrefix("en-") || language.hasPrefix("en_") else {
                throw Command.Invalid("Parakeet v2 supports English only.")
            }
        case .parakeet: break // Parakeet v3 detects the language itself.
        default:
            guard !language.utf8.contains(0), whisper_lang_id(language) >= 0 else {
                throw Command.Invalid("Unsupported Whisper language.")
            }
        }
    }

    var asset: Asset? {
        switch self {
        case .tinyASR, .gigaAM: return nil
        case .whisperTiny:
            return Asset(filename: "ggml-\(rawValue).bin", bytes: 32_152_673,
                         sha: "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7")
        case .whisperMedium:
            return Asset(filename: "ggml-\(rawValue).bin", bytes: 539_212_467,
                         sha: "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f")
        case .whisperTurbo:
            return Asset(filename: "ggml-\(rawValue).bin", bytes: 574_041_195,
                         sha: "f3d8dc1fb1ba4700e8f550d84f8c05187d53fea2dfcbdd7988f74b81e401f8ff")
        case .parakeetV2:
            return Asset(filename: "ggml-\(rawValue)-q4_0.bin", bytes: 350_355_828,
                         sha: "177dc926c2b6c14a34c167f740042275a300f0f0f910aa3934bb368ea2089e2b",
                         source: "JoaoZaokk/parakeet-tdt-0.6b-v2-ggml/resolve/873e1ee9a7e4871e407c77b2f413d8a5e8c0af17")
        case .parakeet:
            return Asset(filename: "ggml-\(rawValue)-q4_0.bin", bytes: 355_615_679,
                         sha: "aa7fe2f5fb47d863ca23e8b1d490632d63a2599f515268b6d6bd656158dad45e",
                         source: "ggml-org/parakeet-GGUF/resolve/35156454d1a39de06863303dd209fd2bed6ee079")
        }
    }

    struct Asset: Sendable {
        let filename: String
        let bytes: Int
        let sha: String
        var source = "pfrankov/whisper-server/resolve/31d1c4b0e987b1d11f8b748b0f22034b2a3d0e7b"

        func present(in directory: URL) -> Bool {
            let url = directory.appendingPathComponent(filename)
            return (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) == bytes
        }

        private func verify(_ url: URL) throws {
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            var hash = SHA256()
            var count = 0
            while let chunk = try file.read(upToCount: 1024 * 1024), !chunk.isEmpty {
                try Task.checkCancellation()
                count += chunk.count
                if count > bytes { break }
                hash.update(data: chunk)
            }
            guard count == bytes, hash.finalize().map({ String(format: "%02x", $0) }).joined() == sha else {
                throw Command.Invalid("Model checksum failed for \(filename) (\(count) of \(bytes) bytes).")
            }
        }

        func prepare(in directory: URL, offline: Bool) async throws -> URL {
            let file = directory.appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: file.path) {
                try verify(file)
                return file
            }
            guard !offline, let url = URL(string: "https://huggingface.co/\(source)/\(filename)") else {
                throw Command.Invalid("Missing model \(filename) in offline mode.")
            }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let staging = directory.appendingPathComponent(".\(UUID().uuidString).partial")
            guard FileManager.default.createFile(atPath: staging.path, contents: nil, attributes: [.posixPermissions: 0o600])
            else { throw Command.Invalid("Cannot create a temporary model file.") }
            defer { try? FileManager.default.removeItem(at: staging) }
            let response = try await HTTPClient.shared.execute(
                HTTPClientRequest(url: url.absoluteString), timeout: .seconds(600)
            )
            guard response.status == .ok else {
                throw Command.Invalid("Could not download \(filename) (HTTP \(response.status.code)).")
            }
            do {
                let handle = try FileHandle(forWritingTo: staging)
                defer { try? handle.close() }
                var remaining = bytes
                for try await chunk in response.body {
                    try Task.checkCancellation()
                    remaining -= chunk.readableBytes
                    guard remaining >= 0 else { throw Command.Invalid("Oversized model file: \(filename).") }
                    try handle.write(contentsOf: Data(chunk.readableBytesView))
                }
            }
            try verify(staging)
            try FileManager.default.moveItem(at: staging, to: file)
            return file
        }
    }
}
