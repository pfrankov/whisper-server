import Foundation
import Synchronization
import TinyASR

/// Owns the native model; consecutive transcriptions use independent file state.
final class TinyASRDecoder: @unchecked Sendable {
    struct Piece: Equatable, Sendable {
        struct Word: Equatable, Sendable {
            let from: Int
            let to: Int
            let start: TimeInterval
            let end: TimeInterval
        }

        let text: String
        let start: TimeInterval
        let end: TimeInterval
        var words: [Word] = []
        var joinsPrevious = false

        func append(to text: inout String) {
            if !text.isEmpty && !joinsPrevious { text += " " }
            text += self.text
        }

        var timedWords: [[String: Any]] {
            let utf8 = Array(text.utf8)
            return words.map { word in
                ["word": String(decoding: utf8[word.from..<word.to], as: UTF8.self),
                 "start": word.start, "end": word.end]
            }
        }

        /// One sentence per subtitle when the recognizer returns a multi-sentence window.
        var sentences: [Piece] {
            guard words.count > 1 else { return [self] }
            let bytes = Array(text.utf8)
            var parts: [Piece] = []
            var first = 0
            var begin = 0
            for i in 1...words.count {
                let limit = i == words.count ? bytes.count : words[i].from
                if i < words.count {
                    let gap = bytes[words[i - 1].to..<limit]
                    guard gap.last == 32, gap.dropLast().last != 32,
                          gap.contains(46) || gap.contains(33) || gap.contains(63) else { continue }
                }
                let end = i == words.count ? limit : limit - 1
                let timings = words[first..<i].map {
                    Word(from: $0.from - begin, to: $0.to - begin, start: $0.start, end: $0.end)
                }
                parts.append(Piece(text: String(decoding: bytes[begin..<end], as: UTF8.self),
                                   start: words[first].start, end: words[i-1].end, words: timings,
                                   joinsPrevious: first == 0 && joinsPrevious))
                first = i
                begin = limit
            }
            return parts
        }

        /// Reuse token offsets so punctuation, casing and unspaced scripts survive SSE.
        var deltas: [String] {
            guard words.count > 1 else { return [text] }
            let bytes = Array(text.utf8)
            var start = 0
            var output: [String] = []
            for word in words.dropFirst() {
                output.append(String(decoding: bytes[start..<word.from], as: UTF8.self))
                start = word.from
            }
            output.append(String(decoding: bytes[start...], as: UTF8.self))
            return output
        }
    }

    static func acceptsVocabulary(_ prompt: String?) -> Bool {
        guard let prompt, !prompt.isEmpty else { return true }
        return !prompt.utf8.contains(0) && prompt.withCString { tinyasr_accepts_vocabulary($0) == 1 }
    }

    enum Failure: LocalizedError {
        case unsupportedABI
        case loading(String)
        case invalidVocabulary
        case invalidAudio
        case invalidResponse

        var errorDescription: String? {
            switch self {
            case .unsupportedABI: return "Unsupported TinyASR library version"
            case .loading(let message): return "Could not load TinyASR: \(message)"
            case .invalidVocabulary: return "TinyASR vocabulary exceeds the decoder limits."
            case .invalidAudio: return "Could not initialize TinyASR audio"
            case .invalidResponse: return "TinyASR returned invalid segment data"
            }
        }
    }

    enum Profile: Sendable {
        case quality, fast

        var modelID: String { self == .fast ? TinyASRService.fastID : TinyASRService.id }
    }

    struct DeviceTime: Sendable {
        var encoder = 0.0
        var greedy = 0.0
        var review = 0.0

        var total: Double { encoder + greedy + review }

        mutating func add(_ delta: Self) {
            encoder += delta.encoder
            greedy += delta.greedy
            review += delta.review
        }
    }

    enum FileBackend: String, Sendable {
        case auto, cpu, metal, vulkan, cuda

        func forFile(accelerated: Bool) -> Self {
            self == .auto && !accelerated ? .cpu : self
        }
    }

    private let fileBackend: FileBackend
    private let model: OpaquePointer
    private let asr: Data
    private let vad: Data
    private let threads: UInt32
    private let batch = TinyASRBatchCache()
    private let extra = ExtraPack()
    private struct ActiveDevice: Sendable {
        weak var engine: TinyASRBatch?
        var name: String
    }

    private let lastBackend = Mutex(ActiveDevice(name: "cpu"))
    let resources: TinyASRResources

    func residentBackend(for profile: Profile) -> String? {
        lastBackend.withLock { $0.engine?.profile == profile ? $0.name : nil }
    }

    /// An active live session retains its own decoder even after another pack is selected.
    private actor ExtraPack {
        private var current: (name: String, decoder: TinyASRDecoder)?
        private var expire: Task<Void, Never>?

        private func releaseIfIdle() {
            if !Task.isCancelled { current = nil }
        }
        private let access = ModelCacheAccess()

        func resolve(_ pack: TinyASRResources.Pack, for root: TinyASRDecoder) async throws -> TinyASRDecoder {
            try await access.withAccess(to: root.resources.directory) {
                try await self.load(pack, for: root)
            }
        }

        private func load(_ pack: TinyASRResources.Pack, for root: TinyASRDecoder) async throws -> TinyASRDecoder {
            expire?.cancel()
            defer {
                expire = Task { [weak self] in
                    try? await Task.sleep(for: .seconds(90))
                    await self?.releaseIfIdle()
                }
            }
            if let current, current.name == pack.name,
               let file = TinyASRResources.archives[pack.name], file.isVerified(in: root.resources.directory) {
                return current.decoder
            }
            let data = try await root.resources.unpack(pack)
            try Task.checkCancellation()
            let decoder = try TinyASRDecoder(asr: data, vad: root.vad, threads: root.threads, resources: root.resources,
                                              fileBackend: root.fileBackend)
            current = (pack.name, decoder)
            return decoder
        }
    }

    private func decoder(for language: Language) async throws -> TinyASRDecoder {
        guard let pack = language.pack, !pack.bundled else { return self }
        return try await extra.resolve(pack, for: self)
    }

    init(asr: Data, vad: Data, threads: UInt32,
         resources: TinyASRResources = .init(directory: FileManager.default.temporaryDirectory, offline: true),
         fileBackend: FileBackend = .auto) throws {
        self.fileBackend = fileBackend
        self.asr = asr
        self.vad = vad
        self.threads = threads
        self.resources = resources
        guard tinyasr_version() == 11 else { throw Failure.unsupportedABI }
        var error = [CChar](repeating: 0, count: 512)
        let loaded = asr.withUnsafeBytes { recognizer in
            vad.withUnsafeBytes { detector in
                error.withUnsafeMutableBufferPointer { message in
                    tinyasr_load(
                        recognizer.bindMemory(to: UInt8.self).baseAddress, recognizer.count,
                        detector.bindMemory(to: UInt8.self).baseAddress, detector.count,
                        message.baseAddress, message.count
                    )
                }
            }
        }
        guard let loaded else {
            throw Failure.loading(error.withUnsafeBufferPointer { bytes in
                bytes.baseAddress.flatMap(String.init(validatingUTF8:)) ?? "unknown error"
            })
        }
        tinyasr_set_threads(loaded, max(1, threads))
        model = loaded
    }

    deinit { tinyasr_free(model) }

    /// One native session per connection; only the connection's worker calls it.
    final class LiveSession: @unchecked Sendable {
        private let owner: TinyASRDecoder
        private let state: OpaquePointer

        fileprivate init(decoder: TinyASRDecoder, language: Language) throws {
            let session = language == .auto
                ? tinyasr_session_new(decoder.model, nil, nil, nil, 4, 0)
                : language.rawValue.withCString { tinyasr_session_new(decoder.model, $0, nil, nil, 4, 0) }
            guard let session else { throw Failure.invalidAudio }
            owner = decoder
            state = session
        }

        deinit {
            tinyasr_session_free(state)
            withExtendedLifetime(owner) {}
        }

        func push(_ samples: [Float]) throws -> String {
            try samples.withUnsafeBufferPointer {
                try events(tinyasr_session_push(state, $0.baseAddress, $0.count))
            }
        }

        func finish() throws -> String {
            try events(tinyasr_session_finish(state))
        }

        private func events(_ raw: UnsafePointer<CChar>?) throws -> String {
            // The result is borrowed until the next call; copy it on this worker.
            guard let raw, let result = String(validatingUTF8: raw),
                  result.first == "[", result.last == "]" else { throw Failure.invalidResponse }
            return result
        }
    }

    func liveSession(language: Language) async throws -> LiveSession {
        try await LiveSession(decoder: decoder(for: language), language: language)
    }

    /// Sample the whole timeline. A recording with several strong, conflicting
    /// language readings gets a fresh choice at each independent pause cut.
    private func identify(_ samples: [Float], at offset: Int, count: Int, hints: [String]) throws -> (Language, Float)? {
        try Task.checkCancellation()
        guard let detector = TinyASRLanguageDetector.shared else { throw Failure.loading("Missing TinyLID") }
        return try samples.withUnsafeBufferPointer { pcm in
            let excerpt = UnsafeBufferPointer(rebasing: pcm[offset..<(offset + count)])
            return try detector.identify(excerpt, hints: hints, native: model)
        }
    }

    private func detect(_ samples: [Float], length: Int, hints: [String]) throws -> Language? {
        let long = length > 30 * 16_000
        let count = min(length, (long ? 8 : 16) * 16_000)
        let span = length - count
        let starts = long ? [0, span / 2, span, span / 4, 3 * span / 4] : [span / 2]
        var scores = [String: Float]()
        var strong = Set<String>()
        for (i, offset) in starts.enumerated() {
            if let (code, score) = try identify(samples, at: offset, count: count, hints: hints) {
                scores[code.rawValue, default: 0] += score
                if score >= 0.8 { strong.insert(code.rawValue) }
            }
            if i == 2 && scores.count == 1 && (scores.values.first ?? 0) >= 1.5 { break }
        }
        if strong.count > 1 { return nil }
        return scores.sorted { lhs, rhs in
            lhs.value == rhs.value ? lhs.key < rhs.key : lhs.value > rhs.value
        }.first.flatMap { Language.parse($0.key) }
    }

    /// Both file profiles support automatic selection, multilingual audio
    /// and explicit languages. Hints never cross request boundaries.
    func decode(
        _ samples: [Float], language: Language, prompt: String? = nil, streaming: Bool = false,
        profile: Profile = .quality, timing: ((DeviceTime) -> Void)? = nil,
        progress: ((Double) -> Void)? = nil, emit: (Piece) async throws -> Void
    ) async throws {
        try Task.checkCancellation()
        guard !samples.isEmpty else { throw Failure.invalidAudio }
        guard let last = samples.lastIndex(where: { $0 != 0 }) else { return }
        let length = last + 1
        guard length >= 2_560 else { return }
        let fixed = try language.rawValue == "auto"
            ? detect(samples, length: length, hints: language.choices) : language
        let backend = fileBackend.forFile(accelerated: fixed != nil && length > 30 * 16_000)
        var active: (decoder: TinyASRDecoder, batch: TinyASRBatch)?
        var offset = 0
        while length - offset >= 2_560 {
            try Task.checkCancellation()
            let requested: Language?
            if let fixed { requested = fixed }
            else {
                let count = min(length - offset, 16 * 16_000)
                requested = try identify(samples, at: offset, count: count, hints: language.choices)?.0
                if requested == nil { offset += count; continue }
            }
            guard let code = requested else { throw Failure.invalidResponse }
            if active?.batch.language != code {
                if let active { await active.decoder.batch.put(active.batch) }
                let owner = try await decoder(for: code)
                let current = try await owner.batch.take(asr: owner.asr, language: code, requested: backend, profile: profile)
                try current.begin(prompt ?? "", measure: timing != nil)
                active = (owner, current)
            }
            guard let active else { throw Failure.invalidResponse }
            let delivery = fixed == nil ? TINYASR_LANGUAGE : (streaming ? TINYASR_STREAM : TINYASR_FILE)
            let start = timing == nil ? nil : active.batch.timing
            let pieces = try active.batch.next(
                samples, model: active.decoder.model, offset: &offset, length: length,
                delivery: delivery, progress: progress
            )
            if let start, let timing {
                let end = active.batch.timing
                timing(DeviceTime(encoder: end.encoder - start.encoder, greedy: end.greedy - start.greedy,
                                  review: end.review - start.review))
            }
            lastBackend.withLock { $0 = ActiveDevice(engine: active.batch, name: active.batch.backend) }
            for var piece in pieces {
                try Task.checkCancellation()
                piece.joinsPrevious = code.unspaced
                for sentence in piece.sentences { try await emit(sentence) }
            }
        }
        if let active { await active.decoder.batch.put(active.batch) }
    }
}
