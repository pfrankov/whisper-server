import Foundation
import TinyASR

/// Owns the native device and weights. A borrower has exclusive access for one file.
final class TinyASRBatch: @unchecked Sendable {
    typealias Failure = TinyASRDecoder.Failure
    typealias Piece = TinyASRDecoder.Piece
    private let pointer: OpaquePointer
    let language: TinyASRDecoder.Language
    let requested: TinyASRDecoder.FileBackend
    let profile: TinyASRDecoder.Profile

    init(asr: Data, language: TinyASRDecoder.Language, requested: TinyASRDecoder.FileBackend,
         profile: TinyASRDecoder.Profile) throws {
        self.language = language
        self.requested = requested
        self.profile = profile
        var error = [CChar](repeating: 0, count: 1024)
        let result = asr.withUnsafeBytes { bytes in
            language.rawValue.withCString { code in
                error.withUnsafeMutableBufferPointer { message in
                    tinyasr_batch_new(bytes.bindMemory(to: UInt8.self).baseAddress, bytes.count, code,
                                      requested.rawValue, profile == .fast ? TINYASR_FAST : TINYASR_QUALITY,
                                      message.baseAddress, message.count)
                }
            }
        }
        guard let result else {
            throw Failure.loading(error.withUnsafeBufferPointer {
                $0.baseAddress.flatMap(String.init(validatingUTF8:)) ?? "Could not create the speech engine"
            })
        }
        pointer = result
    }

    deinit { tinyasr_batch_free(pointer) }

    var timing: tinyasr_timing { tinyasr_batch_timing(pointer) }

    var backend: String {
        guard let name = tinyasr_batch_backend(pointer) else { return "cpu" }
        return String(cString: name)
    }

    func begin(_ vocabulary: String, measure: Bool) throws {
        if let reason = vocabulary.withCString({ tinyasr_batch_begin(pointer, $0, measure ? 1 : 0) }) {
            let message = String(cString: reason)
            if message == "Dictionary too large" { throw Failure.invalidVocabulary }
            throw Failure.loading(message)
        }
    }

    func clear() { tinyasr_batch_clear(pointer) }

    private struct Control {
        let report: ((Double) -> Void)?
        let base: Int
        let total: Int
        var lastPercent: Int
        var pieces: [Piece] = []
        var latest = 0.0

        // Both buffers expire on return. Only owned Swift values leave this scope.
        mutating func append(_ row: tinyasr_text_row) -> Bool {
            guard row.length > 0, let bytes = row.bytes, row.start >= 0, row.end >= row.start,
                  row.count >= 0, row.count <= row.length, row.count == 0 || row.words != nil else { return false }
            let contents = UnsafeBufferPointer(start: bytes, count: row.length)
            guard let text = String(bytes: contents, encoding: .utf8) else { return false }
            let start = Double(base) / 16_000
            let timings = UnsafeBufferPointer(start: row.words, count: row.count)
            var words: [Piece.Word] = []
            words.reserveCapacity(row.count)
            latest = max(latest, row.end)
            for word in timings {
                guard word.from >= (words.last?.to ?? 0), word.from < word.to, word.to <= row.length,
                      word.start >= 0, word.end >= word.start else { return false }
                latest = max(latest, word.end)
                words.append(.init(from: word.from, to: word.to, start: start + word.start, end: start + word.end))
            }
            pieces.append(Piece(text: text, start: start + row.start, end: start + row.end, words: words))
            return true
        }

        mutating func update(_ completed: Int) {
            guard let report else { return }
            let fraction = (Double(base) + Double(completed) / 2) / Double(total)
            // Leave completion to the request owner after any seam and speaker work.
            let percent = min(99, Int(fraction * 100))
            guard percent > lastPercent else { return }
            lastPercent = percent
            report(Double(percent) / 100)
        }
    }

    func next(
        _ pcm: [Float], model: OpaquePointer, offset: inout Int, length: Int,
        delivery: tinyasr_delivery, progress: ((Double) -> Void)?
    ) throws -> [Piece] {
        let base = delivery == TINYASR_LANGUAGE ? offset : 0
        var consumed = 0
        var control = Control(report: progress, base: base, total: length, lastPercent: offset * 100 / length)
        let error = pcm.withUnsafeBufferPointer { samples in
            withUnsafeMutablePointer(to: &control) { context in
                tinyasr_batch_next(
                    pointer, model, samples.baseAddress?.advanced(by: base), length - base, delivery, context,
                    { raw, completed in
                        guard !Task.isCancelled else { return 1 }
                        raw?.assumingMemoryBound(to: Control.self).pointee.update(completed)
                        return 0
                    }, { raw, row in
                        guard let raw, let row, !Task.isCancelled else { return 1 }
                        return raw.assumingMemoryBound(to: Control.self).pointee.append(row.pointee) ? 0 : 1
                    }, &consumed
                )
            }
        }
        try Task.checkCancellation()
        if let error { throw Failure.loading(String(cString: error)) }
        guard consumed > offset - base, consumed <= length - base,
              control.latest <= Double(consumed) / 16_000 + 0.0001 else {
            throw Failure.invalidResponse
        }
        offset = base + consumed
        return control.pieces
    }
}

/// Keep one idle recognizer. Live input has separate native state and never waits for this actor.
actor TinyASRBatchCache {
    private var idle: TinyASRBatch?
    private var expire: Task<Void, Never>?

    func take(asr: Data, language: TinyASRDecoder.Language, requested: TinyASRDecoder.FileBackend,
              profile: TinyASRDecoder.Profile) throws -> TinyASRBatch {
        expire?.cancel()
        let cached = idle
        idle = nil
        if let cached, cached.language == language, cached.requested == requested, cached.profile == profile { return cached }
        return try TinyASRBatch(asr: asr, language: language, requested: requested, profile: profile)
    }

    func put(_ engine: TinyASRBatch) {
        engine.clear()
        idle = engine
        expire = Task { [weak self] in
            try? await Task.sleep(for: .seconds(90))
            await self?.releaseIfIdle()
        }
    }

    private func releaseIfIdle() {
        if !Task.isCancelled { idle = nil }
    }
}
