import Foundation
import TinyASR

/// Owns the native device and weights. A borrower has exclusive access for one file.
final class TinyASRBatch: @unchecked Sendable {
    typealias Failure = TinyASRDecoder.Failure
    typealias Piece = TinyASRDecoder.Piece
    private let pointer: OpaquePointer
    let language: TinyASRDecoder.Language
    let requested: TinyASRDecoder.FileBackend

    init(asr: Data, language: TinyASRDecoder.Language, requested: TinyASRDecoder.FileBackend) throws {
        self.language = language
        self.requested = requested
        var error = [CChar](repeating: 0, count: 1024)
        let result = asr.withUnsafeBytes { bytes in
            language.rawValue.withCString { code in
                error.withUnsafeMutableBufferPointer { message in
                    tinyasr_batch_new(bytes.bindMemory(to: UInt8.self).baseAddress, bytes.count, code,
                                      requested.rawValue, message.baseAddress, message.count)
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

    var backend: String {
        guard let name = tinyasr_batch_backend(pointer) else { return "cpu" }
        return String(cString: name)
    }

    private struct Output: Decodable {
        let text: String
        let start: TimeInterval
        let end: TimeInterval
        let words: [Timing]
    }

    private struct Timing: Decodable {
        let from: Int
        let to: Int
        let start: TimeInterval
        let end: TimeInterval
        init(from decoder: Decoder) throws {
            var fields = try decoder.unkeyedContainer()
            from = try fields.decode(Int.self)
            to = try fields.decode(Int.self)
            start = try fields.decode(Double.self)
            end = try fields.decode(Double.self)
        }
    }

    func begin(_ vocabulary: String) throws {
        if let reason = vocabulary.withCString({ tinyasr_batch_begin(pointer, $0) }) {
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
        let utf8 = pcm.withUnsafeBufferPointer { samples in
            withUnsafeMutablePointer(to: &control) { context in
                tinyasr_batch_next(
                    pointer, model, samples.baseAddress?.advanced(by: base), length - base, delivery, context,
                    { raw, completed in
                        guard !Task.isCancelled else { return 1 }
                        raw?.assumingMemoryBound(to: Control.self).pointee.update(completed)
                        return 0
                    }, &consumed
                )
            }
        }
        try Task.checkCancellation()
        guard let utf8 else { throw Failure.invalidResponse }
        guard consumed > offset - base && consumed <= length - base else {
            throw Failure.loading(String(cString: utf8))
        }
        let start = Double(base) / 16_000
        let length = Double(consumed) / 16_000
        offset = base + consumed
        let outputs = try JSONDecoder().decode([Output].self, from: Data(bytes: utf8, count: strlen(utf8)))
        return try outputs.map { row in
            guard row.start >= 0, row.end >= row.start, row.end <= length + 0.0001, !row.text.isEmpty else {
                throw Failure.invalidResponse
            }
            let bytes = row.text.utf8
            var previous = 0
            let words = try row.words.map { entry -> Piece.Word in
                guard entry.from >= previous, entry.from < entry.to, entry.to <= bytes.count,
                      entry.start >= 0, entry.end >= entry.start, entry.end <= length + 0.0001 else {
                    throw Failure.invalidResponse
                }
                previous = entry.to
                return .init(from: entry.from, to: entry.to, start: start + entry.start, end: start + entry.end)
            }
            return Piece(text: row.text, start: start + row.start, end: start + row.end, words: words)
        }
    }
}

/// Keep one idle recognizer. Live input has separate native state and never waits for this actor.
actor TinyASRBatchCache {
    private var idle: TinyASRBatch?
    private var expire: Task<Void, Never>?

    func take(asr: Data, language: TinyASRDecoder.Language, requested: TinyASRDecoder.FileBackend) throws -> TinyASRBatch {
        expire?.cancel()
        let cached = idle
        idle = nil
        if let cached, cached.language == language, cached.requested == requested { return cached }
        return try TinyASRBatch(asr: asr, language: language, requested: requested)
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
