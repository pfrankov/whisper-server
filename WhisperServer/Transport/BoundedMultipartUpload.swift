import NIOCore
import Vapor

/// Collects one multipart body under both a byte limit and an absolute upload
/// deadline. Once finished, the drain callback discards further data.
enum BoundedMultipartUpload {
    static let maxBytes = 128 * 1024 * 1024
    static let timeout: TimeAmount = .seconds(120)

    static func decode<T: Decodable>(_ type: T.Type, from request: Request) async throws -> T {
        guard let mediaType = request.headers.contentType,
              mediaType.type.lowercased() == "multipart", mediaType.subType.lowercased() == "form-data" else {
            throw Abort(.unsupportedMediaType, reason: "Expected multipart/form-data")
        }
        let body = try await request.eventLoop.flatSubmit {
            let loop = request.eventLoop
            let promise = loop.makePromise(of: ByteBuffer.self)
            let collector = NIOLoopBound(Collector(promise: promise), eventLoop: loop)
            let receiveDeadline = loop.scheduleTask(in: timeout) {
                collector.value.finish(.failure(Abort(.requestTimeout, reason: "Multipart upload did not finish in time")))
            }
            request.body.drain { event in
                let state = collector.value
                switch event {
                case .buffer(var fragment):
                    if let remaining = state.remaining {
                        if fragment.readableBytes <= remaining {
                            state.buffer.writeBuffer(&fragment)
                        } else {
                            state.finish(.failure(Abort(.payloadTooLarge, reason: "Multipart upload exceeds 128 MiB")))
                        }
                    }
                case .end:
                    state.succeed()
                case .error(let error):
                    state.finish(.failure(error))
                }
                return loop.makeSucceededFuture(())
            }
            return promise.futureResult.always { _ in receiveDeadline.cancel() }
        }.get()
        try Task.checkCancellation()
        let decoder = try ContentConfiguration.global.requireDecoder(for: mediaType)
        do {
            return try decoder.decode(type, from: body, headers: request.headers)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // MultipartKit also throws private syntax errors, not only DecodingError.
            throw Abort(.badRequest, reason: "Expected multipart form data with a file and valid transcription options")
        }
    }

    private final class Collector {
        var buffer = ByteBufferAllocator().buffer(capacity: 0)
        private var promise: EventLoopPromise<ByteBuffer>?

        init(promise: EventLoopPromise<ByteBuffer>) { self.promise = promise }

        var remaining: Int? { promise == nil ? nil : maxBytes - buffer.readableBytes }

        func succeed() { finish(.success(buffer)) }

        func finish(_ result: Result<ByteBuffer, any Error>) {
            guard let promise else { return }
            self.promise = nil
            buffer = ByteBufferAllocator().buffer(capacity: 0)
            promise.completeWith(result)
        }
    }
}
