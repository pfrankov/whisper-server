import Foundation
import Vapor

extension OpenAIAudioWire {
    static func diarized(_ result: FluidTranscriptionService.TranscriptionResult) -> Diarized {
        diarized(
            text: result.text, duration: result.duration, segments: result.speakerSegments.map {
                .init(speakerID: $0.speakerId, start: $0.startTime, end: $0.endTime, text: $0.text)
            }
        )
    }

    typealias Emitter = (Event) async throws -> Void
    struct Final {
        let text: String
        var speakerStatus: String? = nil
    }

    static func stream(
        _ request: Request,
        cleanup: @escaping () -> Void,
        run: @escaping (Emitter) async throws -> Final
    ) -> Response {
        var headers = HTTPHeaders()
        headers.replaceOrAdd(name: "Content-Type", value: "text/event-stream")
        headers.replaceOrAdd(name: "Cache-Control", value: "no-cache")
        // Retain the existing stream CORS behavior.
        headers.replaceOrAdd(name: "Access-Control-Allow-Origin", value: "*")
        let logger = request.logger
        let body = Response.Body(managedAsyncStream: { writer in
            defer { cleanup() }
            let allocator = ByteBufferAllocator()
            var disconnected = false
            func emit(_ event: Event) async throws {
                let frame = try event.frame()
                var buffer = allocator.buffer(capacity: frame.utf8.count)
                buffer.writeString(frame)
                do {
                    try await writer.write(.buffer(buffer))
                } catch {
                    disconnected = true
                    throw error
                }
            }

            do {
                let final = try await run(emit)
                try Task.checkCancellation()
                try await emit(.done(final.text, speakerStatus: final.speakerStatus))
            } catch {
                if disconnected || error is CancellationError || Task.isCancelled { throw error }
                logger.warning("Audio transcription stream failed")
                try await emit(.error(.recognition))
            }
        })
        return Response(status: .ok, headers: headers, body: body)
    }
}

/// Normalize errors only on the documented Audio HTTP endpoints. Preserve the native WebSocket.
struct OpenAIAudioErrorMiddleware: AsyncMiddleware {
    func respond(to request: Request, chainingTo next: AsyncResponder) async throws -> Response {
        let paths = [
            "/v1/audio/transcriptions", "/v1/audio/transcriptions/status"
        ]
        guard paths.contains(request.url.path) else { return try await next.respond(to: request) }
        do {
            return try await next.respond(to: request)
        } catch {
            if error is CancellationError { throw error }
            let abort = error as? any AbortError
            let status = abort?.status ?? .internalServerError
            // Do not leak local file paths or raw internal errors.
            let reason = status.code < 500 || status == .serviceUnavailable ? abort?.reason : nil
            let errorBody = OpenAIAudioWire.ErrorBody(error: .http(Int(status.code), reason: reason))
            let data = try JSONEncoder().encode(errorBody)
            var headers = abort?.headers ?? HTTPHeaders()
            headers.replaceOrAdd(name: "Content-Type", value: "application/json")
            return Response(status: status, headers: headers, body: .init(data: data))
        }
    }
}
