import Foundation
import NIOHTTP1
import NIOWebSocket
import Vapor

/// Duplex PCM input and text output; the existing multipart route is unchanged.
enum TinyASRLiveRoute {
    private static let maxAudioBytes = 8192
    private static let maxSamples = 16_000 * 60 * 10
    /// Audio waiting for inference; bounded by duration, not message count, so 20 ms frames get the same slack.
    private static let maxPendingSamples = 16_000 * 10
    private static let maxPendingMessages = 1024
    private static let sessions = SessionLimit()

    private enum Input: Sendable { case audio(ByteBuffer), finish, invalid }

    private final class SessionLimit: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0

        func enter() -> Bool {
            lock.withLock {
                guard count < 4 else { return false }
                count += 1
                return true
            }
        }

        func leave() { lock.withLock { count -= 1 } }
    }

    private final class Backlog: @unchecked Sendable {
        private let lock = NSLock()
        private var samples = 0
        private var overflowed = false

        func add(_ count: Int) -> Bool {
            lock.withLock {
                guard !overflowed, samples + count <= maxPendingSamples else { return false }
                samples += count
                return true
            }
        }

        func remove(_ count: Int) { lock.withLock { samples -= count } }

        /// True only for the first overflow, so the error is sent once.
        func overflow() -> Bool {
            lock.withLock {
                defer { overflowed = true }
                return !overflowed
            }
        }
    }

    private final class Activity: @unchecked Sendable {
        private let lock = NSLock()
        private let start = ContinuousClock.now
        private var last = ContinuousClock.now

        func received() { lock.withLock { last = .now } }
        var isExpired: Bool {
            lock.withLock {
                let now = ContinuousClock.now
                return now - last >= .seconds(20) || now - start >= .seconds(630)
            }
        }
    }

    private struct BoundedUpgrade: Upgrader {
        let language: TinyASRDecoder.Language

        func applyUpgrade(req: Request, res: Response) -> HTTPServerProtocolUpgrader {
            var configuration = WebSocket.Configuration()
            configuration.maxAccumulatedFrameSize = maxAudioBytes
            configuration.maxAccumulatedFrameCount = 32
            let limits = configuration
            return NIOWebSocketServerUpgrader(
                maxFrameSize: maxAudioBytes, automaticErrorHandling: true,
                shouldUpgrade: { channel, _ in channel.eventLoop.makeSucceededFuture([:]) },
                upgradePipelineHandler: { channel, _ in
                    WebSocket.server(on: channel, config: limits) { socket in
                        connect(socket, language: language)
                    }
                }
            )
        }
    }

    static func register(on app: Application) {
        app.get("v1", "audio", "transcriptions", "live") { request -> Response in
            guard request.headers[.upgrade].contains(where: { $0.lowercased() == "websocket" }) else {
                throw Abort(.upgradeRequired, reason: "WebSocket upgrade required")
            }
            let origins = request.headers[.origin]
            let hosts = request.headers[.host]
            // Don't let a cross-site page use a loopback service through the browser,
            // or rely on a user-controlled DNS name for the loopback check.
            if !origins.isEmpty {
                guard origins.count == 1, hosts.count == 1,
                      browserOriginAllowed(origins[0], authority: hosts[0]) else {
                    throw Abort(.forbidden, reason: "Browser origin is not allowed")
                }
            }
            guard let language = TinyASRDecoder.Language.parse(request.query[String.self, at: "language"]) else {
                throw Abort(.badRequest, reason: "TinyASR live supports en, ru, uk, or auto")
            }

            let response = Response(status: .switchingProtocols)
            response.upgrader = BoundedUpgrade(language: language)
            return response
        }
    }

    private static func browserOriginAllowed(_ origin: String, authority: String) -> Bool {
        guard let url = URLComponents(string: origin),
              let scheme = url.scheme, scheme == "http" || scheme == "https",
              let host = url.host?.lowercased(), ["localhost", "127.0.0.1", "[::1]", "::1"].contains(host),
              url.user == nil, url.password == nil, url.path.isEmpty, url.query == nil, url.fragment == nil else {
            return false
        }
        let literal = host == "::1" ? "[::1]" : host
        let expected = url.port.map { "\(literal):\($0)" } ?? literal
        return authority.lowercased() == expected
    }

    private static func connect(_ socket: WebSocket, language: TinyASRDecoder.Language) {
        guard sessions.enter() else {
            socket.send(#"{"type":"error","code":"busy"}"#)
            socket.close(code: .policyViolation, promise: nil)
            return
        }

        let (input, continuation) = AsyncStream<Input>.makeStream(
            bufferingPolicy: .bufferingOldest(maxPendingMessages)
        )
        let activity = Activity()
        let backlog = Backlog()
        let worker = Task(priority: .userInitiated) {
            defer {
                continuation.finish()
                sessions.leave()
            }
            do {
                let session = try await TinyASRService.liveSession(language: language)
                try await socket.send(#"{"type":"ready","sample_rate":16000,"encoding":"pcm_s16le","channels":1}"#)
                var received = 0
                for await next in input {
                    try Task.checkCancellation()
                    switch next {
                    case .audio(let data):
                        received += data.readableBytes / 2
                        guard received <= maxSamples else {
                            try await socket.send(#"{"type":"error","code":"audio_limit"}"#)
                            try await socket.close(code: .policyViolation)
                            return
                        }
                        let events = try session.push(decodePCM(data))
                        backlog.remove(data.readableBytes / 2)
                        try Task.checkCancellation()
                        try await sendEvents(events, to: socket)
                    case .finish:
                        if received > 0 { try await sendEvents(session.finish(), to: socket) }
                        try await socket.send(#"{"type":"end"}"#)
                        try await socket.close(code: .normalClosure)
                        return
                    case .invalid:
                        try await socket.send(#"{"type":"error","code":"invalid_message"}"#)
                        try await socket.close(code: .policyViolation)
                        return
                    }
                }
            } catch {
                if !Task.isCancelled && !socket.isClosed {
                    try? await socket.send(#"{"type":"error","code":"recognition_failed"}"#)
                    try? await socket.close(code: .unexpectedServerError)
                }
            }
        }
        let overflow: @Sendable () -> Void = {
            guard backlog.overflow() else { return }
            // Stop recognition: buffered audio would otherwise keep running and write after the Close frame.
            worker.cancel()
            continuation.finish()
            socket.send(#"{"type":"error","code":"overloaded"}"#)
            socket.close(code: .policyViolation, promise: nil)
        }
        let submit: @Sendable (Input) -> Void = { message in
            let samples: Int
            if case .audio(let data) = message { samples = data.readableBytes / 2 } else { samples = 0 }
            guard backlog.add(samples) else { return overflow() }
            switch continuation.yield(message) {
            case .enqueued: activity.received()
            case .dropped: overflow()
            case .terminated: break
            @unknown default: break
            }
        }
        // Synchronous callbacks enqueue in wire order without running inference on the event loop.
        socket.onBinary { _, data in
            let count = data.readableBytes
            submit(count > 0 && count <= maxAudioBytes && count.isMultiple(of: 2) ? .audio(data) : .invalid)
        }
        socket.onText { _, text in
            struct Command: Decodable { let type: String }
            let command = text.utf8.count <= 64
                ? try? JSONDecoder().decode(Command.self, from: Data(text.utf8)) : nil
            submit(command?.type == "finish" ? .finish : .invalid)
        }

        let watchdog = Task {
            // Also covers a connection with no input (including during model loading).
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(2)) } catch { return }
                if activity.isExpired {
                    worker.cancel()
                    continuation.finish()
                    try? await socket.close(code: .policyViolation)
                    return
                }
            }
        }
        socket.onClose.whenComplete { _ in
            continuation.finish()
            worker.cancel()
            watchdog.cancel()
        }
    }

    private static func decodePCM(_ data: ByteBuffer) -> [Float] {
        let bytes = data.readableBytesView
        let start = bytes.startIndex
        return stride(from: 0, to: bytes.count, by: 2).map { offset in
            let bits = UInt16(bytes[start + offset]) | (UInt16(bytes[start + offset + 1]) << 8)
            return Float(Int16(bitPattern: bits)) / 32768
        }
    }

    private static func sendEvents(_ events: String, to socket: WebSocket) async throws {
        if events != "[]" {
            try await socket.send(#"{"type":"transcript","events":"# + events + "}")
        }
    }
}
