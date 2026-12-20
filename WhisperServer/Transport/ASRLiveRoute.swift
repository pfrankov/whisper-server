import Foundation
import NIOCore
import NIOHTTP1
import NIOWebSocket
import Vapor

/// Duplex PCM input and text output; the existing multipart route is unchanged.
enum ASRLiveRoute {
    private static let maxAudioBytes = 8192
    private static let maxSamples = 16_000 * 60 * 10
    /// Audio waiting for inference; bounded by duration, not message count, so 20 ms frames get the same slack.
    private static let maxPendingSamples = 16_000 * 10
    private static let maxPendingMessages = 1024

    private enum Input: Sendable { case audio(ByteBuffer), finish, invalid }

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
        private var readyAt: ContinuousClock.Instant?
        let heavy: Bool
        let cold: Bool

        init(heavy: Bool, cold: Bool) {
            self.heavy = heavy
            self.cold = cold
        }
        func received() { lock.withLock { last = .now } }
        func ready() {
            lock.withLock {
                let now = ContinuousClock.now
                readyAt = now
                last = now
            }
        }
        var isExpired: Bool {
            lock.withLock {
                let now = ContinuousClock.now
                if heavy && readyAt == nil { return now - start >= .seconds(cold ? 600 : 90) }
                let sessionStart = heavy ? (readyAt ?? start) : start
                return now - last >= .seconds(20) || now - sessionStart >= .seconds(630)
            }
        }
    }

    /// Allow a normal WebSocket closing handshake, but never let a stalled
    /// write or an unacknowledged close retain the socket indefinitely.
    final class Connection: @unchecked Sendable {
        let socket: WebSocket
        private let channel: Channel
        private let lock = NSLock()
        private var closing = false

        init(socket: WebSocket, channel: Channel) {
            self.socket = socket
            self.channel = channel
        }

        func boundClosingHandshake() {
            let first = lock.withLock {
                guard !closing else { return false }
                closing = true
                return true
            }
            guard first else { return }
            let timeout = channel.eventLoop.scheduleTask(in: .seconds(2)) { [channel] in
                channel.close(promise: nil)
            }
            channel.closeFuture.whenComplete { _ in timeout.cancel() }
        }
    }

    private struct BoundedUpgrade: Upgrader {
        let maxFrameBytes: Int
        let connected: @Sendable (Connection) -> Void

        func applyUpgrade(req: Request, res: Response) -> HTTPServerProtocolUpgrader {
            var configuration = WebSocket.Configuration()
            configuration.maxAccumulatedFrameSize = maxFrameBytes
            configuration.maxAccumulatedFrameCount = 32
            let limits = configuration
            return NIOWebSocketServerUpgrader(
                maxFrameSize: maxFrameBytes, automaticErrorHandling: true,
                shouldUpgrade: { channel, _ in channel.eventLoop.makeSucceededFuture([:]) },
                upgradePipelineHandler: { channel, _ in
                    WebSocket.server(on: channel, config: limits) { socket in connected(Connection(socket: socket, channel: channel)) }
                }
            )
        }
    }

    static func register(on app: Application, catalog: LiveModelCatalog, sessions: LiveSessionLimit) {
        app.get("v1", "audio", "transcriptions", "live") { request -> Response in
            try authorizeUpgrade(request)
            let selection = try selectModel(request, catalog: catalog)
            guard selection.downloadsMissingAssets || selection.available else {
                throw Abort(.serviceUnavailable, reason: "The bundled model or external worker is unavailable")
            }
            return upgrade(maxFrameBytes: maxAudioBytes) { connect($0, selection: selection, sessions: sessions) }
        }
    }

    static func authorizeUpgrade(_ request: Request) throws {
        guard request.headers[.upgrade].contains(where: { $0.lowercased() == "websocket" }) else {
            throw Abort(.upgradeRequired, reason: "WebSocket upgrade required")
        }
        let origins = request.headers[.origin]
        let hosts = request.headers[.host]
        // Do not allow cross-site pages or attacker-chosen DNS names to reach loopback.
        if !origins.isEmpty {
            guard origins.count == 1, hosts.count == 1,
                  browserOriginAllowed(origins[0], authority: hosts[0]) else {
                throw Abort(.forbidden, reason: "Browser origin is not allowed")
            }
        }
    }

    static func upgrade(maxFrameBytes: Int, connected: @escaping @Sendable (Connection) -> Void) -> Response {
        let response = Response(status: .switchingProtocols)
        response.upgrader = BoundedUpgrade(maxFrameBytes: maxFrameBytes, connected: connected)
        return response
    }

    private static func selectModel(_ request: Request, catalog: LiveModelCatalog) throws -> LiveModel {
        let setting = request.query[String.self, at: "diarize"]?.lowercased()
        let format = request.query[String.self, at: "response_format"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "json"
        guard setting == nil || setting == "true" || setting == "false",
              format == "json" || format == "diarized_json",
              !(format == "diarized_json" && setting == "false") else {
            throw Abort(.badRequest, reason: "Invalid live response format or diarize option")
        }
        if let prompt = request.query[String.self, at: "prompt"], !prompt.isEmpty {
            throw Abort(.badRequest, reason: "Live audio does not support prompt")
        }
        return try catalog.resolve(
            request.query[String.self, at: "model"], request.query[String.self, at: "language"],
            setting == "true" || format == "diarized_json"
        )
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

    private static func connect(_ connection: Connection, selection: LiveModel, sessions: LiveSessionLimit) {
        let socket = connection.socket
        guard sessions.enter(heavy: selection.heavy) else {
            connection.boundClosingHandshake()
            socket.send(#"{"type":"error","code":"busy"}"#)
            socket.close(code: .policyViolation, promise: nil)
            return
        }

        let (input, continuation) = AsyncStream<Input>.makeStream(
            bufferingPolicy: .bufferingOldest(maxPendingMessages)
        )
        let activity = Activity(heavy: selection.heavy, cold: selection.downloadsMissingAssets && !selection.available)
        let backlog = Backlog()
        let worker = Task(priority: .userInitiated) {
            let finished: Bool
            do {
                let session = try await selection.createSession()
                finished = await recognize(
                    input, with: session, connection: connection, backlog: backlog, activity: activity
                )
                await session.close()
            } catch {
                finished = false
                await sendFailure(to: connection)
            }
            continuation.finish()
            sessions.leave(heavy: selection.heavy)
            // A client may start its next recording immediately after receiving end.
            guard finished, !Task.isCancelled, !socket.isClosed else { return }
            connection.boundClosingHandshake()
            try? await socket.send(#"{"type":"end"}"#)
            try? await socket.close(code: .normalClosure)
        }
        let overflow: @Sendable () -> Void = {
            guard backlog.overflow() else { return }
            // Stop recognition: buffered audio would otherwise keep running and write after the Close frame.
            worker.cancel()
            continuation.finish()
            connection.boundClosingHandshake()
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
                    connection.boundClosingHandshake()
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

    private static func recognize(
        _ input: AsyncStream<Input>, with session: any LiveASRSession,
        connection: Connection, backlog: Backlog, activity: Activity
    ) async -> Bool {
        let socket = connection.socket
        do {
            try Task.checkCancellation()
            activity.ready()
            try await socket.send(#"{"type":"ready","sample_rate":16000,"encoding":"pcm_s16le","channels":1}"#)
            var received = 0
            var lastSnapshot = ""
            for await next in input {
                try Task.checkCancellation()
                switch next {
                case .audio(let data):
                    received += data.readableBytes / 2
                    guard received <= maxSamples else {
                        connection.boundClosingHandshake()
                        try await socket.send(#"{"type":"error","code":"audio_limit"}"#)
                        try await socket.close(code: .policyViolation)
                        return false
                    }
                    let update = try await session.push(decodePCM(data))
                    backlog.remove(data.readableBytes / 2)
                    try Task.checkCancellation()
                    try await sendUpdate(update, lastSnapshot: &lastSnapshot, socket: socket)
                case .finish:
                    if received > 0 {
                        let update = try await session.finish()
                        try Task.checkCancellation()
                        try await sendUpdate(update, lastSnapshot: &lastSnapshot, socket: socket)
                    }
                    return true
                case .invalid:
                    connection.boundClosingHandshake()
                    try await socket.send(#"{"type":"error","code":"invalid_message"}"#)
                    try await socket.close(code: .policyViolation)
                    return false
                }
            }
        } catch {
            await sendFailure(to: connection)
        }
        return false
    }

    private static func sendFailure(to connection: Connection) async {
        let socket = connection.socket
        guard !Task.isCancelled, !socket.isClosed else { return }
        connection.boundClosingHandshake()
        try? await socket.send(#"{"type":"error","code":"recognition_failed"}"#)
        try? await socket.close(code: .unexpectedServerError)
    }

    private static func decodePCM(_ data: ByteBuffer) -> [Float] {
        let bytes = data.readableBytesView
        let start = bytes.startIndex
        return stride(from: 0, to: bytes.count, by: 2).map { offset in
            let bits = UInt16(bytes[start + offset]) | (UInt16(bytes[start + offset + 1]) << 8)
            return Float(Int16(bitPattern: bits)) / 32768
        }
    }

    private static func sendUpdate(
        _ update: LiveASRUpdate, lastSnapshot: inout String, socket: WebSocket
    ) async throws {
        switch update {
        case .tinyEvents(let events):
            if events != "[]" {
                try await socket.send(#"{"type":"transcript","events":"# + events + "}")
            }
        case .snapshot(let text):
            guard text != lastSnapshot else { return }
            lastSnapshot = text
            struct Event: Encodable {
                let type = "snapshot"
                let text: String
            }
            struct Message: Encodable {
                let type = "transcript"
                let events: [Event]
            }
            let message = try JSONEncoder().encode(Message(events: [Event(text: text)]))
            try await socket.send(String(decoding: message, as: UTF8.self))
        }
    }
}
