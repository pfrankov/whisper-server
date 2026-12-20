import Foundation
import Vapor

/// A one-turn, final-only subset of the GA transcription WebSocket.
enum OpenAIRealtimeTranscription {
    private static let sampleRate = 24_000
    private static let maxFrameBytes = 33_024
    private static let maxAppendBytes = 24_000
    private static let maxPendingBytes = 2 * 1024 * 1024
    private static let maxColdPendingBytes = 9 * 1024 * 1024
    private static let maxColdPendingFrames = 6_144
    private static let maxAudioBytes = sampleRate * 2 * 120
    private static let minimumCommitBytes = sampleRate * 2 / 10

    private enum Input: Sendable {
        case text(String), binary
        var wireBytes: Int {
            switch self {
            case .text(let json): return json.utf8.count
            case .binary: return 0
            }
        }
    }

    private final class PendingInput: @unchecked Sendable {
        private let lock = NSLock()
        private var bytes = 0
        private var frames = 0
        private var cold = false

        // Only the owner of the sole heavy-session lease can grant the cold budget.
        func allowColdTurn() { lock.withLock { cold = true } }

        func reserve(_ size: Int) -> Bool {
            lock.withLock {
                guard size <= maxFrameBytes,
                      bytes + size <= (cold ? maxColdPendingBytes : maxPendingBytes),
                      frames < (cold ? maxColdPendingFrames : 1_024) else { return false }
                bytes += size
                frames += 1
                return true
            }
        }

        func release(_ size: Int) {
            lock.withLock {
                bytes -= size
                frames -= 1
            }
        }
    }
    private typealias Object = [String: Any]

    private struct Rejection: Error {
        let code: String
        let message: String
        var param: String? = nil

        func body(clientEventID: String? = nil, type: String = "invalid_request_error") -> Object {
            [
                "type": type, "code": code, "message": message,
                "param": param.map { $0 as Any } ?? NSNull(),
                "event_id": clientEventID.map { $0 as Any } ?? NSNull(),
            ]
        }
    }

    private final class Deadline: @unchecked Sendable {
        private let lock = NSLock()
        private var captureStart = ContinuousClock.now
        private var deadline = ContinuousClock.now.advanced(by: .seconds(20))
        private var stopped = false

        func received() {
            lock.withLock {
                deadline = min(.now.advanced(by: .seconds(20)), captureStart.advanced(by: .seconds(150)))
            }
        }

        func starting(cold: Bool) {
            lock.withLock {
                if cold {
                    deadline = .now.advanced(by: .seconds(600))
                } else {
                    deadline = min(.now.advanced(by: .seconds(90)), captureStart.advanced(by: .seconds(150)))
                }
            }
        }

        func coldStartFinished() { lock.withLock { captureStart = .now } }

        func committed() {
            lock.withLock { deadline = .now.advanced(by: .seconds(150)) }
        }

        var expired: Bool { lock.withLock { !stopped && .now >= deadline } }
        var active: Bool { lock.withLock { !stopped } }

        func stop() -> Bool {
            lock.withLock {
                guard !stopped else { return false }
                stopped = true
                return true
            }
        }
    }

    static func register(on app: Application, catalog: LiveModelCatalog, sessions: LiveSessionLimit) {
        app.get("v1", "realtime") { request -> Response in
            try ASRLiveRoute.authorizeUpgrade(request)
            guard request.query[String.self, at: "intent"] == "transcription",
                  request.query[String.self, at: "model"] == nil else {
                throw Abort(.badRequest, reason: "Only intent=transcription is supported; configure a local model in session.update")
            }
            return ASRLiveRoute.upgrade(maxFrameBytes: maxFrameBytes) { connect($0, catalog: catalog, sessions: sessions) }
        }
    }

    private static func connect(_ connection: ASRLiveRoute.Connection, catalog: LiveModelCatalog, sessions: LiveSessionLimit) {
        let socket = connection.socket
        guard sessions.enter(heavy: false) else {
            connection.boundClosingHandshake()
            if let message = try? event("error", ["error": Rejection(
                code: "server_busy", message: "No live transcription slot is available"
            ).body(type: "server_error")]) { socket.send(message) }
            socket.close(code: .policyViolation, promise: nil)
            return
        }

        let (input, continuation) = AsyncStream<Input>.makeStream(bufferingPolicy: .bufferingOldest(maxColdPendingFrames))
        let deadline = Deadline()
        let pending = PendingInput()
        let worker = Task(priority: .userInitiated) {
            var heavy = false
            defer {
                continuation.finish()
                sessions.leave(heavy: heavy)
            }
            do {
                try await run(input, connection: connection, deadline: deadline, pending: pending, heavy: &heavy,
                              catalog: catalog, sessions: sessions)
            } catch {
                if !Task.isCancelled, deadline.stop() {
                    connection.boundClosingHandshake()
                    try? await socket.send(event("error", ["error": Rejection(
                        code: "server_error", message: "The transcription session failed"
                    ).body(type: "server_error")]))
                    try? await socket.close(code: .unexpectedServerError)
                }
            }
        }
        let overflow: @Sendable () -> Void = {
            guard deadline.stop() else { return }
            connection.boundClosingHandshake()
            worker.cancel()
            continuation.finish()
            if let failure = try? event("error", ["error": Rejection(
                code: "buffer_overflow", message: "Too many audio events are pending"
            ).body()]) { socket.send(failure) }
            socket.close(code: .policyViolation, promise: nil)
        }
        let submit: @Sendable (Input) -> Void = { message in
            guard deadline.active else { return }
            let size = message.wireBytes
            guard pending.reserve(size) else { return overflow() }
            switch continuation.yield(message) {
            case .enqueued: break
            case .dropped:
                pending.release(size)
                overflow()
            case .terminated: pending.release(size)
            @unknown default:
                pending.release(size)
                overflow()
            }
        }
        socket.onText { _, text in submit(.text(text)) }
        socket.onBinary { _, _ in submit(.binary) }

        let watchdog = Task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
                if deadline.expired, deadline.stop() {
                    connection.boundClosingHandshake()
                    worker.cancel()
                    continuation.finish()
                    try? await socket.send(event("error", ["error": Rejection(
                        code: "session_timeout", message: "The transcription session timed out"
                    ).body(type: "server_error")]))
                    try? await socket.close(code: .policyViolation)
                    return
                }
            }
        }
        socket.onClose.whenComplete { _ in
            _ = deadline.stop()
            continuation.finish()
            worker.cancel()
            watchdog.cancel()
        }
    }

    private static func run(
        _ input: AsyncStream<Input>, connection: ASRLiveRoute.Connection, deadline: Deadline,
        pending: PendingInput, heavy: inout Bool, catalog: LiveModelCatalog, sessions: LiveSessionLimit
    ) async throws {
        let turn = Turn()
        do {
            try await run(input, connection: connection, deadline: deadline, pending: pending, heavy: &heavy,
                          catalog: catalog, sessions: sessions, turn: turn)
        } catch {
            await turn.close()
            throw error
        }
        await turn.close()
    }

    private static func run(
        _ input: AsyncStream<Input>, connection: ASRLiveRoute.Connection, deadline: Deadline,
        pending: PendingInput, heavy: inout Bool, catalog: LiveModelCatalog, sessions: LiveSessionLimit, turn: Turn
    ) async throws {
        let socket = connection.socket
        let sessionID = id("sess")
        var selection: LiveModel?
        try await socket.send(event("session.created", [
            "session": session(sessionID, model: catalog.defaultModelID, language: nil),
        ]))
        for await frame in input {
            pending.release(frame.wireBytes)
            try Task.checkCancellation()
            var clientEventID: String?
            do {
                guard case .text(let json) = frame, json.utf8.count <= maxFrameBytes,
                      let payload = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? Object,
                      let type = payload["type"] as? String else {
                    throw Rejection(code: "invalid_event", message: "Send a JSON WebSocket text message")
                }
                if let rawID = payload["event_id"] {
                    guard let eventID = rawID as? String, eventID.utf8.count <= 128 else {
                        throw Rejection(code: "invalid_event", message: "event_id must be a short string", param: "event_id")
                    }
                    clientEventID = eventID
                }
                switch type {
                case "session.update":
                    guard turn.byteCount == 0 else {
                        throw Rejection(code: "invalid_state", message: "Configure the session before appending audio")
                    }
                    let (resolved, language) = try configure(payload["session"], catalog: catalog)
                    selection = resolved
                    deadline.received()
                    try await socket.send(event("session.updated", [
                        "session": session(sessionID, model: resolved.id, language: language),
                    ]))
                case "input_audio_buffer.append":
                    guard let selection else {
                        throw Rejection(code: "invalid_state", message: "Send session.update before appending audio")
                    }
                    guard let audio = payload["audio"] as? String, let data = Data(base64Encoded: audio),
                          !data.isEmpty, data.count <= maxAppendBytes, data.count.isMultiple(of: 2) else {
                        throw Rejection(code: "invalid_audio", message: "Send up to 500 ms of base64 PCM16 audio", param: "audio")
                    }
                    guard turn.byteCount + data.count <= maxAudioBytes else {
                        throw Rejection(code: "audio_limit", message: "The maximum turn duration is 120 seconds")
                    }
                    var coldStart = false
                    if turn.byteCount == 0 {
                        if selection.heavy {
                            guard sessions.promote() else {
                                try await abortTurn(
                                    code: "server_busy", message: "Another live model is in use",
                                    clientEventID: clientEventID, connection: connection, deadline: deadline
                                )
                                return
                            }
                            heavy = true
                            coldStart = selection.downloadsMissingAssets && !selection.available
                            if coldStart { pending.allowColdTurn() }
                        }
                        deadline.starting(cold: coldStart)
                    }
                    do {
                        try await turn.append(data, selection: selection)
                    } catch {
                        try Task.checkCancellation()
                        try await abortTurn(
                            code: "transcription_failed", message: "Local transcription failed",
                            clientEventID: clientEventID, connection: connection, deadline: deadline
                        )
                        return
                    }
                    if coldStart { deadline.coldStartFinished() }
                    deadline.received()
                case "input_audio_buffer.commit":
                    guard turn.byteCount >= minimumCommitBytes else {
                        throw Rejection(code: "input_audio_buffer_commit_empty", message: "Append at least 100 ms before committing")
                    }
                    deadline.committed()
                    try await complete(turn, connection: connection, deadline: deadline)
                    return
                default:
                    throw Rejection(code: "unsupported_event", message: "Only session.update, append and commit are supported")
                }
            } catch let rejection as Rejection {
                try Task.checkCancellation()
                try await socket.send(event("error", ["error": rejection.body(clientEventID: clientEventID)]))
            }
        }
    }

    private static func configure(_ raw: Any?, catalog: LiveModelCatalog) throws -> (LiveModel, String?) {
        guard let session = raw as? Object, session["type"] as? String == "transcription",
              Set(session.keys).isSubset(of: ["type", "audio"]),
              let audio = session["audio"] as? Object, Set(audio.keys).isSubset(of: ["input"]),
              let input = audio["input"] as? Object,
              Set(input.keys).isSubset(of: ["format", "transcription", "turn_detection", "noise_reduction"]),
              input["turn_detection"] == nil || input["turn_detection"] is NSNull,
              input["noise_reduction"] == nil || input["noise_reduction"] is NSNull,
              let transcription = input["transcription"] as? Object,
              Set(transcription.keys).isSubset(of: ["model", "language"]),
              let model = transcription["model"] as? String,
              !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              transcription["language"] == nil || transcription["language"] is String else {
            throw Rejection(
                code: "unsupported_session", message: "Configure a local transcription model with manual turn detection",
                param: "session"
            )
        }
        if let configured = input["format"] {
            guard let format = configured as? Object, Set(format.keys).isSubset(of: ["type", "rate"]),
                  format["type"] as? String == "audio/pcm",
                  format["rate"] == nil || (format["rate"] as? Int) == sampleRate else {
                throw Rejection(
                    code: "unsupported_audio_format", message: "Only 24 kHz mono PCM16 is supported",
                    param: "session.audio.input.format"
                )
            }
        }
        let language = ASRLanguage.normalize(transcription["language"] as? String)
        let selection: LiveModel
        do {
            selection = try catalog.resolve(model, language, false)
        } catch {
            throw Rejection(
                code: "unsupported_model", message: "Choose a supported local live model and language",
                param: "session.audio.input.transcription"
            )
        }
        guard selection.downloadsMissingAssets || selection.available else {
            throw Rejection(code: "model_unavailable", message: "The bundled model or external worker is unavailable")
        }
        return (selection, language)
    }

    private static func abortTurn(
        code: String, message: String, clientEventID: String?,
        connection: ASRLiveRoute.Connection, deadline: Deadline
    ) async throws {
        guard deadline.stop() else { return }
        connection.boundClosingHandshake()
        let failure = Rejection(code: code, message: message)
        try await connection.socket.send(event("error", ["error": failure.body(
            clientEventID: clientEventID, type: "server_error"
        )]))
        try await connection.socket.close(code: .normalClosure)
    }

    private static func complete(_ turn: Turn, connection: ASRLiveRoute.Connection, deadline: Deadline) async throws {
        let socket = connection.socket
        let itemID = id("item")
        try await socket.send(event("input_audio_buffer.committed", [
            "item_id": itemID, "previous_item_id": NSNull(),
        ]))
        try await socket.send(event("conversation.item.added", [
            "previous_item_id": NSNull(),
            "item": [
                "id": itemID, "type": "message", "object": "realtime.item", "role": "user",
                "status": "completed", "content": [["type": "input_audio"]],
            ],
        ]))
        let transcript: String
        do {
            transcript = try await turn.finish()
        } catch {
            try Task.checkCancellation()
            guard deadline.stop() else { return }
            connection.boundClosingHandshake()
            let rejection = error as? Rejection
                ?? Rejection(code: "transcription_failed", message: "Local transcription failed")
            var error = rejection.body(type: "transcription_error")
            error.removeValue(forKey: "event_id")
            try await socket.send(event("conversation.item.input_audio_transcription.failed", [
                "item_id": itemID, "content_index": 0, "error": error,
            ]))
            try await socket.close(code: .normalClosure)
            return
        }
        try Task.checkCancellation()
        guard deadline.stop() else { return }
        connection.boundClosingHandshake()
        try await socket.send(event("conversation.item.input_audio_transcription.completed", [
            "item_id": itemID, "content_index": 0, "transcript": transcript,
            "usage": ["type": "duration", "seconds": Double(turn.byteCount) / Double(sampleRate * 2)],
        ]))
        try await socket.close(code: .normalClosure)
    }

    /// Owned and mutated only by the connection worker, never by socket callbacks.
    private final class Turn {
        private var recognition = RealtimeAudioTurn()
        private(set) var byteCount = 0

        func append(_ audio: Data, selection: LiveModel) async throws {
            try await recognition.append(audio, makeSession: selection.createSession)
            byteCount += audio.count
        }

        func finish() async throws -> String {
            guard recognition.hasSession else {
                throw Rejection(code: "transcription_failed", message: "Local transcription did not start")
            }
            return try await recognition.finish()
        }

        func close() async { await recognition.close() }
    }

    private static func session(_ id: String, model: String, language: String?) -> Object {
        var transcription = ["model": model]
        transcription["language"] = language
        let input: Object = [
            "format": ["type": "audio/pcm", "rate": sampleRate], "transcription": transcription,
            "turn_detection": NSNull(), "noise_reduction": NSNull(),
        ]
        return ["type": "transcription", "object": "realtime.session", "id": id, "audio": ["input": input]]
    }

    private static func event(_ type: String, _ fields: Object) throws -> String {
        var fields = fields
        fields["event_id"] = id("event")
        fields["type"] = type
        return String(decoding: try JSONSerialization.data(withJSONObject: fields), as: UTF8.self)
    }

    private static func id(_ kind: String) -> String { kind + "_" + UUID().uuidString.lowercased() }
}
