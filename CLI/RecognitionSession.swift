import Foundation

/// A private process owns one recognizer. Files reuse it across independent windows.
actor RecognitionSession: LiveASRSession {
    private let worker: Process
    private let socket: WorkerSocket
    private var finished = false
    private var snapshot = ""

    static func installed(_ model: FileModel) -> Bool {
        guard model.usesWorker, let root = RecognitionRuntime.root else { return false }
        let files = model.isCohere || model == .unified
            ? ["model.safetensors", "config.json", "processor_config.json", "tokenizer.json"]
            : ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]
        return RecognitionRuntime.has(["recognition_worker.py"] + files.map { model.rawValue + "/" + $0 }, in: root)
    }

    private init(worker: Process, socket: WorkerSocket) {
        self.worker = worker
        self.socket = socket
    }

    static func make(model: FileModel, language: String?, live: Bool) async throws -> RecognitionSession {
        guard installed(model), let root = RecognitionRuntime.root else {
            throw Command.Invalid("Install the requested model with scripts/setup_runtime.py and set WHISPER_RUNTIME_DIR.")
        }
        let child = Process()
        child.executableURL = root.appendingPathComponent("venv/bin/python")
        let code = language?.prefix(while: { $0 != "-" && $0 != "_" }).lowercased()
        child.arguments = ["-I", root.appendingPathComponent("recognition_worker.py").path,
                           model.rawValue, code ?? "auto", live ? "live" : "file"]
        child.environment = ["PATH": "/usr/bin:/bin", "PYTHONUTF8": "1"]
        let socket = try await WorkerSocket.launch(child)
        let session = RecognitionSession(worker: child, socket: socket)
        guard try await session.receive().isEmpty else { throw Command.Invalid("Recognition worker startup failed.") }
        return session
    }

    deinit {
        socket.cancel()
        if worker.isRunning { worker.terminate() }
    }

    private func receive() async throws -> String {
        let header = try await socket.receive(4)
        let size = Int(header.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self).littleEndian })
        if size == 0 { return "" }
        guard size <= 1_048_576, let text = String(data: try await socket.receive(size), encoding: .utf8) else {
            throw Command.Invalid("Invalid worker transcript.")
        }
        return text
    }

    private func exchange(_ samples: ArraySlice<Float>) async throws -> String {
        try Task.checkCancellation()
        guard !finished, samples.count <= 480_000 else { throw Command.Invalid("Invalid recognition frame.") }
        var length = UInt32(samples.count * MemoryLayout<Float>.size).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        samples.withUnsafeBytes { data.append(contentsOf: $0) }
        try await socket.send(data)
        return try await receive()
    }

    func recognize(_ samples: ArraySlice<Float>) async throws -> String {
        try await exchange(samples)
    }

    func push(_ samples: [Float]) async throws -> LiveASRUpdate {
        guard !samples.isEmpty else { throw Command.Invalid("Empty recognition frame.") }
        snapshot = try await exchange(samples[...])
        return .snapshot(snapshot)
    }

    func finish() async throws -> LiveASRUpdate {
        if !finished {
            snapshot = try await exchange([])
            finished = true
        }
        return .snapshot(snapshot)
    }

    func close() async {
        finished = true
        socket.cancel()
        if worker.isRunning { worker.terminate() }
    }
}
