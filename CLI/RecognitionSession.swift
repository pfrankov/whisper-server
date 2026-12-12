import Foundation

/// A private process owns one recognizer. Files reuse it across independent windows.
actor RecognitionSession: LiveASRSession {
    nonisolated let model: FileModel
    nonisolated let backend: ComputeBackend
    nonisolated var running: Bool { worker.isRunning }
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

    private init(worker: Process, socket: WorkerSocket, model: FileModel, backend: ComputeBackend) {
        self.model = model
        self.backend = backend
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
        for key in ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "LD_LIBRARY_PATH"] {
            child.environment?[key] = ProcessInfo.processInfo.environment[key]
        }
        let socket = try await WorkerSocket.launch(child)
        do {
            let name = try await receive(from: socket)
            guard let backend = ComputeBackend(rawValue: name) else {
                throw Command.Invalid("Unknown worker backend. Run scripts/setup_runtime.py again.")
            }
            return RecognitionSession(worker: child, socket: socket, model: model, backend: backend)
        } catch {
            socket.cancel()
            if child.isRunning { child.terminate() }
            throw error
        }
    }

    deinit {
        socket.cancel()
        if worker.isRunning { worker.terminate() }
    }

    private static func receive(from socket: WorkerSocket) async throws -> String {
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
        return try await Self.receive(from: socket)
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
