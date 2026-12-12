import Foundation

extension GigaAMTranscriptionService {
    static var workerDirectory: URL? {
        guard let path = ProcessInfo.processInfo.environment["GIGAAM_ROOT"], !path.isEmpty else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    static var available: Bool { Installation.find()?.livePort != nil }

    static func session() async throws -> GigaAMLiveSession {
        guard let installation = Installation.find() else {
            throw Command.Invalid("Start the GigaAM worker and set GIGAAM_ROOT.")
        }
        return try await GigaAMLiveSession.make(installation: installation)
    }

    static func recognize(_ samples: [Float], emit: (String) async throws -> Void) async throws -> String {
        guard samples.count <= 600 * 16_000 else { throw Command.Invalid("GigaAM supports up to 10 minutes.") }
        let session = try await session()
        do {
            var text = ""
            func consume(_ update: LiveASRUpdate) async throws {
                guard case .snapshot(let current) = update, current.hasPrefix(text) else {
                    throw Failure.invalidWorkerOutput
                }
                if current != text {
                    try await emit(String(current.dropFirst(text.count)))
                    text = current
                }
            }
            for start in stride(from: 0, to: samples.count, by: 5120) {
                try Task.checkCancellation()
                let packet = Array(samples[start..<min(start + 5120, samples.count)])
                try await consume(session.push(packet))
            }
            try await consume(session.finish())
            await session.close()
            return text
        } catch {
            await session.close()
            throw error
        }
    }
}
