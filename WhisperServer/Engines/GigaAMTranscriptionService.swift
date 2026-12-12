import Foundation
#if os(Linux)
import Glibc
#else
import Darwin
#endif

/// Local ONNX RNN-T through an opt-in worker. The app keeps its normal sandbox.
enum GigaAMTranscriptionService {
    static let modelID = "gigaam-v4-rnnt"
    static let displayName = "GigaAM v4 RNN-T"
    static let maximumUploadBytes = 32 * 1024 * 1024

    static func supportsLanguage(_ language: String?) -> Bool {
        guard let language else { return true }
        return ["auto", "ru", "ru-ru", "en", "en-us", "en-gb"].contains(language)
    }

    struct Installation: Decodable, Equatable {
        let port: UInt16
        let token: String
        let livePort: UInt16?

        private enum CodingKeys: String, CodingKey {
            case port, token
            case livePort = "live_port"
        }

        static func find() -> Self? {
            guard let root = GigaAMTranscriptionService.workerDirectory else { return nil }
            let descriptor = root.appendingPathComponent("worker.json")
            guard workerHoldsLock(at: root.appendingPathComponent("worker.lock")),
                  let data = try? Data(contentsOf: descriptor), data.count <= 1024,
                  let worker = try? JSONDecoder().decode(Self.self, from: data),
                  worker.port >= 1024, worker.token.utf8.count == 64,
                  worker.livePort.map({ $0 >= 1024 && $0 != worker.port }) ?? true,
                  worker.token.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
            else { return nil }
            return worker
        }

        private static func workerHoldsLock(at url: URL) -> Bool {
            let fd = open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            guard fd >= 0 else { return false }
            defer { close(fd) }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return false }
            // Worker takes an exclusive lock before publishing its descriptor.
            guard flock(fd, LOCK_SH | LOCK_NB) != 0 else { return false }
            return errno == EWOULDBLOCK
        }
    }

    enum Failure: Error {
        case invalidAudio
        case workerUnavailable
        case invalidWorkerOutput
    }
}
