import Foundation
#if os(Linux)
import Glibc
#else
import Darwin
#endif

/// File and live requests use the same authenticated loopback stream.
final class GigaAMConnection: Sendable {
    private let fd: Int32
    private typealias Failure = GigaAMTranscriptionService.Failure

    init(port: UInt16) async throws {
        fd = try await Self.perform {
            #if os(Linux)
            let socketType = Int32(SOCK_STREAM.rawValue)
            #else
            let socketType = SOCK_STREAM
            #endif
            let fd = socket(AF_INET, socketType, 0)
            guard fd >= 0 else { throw Failure.workerUnavailable }
            do {
                var timeout = timeval(tv_sec: 15, tv_usec: 0)
                for key in [SO_RCVTIMEO, SO_SNDTIMEO] {
                    guard setsockopt(fd, SOL_SOCKET, key, &timeout, socklen_t(MemoryLayout<timeval>.size)) == 0
                    else { throw Failure.workerUnavailable }
                }
                #if !os(Linux)
                var yes: Int32 = 1
                guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, 4) == 0 else { throw Failure.workerUnavailable }
                #endif
                var address = sockaddr_in()
                address.sin_family = sa_family_t(AF_INET)
                address.sin_port = port.bigEndian
                address.sin_addr.s_addr = inet_addr("127.0.0.1")
                let status = withUnsafePointer(to: &address) {
                    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                        connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                    }
                }
                guard status == 0 else { throw Failure.workerUnavailable }
                return fd
            } catch {
                close(fd)
                throw error
            }
        }
    }

    deinit { close(fd) }
    func cancel() { _ = shutdown(fd, Int32(SHUT_RDWR)) }

    private static func perform<T: Sendable>(_ operation: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result(catching: operation))
            }
        }
    }

    func send(_ bytes: Data) async throws {
        try await withTaskCancellationHandler {
            try await Self.perform { [self] in
                try bytes.withUnsafeBytes { buffer in
                    guard let base = buffer.baseAddress else { throw Failure.invalidAudio }
                    var offset = 0
                    while offset < buffer.count {
                        #if os(Linux)
                        let n = Glibc.send(fd, base + offset, buffer.count - offset, Int32(MSG_NOSIGNAL))
                        #else
                        let n = Darwin.send(fd, base + offset, buffer.count - offset, 0)
                        #endif
                        guard n > 0 else { throw Failure.workerUnavailable }
                        offset += n
                    }
                }
            }
        } onCancel: { self.cancel() }
    }

    func receive(_ count: Int) async throws -> Data {
        try await withTaskCancellationHandler {
            try await Self.perform { [self] in
                var data = Data(count: count)
                let n = data.withUnsafeMutableBytes { recv(fd, $0.baseAddress, count, Int32(MSG_WAITALL)) }
                guard n == count else { throw Failure.invalidWorkerOutput }
                return data
            }
        } onCancel: { self.cancel() }
    }
}
