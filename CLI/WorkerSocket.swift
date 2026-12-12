import Foundation
#if os(Linux)
import Glibc
#else
import Darwin
#endif

typealias GigaAMConnection = WorkerSocket

/// Async I/O for the authenticated loopback worker and private child sockets.
final class WorkerSocket: Sendable {
    private let fd: Int32
    private enum Failure: Error { case workerUnavailable, invalidAudio, invalidWorkerOutput }

    #if os(Linux)
    private static let socketType = Int32(SOCK_STREAM.rawValue)
    #else
    private static let socketType = SOCK_STREAM
    #endif

    private static func configure(_ fd: Int32, seconds: Int) throws {
        var timeout = timeval(tv_sec: seconds, tv_usec: 0)
        for key in [SO_RCVTIMEO, SO_SNDTIMEO] {
            guard setsockopt(fd, SOL_SOCKET, key, &timeout, socklen_t(MemoryLayout<timeval>.size)) == 0
            else { throw Failure.workerUnavailable }
        }
        #if !os(Linux)
        var yes: Int32 = 1
        guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, 4) == 0 else { throw Failure.workerUnavailable }
        #endif
    }

    private init(fd: Int32) { self.fd = fd }

    static func launch(_ child: Process) async throws -> WorkerSocket {
        try await perform {
            var pair: [Int32] = [-1, -1]
            guard socketpair(AF_UNIX, socketType, 0, &pair) == 0 else { throw Failure.workerUnavailable }
            let parent = WorkerSocket(fd: pair[0])
            let stream = FileHandle(fileDescriptor: pair[1], closeOnDealloc: true)
            defer { try? stream.close() }
            guard fcntl(pair[0], F_SETFD, FD_CLOEXEC) == 0 else { throw Failure.workerUnavailable }
            try configure(pair[0], seconds: 60)
            child.standardInput = stream
            child.standardOutput = stream
            try child.run()
            return parent
        }
    }

    init(port: UInt16) async throws {
        fd = try await Self.perform {
            let fd = socket(AF_INET, Self.socketType, 0)
            guard fd >= 0 else { throw Failure.workerUnavailable }
            do {
                try Self.configure(fd, seconds: 15)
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
