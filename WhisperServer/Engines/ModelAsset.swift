#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif
import AsyncHTTPClient
import NIOCore
import Foundation
import Synchronization
#if os(Linux)
import Glibc
#endif

/// A pinned download shared by the desktop and headless model stores.
final class ModelAsset: Sendable {
    static let whisperTurbo = ModelAsset(
        filename: "ggml-large-v3-turbo-q5_0.bin", bytes: 574_041_195,
        sha: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        source: "ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1",
        replaces: "f3d8dc1fb1ba4700e8f550d84f8c05187d53fea2dfcbdd7988f74b81e401f8ff"
    )

    private static let access = ModelCacheAccess()
    private let checked = Mutex<(version: Version, digest: String)?>(nil)
    let filename: String
    let bytes: Int
    let sha: String
    let source: String
    let url: URL?
    private let replaces: String?

    init(filename: String, bytes: Int, sha: String,
         source: String = "pfrankov/whisper-server/resolve/31d1c4b0e987b1d11f8b748b0f22034b2a3d0e7b",
         replaces: String? = nil, url: URL? = nil) {
        self.filename = filename
        self.bytes = bytes
        self.sha = sha
        self.source = source
        self.replaces = replaces
        self.url = url ?? URL(string: "https://huggingface.co/\(source)/\(filename)")
    }

    struct Failure: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    /// In-process only. Replacing the file, even with one of the same size, invalidates the check.
    private struct Version: Equatable, Sendable {
        let device, inode: UInt64
        let size, modified, changed: Int64
        let modifiedNanos, changedNanos: Int

        static func read(_ url: URL) throws -> Version? {
            var info = stat()
            guard lstat(url.path, &info) == 0 else {
                if errno == ENOENT { return nil }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            guard (info.st_mode & S_IFMT) == S_IFREG else { throw Failure("Expected a regular model file.") }
            #if os(Linux)
            let m = info.st_mtim, c = info.st_ctim
            #else
            let m = info.st_mtimespec, c = info.st_ctimespec
            #endif
            return Version(device: UInt64(truncatingIfNeeded: info.st_dev), inode: UInt64(info.st_ino),
                           size: Int64(info.st_size), modified: Int64(m.tv_sec), changed: Int64(c.tv_sec),
                           modifiedNanos: Int(m.tv_nsec), changedNanos: Int(c.tv_nsec))
        }
    }

    func isVerified(in directory: URL) -> Bool {
        guard let version = try? Version.read(directory.appendingPathComponent(filename)) else { return false }
        return checked.withLock { $0?.version == version && $0?.digest == sha }
    }

    func present(in directory: URL) async -> Bool {
        let file = directory.appendingPathComponent(filename)
        guard let version = try? Version.read(file), version.size == bytes else { return false }
        return (try? isCurrent(file, version: version)) == true
    }

    private func digest(_ url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        var count = 0
        while let chunk = try file.read(upToCount: 1024 * 1024), !chunk.isEmpty {
            try Task.checkCancellation()
            count += chunk.count
            if count > bytes { break }
            hash.update(data: chunk)
        }
        guard count == bytes else { throw Failure("Model checksum failed for \(filename) (\(count) of \(bytes) bytes).") }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func isCurrent(_ file: URL, version: Version) throws -> Bool {
        let value: String
        if let saved = checked.withLock({ $0 }), saved.version == version {
            value = saved.digest
        } else {
            value = try digest(file)
            guard try Version.read(file) == version else { throw Failure("Model changed during verification.") }
            checked.withLock { $0 = (version, value) }
        }
        if value == replaces { return false }
        guard value == sha else { throw Failure("Model checksum failed for \(filename).") }
        return true
    }

    typealias Download = @Sendable (_ remote: URL, _ staging: URL) async throws -> Void

    /// Only an exact match for the superseded release may be overwritten.
    func prepare(in directory: URL, offline: Bool, existingOnly: Bool = false,
                 download: @escaping Download) async throws -> URL {
        let file = directory.appendingPathComponent(filename)
        return try await Self.access.withAccess(to: file) { [self] in
            let original = try Version.read(file)
            if let original, try isCurrent(file, version: original) { return file }
            if existingOnly && original == nil { throw CocoaError(.fileNoSuchFile) }
            guard !offline else {
                if original != nil {
                    throw Failure("Cached \(filename) needs an update. Run once without --offline to update it.")
                }
                throw Failure("Missing model \(filename) in offline mode.")
            }
            guard let url else { throw Failure("Invalid download URL for \(filename).") }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let staging = directory.appendingPathComponent(".\(UUID().uuidString).partial")
            defer { try? FileManager.default.removeItem(at: staging) }
            try await download(url, staging)
            try Task.checkCancellation()
            guard let staged = try Version.read(staging), try digest(staging) == sha,
                  try Version.read(staging) == staged else { throw Failure("Model checksum failed for \(filename).") }
            try Task.checkCancellation()

            guard try Version.read(file) == original else {
                throw Failure("Model changed during download. Try again.")
            }
            if original == nil {
                try FileManager.default.moveItem(at: staging, to: file)
            } else if rename(staging.path, file.path) != 0 {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            guard let installed = try Version.read(file), installed.inode == staged.inode,
                  installed.device == staged.device, installed.size == staged.size else {
                throw Failure("Model changed during installation.")
            }
            checked.withLock { $0 = (installed, sha) }
            return file
        }
    }
}

extension ModelAsset {
    func prepare(in directory: URL, offline: Bool, existingOnly: Bool = false) async throws -> URL {
        try await prepare(in: directory, offline: offline, existingOnly: existingOnly) { [self] url, staging in
            let deadline = NIODeadline.now() + .seconds(600)
            try await receive(to: staging) {
                try await HTTPClient.shared.execute(HTTPClientRequest(url: url.absoluteString), deadline: deadline)
            }
        }
    }

    private struct Interrupted: Error {
        let cause: Error
    }

    // Only a failed network read can restart this GET. File I/O, status and
    // integrity failures must propagate without downloading the weights again.
    private func readNetwork<Value>(_ operation: () async throws -> Value) async throws -> Value {
        do { return try await operation() }
        catch is CancellationError { throw CancellationError() }
        catch { throw Interrupted(cause: error) }
    }

    func receive(to staging: URL, request: () async throws -> HTTPClientResponse) async throws {
        guard FileManager.default.createFile(atPath: staging.path, contents: nil, attributes: [.posixPermissions: 0o600])
        else { throw Failure("Cannot create a temporary model file.") }
        let handle = try FileHandle(forWritingTo: staging)
        defer { try? handle.close() }
        for attempt in 0..<2 {
            try Task.checkCancellation()
            do {
                let response = try await readNetwork(request)
                guard response.status == .ok else {
                    throw Failure("Could not download \(filename) (HTTP \(response.status.code)).")
                }
                var chunks = response.body.makeAsyncIterator()
                var remaining = bytes
                while let chunk = try await readNetwork({ try await chunks.next() }) {
                    try Task.checkCancellation()
                    remaining -= chunk.readableBytes
                    guard remaining >= 0 else { throw Failure("Oversized model file: \(filename).") }
                    try handle.write(contentsOf: Data(chunk.readableBytesView))
                }
                return
            } catch let failure as Interrupted {
                try Task.checkCancellation()
                guard attempt == 0 else { throw failure.cause }
                try handle.truncate(atOffset: 0)
                try handle.seek(toOffset: 0)
                try await Task.sleep(for: .milliseconds(400))
            }
        }
    }
}
