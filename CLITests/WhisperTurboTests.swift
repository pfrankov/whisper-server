import AsyncHTTPClient
import Foundation
import NIOCore
import NIOHTTP2
import Synchronization
import XCTest
@testable import WhisperServerCLI

final class WhisperTurboTests: XCTestCase {
    func testTurboUsesOriginalOpenAIWeights() throws {
        let asset = try XCTUnwrap(FileModel.whisperTurbo.asset)
        XCTAssertEqual(asset.filename, "ggml-large-v3-turbo-q5_0.bin")
        XCTAssertEqual(asset.bytes, 574_041_195)
        XCTAssertEqual(asset.sha, "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2")
        XCTAssertEqual(asset.source, "ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1")
    }
}

extension WhisperTurboTests {
    private var fixture: ModelAsset {
        ModelAsset(filename: "weights.bin", bytes: 3,
                   sha: "11507a0e2f5e69d5dfa40a62a1bd7b6ee57e6bcd85c67c9b8431b36fff21c437",
                   replaces: "cba06b5736faf67e54b07b561eae94395e774c517a7d910a54369e1263ccfbd4")
    }

    private func cache(_ value: String? = nil) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        if let value { try Data(value.utf8).write(to: directory.appendingPathComponent("weights.bin")) }
        return directory
    }

    func testCachedReleaseIsReplacedOnlyAfterDownloadAndThenWorksOffline() async throws {
        let asset = fixture
        let dir = try cache("old")
        let file = dir.appendingPathComponent(asset.filename)
        let ready = await asset.present(in: dir)
        XCTAssertFalse(ready)
        let url = try await asset.prepare(in: dir, offline: false) { _, staging in
            XCTAssertEqual(try Data(contentsOf: file), Data("old".utf8))
            try Data("new".utf8).write(to: staging)
        }
        XCTAssertEqual(url, file)
        XCTAssertEqual(try Data(contentsOf: url), Data("new".utf8))
        let current = await asset.present(in: dir)
        XCTAssertTrue(current)
        let offline = try await fixture.prepare(in: dir, offline: true) { _, _ in XCTFail("Unexpected network access") }
        XCTAssertEqual(offline, url)
    }
}

extension WhisperTurboTests {
    func testOfflineOrUnknownWeightsNeverStartADownload() async throws {
        let asset = fixture
        for (text, offline, error) in [("old", true, "--offline"), ("bad", false, "checksum failed"),
                                        ("truncated", false, "checksum failed")] {
            let dir = try cache(text)
            do {
                _ = try await asset.prepare(in: dir, offline: offline) { _, _ in XCTFail("Unexpected download") }
                XCTFail("Unusable weights should not reach inference")
            } catch let failure {
                XCTAssertTrue(failure.localizedDescription.contains(error), failure.localizedDescription)
            }
            XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(asset.filename)), Data(text.utf8))
        }
    }

    func testInterruptedOrCorruptUpdateLeavesOriginalForRetry() async throws {
        let dir = try cache("old")
        let asset = fixture
        for data in ["n", "bad", "new!"] {
            do {
                _ = try await asset.prepare(in: dir, offline: false) { _, staging in
                    try Data(data.utf8).write(to: staging)
                    if data == "n" { throw URLError(.networkConnectionLost) }
                }
                XCTFail("Expected a failed download")
            } catch {
                XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path), [asset.filename])
                XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(asset.filename)), Data("old".utf8))
            }
        }
        let result = try await asset.prepare(in: dir, offline: false) { _, staging in
            try Data("new".utf8).write(to: staging)
        }
        XCTAssertEqual(try Data(contentsOf: result), Data("new".utf8))
    }

    func testConcurrentMigrationSharesTheVerifiedFileAndDetectsLaterChanges() async throws {
        let dir = try cache("old")
        let asset = fixture
        let downloads = dir.appendingPathComponent("download")
        let fetch: ModelAsset.Download = { _, staging in
            try Data().write(to: downloads, options: .withoutOverwriting)
            try await Task.sleep(for: .milliseconds(20))
            try Data("new".utf8).write(to: staging)
        }
        async let first = asset.prepare(in: dir, offline: false, existingOnly: true, download: fetch)
        async let second = asset.prepare(in: dir, offline: false, download: fetch)
        let (a, b) = try await (first, second)
        XCTAssertEqual(a, b)
        XCTAssertTrue(asset.isVerified(in: dir))
        try Data("bad".utf8).write(to: b, options: .atomic)
        XCTAssertFalse(asset.isVerified(in: dir))
        let present = await asset.present(in: dir)
        XCTAssertFalse(present)
    }

    func testDeletionDuringUpdateDoesNotRestoreTheModel() async throws {
        let dir = try cache("old")
        let asset = fixture
        do {
            _ = try await asset.prepare(in: dir, offline: false) { _, staging in
                try Data("new".utf8).write(to: staging)
                try FileManager.default.removeItem(at: dir.appendingPathComponent(asset.filename))
            }
            XCTFail("The model was removed")
        } catch {
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path), [])
        }
    }
}

extension WhisperTurboTests {
    func testCancelledDownloadCannotPublishOrLeavePartialWeights() async throws {
        let asset = fixture
        let dir = try cache("old")
        let task = Task {
            try await asset.prepare(in: dir, offline: false) { _, staging in
                try Data("new".utf8).write(to: staging)
                withUnsafeCurrentTask { $0?.cancel() }
            }
        }
        do {
            _ = try await task.value
            XCTFail("The cancelled request published its staging file")
        } catch is CancellationError {}
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path), [asset.filename])
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(asset.filename)), Data("old".utf8))
    }
}

extension WhisperTurboTests {
    func testClosedHTTP2StreamDiscardsPartialWeightsAndRetriesOnce() async throws {
        let dir = try cache("old")
        let asset = fixture
        let file = try await asset.prepare(in: dir, offline: false) { _, staging in
            var calls = 0
            try await asset.receive(to: staging) {
                calls += 1
                if calls == 1 {
                    let body = AsyncThrowingStream<ByteBuffer, Error> { producer in
                        producer.yield(ByteBuffer(string: "n"))
                        producer.finish(throwing: NIOHTTP2Errors.streamClosed(streamID: 1, errorCode: .internalError))
                    }
                    return HTTPClientResponse(body: .stream(body))
                }
                return HTTPClientResponse(body: .bytes(ByteBuffer(string: "new")))
            }
            XCTAssertEqual(calls, 2)
        }
        XCTAssertEqual(try Data(contentsOf: file), Data("new".utf8))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path), [asset.filename])
    }

    func testTransferAttemptsAreBoundedAndDoNotRetryRejectedOrCorruptResponses() async throws {
        let asset = fixture
        for kind in ["interrupted", "cancelled", "http", "oversize", "checksum"] {
            let dir = try cache("old")
            let attempts = Mutex(0)
            do {
                _ = try await asset.prepare(in: dir, offline: false) { _, staging in
                    try await asset.receive(to: staging) {
                        attempts.withLock { $0 += 1 }
                        switch kind {
                        case "interrupted": throw URLError(.networkConnectionLost)
                        case "cancelled": throw CancellationError()
                        case "http": return HTTPClientResponse(status: .forbidden)
                        case "oversize": return HTTPClientResponse(body: .bytes(ByteBuffer(string: "new!")))
                        default: return HTTPClientResponse(body: .bytes(ByteBuffer(string: "bad")))
                        }
                    }
                }
                XCTFail("The invalid response was accepted")
            } catch {
                XCTAssertEqual(attempts.withLock { $0 }, kind == "interrupted" ? 2 : 1, kind)
                XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(asset.filename)), Data("old".utf8))
                XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path), [asset.filename])
            }
        }
    }
}
