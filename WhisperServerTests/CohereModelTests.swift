import FluidAudio
import Foundation
import XCTest
@testable import WhisperServer

final class CohereModelTests: XCTestCase {
    func testCohereModelsAreOptInAndOnlyNanoSupportsLiveAudio() throws {
        let nano = try XCTUnwrap(FluidTranscriptionService.modelDescriptor(for: " COHERE-TRANSCRIBE-2.0-NANO "))
        let full = try XCTUnwrap(FluidTranscriptionService.modelDescriptor(for: "cohere-transcribe-2.0"))
        XCTAssertEqual(nano.cohereModel, .transcribe2Nano)
        XCTAssertEqual(full.cohereModel, .transcribe2)
        XCTAssertTrue(nano.supportsLiveStreaming)
        XCTAssertFalse(full.supportsLiveStreaming)
        XCTAssertNil(nano.parakeetVersion)
        XCTAssertNil(full.parakeetVersion)
        XCTAssertEqual(FluidTranscriptionService.modelDescriptor(for: "default")?.parakeetVersion, .v3)
    }

    func testCohereLanguageValidationDoesNotSilentlyFallback() throws {
        XCTAssertNil(try CohereTranscriptionService.language(for: nil))
        XCTAssertNil(try CohereTranscriptionService.language(for: " AUTO "))
        XCTAssertEqual(try CohereTranscriptionService.language(for: " EN-us "), .english)
        XCTAssertEqual(try CohereTranscriptionService.language(for: "zh-Hant"), .chinese)
        XCTAssertThrowsError(try CohereTranscriptionService.language(for: "ru-RU"))
        XCTAssertThrowsError(try CohereTranscriptionService.language(for: "-en"))
    }

    func testOptionalCohereDiarizationFallsBackButPropagatesCancellation() async throws {
        enum DiarizerError: Error { case unavailable }
        let fallback = try await CohereTranscriptionService.optionalDiarization {
            throw DiarizerError.unavailable
        }
        XCTAssertTrue(fallback.isEmpty)

        do {
            _ = try await CohereTranscriptionService.optionalDiarization {
                throw CancellationError()
            }
            XCTFail("Diarization swallowed cancellation")
        } catch is CancellationError {
            // Expected: cancellation must not be reported as a successful response.
        }
    }

    func testCohereCheckpointsUseDistinctCacheDirectories() {
        let base = URL(fileURLWithPath: "/tmp/test-cohere", isDirectory: true)
        let nano = CohereTranscriptionService.cacheDirectory(for: .transcribe2Nano, baseDirectory: base)
        let full = CohereTranscriptionService.cacheDirectory(for: .transcribe2, baseDirectory: base)
        XCTAssertTrue(nano.path.hasPrefix(base.path + "/"))
        XCTAssertTrue(full.path.hasPrefix(base.path + "/"))
        XCTAssertNotEqual(nano, full)
    }

    func testCohereLiveCacheRequiresNonemptyVADBinaries() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: base) }
        let model = CohereAsrConfig.Model.transcribe2Nano
        let cache = CohereTranscriptionService.cacheDirectory(for: model, baseDirectory: base)
        func writeMarker(_ url: URL, bytes: Data = Data([1])) throws {
            let file = url.pathExtension == "mlmodelc" ? url.appendingPathComponent("coremldata.bin") : url
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try bytes.write(to: file)
        }

        for asset in ModelNames.CohereTranscribe.requiredModels {
            try writeMarker(cache.appendingPathComponent(asset))
        }
        XCTAssertTrue(CohereTranscriptionService.isCached(model, baseDirectory: base))
        XCTAssertFalse(CohereLiveSession.isCached(baseDirectory: base))

        let vad = CohereLiveSession.vadModelURL(baseDirectory: base)
        try writeMarker(vad, bytes: Data())
        XCTAssertFalse(CohereLiveSession.isCached(baseDirectory: base))
        try writeMarker(vad)
        XCTAssertTrue(CohereLiveSession.isCached(baseDirectory: base))
    }

    func testCohereUtteranceKeepsOnlyTheCurrentWindowAndCommitsOnPause() throws {
        let frame = Array(repeating: Float(0.5), count: VadManager.chunkSize)
        let silence = frame.map { _ in Float(0) }
        var window = CohereLiveSession.Utterance()
        XCTAssertNil(window.push(silence, speech: false))
        for _ in 1..<7 { XCTAssertNil(window.push(frame, speech: true)) }
        let preview = try XCTUnwrap(window.push(frame, speech: true))
        XCTAssertFalse(preview.commit)
        XCTAssertEqual(preview.samples.count, CohereLiveSession.Utterance.firstPartial)
        XCTAssertEqual(preview.samples.first, 0)
        let commit = try XCTUnwrap(window.push(silence, speech: false))
        XCTAssertTrue(commit.commit)
        XCTAssertTrue(commit.reusesPreview)
        XCTAssertEqual(commit.samples, preview.samples)
        XCTAssertNil(window.finish())
        XCTAssertNil(window.push(frame, speech: true))
        XCTAssertEqual(try XCTUnwrap(window.finish()).samples, silence + frame)
    }

    func testCohereUtteranceForcesProgressInContinuousSpeechAndFlushesShortTail() throws {
        let count = VadManager.chunkSize
        let frame = Array(repeating: Float(0.5), count: count)
        var window = CohereLiveSession.Utterance()
        var commits: [Int] = []
        var previews: [Int] = []
        for _ in 0..<48 {
            if let work = window.push(frame, speech: true) {
                XCTAssertFalse(work.reusesPreview)
                if work.commit { commits.append(work.samples.count) }
                else { previews.append(work.samples.count) }
            }
        }
        XCTAssertEqual(previews, [CohereLiveSession.Utterance.firstPartial])
        XCTAssertEqual(commits, [CohereLiveSession.Utterance.maximum])
        let tail = try XCTUnwrap(window.push([0.3, 0.4], speech: true, finalFrame: true))
        XCTAssertTrue(tail.commit)
        XCTAssertEqual(tail.samples, [0.3, 0.4])
        XCTAssertNil(window.finish())
    }
}
