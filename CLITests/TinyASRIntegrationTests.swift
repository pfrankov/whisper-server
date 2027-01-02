import Foundation
import XCTest
@testable import WhisperServerCLI

final class TinyASRIntegrationTests: XCTestCase {
    func testFileBackendSelectionIsExplicitAndScopedToTinyASR() throws {
        func parse(_ arguments: [String]) throws -> Command {
            try Command(arguments: arguments, executable: URL(fileURLWithPath: "/bin/whisper-server"))
        }
        XCTAssertEqual(try parse(["serve"]).tinyASRBackend, .auto)
        for name in ["cpu", "metal", "vulkan", "cuda"] {
            let flags = ["--tinyasr-backend", name]
            XCTAssertEqual(try parse(["serve"] + flags).tinyASRBackend.rawValue, name)
            XCTAssertEqual(try parse(["transcribe", "a.wav"] + flags).tinyASRBackend.rawValue, name)
            XCTAssertThrowsError(try parse(["serve"] + flags + flags))
        }
        XCTAssertThrowsError(try parse(["serve", "--tinyasr-backend", "unknown"]))
        XCTAssertThrowsError(try parse(["transcribe", "a.wav", "--model", "tiny-q5_1", "--tinyasr-backend", "cuda"]))
        XCTAssertEqual(TinyASRDecoder.FileBackend.auto.forFile(accelerated: false), .cpu)
        XCTAssertEqual(TinyASRDecoder.FileBackend.cuda.forFile(accelerated: false), .cuda)
    }

    func testTinyASRUsesCatalogLanguagesAndPerRecordingVocabulary() throws {
        let command = try Command(arguments: [
            "transcribe", "sample.wav", "--model", "tinyasr", "--language", "de-DE",
            "--prompt", "SwiftUI\nMetal", "--offline"
        ], executable: URL(fileURLWithPath: "/bin/whisper-server"))
        XCTAssertEqual(command.prompt, "SwiftUI\nMetal")
        XCTAssertTrue(command.offline)
        XCTAssertEqual(TinyASRDecoder.Language.parse("de-DE")?.rawValue, "de")
        XCTAssertEqual(TinyASRDecoder.Language.parse("zh-Hant")?.rawValue, "zh-Hant")
        XCTAssertEqual(TinyASRDecoder.Language.parse("ja")?.rawValue, "ja")
        XCTAssertNil(TinyASRDecoder.Language.parse("zz"))
        XCTAssertNil(TinyASRDecoder.Language.parse("../../test"))
    }

    func testDiarizedJSONSelectsSpeakerRecognitionForTinyASR() throws {
        let cli = try Command(arguments: [
            "transcribe", "meeting.wav", "--model", "tinyasr", "--language", "ru", "--format", "diarized_json"
        ], executable: URL(fileURLWithPath: "/bin/whisper-server"))
        XCTAssertTrue(cli.diarize)
        let shortcut = try Command(arguments: ["transcribe", "meeting.wav", "--diarize"],
                                   executable: URL(fileURLWithPath: "/bin/whisper-server"))
        XCTAssertEqual(shortcut.format, .diarizedJson)
        XCTAssertTrue(shortcut.diarize)
        XCTAssertTrue(FileModel.tinyASR.capabilities.streamDiarizationFormats.contains("diarized_json"))
        XCTAssertThrowsError(try FileModel.tinyASR.capabilities.validate(
            format: .srt, stream: false, diarize: true, prompt: nil
        ))
    }
}

extension TinyASRIntegrationTests {
    func testSpeakerAlignmentKeepsPunctuationAndUnspacedScripts() throws {
        typealias Piece = TinyASRDecoder.Piece
        let pieces = [
            Piece(text: "甲。乙", start: 0, end: 2,
                  words: [.init(from: 0, to: 3, start: 0, end: 1), .init(from: 6, to: 9, start: 1, end: 2)]),
            Piece(text: "丙", start: 2, end: 3, joinsPrevious: true)
        ]
        let result = TinyASRSpeakers.align(pieces, turns: [
            .init(speaker: 3, reference: 0, start: 0, end: 1),
            .init(speaker: 2, reference: nil, start: 1, end: 3)
        ], duration: 3, names: ["A"])
        XCTAssertEqual(result.text, "甲。乙丙")
        XCTAssertEqual(result.segments.map(\.text).joined(), result.text)
        XCTAssertEqual(result.segments.map(\.speaker), ["A", "B", "B"])
        XCTAssertEqual(result.segments.map(\.start), [0, 1, 2])
        XCTAssertEqual(pieces[0].deltas.joined(), "甲。乙")
    }

    func testVoiceReferenceInputsArePairedLocalAndBounded() throws {
        let encoded = "data:audio/wav;base64,AQID"
        let valid = try VoiceReference.parse(names: ["A"], urls: [encoded], diarize: true)
        XCTAssertEqual(valid.first?.data, Data([1, 2, 3]))
        XCTAssertThrowsError(try VoiceReference.parse(names: ["A"], urls: ["https://example.org/a.wav"], diarize: true))
        XCTAssertThrowsError(try VoiceReference.parse(names: ["A"], urls: [], diarize: true))
        XCTAssertThrowsError(try VoiceReference.parse(names: ["A"], urls: [encoded], diarize: false))
        XCTAssertThrowsError(try VoiceReference.parse(names: ["A", "A"], urls: [encoded, encoded], diarize: true))
        XCTAssertThrowsError(try VoiceReference.parse(names: ["A", "B", "C", "D", "E"],
                                                      urls: Array(repeating: encoded, count: 5), diarize: true))
    }

    func testDedicatedEnglishRoutingKeepsSharedRussianAndUkrainian() {
        let english = TinyASRDecoder.Language.parse("en")
        XCTAssertEqual(english?.pack?.name, "en.tzf")
        XCTAssertEqual(TinyASRDecoder.Language.parse("en-US"), english)
        XCTAssertEqual(TinyASRDecoder.Language.parse("ru")?.pack?.name, "en-ru-uk.tzf")
        XCTAssertEqual(TinyASRDecoder.Language.parse("uk")?.pack?.name, "en-ru-uk.tzf")
        XCTAssertNil(TinyASRDecoder.Language.auto.pack)
        XCTAssertEqual(TinyASRResources.catalog.models.count, 38)
        XCTAssertEqual(TinyASRResources.languages.count, 94)
        XCTAssertEqual(TinyASRResources.offlineEnglish?.bytes, 39_890_767)
    }

    func testCorruptBundledEnglishDoesNotBecomeAvailableOffline() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let resource = TinyASRResources(directory: folder, offline: true, bundledDirectory: folder)
        let pack = try XCTUnwrap(TinyASRDecoder.Language.en.pack)
        let path = folder.appendingPathComponent(pack.name)
        XCTAssertTrue(FileManager.default.createFile(atPath: path.path, contents: nil))
        let handle = try FileHandle(forWritingTo: path)
        try handle.truncate(atOffset: UInt64(pack.size))
        try handle.close()
        let verified = await resource.verified(.en)
        XCTAssertFalse(verified)
        do {
            _ = try await resource.unpack(pack)
            XCTFail("Corrupt bundled English must not load offline")
        } catch { }
    }

    func testVerifiedAvailabilityRejectsSameLengthCorruption() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let resource = TinyASRResources(directory: folder, offline: true)
        let file = try XCTUnwrap(TinyASRResources.archives["fr-de.tzf"])
        let location = folder.appendingPathComponent(file.filename)
        XCTAssertTrue(FileManager.default.createFile(atPath: location.path, contents: nil))
        let handle = try FileHandle(forWritingTo: location)
        try handle.truncate(atOffset: UInt64(file.bytes))
        try handle.close()
        let local = await resource.verified(try XCTUnwrap(TinyASRDecoder.Language.parse("de")))
        XCTAssertFalse(local)
    }
}

extension TinyASRIntegrationTests {
    func testVocabularyLimitsApplyBeforeLoadingTheModel() throws {
        let valid = Array(repeating: "term", count: 512).joined(separator: "\n")
        XCTAssertNoThrow(try FileModel.tinyASR.validate(language: nil, prompt: valid))
        XCTAssertThrowsError(try FileModel.tinyASR.validate(language: nil, prompt: valid + "\nextra"))
        XCTAssertNoThrow(try FileModel.tinyASR.validate(language: "ru", prompt: String(repeating: "я", count: 128)))
        XCTAssertThrowsError(try FileModel.tinyASR.validate(language: "ru", prompt: String(repeating: "я", count: 129)))
        XCTAssertNoThrow(try FileModel.whisperTiny.validate(language: nil, prompt: String(repeating: "a", count: 129)))
    }
}
