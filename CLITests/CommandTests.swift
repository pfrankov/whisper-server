import Foundation
import XCTest
@testable import WhisperServerCLI

final class CommandTests: XCTestCase {
    private let executable = URL(fileURLWithPath: "/opt/whisper/whisper-server")

    func testDefaultsKeepServerLocalAndFindAdjacentModels() throws {
        let command = try Command(arguments: ["serve"], executable: executable)
        guard case .serve("127.0.0.1", 12017) = command.action else { return XCTFail("Wrong default bind address") }
        XCTAssertEqual(command.models.path, "/opt/whisper/TinyASRModels")
    }

    func testSeparateServerAndLocalFileOptions() throws {
        let server = try Command(arguments: ["serve", "--port", "12500", "--host", "0.0.0.0"], executable: executable)
        guard case .serve("0.0.0.0", 12500) = server.action else { return XCTFail("Wrong bind address") }
        let local = try Command(
            arguments: ["transcribe", "--models", "/models", "/test.wav", "--language", "ru"], executable: executable
        )
        guard case .transcribe(let file, "ru") = local.action else { return XCTFail("Wrong file command") }
        XCTAssertEqual(local.models.path, "/models")
        XCTAssertEqual(file.path, "/test.wav")
    }

    func testInvalidArgumentsFailBeforeStartingAServer() {
        for args in [
            ["other"], ["serve", "--diarize"], ["transcribe", "test.wav", "--diarize", "--format", "text"],
            ["serve", "--port", "0"], ["serve", "--port", "65536"], ["serve", "--host"],
            ["serve", "--models", "--port"], ["serve", "--port", "9901", "--port", "9902"],
            ["serve", "--language", "ru"], ["transcribe"], ["transcribe", "test.wav", "--language", "zz"],
            ["transcribe", "test.wav", "--host", "localhost"]
        ] {
            XCTAssertThrowsError(try Command(arguments: args, executable: executable), "\(args)")
        }
    }
}

extension CommandTests {
    func testWhisperSelectionAndOptions() throws {
        let options = try Command(
            arguments: ["transcribe", "voice.m4a", "--model", "tiny-q5_1", "--language", "es",
                        "--prompt", "Hola", "--format", "srt", "--offline"],
            executable: executable
        )
        XCTAssertEqual(options.model, .whisperTiny)
        XCTAssertEqual(options.format, .srt)
        XCTAssertEqual(options.prompt, "Hola")
        XCTAssertTrue(options.offline)
        XCTAssertThrowsError(try Command(arguments: ["serve", "--model", "unknown"], executable: executable))
        XCTAssertThrowsError(try Command(arguments: ["transcribe", "a.mp3", "--model", "nemotron", "--prompt", "x"], executable: executable))
    }

    func testNemotronCapabilitiesAndLanguageHints() throws {
        XCTAssertEqual(FileModel(id: "nemotron"), .nemotronEN)
        XCTAssertEqual(FileModel(id: "nemotron-multilingual"), .nemotronMulti)
        XCTAssertTrue(FileModel.nemotronMulti.capabilities.liveAudio)
        XCTAssertThrowsError(try FileModel.nemotronEN.validate(language: "ru"))
        XCTAssertNoThrow(try FileModel.nemotronMulti.validate(language: "ru-RU"))
        XCTAssertThrowsError(try FileModel.nemotronMulti.validate(language: "--check"))
        XCTAssertThrowsError(try FileModel.nemotronMulti.validate(language: "en", prompt: "hello"))
    }

    func testWindowModelContracts() throws {
        XCTAssertEqual(FileModel(id: "nemotron-unified"), .unified)
        XCTAssertNoThrow(try FileModel.unified.validate(language: "ru-RU"))
        XCTAssertThrowsError(try FileModel.unified.validate(language: "ja"))
        XCTAssertTrue(FileModel.unified.capabilities.liveAudio)
        XCTAssertEqual(FileModel.unified.capabilities.streamOutput, .incremental)
        let withSpeakers = ASRAPICapabilities.speechModel(
            cohere: true, incremental: false, live: true, speakers: true, policy: .selectable, languages: nil
        )
        XCTAssertNoThrow(try withSpeakers.validate(format: .diarizedJson, stream: true, diarize: true, prompt: nil))
        XCTAssertTrue(FileModel.cohereNano.capabilities.liveAudio)
        XCTAssertFalse(FileModel.cohere.capabilities.liveAudio)
        for choice in [FileModel.cohere, .cohereNano] {
            XCTAssertNoThrow(try choice.validate(language: "ja"))
            XCTAssertThrowsError(try choice.validate(language: "ru"))
            let formats = SpeakerRecognition.directory == nil ? ["text", "json"] : ["text", "json", "diarized_json"]
            XCTAssertEqual(Set(choice.capabilities.fileFormats), Set(formats))
            XCTAssertThrowsError(try choice.capabilities.validate(format: .srt, stream: false, diarize: false, prompt: nil))
        }
    }

    func testParakeetLanguages() throws {
        for language in ["en", "en-us", "auto"] {
            XCTAssertNoThrow(try FileModel.parakeetV2.validate(language: language))
        }
        XCTAssertThrowsError(try FileModel.parakeetV2.validate(language: "ru"))
        XCTAssertNoThrow(try FileModel.parakeet.validate(language: "ru"))
    }

    func testSpeechWindowsKeepContextAndBoundContinuousAudio() {
        let rate = 16_000
        var pcm = [Float](repeating: 0.1, count: 25 * rate)
        pcm += [Float](repeating: 0, count: rate)
        pcm += [Float](repeating: 0.1, count: 7 * rate)
        let windows = RecognitionEngine.windows(pcm)
        XCTAssertEqual(windows.count, 2)
        XCTAssertTrue((25 * rate...26 * rate).contains(windows[0].upperBound))
        XCTAssertEqual(windows[0].upperBound, windows[1].lowerBound)
        XCTAssertEqual(windows[1].upperBound, pcm.count)
        XCTAssertEqual(RecognitionEngine.windows(Array(pcm.prefix(28 * rate))), [0..<(28 * rate)])
        XCTAssertEqual(RecognitionEngine.windows([Float](repeating: 0, count: 31 * rate)),
                       [0..<(30 * rate), (30 * rate)..<(31 * rate)])
    }
}
