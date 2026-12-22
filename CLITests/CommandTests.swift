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

    func testTinyASRProfilesAndBenchmark() throws {
        let file = ["transcribe", "test.wav"]
        let standard = try Command(arguments: file, executable: executable)
        XCTAssertEqual(standard.model.tinyProfile, .quality)
        XCTAssertNil(standard.benchmarkRuns)
        let fast = try Command(arguments: file + ["--model", "tinyasr-fast", "--benchmark", "9"],
                               executable: executable)
        XCTAssertEqual(fast.model.tinyProfile, .fast)
        XCTAssertEqual(fast.benchmarkRuns, 9)
        XCTAssertFalse(fast.model.capabilities.liveAudio)
        XCTAssertFalse(fast.model.capabilities.liveDiarization)
        XCTAssertEqual(fast.model.capabilities.fileFormats, standard.model.capabilities.fileFormats)
        XCTAssertEqual(FileModel(id: "TINYASR-FAST"), .tinyASRFast)
        XCTAssertFalse(TinyASRService.matches("tinyasr-fast"))
        let selected = try Command(arguments: ["serve", "--model", "tinyasr-fast"], executable: executable)
        XCTAssertEqual(selected.model, .tinyASRFast)
        for args in [
            file + ["--benchmark", "0"], file + ["--benchmark", "10"], file + ["--benchmark", "NaN"],
            file + ["--benchmark", "1", "--benchmark", "2"], file + ["--benchmark", "1", "--diarize"],
            file + ["--benchmark", "1", "--model", "medium-q5_0"], ["serve", "--benchmark", "1"]
        ] {
            XCTAssertThrowsError(try Command(arguments: args, executable: executable), "\(args)")
        }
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
        let windows = WhisperVoiceActivity.windows(pcm)
        XCTAssertEqual(windows.count, 2)
        XCTAssertTrue((25 * rate...26 * rate).contains(windows[0].upperBound))
        XCTAssertEqual(windows[0].upperBound, windows[1].lowerBound)
        XCTAssertEqual(windows[1].upperBound, pcm.count)
        XCTAssertEqual(WhisperVoiceActivity.windows(Array(pcm.prefix(28 * rate))), [0..<(28 * rate)])
        XCTAssertEqual(WhisperVoiceActivity.windows([Float](repeating: 0, count: 31 * rate)),
                       [0..<(30 * rate), (30 * rate)..<(31 * rate)])
    }

    func testWhisperDoesNotSendAnUndecodableTail() {
        let rate = 16_000
        let pcm = [Float](repeating: 0.01, count: 30 * rate + 800)
        let windows = WhisperVoiceActivity.whisperWindows(pcm)
        XCTAssertEqual(windows.count, 2)
        XCTAssertTrue(windows.allSatisfy { $0.count >= rate && $0.count <= 30 * rate })
        XCTAssertEqual(windows.first?.lowerBound, 0)
        XCTAssertEqual(windows.first?.upperBound, windows.last?.lowerBound)
        XCTAssertEqual(windows.last?.upperBound, pcm.count)
    }

    func testWhisperAvoidsCuttingIntoSpeechAfterLongSilence() {
        let rate = 16_000
        let speech = [Float](repeating: 0.001, count: 6 * rate)
        let pause = [Float](repeating: 0, count: 29 * rate)
        let pcm = pause + speech + pause + speech + pause
        XCTAssertEqual(WhisperVoiceActivity.whisperWindows(pcm),
                       [29 * rate ..< 35 * rate, 64 * rate ..< 70 * rate])
        XCTAssertTrue(WhisperVoiceActivity.whisperWindows(pause).isEmpty)
        let withShortTail = pause + [Float](repeating: 0.01, count: 800)
        let suffix = WhisperVoiceActivity.whisperWindows(withShortTail)
        XCTAssertEqual(suffix.last?.upperBound, withShortTail.count)
        XCTAssertGreaterThanOrEqual(suffix.last?.count ?? 0, rate)
    }

    func testWhisperPrefersARelativePauseInQuietSpeech() {
        let rate = 16_000
        var pcm = [Float](repeating: 0.005, count: 37 * rate)
        let pause = (28 * rate - 1_600)..<(28 * rate + 1_600)
        pcm.replaceSubrange(pause, with: repeatElement(0.00003, count: pause.count))
        let windows = WhisperVoiceActivity.whisperWindows(pcm)
        XCTAssertEqual(windows, [0 ..< 28 * rate, 28 * rate ..< pcm.count])
        XCTAssertEqual(WhisperVoiceActivity.windows(pcm).first?.upperBound, 30 * rate)
    }
}
