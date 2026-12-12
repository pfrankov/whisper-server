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
        guard case .transcribe(let file, .ru) = local.action else { return XCTFail("Wrong file command") }
        XCTAssertEqual(local.models.path, "/models")
        XCTAssertEqual(file.path, "/test.wav")
    }

    func testInvalidArgumentsFailBeforeStartingAServer() {
        for args in [
            ["other"], ["serve", "--port", "0"], ["serve", "--port", "65536"], ["serve", "--host"],
            ["serve", "--models", "--port"], ["serve", "--port", "9901", "--port", "9902"],
            ["serve", "--language", "ru"], ["transcribe"], ["transcribe", "test.wav", "--language", "es"],
            ["transcribe", "test.wav", "--host", "localhost"]
        ] {
            XCTAssertThrowsError(try Command(arguments: args, executable: executable), "\(args)")
        }
    }
}
