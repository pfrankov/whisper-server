import Foundation
import XCTest
@testable import WhisperServer

final class TinyASRDecoderTests: XCTestCase {
    func testTinyASRAliasesAndLanguageSelection() {
        XCTAssertTrue(TinyASRService.matches("TINYASR"))
        XCTAssertTrue(TinyASRService.matches("tinyasr-en-ru-uk"))
        XCTAssertFalse(TinyASRService.matches("tiny-q5_1"))
        XCTAssertFalse(TinyASRService.matches("default"))
        XCTAssertEqual(TinyASRDecoder.Language.parse(nil), .auto)
        XCTAssertEqual(TinyASRDecoder.Language.parse(" auto "), .auto)
        XCTAssertEqual(TinyASRDecoder.Language.parse("EN-US"), .en)
        XCTAssertEqual(TinyASRDecoder.Language.parse("ru-RU"), .ru)
        XCTAssertEqual(TinyASRDecoder.Language.parse("uk-UA"), .uk)
        XCTAssertEqual(TinyASRDecoder.Language.parse("ja")?.rawValue, "ja")
        XCTAssertNil(TinyASRDecoder.Language.parse("zz"))
        XCTAssertNil(TinyASRDecoder.Language.parse("-en"))
    }

    func testTinyASRRejectsInvalidModelWithoutCrashing() {
        XCTAssertThrowsError(try TinyASRDecoder(asr: Data([1]), vad: Data([2]), threads: 1)) {
            guard let error = $0 as? TinyASRDecoder.Failure, case .loading = error else {
                return XCTFail("Unexpected result from the pinned TinyASR ABI: \($0)")
            }
        }
    }
}
