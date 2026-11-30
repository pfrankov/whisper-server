import AppKit
import XCTest
@testable import WhisperServer

final class GigaAMModelMenuTests: XCTestCase {
    @MainActor
    func testGigaAMIsASelectableRowWithoutASubmenu() {
        let service = MenuBarService(modelManager: ModelManager(automaticallyPrepareModels: false))
        let item = service.makeGigaAMMenuItem()

        XCTAssertEqual(item.title, "GigaAM v4 RNN-T · Russian / English  ·  ~3.5 GB")
        XCTAssertNil(item.submenu)
        XCTAssertNotNil(item.action)
        XCTAssertTrue(item.target === service)
    }

    @MainActor
    func testDiskSizeIsShownForBundledModelsWithoutGuessingForImports() {
        XCTAssertEqual(
            MenuBarService.titleWithStorage("Tiny (~47MB)", modelID: "tiny-q5_1"), "Tiny  ·  ~0.05 GB"
        )
        XCTAssertEqual(
            MenuBarService.titleWithStorage("Nemotron Labs Unified ASR (0.6B)", modelID: "nemotron-labs-unified-asr-0.6b"),
            "Nemotron Labs Unified ASR (0.6B)  ·  ~2.4 GB"
        )
        XCTAssertEqual(MenuBarService.titleWithStorage("My Model", modelID: "user-model"), "My Model")
    }
}
