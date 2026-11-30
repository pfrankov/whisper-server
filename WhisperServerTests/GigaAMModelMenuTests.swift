import AppKit
import XCTest
@testable import WhisperServer

final class GigaAMModelMenuTests: XCTestCase {
    @MainActor
    func testGigaAMIsASelectableRowWithoutASubmenu() {
        let service = MenuBarService(modelManager: ModelManager(automaticallyPrepareModels: false))
        let item = service.makeGigaAMMenuItem()

        XCTAssertEqual(item.title, "GigaAM v4 RNN-T · Russian / English")
        XCTAssertNil(item.submenu)
        XCTAssertNotNil(item.action)
        XCTAssertTrue(item.target === service)
    }
}
