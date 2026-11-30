import AppKit
import XCTest
@testable import WhisperServer

final class GigaAMModelMenuTests: XCTestCase {
    @MainActor
    func testGigaAMMenuOffersSetupButOnlyLetsInstalledUsersCopyTheModelID() throws {
        let service = MenuBarService(modelManager: ModelManager(automaticallyPrepareModels: false))
        let missing = try XCTUnwrap(service.makeGigaAMMenuItem(installed: false).submenu)
        let installed = try XCTUnwrap(service.makeGigaAMMenuItem(installed: true).submenu)

        XCTAssertEqual(missing.items.map(\.title), ["Setup required · API only", "Setup Instructions…"])
        XCTAssertEqual(installed.items.map(\.title), ["Ready · API only", "Copy API Model ID", "Setup Instructions…"])
        XCTAssertTrue(installed.item(withTitle: "Copy API Model ID")?.target === service)
    }
}
