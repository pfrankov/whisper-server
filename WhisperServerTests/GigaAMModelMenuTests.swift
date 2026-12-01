import AppKit
import XCTest
@testable import WhisperServer

final class GigaAMModelMenuTests: XCTestCase {
    @MainActor
    func testGigaAMIsASelectableRowWithoutASubmenu() {
        let service = MenuBarService(modelManager: ModelManager(automaticallyPrepareModels: false))
        let item = service.makeGigaAMMenuItem()

        XCTAssertEqual(item.title, "GigaAM v4 (RU / EN)")
        XCTAssertNil(item.submenu)
        XCTAssertNotNil(item.action)
        XCTAssertTrue(item.target === service)
    }

    @MainActor
    func testDiskSizeIsShownForBundledModelsWithoutGuessingForImports() throws {
        let menu = NSMenu()
        let ids = ["tiny-q5_1", "nemotron-labs-unified-asr-0.6b", "user-model"]
        for id in ids {
            let item = NSMenuItem(
                title: MenuBarService.modelMenuTitle(for: id, fallback: "My Model"),
                action: nil,
                keyEquivalent: ""
            )
            item.representedObject = id
            menu.addItem(item)
        }
        MenuBarService.alignModelSizes(in: menu)
        XCTAssertEqual(menu.items[0].attributedTitle?.string, "Tiny\t~0.05 GB")
        XCTAssertEqual(menu.items[1].attributedTitle?.string, "Nemotron Labs Unified\t~2.4 GB")
        let styles = try menu.items.prefix(2).map { item in
            try XCTUnwrap(item.attributedTitle?.attribute(.paragraphStyle, at: 0, effectiveRange: nil)
                as? NSParagraphStyle)
        }
        XCTAssertEqual(styles[0].tabStops.first?.alignment, .right)
        XCTAssertEqual(styles[0].tabStops.first?.location, styles[1].tabStops.first?.location)
        XCTAssertEqual(menu.items[2].title, "My Model")
        XCTAssertNil(menu.items[2].attributedTitle)
    }
}
