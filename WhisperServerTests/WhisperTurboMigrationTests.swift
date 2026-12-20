import XCTest
@testable import WhisperServer

final class WhisperTurboMigrationTests: XCTestCase {
    private let id = "large-v3-turbo-q5_0"
    private let bin = "ggml-large-v3-turbo-q5_0.bin"
    private let encoder = "ggml-large-v3-turbo-encoder.mlmodelc"

    func testTurboCatalogPairsTheOriginalWeightsWithTheExistingCoreMLEncoder() throws {
        let manager = ModelManager()
        let entry = try XCTUnwrap(manager.availableModels.first { $0.id == id })
        XCTAssertEqual(entry.files.map(\.filename), [bin, encoder + ".zip"])
        XCTAssertEqual(entry.files[0].url,
                       "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/" + bin)
        XCTAssertTrue(entry.files[1].url.hasPrefix("https://huggingface.co/pfrankov/whisper-server/resolve/"))
        XCTAssertTrue(entry.files[1].url.hasSuffix("/" + encoder + ".zip"))
    }
}

extension WhisperTurboMigrationTests {
    private var fixture: ModelAsset {
        ModelAsset(filename: bin, bytes: 3,
                   sha: "11507a0e2f5e69d5dfa40a62a1bd7b6ee57e6bcd85c67c9b8431b36fff21c437",
                   replaces: "cba06b5736faf67e54b07b561eae94395e774c517a7d910a54369e1263ccfbd4")
    }

    private func cache() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("User"), withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testStartupReplacesOnlyTheInstalledBinaryWithoutChangingTheSelection() async throws {
        let dir = try cache()
        let imported = dir.appendingPathComponent("User").appendingPathComponent(bin)
        let local = dir.appendingPathComponent(bin)
        let coreML = dir.appendingPathComponent(encoder)
        let artifact = coreML.appendingPathComponent("coremldata.bin")
        try FileManager.default.createDirectory(at: coreML, withIntermediateDirectories: false)
        try Data("preserve".utf8).write(to: artifact)
        try Data("old".utf8).write(to: local)
        try Data("old".utf8).write(to: imported)
        let manager = ModelManager(modelsDirectory: dir, turbo: fixture, downloadWeights: { _, staging in
            try Data("new".utf8).write(to: staging)
        })
        let selected = manager.selectedModelID
        let provider = manager.selectedProvider
        XCTAssertNil(manager.localWhisperPaths(modelID: id))
        try await manager.refreshInstalledTurbo()
        XCTAssertEqual(manager.selectedProvider, provider)
        XCTAssertEqual(manager.selectedModelID, selected)
        XCTAssertEqual(try Data(contentsOf: artifact), Data("preserve".utf8))
        XCTAssertEqual(try Data(contentsOf: imported), Data("old".utf8))
        XCTAssertEqual(try Data(contentsOf: local), Data("new".utf8))
        let paths = try XCTUnwrap(manager.localWhisperPaths(modelID: id))
        XCTAssertEqual(paths.binPath.path, local.path)
        XCTAssertEqual(paths.encoderDir.path, coreML.path)
        let user = try XCTUnwrap(manager.localWhisperPaths(modelID: "user-ggml-large-v3-turbo-q5_0"))
        XCTAssertEqual(user.binPath.path, imported.path)
    }

    func testStartupSkipsMissingBundleEvenWithAnImportedNamesake() async throws {
        let dir = try cache()
        try Data("old".utf8).write(to: dir.appendingPathComponent("User").appendingPathComponent(bin))
        let manager = ModelManager(modelsDirectory: dir, turbo: fixture, downloadWeights: { _, _ in
            XCTFail("A user model must not trigger a background download")
        })
        try await manager.refreshInstalledTurbo()
        XCTAssertFalse(manager.downloadedBundledWhisperModelIDs().contains(id))
    }
}
