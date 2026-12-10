import XCTest
import FluidAudio
@testable import WhisperServer

final class NemotronModelRoutingTests: XCTestCase {
    func testFluidCatalogContainsNemotronModels() {
        let ids = FluidTranscriptionService.availableModelIDs
        XCTAssertTrue(ids.contains("parakeet-tdt-0.6b-v3"))
        XCTAssertTrue(ids.contains("nemotron-speech-streaming-en-0.6b"))
        XCTAssertTrue(ids.contains("nemotron-3.5-asr-streaming-multilingual-0.6b"))
        XCTAssertTrue(ids.contains("nemotron-labs-unified-asr-0.6b"))
    }

    func testDefaultModelRemainsParakeet() {
        XCTAssertEqual(FluidTranscriptionService.defaultModel.id, "parakeet-tdt-0.6b-v3")
    }

    func testNemotronAliasesResolve() {
        XCTAssertEqual(
            FluidTranscriptionService.modelDescriptor(for: "nemotron")?.id,
            "nemotron-speech-streaming-en-0.6b"
        )
        XCTAssertEqual(
            FluidTranscriptionService.modelDescriptor(for: "Nemotron-3.5")?.id,
            "nemotron-3.5-asr-streaming-multilingual-0.6b"
        )
        XCTAssertEqual(
            FluidTranscriptionService.modelDescriptor(for: "nemotron-multilingual")?.id,
            "nemotron-3.5-asr-streaming-multilingual-0.6b"
        )
    }

    func testVariantRouting() {
        XCTAssertEqual(
            NemotronTranscriptionService.variant(forModelID: "nemotron-speech-streaming-en-0.6b"),
            .english
        )
        XCTAssertEqual(
            NemotronTranscriptionService.variant(forModelID: "nemotron-3.5-asr-streaming-multilingual-0.6b"),
            .multilingual
        )
        XCTAssertNil(NemotronTranscriptionService.variant(forModelID: "parakeet-tdt-0.6b-v3"))
    }

    func testLabsUnifiedAliasesUseTheDistinctTranscriptionBackend() throws {
        for id in ["nemotron-labs-unified-asr-0.6b", "Nemotron-Unified", "nemotron-labs-unified-asr-0.6b-coreml"] {
            let descriptor = try XCTUnwrap(FluidTranscriptionService.modelDescriptor(for: id))
            XCTAssertEqual(descriptor.id, "nemotron-labs-unified-asr-0.6b")
            XCTAssertEqual(NemotronTranscriptionService.variant(forModelID: descriptor.id), .unified)
        }
    }

    func testLabsUnifiedMapsLocaleToModelLanguageWithoutSilentlyFallingBack() {
        XCTAssertEqual(NemotronTranscriptionService.unifiedLanguage(nil), .auto)
        XCTAssertEqual(NemotronTranscriptionService.unifiedLanguage("  "), .auto)
        XCTAssertEqual(NemotronTranscriptionService.unifiedLanguage(" RU-ru "), .ru)
        XCTAssertEqual(NemotronTranscriptionService.unifiedLanguage("en_US"), .en)
        XCTAssertNil(NemotronTranscriptionService.unifiedLanguage("ja"))
        XCTAssertNil(NemotronTranscriptionService.unifiedLanguage("-ru"))
    }

    func testNemotronCacheDirectoriesMatchDownloaders() {
        let base = NemotronTranscriptionService.cacheBaseDirectory()
        let english = NemotronTranscriptionService.cacheDirectory(for: .english)
        let multilingual = NemotronTranscriptionService.cacheDirectory(for: .multilingual)
        XCTAssertNotEqual(english, multilingual)
        XCTAssertEqual(
            english,
            base.appendingPathComponent(NemotronChunkSize.ms2240.repo.folderName, isDirectory: true)
        )
        XCTAssertEqual(
            multilingual,
            base.appendingPathComponent(Repo.nemotronMultilingual.folderName, isDirectory: true)
        )
    }

    func testLiveStatusDoesNotTreatLatinCacheAsFullVocabulary() throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let latin = root.appendingPathComponent(Repo.nemotronMultilingual.folderName)
            .appendingPathComponent("latin/2240ms")
        try manager.createDirectory(at: latin, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: root) }
        typealias Names = ModelNames.NemotronMultilingualStreaming
        for name in [Names.encoderV2File, Names.decoderFile, Names.jointFile, Names.tokenizer] {
            try Data([1]).write(to: latin.appendingPathComponent(name))
        }
        try Data(#"{"chunk_mel_frames":224}"#.utf8).write(to: latin.appendingPathComponent(Names.metadata))
        XCTAssertTrue(NemotronLiveSession.isAvailable(variant: .multilingual, language: "en", baseDirectory: root))
        XCTAssertFalse(NemotronLiveSession.isAvailable(variant: .multilingual, language: "ru", baseDirectory: root))
        XCTAssertFalse(NemotronLiveSession.isAvailable(variant: .multilingual, language: nil, baseDirectory: root))
        XCTAssertFalse(manager.fileExists(
            atPath: root.appendingPathComponent(Repo.nemotronMultilingual.folderName)
                .appendingPathComponent("multilingual").path
        ))
    }

}
