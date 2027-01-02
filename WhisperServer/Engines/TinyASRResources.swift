#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif
import Foundation
import TinyASR

/// The Rust loader and the model catalog use the same pinned checkpoint list.
struct TinyASRResources: Sendable {
    struct Pack: Decodable, Sendable {
        let name: String
        let languages: [String]
        let size: Int
        let sha256: String
        let gzipSize: Int
        let gzipSha256: String

        var bundled: Bool { name == "en-ru-uk.tzf" }

        fileprivate func makeArchive() -> ModelAsset {
            let origin = "https://raw.githubusercontent.com/dkaraush/tinyasr/\(catalog.revision)/models/"
            return ModelAsset(filename: name + ".gz", bytes: gzipSize, sha: gzipSha256,
                              url: URL(string: origin + name + ".gz"))
        }
    }

    struct Catalog: Decodable {
        let revision: String
        let models: [Pack]
    }

    static let catalog: Catalog = {
        guard let source = tinyasr_catalog(), let parsed = try? JSONDecoder().decode(
            Catalog.self, from: Data(bytes: source, count: strlen(source))
        ) else { return Catalog(revision: "", models: []) }
        return parsed
    }()

    static let languages = catalog.models.flatMap(\.languages).sorted()
    static let codes = Dictionary(uniqueKeysWithValues: languages.map { ($0.lowercased(), $0) })

    static let archives = Dictionary(uniqueKeysWithValues: catalog.models.map { ($0.name, $0.makeArchive()) })
    // The new offline distribution contains the dedicated English checkpoint
    // alongside the original multilingual model. Older installs can fetch
    // the same verified archive on the first English request.
    static let offlineEnglish: ModelAsset? = catalog.models.first { $0.name == "en.tzf" }.map {
        ModelAsset(filename: $0.name, bytes: $0.size, sha: $0.sha256)
    }

    static let segmentation = ModelAsset(
        filename: "tinyasr-segmentation.onnx", bytes: 5_986_908,
        sha: "057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25",
        url: URL(string: "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx")
    )
    static let embedding = ModelAsset(
        filename: "tinyasr-embedding.onnx", bytes: 23_844_247,
        sha: "d48d8665ba3a21a66643587ea759b26c30bfce9b11daebc9446f21816bafd5fa",
        url: URL(string: "https://huggingface.co/notaneimu/titanet-s-optimized-onnx/resolve/283246c06875a204ea6cc47d39576a4c090bbe75/titanet-s-tuned.onnx")
    )

    let directory: URL
    let offline: Bool
    var bundledDirectory: URL? = nil

    private func localEnglish(_ pack: Pack) -> (ModelAsset, URL)? {
        guard pack.name == "en.tzf", let asset = Self.offlineEnglish,
              let directory = bundledDirectory else { return nil }
        return (asset, directory)
    }

    func cached(_ pack: Pack) -> Bool {
        if let (asset, root) = localEnglish(pack), asset.isVerified(in: root) { return true }
        return Self.archives[pack.name]?.isVerified(in: directory) == true
    }

    func available(_ language: TinyASRDecoder.Language, speakers: Bool = false) -> Bool {
        func present(_ asset: ModelAsset) -> Bool {
            let url = directory.appendingPathComponent(asset.filename)
            return (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) == asset.bytes
        }
        if speakers && !(present(Self.segmentation) && present(Self.embedding)) { return false }
        guard let pack = language.pack, !pack.bundled else { return true }
        if let (asset, root) = localEnglish(pack),
           (try? root.appendingPathComponent(asset.filename).resourceValues(forKeys: [.fileSizeKey]).fileSize) == asset.bytes {
            return true
        }
        return Self.archives[pack.name].map(present) ?? false
    }

    func verified(_ language: TinyASRDecoder.Language, speakers: Bool = false) async -> Bool {
        if speakers {
            guard await Self.segmentation.present(in: directory), await Self.embedding.present(in: directory)
            else { return false }
        }
        guard let pack = language.pack, !pack.bundled else { return true }
        if let (asset, root) = localEnglish(pack), await asset.present(in: root) { return true }
        guard let archive = Self.archives[pack.name] else { return false }
        return await archive.present(in: directory)
    }

    func data(_ asset: ModelAsset) async throws -> Data {
        do {
            let path = try await asset.prepare(in: directory, offline: offline)
            try Task.checkCancellation()
            return try Data(contentsOf: path, options: .mappedIfSafe)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw ModelAsset.Failure("Could not prepare \(asset.filename): \(error.localizedDescription)")
        }
    }

    func unpack(_ pack: Pack) async throws -> Data {
        if let (asset, root) = localEnglish(pack), await asset.present(in: root) {
            let raw = try Data(contentsOf: root.appendingPathComponent(asset.filename), options: .mappedIfSafe)
            guard raw.count == pack.size,
                  SHA256.hash(data: raw).map({ String(format: "%02x", $0) }).joined() == pack.sha256 else {
                throw TinyASRDecoder.Failure.loading("TinyASR checkpoint verification failed")
            }
            try Task.checkCancellation()
            return raw
        }
        guard let archive = Self.archives[pack.name] else { throw TinyASRDecoder.Failure.invalidResponse }
        let gzip = try await data(archive)
        var raw = Data(count: pack.size)
        let ok = raw.withUnsafeMutableBytes { dst in
            gzip.withUnsafeBytes { src in
                tinyasr_unpack(src.bindMemory(to: UInt8.self).baseAddress, src.count,
                               dst.bindMemory(to: UInt8.self).baseAddress, dst.count)
            }
        }
        guard ok == 1, SHA256.hash(data: raw).map({ String(format: "%02x", $0) }).joined() == pack.sha256 else {
            throw TinyASRDecoder.Failure.loading("TinyASR checkpoint verification failed")
        }
        return raw
    }
}

extension TinyASRDecoder {
    struct Language: Equatable, Sendable {
        let rawValue: String
        var choices: [String] = []
        static let auto = Self(rawValue: "auto")
        static let en = Self(rawValue: "en")
        static let ru = Self(rawValue: "ru")
        static let uk = Self(rawValue: "uk")

        var unspaced: Bool {
            rawValue.withCString { tinyasr_unspaced($0) == 1 }
        }

        var pack: TinyASRResources.Pack? {
            TinyASRResources.catalog.models.first { $0.languages.contains(rawValue) }
        }

        static func parse(_ raw: String?) -> Self? {
            guard let raw else { return .auto }
            let code = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if code.isEmpty || code == "auto" { return .auto }
            let codes = TinyASRResources.codes
            if let match = codes[code] { return Self(rawValue: match) }
            let parts = code.split(separator: "-", omittingEmptySubsequences: false)
            guard let first = parts.first, !first.isEmpty, parts.count <= 3,
                  parts.allSatisfy({ !$0.isEmpty && $0.count <= 12 && $0.allSatisfy(\.isLetter) }) else { return nil }
            let alias = ["zh": "zh-hans", "no": "no-bokmål", "uz": "uz-latn", "ku": "ku-kurmanji"]
            let primary = String(first)
            let key = code == "zh-tw" || code == "zh-hk" ? "zh-hant" : alias[primary] ?? primary
            return codes[key].map { Self(rawValue: $0) }
        }
    }
}
