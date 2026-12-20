import Foundation
import Combine
import FluidAudio

// MARK: - Data Structures

struct ModelFile: Codable, Hashable {
    let filename: String
    let url: String
    let type: String // "bin", "zip", or "mlmodelc"
}

struct Model: Codable, Identifiable, Hashable {
    let id: String
    let name: String
    let files: [ModelFile]
}

// MARK: - ModelManager Class

final class ModelManager: @unchecked Sendable {

    // MARK: - Properties

    enum Provider: String { case whisper, fluid, tinyasr, gigaam }

    enum ModelPreparationError: LocalizedError {
        case modelsDirectoryUnavailable
        case noModelSelected
        case modelNotFound(String)
        case modelVerificationFailed

        var errorDescription: String? {
            switch self {
            case .modelsDirectoryUnavailable:
                return "Models directory is unavailable"
            case .noModelSelected:
                return "No model selected"
            case .modelNotFound(let identifier):
                return "Model with identifier '\(identifier)' is not available"
            case .modelVerificationFailed:
                return "Model verification failed after download"
            }
        }
    }

    enum ModelDeletionError: LocalizedError {
        case userModelsDirectoryUnavailable
        case modelNotFound(String)
        case notAUserModel
        case fileRemovalFailed(path: String, underlying: Error)

        var errorDescription: String? {
            switch self {
            case .userModelsDirectoryUnavailable:
                return "User models directory is unavailable"
            case .modelNotFound(let identifier):
                return "Model with identifier '\(identifier)' was not found"
            case .notAUserModel:
                return "Only user-imported models can be deleted"
            case .fileRemovalFailed(let path, let underlying):
                return "Failed to remove item at \(path): \(underlying.localizedDescription)"
            }
        }
    }

#if DEBUG
    enum ResetError: LocalizedError {
        case directoryRemovalFailed(path: String, underlying: Error)

        var errorDescription: String? {
            switch self {
            case .directoryRemovalFailed(let path, let underlying):
                return "Failed to remove \(path): \(underlying.localizedDescription)"
            }
        }
    }
#endif

    @Published private(set) var availableModels: [Model] = []
    @Published private(set) var selectedModelID: String? {
        didSet {
            UserDefaults.standard.set(selectedModelID, forKey: "selectedModelID")
            // Trigger notification when selection changes
            NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)
            if !suppressAutoPrepare { checkAndPrepareSelectedModel() }
        }
    }

    @Published private(set) var selectedProvider: Provider = .whisper {
        didSet {
            UserDefaults.standard.set(selectedProvider.rawValue, forKey: "selectedProvider")
            NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)
            if !suppressAutoPrepare { checkAndPrepareSelectedModel() }
        }
    }

    /// Which FluidAudio-served model (Parakeet or Nemotron) is active when
    /// `selectedProvider == .fluid`.
    @Published private(set) var selectedFluidModelID: String = FluidTranscriptionService.defaultModel.id {
        didSet {
            UserDefaults.standard.set(selectedFluidModelID, forKey: "selectedFluidModelID")
            NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)
            if !suppressAutoPrepare { checkAndPrepareSelectedModel() }
        }
    }

    var selectedFluidModelDescriptor: FluidTranscriptionService.ModelDescriptor {
        FluidTranscriptionService.modelDescriptor(for: selectedFluidModelID)
            ?? FluidTranscriptionService.defaultModel
    }
    
    /// Name of the selected model for UI display and logging
    var selectedModelName: String? {
        guard let modelID = selectedModelID else { return nil }
        return availableModels.first(where: { $0.id == modelID })?.name
    }
    
    @Published private(set) var currentStatus: String = "Initializing..." {
        didSet { NotificationCenter.default.post(name: .modelManagerStatusChanged, object: self) }
    }
    @Published private(set) var downloadProgress: Double? = nil { didSet { NotificationCenter.default.post(name: .modelManagerProgressChanged, object: self) } }
    
    /// Flag to indicate if model is ready for use
    @Published private(set) var isModelReady: Bool = false
    
    /// Flags to prevent duplicate preparation per provider
    private static let whisperCacheAccess = ModelCacheAccess()
    private var fluidPreparationID: UUID?

    private let fileManager = FileManager.default
    private var modelsDirectory: URL?

    /// Public accessor to the directory where Whisper model files are cached.
    var modelsDirectoryURL: URL? { modelsDirectory }
    private var userModelsDirectory: URL?
    private let turbo: ModelAsset
    private let downloadWeights: ModelAsset.Download?
    private static let turboID = "large-v3-turbo-q5_0"
    private var suppressAutoPrepare: Bool = false
    private var whisperPreparationTask: Task<Void, Never>?
    private var fluidPreparationTask: Task<Void, Never>?

    // MARK: - Initialization

    private let prepareFluidModel: (FluidTranscriptionService.ModelDescriptor) async throws -> Void

    init(
        modelsDirectory: URL? = nil,
        turbo: ModelAsset = .whisperTurbo,
        downloadWeights: ModelAsset.Download? = nil,
        prepareFluidModel: @escaping (FluidTranscriptionService.ModelDescriptor) async throws -> Void = ModelManager.prepareFluidModel
    ) {
        self.prepareFluidModel = prepareFluidModel
        self.turbo = turbo
        self.downloadWeights = downloadWeights
        suppressAutoPrepare = true
        setupModelsDirectory(modelsDirectory)
        loadModelDefinitions()
        selectedModelID = UserDefaults.standard.string(forKey: "selectedModelID") ?? availableModels.first?.id
        if let fluidID = UserDefaults.standard.string(forKey: "selectedFluidModelID"),
           FluidTranscriptionService.modelDescriptor(for: fluidID) != nil {
            selectedFluidModelID = fluidID
        }
        if let providerRaw = UserDefaults.standard.string(forKey: "selectedProvider"),
           let provider = Provider(rawValue: providerRaw) {
            selectedProvider = provider
        } else {
            selectedProvider = .whisper
        }
        NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)
        suppressAutoPrepare = false
    }

    // MARK: - Public Methods

    func selectModel(id: String) {
        guard availableModels.contains(where: { $0.id == id }) else {
            return
        }
        // Batch-update to avoid intermediate preparations on stale state
        suppressAutoPrepare = true
        selectedProvider = .whisper
        selectedModelID = id
        suppressAutoPrepare = false
        checkAndPrepareSelectedModel()
    }

    func selectProvider(_ provider: Provider) {
        selectedProvider = provider
    }

    /// Selects a FluidAudio-served model (Parakeet or Nemotron) and switches to the fluid provider.
    func selectFluidModel(id: String) {
        guard let descriptor = FluidTranscriptionService.modelDescriptor(for: id) else { return }
        suppressAutoPrepare = true
        selectedFluidModelID = descriptor.id
        selectedProvider = .fluid
        suppressAutoPrepare = false
        checkAndPrepareSelectedModel()
    }

#if DEBUG
    /// Removes all cached data and resets model selections to their defaults (debug builds only).
    func resetAllData() throws {
        whisperPreparationTask?.cancel()
        whisperPreparationTask = nil
        fluidPreparationTask?.cancel()
        fluidPreparationTask = nil

        fluidPreparationID = nil

        // Reset user defaults
        if let bundleID = Bundle.main.bundleIdentifier {
            UserDefaults.standard.removePersistentDomain(forName: bundleID)
        } else {
            UserDefaults.standard.removeObject(forKey: "selectedModelID")
            UserDefaults.standard.removeObject(forKey: "selectedProvider")
        }
        UserDefaults.standard.synchronize()

        downloadProgress = nil
        isModelReady = false
        currentStatus = "Resetting application data..."

        suppressAutoPrepare = true
        selectedModelID = nil
        selectedFluidModelID = FluidTranscriptionService.defaultModel.id
        selectedProvider = .whisper
        suppressAutoPrepare = false

        // Remove cached data directories
        var directoriesToRemove: [URL] = []
        if let baseModelsDir = modelsDirectory?.deletingLastPathComponent() {
            directoriesToRemove.append(baseModelsDir)
        } else if let modelsDir = modelsDirectory {
            directoriesToRemove.append(modelsDir)
        }
        directoriesToRemove.append(contentsOf: FluidTranscriptionService.parakeetCacheDirectories())
        directoriesToRemove.append(CohereTranscriptionService.cacheBaseDirectory())

        for directory in Set(directoriesToRemove) {
            if fileManager.fileExists(atPath: directory.path) {
                do {
                    try fileManager.removeItem(at: directory)
                } catch {
                    throw ResetError.directoryRemovalFailed(path: directory.path, underlying: error)
                }
            }
        }

        // Recreate directories and reload bundled models
        setupModelsDirectory()
        loadModelDefinitions()

        suppressAutoPrepare = true
        selectedProvider = .whisper
        selectedModelID = availableModels.first?.id
        suppressAutoPrepare = false

        NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)
        checkAndPrepareSelectedModel()
    }
#endif

    // MARK: - Private Setup & Loading

    private func setupModelsDirectory(_ directory: URL? = nil) {
        guard let appSupportURL = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            currentStatus = "Error: Cannot access Application Support"
            return
        }
        // Use Bundle Identifier to create a unique subdirectory
        let bundleID = Bundle.main.bundleIdentifier ?? "WhisperServer"
        modelsDirectory = directory ?? appSupportURL.appendingPathComponent(bundleID).appendingPathComponent("Models")

        guard let modelsDirectory = modelsDirectory else { return }

        do {
            try fileManager.createDirectory(at: modelsDirectory, withIntermediateDirectories: true, attributes: nil)
        } catch {
            currentStatus = "Error: Cannot create models directory"
            self.modelsDirectory = nil // Prevent further operations if directory failed
        }

        // Ensure user models subdirectory exists
        let userDir = modelsDirectory.appendingPathComponent("User")
        do {
            try fileManager.createDirectory(at: userDir, withIntermediateDirectories: true, attributes: nil)
            userModelsDirectory = userDir
        } catch {
            // If we fail to create user directory, we can still operate without it
            userModelsDirectory = nil
        }

    }

    private func loadModelDefinitions() {
        guard let url = Bundle.main.url(forResource: "Models", withExtension: "json") else {
            currentStatus = "Error: Models.json missing"
            return
        }

        do {
            let data = try Data(contentsOf: url)
            availableModels = try JSONDecoder().decode([Model].self, from: data)
            currentStatus = "Ready" // Initial status after loading JSON
        } catch {
            currentStatus = "Error: Invalid Models.json"
            availableModels = []
        }

        // Merge user models from disk (if any)
        loadUserModelsFromDisk()
    }

    private func encoderArtifactBaseName(for name: String) -> String? {
        var trimmed = name
        // Remove common extensions in sequence
        if trimmed.hasSuffix(".zip") {
            trimmed = (trimmed as NSString).deletingPathExtension
        }
        if trimmed.hasSuffix(".mlmodelc") {
            trimmed = (trimmed as NSString).deletingPathExtension
        }
        let suffix = "-encoder"
        guard trimmed.hasSuffix(suffix) else { return nil }
        return String(trimmed.dropLast(suffix.count))
    }

    // MARK: - User Models

    /// Scans the user models directory for locally added Whisper models and merges them into the catalog.
    private func loadUserModelsFromDisk() {
        guard let userDir = userModelsDirectory else { return }

        // Find top-level artifacts in user directory
        let resourceKeys: [URLResourceKey] = [.isRegularFileKey, .isDirectoryKey, .nameKey]
        let directoryContents = (try? fileManager.contentsOfDirectory(
            at: userDir,
            includingPropertiesForKeys: resourceKeys,
            options: [.skipsHiddenFiles]
        )) ?? []

        var binFiles: [String: URL] = [:]
        var mlmodelcDirs: [String: URL] = [:]

        for item in directoryContents {
            var isDir: ObjCBool = false
            guard fileManager.fileExists(atPath: item.path, isDirectory: &isDir) else { continue }

            if isDir.boolValue {
                if item.pathExtension.lowercased() == "mlmodelc",
                   let base = encoderArtifactBaseName(for: item.lastPathComponent) {
                    mlmodelcDirs[base] = item
                }
                continue
            }

            if item.pathExtension.lowercased() == "bin" {
                let base = (item.lastPathComponent as NSString).deletingPathExtension
                binFiles[base] = item
            }
        }

        var discovered: [Model] = []
        for (base, binURL) in binFiles {
            var files: [ModelFile] = [ModelFile(filename: binURL.lastPathComponent, url: "local", type: "bin")]
            if let mlDir = mlmodelcDirs[base] {
                files.append(ModelFile(filename: mlDir.lastPathComponent, url: "local", type: "mlmodelc"))
            }
            let modelID = "user-\(base)"
            let model = Model(id: modelID, name: base, files: files)
            discovered.append(model)
        }

        if !discovered.isEmpty {
            let existingIDs = Set(availableModels.map { $0.id })
            let newOnes = discovered.filter { !existingIDs.contains($0.id) }
            if !newOnes.isEmpty {
                availableModels.append(contentsOf: newOnes)
            }
        }
    }

    /// Imports a user-provided Whisper model file(s) into the user models directory and returns the created catalog entry.
    /// Accepts a .bin file and optionally additional files (e.g., .zip). Only the .bin is required.
    @discardableResult
    func importUserModel(from urls: [URL]) throws -> Model {
        guard let userDir = userModelsDirectory else {
            throw NSError(domain: "ModelManager", code: 100, userInfo: [NSLocalizedDescriptionKey: "User models directory unavailable"])
        }

        // Identify the primary .bin file
        guard let binURL = urls.first(where: { $0.pathExtension.lowercased() == "bin" }) else {
            throw NSError(domain: "ModelManager", code: 101, userInfo: [NSLocalizedDescriptionKey: "No .bin file selected"])
        }

        let baseName = (binURL.lastPathComponent as NSString).deletingPathExtension
        let newBinName = binURL.lastPathComponent
        let destBinURL = userDir.appendingPathComponent(newBinName)

        // Copy .bin file
        if fileManager.fileExists(atPath: destBinURL.path) {
            // Overwrite existing file with same name
            try fileManager.removeItem(at: destBinURL)
        }
        try fileManager.copyItem(at: binURL, to: destBinURL)

        // Prepare model files list
        var files: [ModelFile] = [ModelFile(filename: newBinName, url: "local", type: "bin")]

        // Optionally copy a Core ML bundle (.mlmodelc directory)
        if let mlmodelcURL = urls.first(where: { url in
            let ext = url.pathExtension.lowercased()
            if ext == "mlmodelc" { return true }
            var isDir: ObjCBool = false
            return fileManager.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue && url.lastPathComponent.lowercased().hasSuffix(".mlmodelc")
        }),
           let artifactBase = encoderArtifactBaseName(for: mlmodelcURL.lastPathComponent),
           artifactBase == baseName {
            let destMLURL = userDir.appendingPathComponent(mlmodelcURL.lastPathComponent)
            if fileManager.fileExists(atPath: destMLURL.path) {
                try? fileManager.removeItem(at: destMLURL)
            }
            try fileManager.copyItem(at: mlmodelcURL, to: destMLURL)
            files.append(ModelFile(filename: mlmodelcURL.lastPathComponent, url: "local", type: "mlmodelc"))
        }

        // Optionally copy a .zip (e.g., encoder assets) if provided
        if let zipURL = urls.first(where: { $0.pathExtension.lowercased() == "zip" }),
           let artifactBase = encoderArtifactBaseName(for: zipURL.lastPathComponent),
           artifactBase == baseName {
            let destZipURL = userDir.appendingPathComponent(zipURL.lastPathComponent)
            if fileManager.fileExists(atPath: destZipURL.path) {
                try? fileManager.removeItem(at: destZipURL)
            }
            try? fileManager.copyItem(at: zipURL, to: destZipURL)
            files.append(ModelFile(filename: zipURL.lastPathComponent, url: "local", type: "zip"))
        }

        // Create model entry and add to catalog
        let modelID = "user-\(baseName)"
        let modelName = baseName
        let model = Model(id: modelID, name: modelName, files: files)

        // Merge into available models (avoid duplicates by id)
        if !availableModels.contains(where: { $0.id == model.id }) {
            availableModels.append(model)
        }

        // Select newly imported model for immediate use
        suppressAutoPrepare = true
        selectedProvider = .whisper
        selectedModelID = model.id
        suppressAutoPrepare = false
        checkAndPrepareSelectedModel()

        // Persist selection; catalog persistence is implicit by scanning user dir on launch
        return model
    }

    func deleteUserModel(id: String) throws {
        guard id.hasPrefix("user-") else {
            throw ModelDeletionError.notAUserModel
        }

        guard let index = availableModels.firstIndex(where: { $0.id == id }) else {
            throw ModelDeletionError.modelNotFound(id)
        }

        guard let userDir = userModelsDirectory else {
            throw ModelDeletionError.userModelsDirectoryUnavailable
        }

        let model = availableModels[index]
        let removedModelWasSelected = (selectedModelID == model.id)

        let removeIfExists: (URL) throws -> Void = { url in
            if self.fileManager.fileExists(atPath: url.path) {
                do {
                    try self.fileManager.removeItem(at: url)
                } catch {
                    throw ModelDeletionError.fileRemovalFailed(path: url.path, underlying: error)
                }
            }
        }

        for fileInfo in model.files {
            try removeIfExists(userDir.appendingPathComponent(fileInfo.filename))

            if fileInfo.type == "zip" {
                let unzippedName = (fileInfo.filename as NSString).deletingPathExtension
                try removeIfExists(userDir.appendingPathComponent(unzippedName))
            }
        }

        availableModels.remove(at: index)

        if removedModelWasSelected {
            suppressAutoPrepare = true

            if let fallback = availableModels.first(where: { !$0.id.hasPrefix("user-") }) ?? availableModels.first {
                selectedModelID = fallback.id
            } else {
                selectedModelID = nil
                isModelReady = false
                currentStatus = "No model selected"
            }

            suppressAutoPrepare = false
        }

        NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)

        if removedModelWasSelected, selectedModelID != nil {
            checkAndPrepareSelectedModel()
        }
    }

    // MARK: - Downloaded Model Inspection & Deletion

    /// Returns the IDs of bundled Whisper models that have any associated on-disk artifact.
    /// Includes unzipped directories for `.zip` entries so orphaned caches (e.g. the
    /// encoder bundle left behind after a partial download) are still discoverable
    /// from "Delete Downloaded Models".
    func downloadedBundledWhisperModelIDs() -> Set<String> {
        guard let dir = modelsDirectory else { return [] }
        var result: Set<String> = []
        for model in availableModels where !model.id.hasPrefix("user-") {
            let hasAnyArtifact = model.files.contains { fileInfo in
                let fileURL = dir.appendingPathComponent(fileInfo.filename)
                if fileManager.fileExists(atPath: fileURL.path) { return true }

                if fileInfo.type == "zip" {
                    let unzippedName = (fileInfo.filename as NSString).deletingPathExtension
                    let unzippedURL = dir.appendingPathComponent(unzippedName)
                    if fileManager.fileExists(atPath: unzippedURL.path) { return true }
                }

                return false
            }

            if hasAnyArtifact {
                result.insert(model.id)
            }
        }
        return result
    }

    /// Returns true if the FluidAudio cache directory exists and contains any entries.
    func isFluidModelDownloaded() -> Bool {
        FluidTranscriptionService.isParakeetModelDownloaded()
    }

    /// Removes the on-disk files for a bundled Whisper model (no effect on user-imported catalog entries).
    func deleteDownloadedBundledWhisperModel(id: String) throws {
        guard let model = availableModels.first(where: { $0.id == id && !$0.id.hasPrefix("user-") }) else {
            throw ModelDeletionError.modelNotFound(id)
        }
        guard let dir = modelsDirectory else {
            throw ModelPreparationError.modelsDirectoryUnavailable
        }

        let removeIfExists: (URL) throws -> Void = { url in
            if self.fileManager.fileExists(atPath: url.path) {
                do {
                    try self.fileManager.removeItem(at: url)
                } catch {
                    throw ModelDeletionError.fileRemovalFailed(path: url.path, underlying: error)
                }
            }
        }

        for fileInfo in model.files {
            try removeIfExists(dir.appendingPathComponent(fileInfo.filename))

            if fileInfo.type == "zip" {
                let unzippedName = (fileInfo.filename as NSString).deletingPathExtension
                try removeIfExists(dir.appendingPathComponent(unzippedName))
            }
        }

        if selectedModelID == id {
            WhisperTranscriptionService.reinitializeContext()
        }
        NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)
    }

    /// Returns true if any Nemotron model cache directory contains downloaded files.
    func isNemotronModelDownloaded() -> Bool {
        NemotronTranscriptionService.Variant.allCases.contains {
            NemotronTranscriptionService.isModelDownloaded($0)
        }
    }

    /// Removes the FluidAudio ASR caches. Models re-download on next use.
    func deleteDownloadedFluidModel() throws {
        try Self.deleteDownloadedFluidModelCaches(
            parakeetDirectories: FluidTranscriptionService.parakeetCacheDirectories(),
            nemotronBaseDirectory: NemotronTranscriptionService.cacheBaseDirectory(),
            cohereDirectories: [CohereTranscriptionService.cacheBaseDirectory()]
        )
        NotificationCenter.default.post(name: .modelManagerDidUpdate, object: self)
    }

    /// Keep filesystem work independent of model preparation and user preferences.
    static func deleteDownloadedFluidModelCaches(
        parakeetDirectories: [URL], nemotronBaseDirectory: URL, cohereDirectories: [URL] = []
    ) throws {
        let directories = parakeetDirectories + cohereDirectories + NemotronTranscriptionService.Variant.allCases.map {
            NemotronTranscriptionService.cacheDirectory(for: $0, baseDirectory: nemotronBaseDirectory)
        }
        let fileManager = FileManager.default

        for dir in directories where fileManager.fileExists(atPath: dir.path) {
            do { try fileManager.removeItem(at: dir) }
            catch { throw ModelDeletionError.fileRemovalFailed(path: dir.path, underlying: error) }
        }
    }

    // MARK: - Model preparation

    private static func prepareFluidModel(_ descriptor: FluidTranscriptionService.ModelDescriptor) async throws {
        if let cohere = descriptor.cohereModel {
            _ = try await CohereTranscriptionService.load(cohere)
        } else if let variant = NemotronTranscriptionService.variant(forModelID: descriptor.id) {
            try await NemotronTranscriptionService.prepareForMenu(variant)
        } else {
            _ = try await FluidTranscriptionService.loadParakeetModel(descriptor)
        }
    }

    func prepareSelectedModelIfNeeded() {
        guard !isModelReady, whisperPreparationTask == nil, fluidPreparationTask == nil,
              downloadProgress == nil else { return }
        checkAndPrepareSelectedModel()
    }

    func checkAndPrepareSelectedModel() {
        let previousFluidTask = fluidPreparationTask
        previousFluidTask?.cancel()
        fluidPreparationID = nil

        if selectedProvider == .gigaam {
            whisperPreparationTask?.cancel()
            whisperPreparationTask = nil
            fluidPreparationTask = nil
            downloadProgress = nil
            // Keep explicit requests for other models available if GigaAM is removed.
            isModelReady = true
            currentStatus = "Ready"
            NotificationCenter.default.post(name: .modelIsReady, object: self)
            return
        }

        if selectedProvider != .whisper {
            let isTinyASR = selectedProvider == .tinyasr
            let providerName = isTinyASR ? "TinyASR" : "FluidAudio"
            whisperPreparationTask?.cancel()
            whisperPreparationTask = nil

            let preparationID = UUID()
            fluidPreparationID = preparationID
            isModelReady = false
            currentStatus = "Preparing \(providerName) model..."
            downloadProgress = nil

            let descriptor = selectedFluidModelDescriptor
            fluidPreparationTask = Task { [weak self] in
                guard let self = self else { return }
                // Let a cancelled download finish before touching either cache again.
                await previousFluidTask?.value
                do {
                    try Task.checkCancellation()
                    if isTinyASR {
                        try await TinyASRService.prepare()
                    } else {
                        try await self.prepareFluidModel(descriptor)
                    }
                    try Task.checkCancellation()
                    await MainActor.run {
                        guard self.fluidPreparationID == preparationID else { return }
                        self.currentStatus = "\(providerName) model ready"
                        self.isModelReady = true
                        self.downloadProgress = nil
                        self.fluidPreparationID = nil
                        self.fluidPreparationTask = nil
                        NotificationCenter.default.post(name: .modelIsReady, object: self)
                    }
                } catch {
                    let cancelled = error is CancellationError || Task.isCancelled
                    await MainActor.run {
                        guard self.fluidPreparationID == preparationID else { return }
                        self.isModelReady = false
                        self.downloadProgress = nil
                        self.fluidPreparationID = nil
                        self.fluidPreparationTask = nil
                        self.currentStatus = cancelled ? "Ready" : "Error preparing \(providerName) model: \(error.localizedDescription)"
                        if !cancelled {
                            NotificationCenter.default.post(name: .modelPreparationFailed, object: self)
                        }
                    }
                }
            }
            return
        }

        guard let targetID = selectedModelID else {
            currentStatus = "No model selected"
            isModelReady = false
            NotificationCenter.default.post(name: .modelPreparationFailed, object: self)
            return
        }

        whisperPreparationTask?.cancel()
        whisperPreparationTask = Task { [weak self] in
            guard let self = self else { return }
            do {
                try Task.checkCancellation()
                _ = try await self.prepareModelForUse(modelID: targetID)
                try Task.checkCancellation()
            } catch {
                if (error is CancellationError) || Task.isCancelled {
                    await MainActor.run {
                        self.downloadProgress = nil
                        self.isModelReady = false
                        self.currentStatus = "Ready"
                    }
                } else {
                    await MainActor.run {
                        self.currentStatus = "Error preparing model: \(error.localizedDescription)"
                        self.isModelReady = false
                        self.downloadProgress = nil
                    }
                }
            }
            await MainActor.run {
                self.whisperPreparationTask = nil
            }
        }
    }

    func prepareModelForUse(modelID requestedModelID: String?) async throws -> (binPath: URL, encoderDir: URL) {
        guard let modelsDir = modelsDirectory else {
            await MainActor.run {
                self.currentStatus = "Error: Cannot prepare model"
                self.isModelReady = false
                self.downloadProgress = nil
                NotificationCenter.default.post(name: .modelPreparationFailed, object: self)
            }
            throw ModelPreparationError.modelsDirectoryUnavailable
        }
        try Task.checkCancellation()

        let trimmedID = requestedModelID?.trimmingCharacters(in: .whitespacesAndNewlines)
        let identifier: String
        if let trimmedID, !trimmedID.isEmpty {
            identifier = trimmedID
        } else if let selectedID = selectedModelID {
            identifier = selectedID
        } else {
            await MainActor.run {
                self.currentStatus = "No model selected"
                self.isModelReady = false
                self.downloadProgress = nil
                NotificationCenter.default.post(name: .modelPreparationFailed, object: self)
            }
            throw ModelPreparationError.noModelSelected
        }

        guard let model = availableModels.first(where: { $0.id == identifier || $0.name.caseInsensitiveCompare(identifier) == .orderedSame }) else {
            await MainActor.run {
                self.currentStatus = "Model '\(identifier)' is not available"
                self.isModelReady = false
                self.downloadProgress = nil
                NotificationCenter.default.post(name: .modelPreparationFailed, object: self)
            }
            throw ModelPreparationError.modelNotFound(identifier)
        }
        // A menu preparation and a request share the same files and URLSession state.
        return try await Self.whisperCacheAccess.withAccess(to: modelsDir.resolvingSymlinksInPath()) {
            try await self.prepareWhisperModel(model, in: modelsDir)
        }
    }

    private func prepareWhisperModel(_ model: Model, in modelsDir: URL) async throws -> (binPath: URL, encoderDir: URL) {
        try Task.checkCancellation()

        await MainActor.run {
            self.suppressAutoPrepare = true
            if self.selectedProvider != .whisper {
                self.selectedProvider = .whisper
            }
            if self.selectedModelID != model.id {
                self.selectedModelID = model.id
            }
            self.suppressAutoPrepare = false
        }

        try Task.checkCancellation()
        if let paths = getPaths(for: model, directory: modelsDir) {
            await markReady(model)
            return paths
        }

        await MainActor.run {
            self.currentStatus = "Preparing \(model.name)..."
            self.downloadProgress = 0
            self.isModelReady = false
        }
        do {
            let directory = try storage(for: model, in: modelsDir)
            if model.id == Self.turboID {
                try await prepareTurbo(in: directory, existingOnly: false)
            }
            for file in model.files {
                try Task.checkCancellation()
                if installed(file, in: directory) { continue }
                guard OfflineQA.configuration == nil else { throw ModelPreparationError.modelVerificationFailed }
                let destination = directory.appendingPathComponent(file.filename)
                if file.url != "local" {
                    guard let remote = URL(string: file.url), remote.scheme == "https" else {
                        throw ModelPreparationError.modelVerificationFailed
                    }
                    try await downloadFile(from: remote, to: destination, modelID: model.id)
                }
                if file.type == "zip" {
                    await MainActor.run {
                        self.currentStatus = "Unzipping \(file.filename)..."
                        self.downloadProgress = nil
                    }
                    try await unzipFile(at: destination, to: directory)
                    guard installed(file, in: directory) else { throw ModelPreparationError.modelVerificationFailed }
                    try fileManager.removeItem(at: destination)
                }
            }
            try Task.checkCancellation()
            guard let paths = getPaths(for: model, directory: directory) else {
                throw ModelPreparationError.modelVerificationFailed
            }
            await markReady(model)
            return paths
        } catch {
            await MainActor.run {
                guard self.selectedProvider == .whisper, self.selectedModelID == model.id else { return }
                self.currentStatus = "Error preparing model: \(error.localizedDescription)"
                self.downloadProgress = nil
                self.isModelReady = false
                NotificationCenter.default.post(name: .modelPreparationFailed, object: self)
            }
            throw error
        }
    }

    @MainActor private func markReady(_ model: Model) {
        guard selectedProvider == .whisper, selectedModelID == model.id else { return }
        currentStatus = "Model '\(model.name)' is ready."
        downloadProgress = nil
        isModelReady = true
        NotificationCenter.default.post(name: .modelIsReady, object: self)
    }

    /// A launch check must never select an inactive model or install a missing one.
    func refreshInstalledTurbo() async throws {
        guard let directory = modelsDirectory,
              fileManager.fileExists(atPath: directory.appendingPathComponent(turbo.filename).path) else { return }
        try await prepareTurbo(in: directory, existingOnly: true)
    }

    private func prepareTurbo(in directory: URL, existingOnly: Bool) async throws {
        let offline = OfflineQA.configuration != nil && downloadWeights == nil
        _ = try await turbo.prepare(in: directory, offline: offline, existingOnly: existingOnly) { [self] remote, staging in
            if let downloadWeights {
                try await downloadWeights(remote, staging)
            } else {
                try await downloadFile(from: remote, to: staging, modelID: Self.turboID, limit: turbo.bytes)
            }
        }
    }

    func localWhisperPaths(modelID: String) -> (binPath: URL, encoderDir: URL)? {
        guard let model = availableModels.first(where: { $0.id == modelID }), let directory = modelsDirectory else {
            return nil
        }
        return getPaths(for: model, directory: directory)
    }

    private func storage(for model: Model, in directory: URL) throws -> URL {
        guard model.id.hasPrefix("user-") else { return directory }
        guard let userModelsDirectory else { throw ModelPreparationError.modelsDirectoryUnavailable }
        return userModelsDirectory
    }

    private func installed(_ file: ModelFile, in directory: URL) -> Bool {
        let url = directory.appendingPathComponent(file.filename)
        if file.type == "bin" {
            guard let info = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]) else { return false }
            return info.isRegularFile == true && (info.fileSize ?? 0) > 0
        }
        let extracted = file.type == "zip" ? url.deletingPathExtension() : url
        return (try? fileManager.contentsOfDirectory(atPath: extracted.path).isEmpty) == false
    }

    private func getPaths(for model: Model, directory: URL) -> (binPath: URL, encoderDir: URL)? {
        guard let base = try? storage(for: model, in: directory),
              model.id != Self.turboID || turbo.isVerified(in: base),
              let bin = model.files.first(where: { $0.type == "bin" }),
              model.files.allSatisfy({ installed($0, in: base) }) else { return nil }
        let encoder = model.files.first { $0.type == "zip" || $0.type == "mlmodelc" }
        let bundle = encoder.map { file in
            let url = base.appendingPathComponent(file.filename)
            return file.type == "zip" ? url.deletingPathExtension() : url
        }
        return (base.appendingPathComponent(bin.filename), bundle ?? base)
    }

    private func downloadFile(from url: URL, to destination: URL, modelID: String, limit: Int? = nil) async throws {
        let progress = DownloadProgress(limit: limit) { [weak self] fraction in
            guard let self, self.selectedProvider == .whisper, self.selectedModelID == modelID,
                  self.downloadProgress != nil else { return }
            self.downloadProgress = fraction
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 60
        let (temporary, response) = try await URLSession.shared.download(for: request, delegate: progress)
        defer { try? fileManager.removeItem(at: temporary) }
        try Task.checkCancellation()
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let size = try temporary.resourceValues(forKeys: [.fileSizeKey]).fileSize, size > 0,
              limit == nil || limit == size else { throw ModelPreparationError.modelVerificationFailed }
        if fileManager.fileExists(atPath: destination.path) {
            _ = try fileManager.replaceItemAt(destination, withItemAt: temporary)
        } else {
            try fileManager.moveItem(at: temporary, to: destination)
        }
    }

    private final class DownloadProgress: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
        private let limit: Int?
        private let report: @MainActor @Sendable (Double) -> Void
        private var percent = -1

        init(limit: Int?, report: @escaping @MainActor @Sendable (Double) -> Void) {
            self.limit = limit
            self.report = report
        }

        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                        didFinishDownloadingTo location: URL) {}

        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData: Int64,
                        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
            let total = limit.map(Int64.init) ?? totalBytesExpectedToWrite
            if let limit, totalBytesWritten > limit { downloadTask.cancel(); return }
            guard total > 0 else { return }
            let fraction = min(1, Double(totalBytesWritten) / Double(total))
            let next = Int(fraction * 100)
            if next != percent {
                percent = next
                Task { @MainActor in report(fraction) }
            }
        }
    }

    private func unzipFile(at archive: URL, to directory: URL) async throws {
        try await Task.detached(priority: .userInitiated) {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
            process.arguments = ["-oq", archive.path, "-d", directory.path]
            try process.run()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { throw ModelPreparationError.modelVerificationFailed }
        }.value
    }

    func getPathsForSelectedModel() -> (binPath: URL, encoderDir: URL)? {
        guard let selectedID = selectedModelID,
              let model = availableModels.first(where: { $0.id == selectedID }),
              let modelsDir = modelsDirectory else {
            return nil
        }

        return getPaths(for: model, directory: modelsDir)
    }
}
