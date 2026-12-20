//
//  WhisperServerApp.swift
//  WhisperServer
//
//  Created by Frankov Pavel on 24.03.2025.
//

import SwiftUI
#if DEBUG
import FluidAudio
#endif

@main
struct WhisperServerApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    
    var body: some Scene {
        Settings {
            EmptyView()
        }
    }
}

/// Lightweight application delegate coordinating specialized services
final class AppDelegate: NSObject, NSApplicationDelegate {
    // MARK: - Properties
    
    private let modelManager: ModelManager
    private let serverCoordinator: ServerCoordinator
    private let menuBarService: MenuBarService?
    private let modelObserver: ModelObserver?
    
    override init() {
        let qa = OfflineQA.configuration
        let models = ModelManager()
        modelManager = models
        serverCoordinator = ServerCoordinator(modelManager: models, port: qa?.port ?? 12017)
        menuBarService = qa == nil ? MenuBarService(modelManager: models) : nil
        modelObserver = qa == nil ? ModelObserver(modelManager: models) : nil
        
        super.init()
        
        guard let menuBarService, let modelObserver else { return }

        // Wire up dependencies
        menuBarService.setServerCoordinator(serverCoordinator)
        serverCoordinator.setMenuBarService(menuBarService)
        modelObserver.setMenuBarService(menuBarService)
    }
    
    // MARK: - Application Lifecycle
    
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Make app appear only in menu bar (no dock icon)
        NSApp.setActivationPolicy(.accessory)
        
        // Check DEBUG flag status
        #if DEBUG
        print("✅ DEBUG mode is ACTIVE")
        #else
        print("❌ DEBUG mode is INACTIVE (Release build)")
        #endif
        
        // Offline QA has no menu, observers or launch-at-login interactions.
        if OfflineQA.configuration != nil {
            serverCoordinator.startServer()
            return
        }

        Task(priority: .utility) {
            do {
                try await modelManager.refreshInstalledTurbo()
            } catch {
                // Keep the cache intact. A subsequent explicit request will retry.
                print("Whisper Turbo update deferred: \(error.localizedDescription)")
            }
        }

        // Initialize services
        menuBarService?.setupMenuBar()
        modelObserver?.updateUIForModelPreparation()
        serverCoordinator.startServer()
    }
    
    func applicationWillTerminate(_ notification: Notification) {
        serverCoordinator.handleApplicationTermination()
    }
}


/// Test-only configuration. Release builds ignore the environment completely.
enum OfflineQA {
    struct Configuration {
        let port: Int
        let fluidModels: URL?
    }

    static let configuration: Configuration? = {
        #if DEBUG
        let environment = ProcessInfo.processInfo.environment
        guard let rawPort = environment["WHISPERSERVER_QA_PORT"] else { return nil }
        guard let port = Int(rawPort), (1024...65535).contains(port), port != 12017,
              let bundleID = Bundle.main.bundleIdentifier,
              bundleID == "pfrankov.WhisperServer.OfflineQA"
                || bundleID.hasPrefix("pfrankov.WhisperServer.OfflineQA.") else {
            fatalError("Offline QA requires a separate OfflineQA bundle ID and an alternate port")
        }
        let models = environment["WHISPERSERVER_QA_FLUID_MODELS"].map { path in
            var directory: ObjCBool = false
            guard path.hasPrefix("/"), FileManager.default.fileExists(atPath: path, isDirectory: &directory),
                  directory.boolValue else {
                fatalError("WHISPERSERVER_QA_FLUID_MODELS must name an existing absolute directory")
            }
            return URL(fileURLWithPath: path, isDirectory: true).resolvingSymlinksInPath()
        }
        // Must be set before model preparation or construction of the server.
        ModelHub.offlineMode = true
        return Configuration(port: port, fluidModels: models)
        #else
        return nil
        #endif
    }()
}
