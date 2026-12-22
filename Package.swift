// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "WhisperServer",
    platforms: [.macOS(.v27)],
    products: [.executable(name: "whisper-server", targets: ["WhisperServerCLI"])],
    dependencies: [
        .package(url: "https://github.com/swift-server/async-http-client.git", exact: "1.26.1"),
        .package(url: "https://github.com/vapor/vapor.git", exact: "4.115.0"),
        .package(url: "https://github.com/apple/swift-nio.git", exact: "2.103.0"),
        .package(url: "https://github.com/apple/swift-crypto.git", exact: "3.15.1")
    ],
    targets: [
        .systemLibrary(name: "CWhisper", path: "CWhisper"),
        .systemLibrary(name: "TinyASR", path: "ThirdParty/TinyASR/include"),
        .executableTarget(
            name: "WhisperServerCLI",
            dependencies: [
                "TinyASR", "CWhisper",
                .product(name: "AsyncHTTPClient", package: "async-http-client"),
                .product(name: "Vapor", package: "vapor"),
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
                .product(name: "NIOWebSocket", package: "swift-nio"),
                .product(name: "Crypto", package: "swift-crypto")
            ],
            path: ".",
            exclude: [
                "CWhisper", "AGENTS.md", "ASRCore/Package.swift", "ASRCore/Tests", "CLITests", "docs", "examples",
                "GenerateAppIcon.sh", "GenerateAppIcon.swift", "icon.png", "jfk.wav", "LICENSE",
                "README.md", "scripts", "TESTING.md", "Tests", "ThirdParty", "WhisperServer.xcodeproj",
                "WhisperServerTests", "test_api.sh", "test_api_lan.sh", "WhisperServer/Platform",
                "WhisperServer/BuildPhases", "WhisperServer/Info.plist", "WhisperServer/Models.json",
                "WhisperServer/Assets.xcassets", "WhisperServer/Preview Content",
                "WhisperServer/WhisperServer.entitlements", "WhisperServer/WhisperServerRelease.entitlements",
                "WhisperServer/ASRModelReadiness.swift", "WhisperServer/ModelManager.swift",
                "WhisperServer/ModelObserver.swift", "WhisperServer/ServerCoordinator.swift",
                "WhisperServer/VaporServer.swift", "WhisperServer/WhisperNotifications.swift"
            ],
            sources: ["CLI", "ASRCore/Sources/WhisperASRCore", "WhisperServer/Transport", "WhisperServer/Engines"],
            linkerSettings: [
                .linkedLibrary("tinyasr"),
                .linkedLibrary("whisper", .when(platforms: [.macOS])),
                .linkedLibrary("parakeet", .when(platforms: [.macOS])),
                .linkedLibrary("ggml", .when(platforms: [.macOS])),
                .linkedLibrary("ggml-cpu", .when(platforms: [.macOS])),
                .linkedLibrary("ggml-base", .when(platforms: [.macOS])),
                .linkedLibrary("c++", .when(platforms: [.macOS])),
                .linkedLibrary("ggml-metal", .when(platforms: [.macOS])),
                .linkedFramework("CoreGraphics", .when(platforms: [.macOS])),
                .linkedFramework("Metal", .when(platforms: [.macOS])),
                .linkedFramework("MetalKit", .when(platforms: [.macOS])),
                .linkedFramework("Accelerate", .when(platforms: [.macOS]))
            ]
        ),
        .testTarget(name: "CLITests", dependencies: ["WhisperServerCLI"], path: "CLITests")
    ],
    swiftLanguageModes: [.v5]
)
