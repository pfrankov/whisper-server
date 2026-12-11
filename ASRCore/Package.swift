// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "WhisperASRCore",
    products: [.library(name: "WhisperASRCore", targets: ["WhisperASRCore"])],
    targets: [
        .target(name: "WhisperASRCore"),
        .testTarget(name: "WhisperASRCoreTests", dependencies: ["WhisperASRCore"]),
    ]
)
