import Foundation

enum RecognitionRuntime {
    static let root: URL? = {
        guard let path = ProcessInfo.processInfo.environment["WHISPER_RUNTIME_DIR"], path.hasPrefix("/") else { return nil }
        let root = URL(fileURLWithPath: path, isDirectory: true)
        return FileManager.default.isExecutableFile(atPath: root.appendingPathComponent("venv/bin/python").path)
            ? root : nil
    }()

    static func has(_ files: [String], in root: URL) -> Bool {
        files.allSatisfy { FileManager.default.isReadableFile(atPath: root.appendingPathComponent($0).path) }
    }
}
