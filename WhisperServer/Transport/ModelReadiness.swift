import Vapor

/// Inspect the selected inference path without sending audio or loading a model.
enum ASRModelReadiness {
    enum Mode: String, Codable { case batch, fileStream = "file_stream", live }
    enum Availability: String, Codable { case local, missing }

    struct Defaults: Content {
        let batch: String?
        let fileStream: String?
        let live: String

        enum CodingKeys: String, CodingKey {
            case batch, fileStream = "file_stream", live
        }
    }

    struct Options: Content {
        let model: String?
        let mode: Mode?
        let language: String?
        let diarize: Bool?
    }

    struct Status: Content {
        let model: String
        let mode: Mode
        let availability: Availability
        let resident: Bool?
        var device: String?
        var backend: String?
    }
}
