import Vapor

/// REST response model for GET /v1/models
struct APIModelListResponse: Content {
    let object: String
    let data: [APIModelResource]
    let defaults: ASRModelReadiness.Defaults
    let stream_event_formats: [String]
}

/// Individual model descriptor for API responses
struct APIModelResource: Content {
    let id: String
    let object: String
    let ownedBy: String
    let created: Int
    let provider: String
    let name: String
    let type: String
    let aliases: [String]?
    let supportsStreaming: Bool
    let supportsLiveStreaming: Bool
    let capabilities: ASRAPICapabilities
    let isDefault: Bool?
    var device: String?
    var backend: String?

    enum CodingKeys: String, CodingKey {
        case id
        case object
        case ownedBy = "owned_by"
        case created
        case provider
        case name
        case type
        case aliases
        case supportsStreaming = "supports_streaming"
        case supportsLiveStreaming = "supports_live_streaming"
        case capabilities
        case isDefault = "default"
        case device, backend
    }

    static func tiny(isDefault: Bool) -> Self {
        Self(
            id: TinyASRService.id, object: "model", ownedBy: "tinyasr", created: 0,
            provider: "tinyasr", name: TinyASRService.name,
            type: "audio.transcription", aliases: [TinyASRService.alias, TinyASRService.transcriptionAlias, TinyASRService.diarizationAlias], supportsStreaming: true,
            supportsLiveStreaming: true,
            capabilities: .tiny,
            isDefault: isDefault
        )
    }
}
