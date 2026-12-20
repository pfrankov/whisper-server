/// The transport works with model descriptors, not platform SDK types.
struct LiveModel: Sendable {
    let id: String
    let heavy: Bool
    let downloadsMissingAssets: Bool
    let checkAvailability: @Sendable () -> Bool
    let createSession: @Sendable () async throws -> any LiveASRSession

    var available: Bool { checkAvailability() }
}

struct LiveModelCatalog: Sendable {
    let defaultModelID: String
    let resolve: @Sendable (_ model: String?, _ language: String?, _ diarize: Bool) throws -> LiveModel
}
