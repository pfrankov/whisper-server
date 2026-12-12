import CWhisper

enum ComputeBackend: String, Sendable {
    case cpu, metal, mps, cuda, rocm, vulkan

    var device: String { self == .cpu ? "cpu" : "gpu" }

    /// Probe lazily, after the model file passes verification. TinyASR never needs ggml.
    static let native: (backend: Self, ordinal: Int32) = {
        var ordinal: Int32 = 0
        guard let name = whisper_server_gpu(&ordinal) else { return (.cpu, 0) }
        switch String(cString: name) {
        case "MTL": return (.metal, ordinal)
        case "CUDA": return (.cuda, ordinal)
        case "Vulkan": return (.vulkan, ordinal)
        case "ROCm": return (.rocm, ordinal)
        default: return (.cpu, 0)
        }
    }()
}
