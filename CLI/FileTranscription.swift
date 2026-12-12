import Foundation
import Vapor

enum FileTranscription {
    static func register(on app: Application, decoder: TinyASRDecoder) {
        FileTranscriptionRequest.register(on: app) { request, input, lease in
            guard TinyASRService.matches(input.model ?? TinyASRService.id) else {
                throw Abort(.notFound, reason: "The requested model is not available")
            }
            let language = try input.tinyASRLanguage()
            let samples: [Float]
            do {
                samples = try input.file.data.withUnsafeReadableBytes(WaveAudio.decode(bytes:))
            } catch WaveAudio.Failure.tooLong {
                throw Abort(.payloadTooLarge, reason: WaveAudio.Failure.tooLong.localizedDescription)
            } catch let error as WaveAudio.Failure {
                throw Abort(.badRequest, reason: "TinyASR requires a valid audio file. " + error.localizedDescription)
            }
            return try await input.tinyASRResponse(request, lease: lease) { emit in
                try await decoder.decode(samples, language: language, emit: emit)
                return Double(samples.count) / AudioFileLimits.targetRate
            }
        }
    }
}
