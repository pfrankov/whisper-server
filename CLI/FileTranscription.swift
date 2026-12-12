import Foundation
import Vapor

enum FileTranscription {
    static func register(on app: Application, decoder: TinyASRDecoder, engine: CPURecognition, selected: FileModel) {
        FileTranscriptionRequest.register(on: app) { request, input, lease in
            guard let model = FileModel(id: input.model ?? selected.rawValue) else {
                throw Abort(.notFound, reason: "The requested model is not available")
            }
            try model.capabilities.validate(
                format: input.format, stream: input.streaming, diarize: input.diarize, prompt: input.prompt
            )
            do { try model.validate(language: input.language, prompt: input.prompt) }
            catch { throw Abort(.badRequest, reason: error.localizedDescription) }

            let samples: [Float]
            do {
                samples = try await AudioInput.decode(Data(buffer: input.file.data))
            } catch WaveAudio.Failure.tooLong {
                throw Abort(.payloadTooLarge, reason: WaveAudio.Failure.tooLong.localizedDescription)
            } catch is WaveAudio.Failure {
                throw Abort(.badRequest, reason: "Expected a valid audio file in a supported format.")
            }
            if model != .tinyASR {
                do { try await engine.prepare(model) }
                catch is CancellationError { throw CancellationError() }
                catch { throw Abort(.serviceUnavailable, reason: "Could not load the requested model") }
            }
            let language = input.language
            let prompt = input.prompt
            return try await input.fileResponse(request, lease: lease) { emit in
                if model == .tinyASR {
                    guard let parsed = TinyASRDecoder.Language.parse(language) else {
                        throw Abort(.badRequest, reason: "Invalid TinyASR language")
                    }
                    try await decoder.decode(samples, language: parsed, emit: emit)
                } else {
                    let segments = try await engine.recognize(samples, model: model, language: language, prompt: prompt)
                    for segment in segments {
                        try Task.checkCancellation()
                        try await emit(.init(text: segment.text, start: segment.startTime, end: segment.endTime))
                    }
                }
                return Double(samples.count) / AudioFileLimits.targetRate
            }
        }
    }
}
