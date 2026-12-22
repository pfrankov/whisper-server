import Foundation
import Vapor

enum FileTranscription {
    static func register(on app: Application, decoder: TinyASRDecoder, engine: RecognitionEngine, selected: FileModel) {
        FileTranscriptionRequest.register(on: app) { request, input, lease in
            guard let model = FileModel(id: input.model ?? selected.rawValue) else {
                throw Abort(.notFound, reason: "The requested model is not available")
            }
            if model.tinyProfile == nil && input.tinyOptions {
                throw Abort(.badRequest, reason: "Known speakers, keywords, languages and word timestamps require TinyASR")
            }
            try model.capabilities.validate(
                format: input.format, stream: input.streaming, diarize: input.diarize, prompt: input.prompt
            )
            do { try model.validate(language: input.language, prompt: input.prompt) }
            catch { throw Abort(.badRequest, reason: error.localizedDescription) }

            if model == .gigaAM, input.file.data.readableBytes > GigaAMTranscriptionService.maximumUploadBytes {
                throw Abort(.payloadTooLarge, reason: "GigaAM supports uploads up to 32 MiB.")
            }
            let samples: [Float]
            do {
                samples = try await AudioInput.decode(Data(buffer: input.file.data), model: model)
            } catch WaveAudio.Failure.tooLong {
                if model.maximumSeconds == 600 {
                    throw Abort(.badRequest, reason: "This model supports up to 10 minutes.")
                }
                throw Abort(.payloadTooLarge, reason: WaveAudio.Failure.tooLong.localizedDescription)
            } catch is WaveAudio.Failure {
                throw Abort(.badRequest, reason: "Expected a valid audio file in a supported format.")
            }
            if let profile = model.tinyProfile {
                return try await input.tinyResponse(request, lease: lease, samples: samples, decoder: decoder, profile: profile) { reference in
                    try await AudioInput.decode(reference.data, model: .tinyASR, maximumSeconds: 10)
                }
            }
            if model == .gigaAM {
                guard GigaAMTranscriptionService.available else {
                    throw Abort(.serviceUnavailable, reason: "Start the GigaAM worker first")
                }
                if input.streaming {
                    return OpenAIAudioWire.stream(request, cleanup: lease.release) { emit in
                        let text = try await GigaAMTranscriptionService.recognize(samples) { try await emit(.delta($0)) }
                        return .init(text: text)
                    }
                }
                let text: String
                do { text = try await GigaAMTranscriptionService.recognize(samples) { _ in } }
                catch is CancellationError { throw CancellationError() }
                catch { throw Abort(.serviceUnavailable, reason: "GigaAM worker unavailable") }
                guard let body = input.format == .json ? OpenAIAudioWire.jsonString(["text": text]) : text else {
                    throw Abort(.internalServerError)
                }
                return input.format.response(body: body)
            }
            do { try await engine.prepare(model, language: input.language) }
            catch is CancellationError { throw CancellationError() }
            catch { throw Abort(.serviceUnavailable, reason: "Could not load the requested model") }
            if input.diarize {
                if input.streaming {
                    return OpenAIAudioWire.stream(request, cleanup: lease.release) { emit in
                        let result = try await SpeakerRecognition.recognize(samples, model: model, engine: engine).wire
                        for segment in result.segments { try await emit(.segment(segment)) }
                        return .init(text: result.text, speakerStatus: result.speaker_segments_status)
                    }
                }
                let result = try await SpeakerRecognition.recognize(samples, model: model, engine: engine)
                return input.format.response(body: try result.render(input.format))
            }
            let language = input.language
            let prompt = input.prompt
            return try await input.fileResponse(request, lease: lease) { emit in
                if model == .unified && input.streaming {
                    try await engine.recognizeWindows(samples, model: model, seconds: 8) { segment in
                        try await emit(.init(text: segment.text, start: segment.startTime, end: segment.endTime))
                    }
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
