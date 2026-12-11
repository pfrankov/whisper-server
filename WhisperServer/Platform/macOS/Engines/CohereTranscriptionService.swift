import AVFoundation
import CoreML
import FluidAudio
import Foundation

enum CohereTranscriptionService {
    enum Failure: Error {
        case unsupportedLanguage
        case invalidAudio
    }

    private static let loads = FluidTranscriptionService.ModelLoadGate<CoherePipeline.LoadedModels>()
    private static let maximumDuration: TimeInterval = 10 * 60

    static func cacheBaseDirectory() -> URL {
        NemotronTranscriptionService.cacheBaseDirectory()
            .appendingPathComponent("Cohere", isDirectory: true)
    }

    static func cacheDirectory(
        for model: CohereAsrConfig.Model, baseDirectory: URL = cacheBaseDirectory()
    ) -> URL {
        baseDirectory.appendingPathComponent(model.repo.folderName, isDirectory: true)
    }

    static func isCached(
        _ model: CohereAsrConfig.Model, baseDirectory: URL = cacheBaseDirectory()
    ) -> Bool {
        let directory = cacheDirectory(for: model, baseDirectory: baseDirectory)
        return ModelNames.CohereTranscribe.requiredModels.allSatisfy {
            hasLocalAsset(at: directory.appendingPathComponent($0))
        }
    }

    /// Check the local compiled bundle marker (or plain vocabulary file).
    /// A positive probe does not replace Core ML model validation on load.
    static func hasLocalAsset(at url: URL) -> Bool {
        let file = url.pathExtension == "mlmodelc" ? url.appendingPathComponent("coremldata.bin") : url
        guard let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        else { return false }
        return values.isRegularFile == true && (values.fileSize ?? 0) > 0
    }

    static func load(_ model: CohereAsrConfig.Model) async throws -> CoherePipeline.LoadedModels {
        let base = cacheBaseDirectory()
        let directory = cacheDirectory(for: model, baseDirectory: base)
        return try await loads.load(at: directory) {
            try await ModelHub.loadWithRecovery(
                model.repo, directory: base, requiredFiles: ModelNames.CohereTranscribe.requiredModels
            ) {
                try await CoherePipeline.loadModels(
                    encoderDir: directory, decoderDir: directory, vocabDir: directory, model: model,
                    // Full is already FP16: allow GPU placement when Core ML cannot use the ANE.
                    // Keep the quantized Nano encoder on the upstream CPU/ANE path.
                    encoderComputeUnits: model == .transcribe2 ? .all : nil
                )
            }
        }
    }

    static func language(for code: String?) throws -> CohereAsrConfig.Language? {
        let normalized = code?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if normalized.isEmpty || normalized == "auto" { return nil }
        let base = normalized.split(separator: "-", omittingEmptySubsequences: false).first
        guard let base, let language = CohereAsrConfig.Language(rawValue: String(base)) else {
            throw Failure.unsupportedLanguage
        }
        return language
    }

    static func transcribe(
        _ audio: URL, model: CohereAsrConfig.Model, language: CohereAsrConfig.Language?,
        includeDiarization: Bool
    ) async throws -> FluidTranscriptionService.TranscriptionResult {
        let samples: [Float]
        do {
            let file = try AVAudioFile(forReading: audio)
            let sampleRate = file.processingFormat.sampleRate
            guard sampleRate > 0, file.length > 0, Double(file.length) / sampleRate <= maximumDuration else {
                throw Failure.invalidAudio
            }
            samples = try AudioConverter().resampleAudioFile(audio)
        } catch {
            throw Failure.invalidAudio
        }
        guard !samples.isEmpty, Double(samples.count) / Double(CohereAsrConfig.sampleRate) <= maximumDuration else {
            throw Failure.invalidAudio
        }

        let models = try await load(model)
        let pipeline = CoherePipeline()
        let result = try await pipeline.transcribeLong(
            audio: samples, models: models, language: language, skipSilentWindows: true
        )
        let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        let sampleRate = Double(CohereAsrConfig.sampleRate)
        let duration = Double(samples.count) / sampleRate
        var speakerSegments: [FluidTranscriptionService.SpeakerSegment] = []
        if includeDiarization, !text.isEmpty {
            speakerSegments = try await optionalDiarization {
                var speakerSegments: [FluidTranscriptionService.SpeakerSegment] = []
                let turns = try await FluidTranscriptionService.detectSpeakerTurns(samples: samples)
                // Core ML Cohere does not return word timings. Decode each actual
                // speaker interval without inventing timestamps for the full text.
                for turn in turns.sorted(by: { $0.startTimeSeconds < $1.startTimeSeconds }) {
                    let start = Double(turn.startTimeSeconds)
                    let end = Double(turn.endTimeSeconds)
                    guard start.isFinite, end.isFinite else { continue }
                    let lower = Int(min(duration, max(0, start)) * sampleRate)
                    let upper = min(samples.count, Int((min(duration, max(0, end)) * sampleRate).rounded(.up)))
                    guard upper > lower else { continue }
                    try Task.checkCancellation()
                    let turnResult = try await pipeline.transcribeLong(
                        audio: Array(samples[lower..<upper]), models: models, language: language,
                        skipSilentWindows: true
                    )
                    let turnText = turnResult.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !turnText.isEmpty else { continue }
                    speakerSegments.append(.init(
                        speakerId: String(describing: turn.speakerId), startTime: Double(lower) / sampleRate,
                        endTime: Double(upper) / sampleRate, text: turnText
                    ))
                }
                return speakerSegments
            }
        }
        return .init(text: text, segments: [], duration: duration, speakerSegments: speakerSegments)
    }

    // A nonessential speaker pass must not turn a completed transcript into a failure.
    static func optionalDiarization(
        _ detect: () async throws -> [FluidTranscriptionService.SpeakerSegment]
    ) async throws -> [FluidTranscriptionService.SpeakerSegment] {
        do {
            try Task.checkCancellation()
            let segments = try await detect()
            try Task.checkCancellation()
            return segments
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            try Task.checkCancellation()
            print("⚠️ Cohere diarization failed: \(error)")
            return []
        }
    }
}
