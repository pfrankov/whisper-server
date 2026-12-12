extension OpenAIAudioWire {
    static func diarized(_ result: FluidTranscriptionService.TranscriptionResult) -> Diarized {
        diarized(
            text: result.text, duration: result.duration, segments: result.speakerSegments.map {
                .init(speakerID: $0.speakerId, start: $0.startTime, end: $0.endTime, text: $0.text)
            }
        )
    }
}
