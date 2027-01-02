# OpenAI Realtime transcription WebSocket subset

For applications using the [OpenAI GA Realtime transcription wire format](https://developers.openai.com/api/docs/guides/realtime-transcription),
WhisperServer offers a local **one-turn, manual-commit, final-only** subset.
Connect to `ws://localhost:12017/v1/realtime?intent=transcription`. Use the usual
LAN bearer key if the server requires one. Direct browser connections follow the
same loopback-origin restriction as the native WebSocket. The native
`/v1/audio/transcriptions/live` protocol is unchanged, with 16 kHz binary PCM
and [optional TinyASR speaker updates](tinyasr.md#live-speaker-labels).

1. Read `session.created`.
2. Send `session.update` with the following shape and read `session.updated`.
   Use a **local** model ID available for live audio in `GET /v1/models`.
   Cohere Nano and Nemotron download missing assets automatically on the first audio append.
   TinyASR bundles dedicated English and the original English/Russian/Ukrainian model. Explicit English uses the new model; the automatic multilingual live session keeps the original shared model. Other selected language packs download on demand. GigaAM requires its running local worker.
   Only the format shown is supported;
   the format may be omitted to use the same default.
3. Send `input_audio_buffer.append` JSON text messages with an `audio` string
   containing base64 **24 kHz mono signed PCM16 little-endian** samples (no WAV header).
   Each message can hold at most 500 ms; 20–100 ms at recording pace is recommended.
   The server converts the sample rate continuously across packet boundaries and
   begins local recognition as audio arrives. In a cold session, audio queues while
   the model loads. The cold startup window is at most 10 minutes; its pending
   queue is limited to 9 MiB of JSON and 6,144 frames, sized for one 120-second turn
   at the recommended packet sizes. There is no per-message acknowledgment.
4. Send `{"type":"input_audio_buffer.commit"}` once after 100 ms to 120 seconds
   of audio. The server acknowledges the commit with an item ID, sends
   `conversation.item.added`, then one `conversation.item.input_audio_transcription.completed`
   or `.failed` for the item and closes. Successful usage reports actual audio seconds,
   not OpenAI billable tokens. The server finishes the active recognizer on commit,
   rather than starting from the beginning. It does not publish engine partial
   hypotheses here, since those can be revised.

```json
{
  "type": "session.update",
  "session": {
    "type": "transcription",
    "audio": {
      "input": {
        "format": { "type": "audio/pcm", "rate": 24000 },
        "transcription": { "model": "tinyasr", "language": "en" },
        "turn_detection": null
      }
    }
  }
}
```

All server events have an `event_id`. Request errors are `error` events, which
carry the explicit client event ID in `error.event_id` when supplied. Close
without a final event is not success. Server VAD, noise reduction, prompts,
OpenAI-hosted model IDs, speech generation, responses, conversation history
or multiple turns, WebRTC, ephemeral credentials, and the older Beta
`transcription_session.update` event are not implemented. Use native live for
replaceable text while audio is arriving.

If the engine cannot start or cannot continue before commit, the server sends an
`error` and closes the socket instead of accepting more audio. A recognition
failure after commit uses `conversation.item.input_audio_transcription.failed`.
