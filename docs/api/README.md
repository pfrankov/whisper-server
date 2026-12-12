# WhisperServer transcription API artifacts

- [OpenAPI 3.1](whisper-server.openapi.json): HTTP requests, responses, content types, and links to the live event types. Use it to generate an HTTP client or TypeScript types.
- [JSON Schema 2020-12](whisper-server-events.schema.json): Validate individual decoded event messages. Use the root schema for file transcription SSE, or select `#/$defs/TranscriptionSSEEvent`, `#/$defs/LegacyLiveFinish`, `#/$defs/LegacyLiveServerEvent`, `#/$defs/RealtimeClientEvent`, or `#/$defs/RealtimeServerEvent` as the entry point.

Both JSON files are standalone and their references are local. For TypeScript types:

```sh
npx openapi-typescript docs/api/whisper-server.openapi.json -o whisper-server-api.d.ts
```

OpenAPI generators do not implement SSE or WebSocket handling from these schemas. For SSE, parse each event's `data:` as JSON and validate that object, not the stream or frame. For WebSockets, use the matching direction's schema for JSON messages only. The native live endpoint's binary audio frames are a separate contract.

Use an OpenAI client with `base_url` pointed at the server's `/v1` and a model ID reported by `GET /v1/models`. Check the model's capabilities before using response formats, timestamps, or streaming. Realtime transcription is a one-turn manual WebSocket subset: mono PCM16LE at 24 kHz, no VAD, and a final transcript after commit. This does not replace the native binary live endpoint. The schemas describe message shapes, not message ordering or sample counts; those constraints are documented on the relevant operations and event types.

In the console server, loaded models include optional `device` and `backend` fields
in the catalog and status responses. Use `mode=live` for a live session. An unloaded
model has no selected device. Clients should allow these fields to be absent.

## Updating and releasing

Run from the repository root:

```sh
python3 scripts/generate_asr_api_schema.py
python3 scripts/generate_asr_api_schema.py --check --validate
```

The optional validation step uses Python's `jsonschema` package. When preparing a release, attach both JSON files from that release's tag as separate assets under their existing filenames. Do not copy schemas from a newer branch into an older release.
