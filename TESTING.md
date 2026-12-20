# WhisperServer — Testing Guide (Simple)

## Headless server on Linux and macOS

Follow the [build prerequisites](docs/portability.md), then run `./scripts/build_headless.sh --test`.
This builds the native TinyASR engine, checks the command line and WAV reader, starts a
temporary loopback server without a display and sends real audio to the HTTP, SSE and
WebSocket routes. No desktop app or running server is required.

To check a release build, run `./scripts/build_headless.sh` and then
`python3 scripts/test_headless.py .build/headless/whisper-server --models .build/headless/TinyASRModels`.

## macOS desktop app
1) Start the app (menu bar) and wait until the server is ready at http://localhost:12017
2) Put a small audio file in the project root (for example `jfk.wav`)
3) Run the test script: `./test_api.sh`

## Requirements
- macOS 27.0 or newer (Apple Silicon only)
- WhisperServer is running (menu bar app) on `http://localhost:12017`
- At least one model is available/selected (the app can download models automatically)
- Test audio file in the repo root
  - If you don’t have it, download: `curl -O https://github.com/openai/whisper/raw/main/tests/jfk.wav`

## What the tests cover
- Endpoint compatibility with the OpenAI Whisper API
  - GET `/v1/models`
  - POST `/v1/audio/transcriptions`
- Response formats: `json` (default), `text`, `srt`, `vtt`, `verbose_json`, `diarized_json`
- Streaming: OpenAI-style file SSE, native live WebSocket, and one-turn OpenAI Realtime transcription
- Diarization on supported models (`response_format=diarized_json`)

## Run the script tests
The script uses `curl` and checks multiple paths and formats.

- Run everything:
  - `./test_api.sh`

- Run specific groups:
  - `./test_api.sh --list-groups`
  - `./test_api.sh --only=models`
  - `./test_api.sh --only=whisper`
  - `./test_api.sh --only=fluid`
  - You can combine: `./test_api.sh --only=models,negative`

Notes
- The script talks to `http://localhost:12017`
- It discovers models from `WhisperServer/Models.json` (Whisper) and from `WhisperServer/Platform/macOS/Engines/FluidTranscriptionService.swift` (Fluid)
- Exit code is non‑zero if a check fails

## Manual API testing (quick examples)

Basic JSON (default format):
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav
```

Text format:
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav \
  -F response_format=text
```

Verbose JSON (with segments):
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav \
  -F response_format=verbose_json
```

SRT subtitles:
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav \
  -F response_format=srt
```

VTT subtitles:
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav \
  -F response_format=vtt
```

Streaming a file (SSE, JSON events):
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav \
  -F response_format=json \
  -F stream=true \
  --no-buffer
```

An explicit `Accept` header is not needed. File SSE uses `transcript.text.delta` for text and
`transcript.text.segment` for speaker segments, when available. It terminates with one
`transcript.text.done` (authoritative text, which can be empty) or `error`.

Diarization (use a model that supports it):
```bash
curl -X POST http://localhost:12017/v1/audio/transcriptions \
  -F file=@jfk.wav \
  -F model=parakeet-tdt-0.6b-v3 \
  -F response_format=diarized_json
```
The response includes `segments` with speaker labels where available.

## Endpoint and parameters

GET `/v1/models` — lists available models from both providers (Whisper and Fluid). Useful to check IDs and defaults.

POST `/v1/audio/transcriptions` — multipart form fields:
- `file` (required): audio file (wav, mp3, m4a)
- `model` (optional): model ID (works for both providers)
- `response_format` (optional): `json` (default), `text`, `srt`, `vtt`, `verbose_json`, `diarized_json`
- `language` (optional): ISO‑639‑1 code, e.g. `en`
- `prompt` (optional): text prompt
- `stream` (optional): `true`/`false` — enables streaming
- `diarize` (optional): `true`/`false` — TinyASR and supported speaker-capable models, adds `speaker_segments` in JSON

Content‑type returned depends on `response_format`. File SSE responses use `text/event-stream`; there is no raw chunked fallback.

## Portable and live tests

- `swift test --package-path ASRCore`: audio conversion, wire framing, session admission,
  and live turn lifecycle with a fake recognizer. No downloads or running app.
- `python3 -m unittest discover -s scripts -p test_openai_sse_contract.py`: checks terminal events,
  exact delta text, and failure handling independently of the app.
- `python3 scripts/test_live_models.py --help` and `python3 scripts/test_openai_realtime.py --help`:
  paced end-to-end live checks against a running macOS app with real models.
  Native live checks require text before the last audio packet where supported; Realtime
  checks final text after manual commit. They report timings separately.

## Building (optional)
Most tests are HTTP-level and do not require building from source. If you want to build:
- Build: `xcodebuild build -project WhisperServer.xcodeproj -scheme WhisperServer`
- There is a small Swift test target; you can run tests from Xcode if available for your setup.

## Troubleshooting
- Server not running
  - Start the app and wait for “server started”
  - Ensure it is on `http://localhost:12017`
- No model configured
  - Pick a model in the menu bar (the app can download it)
  - Check `GET /v1/models` to see available models and defaults
- Audio file problems
  - Use small files first (e.g. `jfk.wav`)
  - Supported: wav, mp3, m4a (macOS codecs)
- Streaming issues
  - Use `-F stream=true -F response_format=json --no-buffer` for file SSE
  - Check the proxy for response buffering if events arrive all at once

## Notes
- Default port: `12017`
- Temporary files are cleaned after each request
- The server serializes transcription requests to keep things stable

## TinyASR GPU and Turbo updates

Use [the pack compatibility test](docs/tinyasr.md#verify-the-catalog) for the entire language catalog.
The short fixture verifies the file and WebSocket paths and does not measure per-language accuracy.
The headless tests also exercise the real speaker models, word timing and SSE events.
The desktop tests check an update with the previous file installed, selection preservation,
same-name imports and reuse of the existing Core ML encoder. Migration failure tests use
a private temporary directory.

Run the native inference tests with the same dependency pins as the release.

```sh
RUSTUP_TOOLCHAIN=1.91.1 python3 scripts/prepare_rust.py
cargo +1.91.1 test --manifest-path ThirdParty/Cargo.toml --locked --offline --lib --features c-api
```
