# Headless WhisperServer

The SwiftPM executable runs in the foreground on Linux and macOS without a window server,
Keychain, an application bundle or a logged-in desktop user. The macOS GUI remains an Xcode target.
Windows is not a tested target.

## Run from source

Use Swift 6.4 with a native C toolchain, Git, Python 3.9+ and rustup with Rust 1.91.1.
On macOS use Apple Silicon and macOS 27 or later. Select the full Xcode installation
for XCTest. The Linux CI job uses Ubuntu 26.04 on x86-64.

```sh
rustup toolchain install 1.91.1 --profile minimal
./scripts/build_headless.sh
.build/headless/whisper-server --help
.build/headless/whisper-server transcribe jfk.wav --language en
.build/headless/whisper-server serve --host 127.0.0.1 --port 12017
```

The build produces `.build/headless/whisper-server` and an adjacent `TinyASRModels/` directory.
Keep them together on the same platform with the Swift runtime installed, or pass
`--models /absolute/path/to/TinyASRModels` to either command. The directory must contain
`en-ru-uk.tzf` and `silero_vad.onnx`. Set `TINYASR_ASSETS_DIR` at build time to stage an
existing copy. Runtime verifies both files before serving, never downloads models, and
exits with a nonzero status on invalid assets or a bind failure.
See [distribution notes](distribution-licensing.md) before redistributing the binary.

The default bind address is loopback. For LAN access set `WHISPER_API_KEY` in the
service environment and pass `serve --host 0.0.0.0`. Remote clients then need an
`Authorization: Bearer …` header. Without the variable, requests are unauthenticated.
Loopback bypasses authentication, including requests forwarded by a local proxy.
Use a trusted network or terminate TLS and enforce authentication at the proxy.
A service manager can run the same foreground command and stop it with SIGTERM.

## Current API

* `GET /v1/models` and `GET /v1/audio/transcriptions/status` describe the loaded CPU model.
  The canonical ID is `tinyasr-en-ru-uk`, with alias `tinyasr`.
* `POST /v1/audio/transcriptions` accepts PCM16 RIFF/WAV, mono or stereo, 8–48 kHz.
  The multipart body is limited to 128 MiB and decoded audio to two hours. Use
  `language=en`, `ru`, `uk` or `auto`. File formats are JSON, text, SRT, VTT and verbose JSON.
  For incremental SSE set `stream=true` with JSON or text.
* Native live audio and [OpenAI Realtime](openai-realtime-transcription.md) use the
  same routes, PCM contracts and shared session limit as the desktop app.
* The CLI does not load whisper.cpp, FluidAudio or GigaAM. It does not offer diarization.

## Checks and boundaries

Run `./scripts/build_headless.sh --test` for a debug build, Swift unit tests, real CPU
recognition and an HTTP/WebSocket smoke test on a temporary loopback port. The smoke
test runs from a different directory with the display variables unset and verifies shutdown.
The separate `swift test --package-path ASRCore` suite needs no model files.

SwiftPM and Xcode compile the same sources from `ASRCore/Sources`, `WhisperServer/Transport`
and `WhisperServer/Engines`. The two entry points supply their own model registry, audio
input and credential source. Keep SwiftPM network dependencies aligned with the Xcode lockfile.
The CLI stages a native Rust static library. The desktop app uses its existing XCFramework.

## Local macOS QA without duplicating models

Use the current Xcode 27 toolchain and a separate build directory. The hosted
`test_parakeet_native.py api` command seeds preferences for a disposable runner
and may download models; do not run it on a personal host. Keep the existing app,
preferences, model directories and installed GigaAM worker intact.

Inventory model caches and free space before running model-dependent tests. Use
already-installed model bytes in place where the loader is read-only. Where an
isolated test account or build needs its own writable copy, use an APFS copy-on-write
clone on the same volume; never make mutable model-cache entries hard links.
Skip missing weights in an offline pass rather than letting an inference test
silently download them. For the no-download smoke use a disposable macOS session
and the already bundled TinyASR model; unit tests do not require model downloads.
